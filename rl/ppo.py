"""PPO (clipped surrogate objective) with GAE, for the tank duel task.

Rollouts are collected from a small batch of DuelEnv copies stepped in a
plain Python loop (no multiprocessing) - the physics sim is cheap enough
that this comfortably saturates a single GPU/MPS forward-pass batch, and it
keeps the code simple to read and debug.
"""

import numpy as np
import torch
import torch.nn as nn

from .env import DuelEnv


class VecDuelEnv:
    """Runs n_envs independent DuelEnv instances, auto-resetting on done."""

    def __init__(self, n_envs, include_extra_obs=True, seed=0):
        self.envs = [DuelEnv(include_extra_obs=include_extra_obs, seed=seed + i)
                     for i in range(n_envs)]
        self.obs_dim = self.envs[0].obs_dim
        self.n_envs = n_envs
        self.completed_episodes = []  # list of info["episode"] dicts, drained by caller

    def reset(self):
        return np.stack([env.reset() for env in self.envs])

    def can_shoot_mask(self):
        """1.0 per env iff that env's agent can fire right now (peeked BEFORE
        step(), so PPO can mask the shoot head's log_prob/entropy the same
        way at both action-selection and update time - see
        ActorCritic.evaluate())."""
        return np.array([env.agent_can_shoot() for env in self.envs], dtype=np.float32)

    def step(self, actions):
        """actions: dict of numpy arrays, each shape (n_envs, ...)."""
        obs_batch = np.zeros((self.n_envs, self.obs_dim), dtype=np.float32)
        rewards = np.zeros(self.n_envs, dtype=np.float32)
        dones = np.zeros(self.n_envs, dtype=np.bool_)

        for i, env in enumerate(self.envs):
            action = {k: v[i] for k, v in actions.items()}
            obs, reward, done, info = env.step(action)
            if done:
                self.completed_episodes.append(info["episode"])
                obs = env.reset()
            obs_batch[i] = obs
            rewards[i] = reward
            dones[i] = done

        return obs_batch, rewards, dones

    def drain_episode_stats(self):
        stats = self.completed_episodes
        self.completed_episodes = []
        return stats


class RolloutBuffer:
    """Fixed-length (n_steps, n_envs, ...) storage for one PPO update."""

    def __init__(self, n_steps, n_envs, obs_dim, device):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.device = device
        self.obs = torch.zeros(n_steps, n_envs, obs_dim, device=device)
        self.move_x = torch.zeros(n_steps, n_envs, dtype=torch.long, device=device)
        self.move_y = torch.zeros(n_steps, n_envs, dtype=torch.long, device=device)
        self.aim = torch.zeros(n_steps, n_envs, 1, device=device)
        self.shoot = torch.zeros(n_steps, n_envs, dtype=torch.long, device=device)
        self.shoot_mask = torch.zeros(n_steps, n_envs, device=device)
        self.log_probs = torch.zeros(n_steps, n_envs, device=device)
        self.values = torch.zeros(n_steps, n_envs, device=device)
        self.rewards = torch.zeros(n_steps, n_envs, device=device)
        self.dones = torch.zeros(n_steps, n_envs, device=device)

    def add(self, t, obs, action, log_prob, value, reward, done, shoot_mask):
        self.obs[t] = obs
        self.move_x[t] = action["move_x"]
        self.move_y[t] = action["move_y"]
        self.aim[t] = action["aim"]
        self.shoot[t] = action["shoot"]
        self.shoot_mask[t] = torch.as_tensor(shoot_mask, device=self.device)
        self.log_probs[t] = log_prob
        self.values[t] = value
        self.rewards[t] = torch.as_tensor(reward, device=self.device)
        self.dones[t] = torch.as_tensor(done, dtype=torch.float32, device=self.device)

    def compute_gae(self, last_value, gamma, gae_lambda):
        advantages = torch.zeros_like(self.rewards)
        last_gae = torch.zeros(self.n_envs, device=self.device)
        for t in reversed(range(self.n_steps)):
            next_value = last_value if t == self.n_steps - 1 else self.values[t + 1]
            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + self.values
        return advantages, returns

    def batches(self, advantages, returns, minibatch_size):
        n = self.n_steps * self.n_envs
        obs = self.obs.reshape(n, -1)
        actions = {
            "move_x": self.move_x.reshape(n),
            "move_y": self.move_y.reshape(n),
            "aim": self.aim.reshape(n, 1),
            "shoot": self.shoot.reshape(n),
        }
        shoot_mask = self.shoot_mask.reshape(n)
        log_probs = self.log_probs.reshape(n)
        advantages = advantages.reshape(n)
        returns = returns.reshape(n)

        idx = torch.randperm(n, device=self.device)
        for start in range(0, n, minibatch_size):
            batch_idx = idx[start:start + minibatch_size]
            yield (
                obs[batch_idx],
                {k: v[batch_idx] for k, v in actions.items()},
                shoot_mask[batch_idx],
                log_probs[batch_idx],
                advantages[batch_idx],
                returns[batch_idx],
            )


class PPO:
    def __init__(self, network, device, lr=3e-4, gamma=0.99, gae_lambda=0.95,
                 clip_eps=0.2, value_coef=0.5, entropy_coef=0.01, max_grad_norm=0.5,
                 epochs=4, minibatch_size=256):
        self.net = network.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.epochs = epochs
        self.minibatch_size = minibatch_size

    @torch.no_grad()
    def collect_rollout(self, vec_env, obs, n_steps):
        buffer = RolloutBuffer(n_steps, vec_env.n_envs, vec_env.obs_dim, self.device)
        obs_t = torch.as_tensor(obs, device=self.device)

        for t in range(n_steps):
            # Peeked BEFORE acting so the mask used here (for the stored old
            # log_prob) matches the one evaluate() will use later for the
            # same timestep - see ActorCritic.evaluate()'s docstring.
            shoot_mask = torch.as_tensor(vec_env.can_shoot_mask(), device=self.device)
            action, log_prob, value = self.net.act(obs_t, shoot_mask=shoot_mask)
            action_np = {k: v.cpu().numpy() for k, v in action.items()}
            next_obs, reward, done = vec_env.step(action_np)

            buffer.add(t, obs_t, action, log_prob, value, reward, done, shoot_mask)
            obs_t = torch.as_tensor(next_obs, device=self.device)

        last_value = self.net.value_only(obs_t)
        return buffer, last_value, obs_t

    def update(self, buffer, last_value):
        advantages, returns = buffer.compute_gae(last_value, self.gamma, self.gae_lambda)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # explained_variance: how much of the return's variance the value function
        # accounts for (1.0 = perfect predictions, 0.0 = no better than predicting
        # the mean, negative = worse than that). A value stuck near 0 despite lots
        # of training data means the critic isn't learning, which starves GAE of a
        # useful baseline and destabilizes the policy update on top of it.
        with torch.no_grad():
            ret_var = returns.var()
            explained_variance = (
                1.0 - (returns - buffer.values).var() / (ret_var + 1e-8)
                if ret_var > 1e-8 else torch.tensor(0.0)
            ).item()

        stats = {
            "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
            "approx_kl": 0.0, "clip_fraction": 0.0, "grad_norm": 0.0,
            "explained_variance": explained_variance, "n": 0,
        }
        for _ in range(self.epochs):
            for obs_b, action_b, shoot_mask_b, old_log_prob_b, adv_b, ret_b in buffer.batches(
                advantages, returns, self.minibatch_size
            ):
                log_prob, entropy, value = self.net.evaluate(obs_b, action_b, shoot_mask=shoot_mask_b)
                log_ratio = log_prob - old_log_prob_b
                ratio = log_ratio.exp()

                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = nn.functional.mse_loss(value, ret_b)
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    # http://joschu.net/blog/kl-approx.html "k3" estimator: low
                    # variance, always >= 0, exact in expectation.
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    clip_fraction = (
                        (ratio - 1.0).abs() > self.clip_eps
                    ).float().mean().item()

                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.mean().item()
                stats["approx_kl"] += approx_kl
                stats["clip_fraction"] += clip_fraction
                stats["grad_norm"] += grad_norm.item()
                stats["n"] += 1

        for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm"):
            stats[k] /= max(1, stats["n"])
        return stats


@torch.no_grad()
def collect_rollout_two_player(ppo_a, ppo_b, vec_env, obs_a, obs_b, n_steps):
    """Like PPO.collect_rollout, but for two INDEPENDENT networks (ppo_a's
    and ppo_b's) sharing one VecTwoPlayerEnv - each net only ever sees and
    trains on its own seat's experience, so a plain RolloutBuffer per side
    (unchanged from the shared-weight path) is all that's needed; only the
    stepping loop differs, since now two separate forward passes drive the
    two seats instead of one batched pass."""
    device = ppo_a.device
    buffer_a = RolloutBuffer(n_steps, vec_env.n_envs, vec_env.obs_dim, device)
    buffer_b = RolloutBuffer(n_steps, vec_env.n_envs, vec_env.obs_dim, device)
    obs_a_t = torch.as_tensor(obs_a, device=device)
    obs_b_t = torch.as_tensor(obs_b, device=device)

    for t in range(n_steps):
        shoot_mask_a = torch.as_tensor(vec_env.can_shoot_mask_a(), device=device)
        shoot_mask_b = torch.as_tensor(vec_env.can_shoot_mask_b(), device=device)
        action_a, log_prob_a, value_a = ppo_a.net.act(obs_a_t, shoot_mask=shoot_mask_a)
        action_b, log_prob_b, value_b = ppo_b.net.act(obs_b_t, shoot_mask=shoot_mask_b)
        action_a_np = {k: v.cpu().numpy() for k, v in action_a.items()}
        action_b_np = {k: v.cpu().numpy() for k, v in action_b.items()}

        next_obs_a, next_obs_b, reward_a, reward_b, done = vec_env.step(action_a_np, action_b_np)

        buffer_a.add(t, obs_a_t, action_a, log_prob_a, value_a, reward_a, done, shoot_mask_a)
        buffer_b.add(t, obs_b_t, action_b, log_prob_b, value_b, reward_b, done, shoot_mask_b)
        obs_a_t = torch.as_tensor(next_obs_a, device=device)
        obs_b_t = torch.as_tensor(next_obs_b, device=device)

    last_value_a = ppo_a.net.value_only(obs_a_t)
    last_value_b = ppo_b.net.value_only(obs_b_t)
    return buffer_a, last_value_a, obs_a_t, buffer_b, last_value_b, obs_b_t
