"""Run training experiments unattended, in chunks, with a proper evaluation
after each (see README.md).

    ./venv/bin/python -m rl.br_pipeline a          # plan step A
    ./venv/bin/python -m rl.br_pipeline b          # plan step B (continues A's run)
    ./venv/bin/python -m rl.br_pipeline c          # any experiment in EXPERIMENTS below
    ./venv/bin/python -m rl.br_pipeline list       # experiments and whether they're done
    ./venv/bin/python -m rl.br_pipeline status [RUN]   # chunk table (default: every run)

Each experiment trains one run folder in CHUNK-step chunks. After every
chunk the new checkpoint gets a proper evaluation:
  - 200 matches vs 9 scripted bots (rl/br_eval.py bots) -> average place
  - 100 matches of 5 vs 5 against the previous chunk (rl/br_eval.py h2h)
A chunk counts as improving if its place vs bots beats the run's best so
far by MIN_GAIN_BOTS, or it beats the previous chunk head-to-head by
MIN_GAIN_H2H. An experiment stops after two chunks in a row that aren't
improving, or after its step budget. (Reaching TARGET_PLACE is noted but
doesn't stop it.)

Best checkpoints:
  - checkpoints/<run>/best.pt: the run's best chunk (place vs bots)
  - checkpoints/best.pt: the best of every run so far, what main.py plays.
    A new overall best is re-checked on 400 different matches
    ("confirmed" in checkpoints/best.json) since the best of many noisy
    scores is usually a little lucky.

Safe to stop at any time (Ctrl-C, sleep, battery): run the same command
again and it carries on from the last saved point.
"""

import json
import os
import shutil
import subprocess
import sys
import time

CK = "checkpoints"
RUN3 = os.path.join(CK, "br_2026-11-23_11-31-05", "latest.pt")   # run 3 (no classes)
GLOBAL_BEST = os.path.join(CK, "best.pt")
GLOBAL_INFO = os.path.join(CK, "best.json")
CHUNK = 5_000_000
TARGET_PLACE = 3.0
MIN_GAIN_BOTS = 0.10
MIN_GAIN_H2H = 0.25
CONFIRM_MATCHES, CONFIRM_SEED = 400, 9_000_000
EVAL_MATCHES = 400      # per chunk vs bots (was 200: the same checkpoint scored 3.44-3.79 on 200)

# Free-for-all experiments (mode="ffa"). Scripted bots are far too easy in
# FFA (the battle royale best gets K/D ~12 against them), so FFA is scored
# head-to-head: 5 tanks of the checkpoint vs 5 of a fixed reference (the
# battle royale best when the first FFA experiment started), K/D ratio
# new / reference (1.0 = equal). Lower-is-better everywhere below, so the
# FFA "score" is -ratio.
FFA_REFERENCE = os.path.join(CK, "ffa_reference.pt")
GLOBAL_BEST_FFA = os.path.join(CK, "best_ffa.pt")
GLOBAL_INFO_FFA = os.path.join(CK, "best_ffa.json")
FFA_EVAL_ROUNDS = 2         # x 10 complete 5-minute worlds per FFA evaluation
MIN_GAIN_RATIO = 0.08       # K/D ratio vs reference, over the run's best
MIN_GAIN_H2H_RATIO = 0.15   # K/D ratio vs the previous chunk
FFA_TRAIN = ["--old-slots", "3", "--selfplay-share", "0.25", "--lr", "1e-4", "--target-kl", "0.015"]
COMMON = ["--sync", "--entropy-coef", "0.003", "--entropy-coef-final", "0.003"]
VS_BOTS_A = ["--scripted-slots", "4", "--selfplay-share", "0.25"]
VS_BOTS_B = ["--scripted-slots", "3", "--old-slots", "2", "--selfplay-share", "0"]

# name -> run folder, starting weights for a new run ("best" = checkpoints/
# best.pt when the experiment starts), br_train flags, reward overrides
# (rl/br_env.py constants), experiment that must finish first, step budget.
EXPERIMENTS = {
    "a": dict(run="br_plan", init=RUN3, flags=VS_BOTS_A, after=None, max_steps=40_000_000,
              about="plan step A: run 3 widened to classes, 4 scripted bots in 3/4 of matches, "
                    "health-curve + top-3 rewards"),
    "b": dict(run="br_plan", flags=VS_BOTS_B, after="a", max_steps=40_000_000,
              about="plan step B: 5 trained + 2 old snapshots + 3 scripted bots per match"),
    "c": dict(run="br_perclass", init="best", flags=VS_BOTS_B + ["--arch", "per-class"],
              after="b", max_steps=40_000_000,
              about="per-class network: shared first layer, separate hidden layer + outputs "
                    "per class, every class starting as a copy of the best network"),
    "c2": dict(run="br_perclass2", init="best", after="b", max_steps=40_000_000,
               flags=VS_BOTS_B + ["--arch", "per-class", "--lr", "1e-4", "--target-kl", "0.015"],
               about="per-class network again, with smaller, capped updates (lr 1e-4, target "
                     "KL 0.015): c regressed at lr 2.5e-4"),
    "ffa1": dict(run="ffa_1", mode="ffa", init="best", after=None, max_steps=60_000_000,
                 flags=FFA_TRAIN,
                 about="free-for-all: no zone, 2x map, respawns; kills/deaths (scaled by level) and "
                       "damage dominate the reward, xp 5x less; opponents = self + 3 old snapshots"),
    # Queued ideas. Each starts from the overall best when it begins (dense or
    # per-class, whichever that is) and changes one thing, so its effect is
    # readable from the table.
    "i": dict(run="br_gamma", init="best", after="c", max_steps=60_000_000,
              flags=VS_BOTS_B + ["--lr", "1e-4", "--target-kl", "0.015", "--gamma", "0.999"],
              about="longer horizon (gamma 0.995 -> 0.999): at 0.995 the top-3 bonus ~95 s away "
                    "is worth ~5% from the start of a match, so early deaths look cheap; most "
                    "lost places are deaths in the first ~40 s"),
    "h": dict(run="br_amix", init="best", after="ffa1", max_steps=30_000_000,
              flags=VS_BOTS_A + ["--lr", "1e-4", "--target-kl", "0.015"],
              about="step A's opponent mix (4 scripted in 3/4 of matches, no old snapshots) with "
                    "the small capped updates: every B-mix chunk after the first got worse"),
    "d": dict(run="br_choose", init="best", after="ffa1", max_steps=30_000_000,
              flags=VS_BOTS_B + ["--evolve-eps", "0.5", "--evolve-eps-final", "0.25"],
              about="learned class choice: the policy picks its class (mixed with 50% -> 25% "
                    "random picks so every class keeps getting played)"),
    "e": dict(run="br_xplight", init="best", after="c", max_steps=30_000_000, flags=VS_BOTS_B,
              rewards={"XP_REWARD": 0.008},
              about="less reward for xp (0.02 -> 0.008) so placement and survival dominate the "
                    "return instead of farming"),
    "f": dict(run="br_morebots", init="best", after="c", max_steps=30_000_000,
              flags=["--scripted-slots", "5", "--old-slots", "2", "--selfplay-share", "0"],
              about="train mostly against what we're scored on: 3 trained + 2 old + 5 scripted"),
    "g": dict(run="br_polish", init="best", after="c", max_steps=30_000_000,
              flags=VS_BOTS_B + ["--lr", "1e-4", "--target-kl", "0.015"],
              about="dense network with c2's smaller, capped updates (lr 1e-4, target KL 0.015): "
                    "the control for c2"),
}

PY = sys.executable


def mode_of(name):
    return EXPERIMENTS[name].get("mode", "br")


def best_paths(mode):
    if mode == "ffa":
        return GLOBAL_BEST_FFA, GLOBAL_INFO_FFA
    if os.environ.get("AUTODIEP_BR_RULES", "v1") != "v1":   # other rules: own best
        r = os.environ["AUTODIEP_BR_RULES"]
        return os.path.join(CK, f"best_{r}.pt"), os.path.join(CK, f"best_{r}.json")
    return GLOBAL_BEST, GLOBAL_INFO


def score(res):
    """Lower is better: battle royale place vs bots, or -K/D ratio (FFA)."""
    return -res["ref"]["ratio"] if "ref" in res else res["bots"]["place"]


def run_dir(name):
    return os.path.join(CK, EXPERIMENTS[name]["run"])


def log(run, msg):
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    os.makedirs(run, exist_ok=True)
    with open(os.path.join(run, "pipeline.log"), "a") as f:
        f.write(line + "\n")


def load_state(run):
    path = os.path.join(run, "pipeline.json")
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return {"chunks": [], "start": {}, "done": {}}


def save_state(run, st):
    os.makedirs(run, exist_ok=True)
    path = os.path.join(run, "pipeline.json")
    with open(path + ".tmp", "w") as f:
        json.dump(st, f, indent=1)
    os.replace(path + ".tmp", path)


def latest_ts(run):
    import torch
    return torch.load(os.path.join(run, "latest.pt"), map_location="cpu")["timesteps"]


def train(name, target):
    ex, run = EXPERIMENTS[name], run_dir(name)
    cmd = [PY, "-u", "-m", "rl.br_train", "--timesteps", str(target)] + COMMON + ex["flags"]
    if os.path.isfile(os.path.join(run, "latest.pt")):
        cmd += ["--resume", run]
    else:
        init = ex["init"]
        if init == "best":
            init = os.path.join(run, "init.pt")
            if not os.path.isfile(init):
                os.makedirs(run, exist_ok=True)
                src = GLOBAL_BEST
                own = best_paths(mode_of(name))[0]
                if own != GLOBAL_BEST and os.path.isfile(own):
                    src = own
                shutil.copy(src, init)     # freeze the starting point
        cmd += ["--run-name", ex["run"], "--init-from", init]
    env = dict(os.environ)
    if ex.get("rewards"):
        env["AUTODIEP_REWARDS"] = json.dumps(ex["rewards"])
    log(run, f"[{name}] train -> {target / 1e6:.2f}M steps  (log: {run}/train.log)")
    with open(os.path.join(run, "train.log"), "a") as f:
        f.write(f"\n=== {time.ctime()} [{name}] {' '.join(cmd)}\n")
        if ex.get("rewards"):
            f.write(f"=== AUTODIEP_REWARDS={env['AUTODIEP_REWARDS']}\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0:
        raise SystemExit(f"training exited with code {r.returncode}; see {run}/train.log")


def evaluate(ckpt, prev, mode="br"):
    import torch
    from .br_eval import ffa_head_to_head, head_to_head, vs_bots
    torch.set_num_threads(2)
    if mode == "ffa":
        res = {"ref": ffa_head_to_head(ckpt, FFA_REFERENCE, FFA_EVAL_ROUNDS)}
        if prev:
            res["h2h"] = ffa_head_to_head(ckpt, prev, FFA_EVAL_ROUNDS)
        return res
    res = {"bots": vs_bots(ckpt, EVAL_MATCHES)}
    if prev:
        res["h2h"] = head_to_head(ckpt, prev, 100)
    return res


def global_best(mode="br"):
    info = best_paths(mode)[1]   # (battle royale: for the rules this process runs)
    if os.path.isfile(info):
        with open(info) as f:
            return json.load(f)
    return None


def offer_global_best(name, ckpt, ts, bots, res=None):
    """Make ckpt the overall best of its mode if it beats the current one."""
    mode = mode_of(name)
    best_pt, best_info = best_paths(mode)
    run = run_dir(name)
    if mode == "ffa":
        cur = global_best("ffa")
        ratio = res["ref"]["ratio"]
        if cur and ratio <= cur["ratio"]:
            return
        from .br_eval import ffa_head_to_head
        log(run, f"new FFA best (K/D ratio {ratio:.2f}); re-checking on {2 * FFA_EVAL_ROUNDS * 10} other worlds")
        conf = ffa_head_to_head(ckpt, FFA_REFERENCE, 2 * FFA_EVAL_ROUNDS, seed=CONFIRM_SEED)
        shutil.copy(ckpt, best_pt + ".tmp")
        os.replace(best_pt + ".tmp", best_pt)
        info = {"experiment": name, "run": EXPERIMENTS[name]["run"], "ckpt": ckpt, "ts": ts,
                "ratio": ratio, "confirmed_ratio": conf["ratio"], "confirmed_kd": conf["new_kd"],
                "reference_kd": conf["old_kd"], "when": time.strftime("%Y-%m-%d %H:%M")}
        with open(best_info, "w") as f:
            json.dump(info, f, indent=1)
        log(run, f"{best_pt} <- {ckpt}: K/D ratio {ratio:.2f}, confirmed {conf['ratio']:.2f}")
        return
    cur = global_best()
    if cur and bots["place"] >= cur["place"]:
        return
    from .br_eval import vs_bots
    log(run, f"new overall best ({bots['place']:.2f}); re-checking on {CONFIRM_MATCHES} other matches")
    conf = vs_bots(ckpt, CONFIRM_MATCHES, seed=CONFIRM_SEED)
    shutil.copy(ckpt, best_pt + ".tmp")
    os.replace(best_pt + ".tmp", best_pt)
    info = {"experiment": name, "run": EXPERIMENTS[name]["run"], "ckpt": ckpt, "ts": ts,
            "place": bots["place"], "place_se": bots["place_se"],
            "confirmed_place": conf["place"], "confirmed_se": conf["place_se"],
            "confirmed_top3": conf["top3"], "confirmed_win": conf["win"],
            "when": time.strftime("%Y-%m-%d %H:%M")}
    info["rules"] = os.environ.get("AUTODIEP_BR_RULES", "v1")
    with open(best_info, "w") as f:
        json.dump(info, f, indent=1)
    log(run, f"{best_pt} <- {ckpt}: place {bots['place']:.2f}, confirmed "
             f"{conf['place']:.2f} ± {conf['place_se']:.2f} on {CONFIRM_MATCHES} new matches")


def seed_global_best():
    """First time: make the best chunk of any existing run the overall best."""
    if global_best():
        return
    cands = []
    for name in EXPERIMENTS:
        if mode_of(name) != "br":
            continue
        for c in load_state(run_dir(name))["chunks"]:
            if os.path.isfile(c["ckpt"]):
                cands.append((c["bots"]["place"], name if c["step"] == "start" else c["step"], c))
    if cands:
        _, name, c = min(cands, key=lambda x: x[0])
        offer_global_best(name if name in EXPERIMENTS else "a", c["ckpt"], c["ts"], c["bots"])


def table_ffa(rows, st):
    out = ["  exp   steps     K/D vs ref (new/ref)   ratio  level  kills/life   h2h vs prev (ratio)",
           "  ----  -------   --------------------   -----  -----  ----------   -------------------"]
    for c in rows:
        r, h = c["ref"], c.get("h2h")
        hs = f"{h['new_kd']:.2f} / {h['old_kd']:.2f} ({h['ratio']:.2f})" if h else "-"
        mark = "" if c.get("improving") is None else ("  improving" if c["improving"] else "  flat")
        out.append(f"  {c['step']:>5} {c['ts'] / 1e6:6.2f}M   {r['new_kd']:6.2f} / {r['old_kd']:5.2f}       "
                   f"{r['ratio']:5.2f}  {r['new_level']:5.1f}  {r['new_kills_per_life']:8.2f}     {hs}{mark}")
    best = min(rows, key=lambda c: score(c))
    out.append(f"\n  run best: {best['ts'] / 1e6:.1f}M ({best['step']}), K/D ratio vs reference "
               f"{best['ref']['ratio']:.2f}")
    for s_, why in st["done"].items():
        out.append(f"  {s_} finished: {why}")
    return "\n".join(out)


def table(st):
    rows = st["chunks"]
    if not rows:
        return "  (no chunks evaluated yet)"
    if "ref" in rows[0]:
        return table_ffa(rows, st)
    out = ["  exp   steps     vs bots place     win  top-3  level   h2h vs prev (new/old)",
           "  ----  -------   ---------------  -----  -----  -----   ---------------------"]
    for c in rows:
        b = c["bots"]
        h = c.get("h2h")
        hs = f"{h['new_place']:.2f} / {h['old_place']:.2f}" if h else "-"
        mark = "" if c.get("improving") is None else ("  improving" if c["improving"] else "  flat")
        out.append(f"  {c['step']:>5} {c['ts'] / 1e6:6.2f}M   {b['place']:5.2f} ± {b['place_se']:.2f}   "
                   f"{b['win']:5.1%}  {b['top3']:5.0%}  {b['level']:5.1f}   {hs:<21}{mark}")
    best = min(rows, key=lambda c: c["bots"]["place"])
    out.append(f"\n  run best: {best['ts'] / 1e6:.1f}M ({best['step']}), place {best['bots']['place']:.2f}")
    for s, why in st["done"].items():
        out.append(f"  {s} finished: {why}")
    return "\n".join(out)


def run_experiment(name):
    ex, run = EXPERIMENTS[name], run_dir(name)
    mode = mode_of(name)
    if os.environ.get("AUTODIEP_NO_CLASSES") == "1":
        raise SystemExit("Unset AUTODIEP_NO_CLASSES: experiments train with classes.")
    want = {"AUTODIEP_MODE": mode, "AUTODIEP_BR_RULES": "v1", **ex.get("env", {})}
    defaults = {"AUTODIEP_MODE": "br", "AUTODIEP_BR_RULES": "v1"}
    if any(os.environ.get(k, defaults.get(k)) != v for k, v in want.items()):
        # Game mode / rules are read at import (game/settings.py), so restart
        # this process with the experiment's settings; training and
        # evaluation workers inherit them.
        os.execve(PY, [PY, "-m", "rl.br_pipeline", name], dict(os.environ, **want))
    if mode == "ffa" and not os.path.isfile(FFA_REFERENCE):
        shutil.copy(GLOBAL_BEST, FFA_REFERENCE)    # frozen for good: every FFA score uses it
    if ex["after"]:
        dep = load_state(run_dir(ex["after"]))
        if ex["after"] not in dep["done"]:
            raise SystemExit(f"Run experiment {ex['after']!r} first.")
    if os.environ.get("AUTODIEP_BR_RULES", "v1") == "v1":
        seed_global_best()
    st = load_state(run)
    if name in st["done"]:
        print(table(st))
        raise SystemExit(f"\n{name} already finished ({st['done'][name]}).")
    st.setdefault("config", {})[name] = {k: v for k, v in ex.items() if k != "after"}
    save_state(run, st)

    # A new run starts with an evaluation of its starting weights (step_0).
    if not st["chunks"]:
        if not os.path.isfile(os.path.join(run, "latest.pt")):
            train(name, 0)
        base = os.path.join(run, "chunk_0.pt")
        shutil.copy(os.path.join(run, "step_0.pt"), base)
        log(run, f"[{name}] evaluating the starting weights")
        res = evaluate(base, None, mode)
        st["chunks"].append({"step": "start", "ts": 0, "ckpt": base, **res, "improving": None})
        shutil.copy(base, os.path.join(run, "best.pt"))
        save_state(run, st)
        print(table(st))

    if name not in st["start"]:
        st["start"][name] = latest_ts(run)
        save_state(run, st)
    begin = st["start"][name]

    while True:
        mine = [c for c in st["chunks"] if c["step"] == name]
        if len(mine) >= 2 and not mine[-1]["improving"] and not mine[-2]["improving"]:
            why = "two chunks in a row without meaningful improvement"
            break
        target = begin + (len(mine) + 1) * CHUNK
        if target - begin > ex["max_steps"]:
            why = f"used its {ex['max_steps'] / 1e6:.0f}M steps"
            break
        if latest_ts(run) < target - 50_000:        # (a rollout can overshoot a little)
            train(name, target)
        ts = latest_ts(run)
        ckpt = os.path.join(run, f"chunk_{ts}.pt")
        shutil.copy(os.path.join(run, "latest.pt"), ckpt)
        prev = st["chunks"][-1]
        log(run, f"[{name}] evaluating {ts / 1e6:.1f}M vs " + (
            "the FFA reference and the previous chunk" if mode == "ffa" else
            f"bots ({EVAL_MATCHES} matches) and the previous chunk ({prev['ts'] / 1e6:.1f}M)"))
        res = evaluate(ckpt, prev["ckpt"], mode)
        best = min(score(c) for c in st["chunks"])
        if mode == "ffa":
            run_best_ratio = -best
            improving = (res["ref"]["ratio"] - run_best_ratio >= MIN_GAIN_RATIO
                         or res["h2h"]["ratio"] >= 1 + MIN_GAIN_H2H_RATIO)
            summary = (f"K/D ratio vs reference {res['ref']['ratio']:.2f} (run best before {-best:.2f}), "
                       f"vs previous chunk {res['h2h']['ratio']:.2f}")
            hit = ""
        else:
            gain_bots = best - res["bots"]["place"]
            gain_h2h = res["h2h"]["old_place"] - res["h2h"]["new_place"]
            improving = gain_bots >= MIN_GAIN_BOTS or gain_h2h >= MIN_GAIN_H2H
            summary = (f"place {res['bots']['place']:.2f} (run best before {best:.2f}), h2h "
                       f"{res['h2h']['new_place']:.2f} vs {res['h2h']['old_place']:.2f}")
            hit = "  ** target reached **" if res["bots"]["place"] <= TARGET_PLACE else ""
        improving = bool(improving)
        if score(res) < best:
            shutil.copy(ckpt, os.path.join(run, "best.pt"))
        st["chunks"].append({"step": name, "ts": ts, "ckpt": ckpt, **res, "improving": improving})
        save_state(run, st)
        log(run, f"[{name}] {ts / 1e6:.1f}M: {summary} -> {'improving' if improving else 'flat'}{hit}")
        offer_global_best(name, ckpt, ts, res.get("bots"), res)
        print(table(st), flush=True)

    st["done"][name] = why
    save_state(run, st)
    log(run, f"[{name}] done: {why}")
    print(table(st))


def list_experiments():
    for name, ex in EXPERIMENTS.items():
        st = load_state(run_dir(name))
        state = st["done"].get(name) or ("running / partly done" if name in st["start"] else "not started")
        print(f"  {name:>4}  {ex['run']:<14} {state}\n        {ex['about']}")
    g = global_best()
    if g:
        print(f"\n  overall best (battle royale): {g['ckpt']} ({g['experiment']}), place {g['place']:.2f}, "
              f"confirmed {g['confirmed_place']:.2f} ± {g['confirmed_se']:.2f}")
    g = global_best("ffa")
    if g:
        print(f"  overall best (FFA): {g['ckpt']} ({g['experiment']}), K/D ratio vs reference "
              f"{g['ratio']:.2f}, confirmed {g['confirmed_ratio']:.2f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    if args[0] == "list":
        list_experiments()
    elif args[0] == "status":
        runs = [os.path.join(CK, args[1])] if len(args) > 1 else \
            sorted({run_dir(n) for n in EXPERIMENTS})
        for r in runs:
            if os.path.isfile(os.path.join(r, "pipeline.json")):
                print(f"\n  {r}\n{table(load_state(r))}")
        list_experiments()
    elif args[0] in EXPERIMENTS:
        run_experiment(args[0])
    else:
        raise SystemExit(f"unknown experiment {args[0]!r}; see: ./venv/bin/python -m rl.br_pipeline list")
