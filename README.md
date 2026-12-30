# autoDiep

A 10-tank diep.io-style battle royale (no respawns, shrinking zone, stat
upgrades, tier-2 classes at level 7, tier-3 at level 14: bullet classes,
Trapper, Smasher and Overseer, whose drones follow your mouse while you hold
fire; tier 4 at 20, with diep's 15/30/45 in free-for-all) with bots trained by
PPO self-play. There is also a free-for-all mode with respawns (section 2b).

Everything here runs offline: the game, training, evaluation and the
status tools only need the local `venv/`. All commands are run from the
project folder (`cd ~/dev/autoDiep`).

---

## 1. Play

```sh
./venv/bin/python main.py                  # you vs 9 bots (best trained bots found)
./venv/bin/python main.py --spectate       # watch 10 bots
./venv/bin/python main.py --bots scripted  # you vs 9 hand-written bots
./venv/bin/python main.py --checkpoint checkpoints/br_plan/best.pt
./venv/bin/python main.py --deterministic  # bots always take their top choice
./venv/bin/python main.py --ffa            # free-for-all: no zone, bigger map, respawns (section 2b)
./venv/bin/python main.py --no-classes --checkpoint checkpoints/br_2026-11-23_11-31-05/latest.pt
                                           # run 3 (trained before classes), everyone Basic
```

### Play against each stage

Oldest to newest. The dates are when each bot was trained.

```sh
# 1. 1v1 duels, PPO self-play (Nov 22-23, watch only)
./venv/bin/python -m rl.watch_versus --run checkpoints/2026-11-22_00-56-23
./venv/bin/python -m rl.watch_versus --run checkpoints/2026-11-23_00-08-13       # half the fire rate

# 2. First battle royale bots, no classes (Nov 23)
./venv/bin/python main.py --no-classes --checkpoint checkpoints/br_2026-11-23_01-08-28/latest.pt   # run 1: barely levels up
./venv/bin/python main.py --no-classes --checkpoint checkpoints/br_2026-11-23_02-04-59/latest.pt   # run 2: learned to farm
./venv/bin/python main.py --no-classes --checkpoint checkpoints/br_2026-11-23_11-31-05/latest.pt   # run 3: real diep physics

# 3. Battle royale with classes (Nov 25-26)
./venv/bin/python main.py --bots policy --checkpoint checkpoints/br_plan/best.pt     # steps A and B
./venv/bin/python main.py --bots policy --checkpoint checkpoints/best.pt             # best PPO bot

# 4. Free-for-all (Nov 26-27)
./venv/bin/python main.py --ffa --checkpoint checkpoints/ffa_1/best.pt               # first FFA bot
./venv/bin/python main.py --ffa                                                      # best FFA bot
./venv/bin/python main.py --ffa --bot-class triplet                                  # also ranger, streamliner, annihilator

# 5. Transformers (Dec 28-29), battle royale
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_br.pt        # copies the PPO bot
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_me.pt        # + the player's movement
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_rl.pt        # + reinforcement learning
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_aggro.pt     # first aggressive bot
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_strong.pt    # aims by choosing a target
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_win.pt       # places best
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_aggro_v4.pt  # charges you
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_closer.pt    # win bot, then aggro for the last two
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_aggro_final.pt    # aggro, trained twice as long
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_closer_final.pt   # the final bot
```

Add `--spectate` to any `main.py` line to watch instead of play. To film a match,
replace `main.py` with `-m video.clips play` (see `video/clips.py`). All
transformer bots now use the zone rule and low randomness from section 2c, so the
older ones play better than they did when they were made.

What the current game can't run (the September 1v1 bots, runs 4 and 5, the per-class
network, the early transformers as they first played) is in `legacy/film.py`:

```sh
./venv/bin/python -m legacy.film list
./venv/bin/python -m legacy.film play run4                      # play against a stage
./venv/bin/python -m legacy.film september video/clips/sept.mp4 # film the first 1v1 bots (watch only)
```

With no `--checkpoint`, the game uses `checkpoints/best.pt`, the best
checkpoint of every experiment so far (see `checkpoints/best.json`). If
that doesn't exist, it uses the newest `checkpoints/br_*` run's `best.pt`,
then its `latest.pt`. Controls are listed at the top
of `game/game.py`. In game, Z/X/C/V/B or clicking a box picks a class at
level 7.

If a checkpoint was trained on an older input layout, the game prints
"doesn't match the current game" and uses scripted bots instead. That
applies to runs 4 and 5 (`br_2026-11-23_15-40-42`, `br_2026-11-23_17-54-45`).

---

## 2. The training plan (steps A and B)

Both steps train one run, `checkpoints/br_plan`. Run them one after the
other:

```sh
caffeinate -is ./venv/bin/python -m rl.br_pipeline a    # step A
caffeinate -is ./venv/bin/python -m rl.br_pipeline b    # step B, after A finishes
```

`caffeinate -is` keeps the Mac awake while the command runs. The laptop
lid must stay open: macOS sleeps on a closed lid when running on battery.
Training uses every CPU core, so expect about 1–2 hours per step and fast
battery drain; plug in if you can. Low Power Mode makes it a lot slower.

**Stopping and resuming:** Ctrl-C (or a sleep, or a dead battery) is
safe. Run the same command again and it continues from the last
checkpoint, saved about once a minute of training. A half-finished
evaluation is simply redone.

### What each step does

| | Step A | Step B |
|---|---|---|
| starts from | run 3's weights, widened to the class inputs (Basic tanks play exactly like run 3 at the start) | where step A ended (`latest.pt`) |
| opponents in each match | 3/4 of matches: 6 trained tanks + 4 scripted bots; 1/4: all 10 trained (self-play) | 5 trained + 2 old snapshots of this run (at least 2M steps old, re-picked every ~0.5M steps) + 3 scripted bots |
| classes | random at level 7 (each about 25%) | same |
| exploration bonus | held at 0.003 | same |
| rewards | see "Rewards" below | same |

Each step trains in **5M-step chunks**. After every chunk the pipeline:

1. plays **200 matches** of the new checkpoint vs 9 scripted bots;
2. plays **100 head-to-head matches**, 5 new tanks vs 5 from the previous
   chunk;
3. marks the chunk *improving* if its placement vs bots beats the best so
   far by 0.10, or it beats the previous chunk head-to-head by 0.25
   places;
4. copies the checkpoint with the best placement vs bots to
   `checkpoints/br_plan/best.pt`, which is what the game plays.

A step stops on its own when it:
- **reaches the target** (average place 3.0 or better vs bots);
- has **two chunks in a row** that aren't improving; or
- has used **40M steps**.

The starting point (run 3, widened, before any training) is evaluated
first. Measured: **place 4.21 ± 0.21**, top 3 in 55% of matches.

The thresholds are at the top of `rl/br_pipeline.py`: `CHUNK`,
`MAX_STEPS`, `TARGET_PLACE`, `MIN_GAIN_BOTS`, `MIN_GAIN_H2H`. The opponent
mix of each step is in `STEPS` in the same file.

**Starting a step over:** step A can't be redone on its own, because
step B continues the same run. To start the whole plan from scratch,
delete or rename `checkpoints/br_plan`:
`mv checkpoints/br_plan checkpoints/br_plan_old`.

### Rewards (`rl/br_env.py`, top of file)

| Reward | Value |
|---|---|
| XP gained | `0.02` × xp |
| Damage dealt to tanks | `2.0` per full enemy health bar (fraction of their max HP) |
| Health curve | `Φ = 4·√(hp/max_hp)`, rewarded as Φ(after) − Φ(before) each decision. A hit at low health costs much more than at full health (full→80%: −0.42, 30%→10%: −0.93), healing pays it back, death drops Φ to 0. Replaces the old flat −0.015 per HP. |
| Each tank you outlive | `+0.4` |
| Final placement | 1st `+8`, 2nd `+6`, 3rd `+4`, paid once when your place is decided |
| Kill | `+1` |
| Death | `−2` |

`HEALTH_C = 4.0` sets how bad taking damage is. If the bots get
passive (few kills, low level), lower it to 2–3. On a timeout at 150 s,
every survivor counts as 1st.

### More experiments (`rl/br_pipeline.py`, `EXPERIMENTS`)

Steps A and B are the first two entries of a list of experiments. Every
experiment runs the same way: chunks, evaluation, stop rules, resume. Each
one has:
- a run folder;
- starting weights (`"best"` = the overall best when it starts);
- `br_train` flags;
- optional reward overrides;
- an experiment that must finish first.

```sh
./venv/bin/python -m rl.br_pipeline list       # every experiment and whether it's done
caffeinate -is ./venv/bin/python -m rl.br_pipeline c
./venv/bin/python -m rl.br_pipeline status     # chunk tables of every run
```

| Name | What |
|---|---|
| `a`, `b` | the plan's steps A and B (`checkpoints/br_plan`) |
| `c` | per-class network: shared first layer, then each class has its own hidden layer and outputs. Every class starts as a copy of the best dense network (`checkpoints/br_perclass`) |

A chunk that beats the overall best becomes `checkpoints/best.pt`, and is
re-checked on 400 different matches. Both numbers are in
`checkpoints/best.json`. The re-check matters because the best of many
noisy scores is usually a little lucky. Reaching 3.0 is logged
("target reached") but doesn't stop an experiment.

Reward overrides need no code edits. Add, for example,
`rewards={"XP_REWARD": 0.01}` to an experiment, or set
`AUTODIEP_REWARDS='{"XP_REWARD": 0.01}'` when running `rl.br_train` by
hand.

### Battle royale rules v2 (`AUTODIEP_BR_RULES=v2`, `main.py --rules v2`)

An analysis of lost final duels found that **88% of the damage came from
the zone**: the bots sat outside the shrinking circle until it killed them.
Under v1, every survivor also shares 1st place at the 150 s time cap, so
two bots hiding from each other both "won" in self-play. v2 fixes both:

- the zone does `max(15, 6% of max HP)` per second, so staying out kills
  any tank in about 17 s, whatever its level;
- at the time cap, survivors are ranked by health.

v2 isn't used for now: the bots are headed for FFA, which has no zone. The
switch, plus the "herding" scripted bots (`--herders`) and the zone-margin
reward (`ZONE_MARGIN_C`), stay in the code, off by default. Under v2, the
pipeline keeps a separate best (`checkpoints/best_v2.pt`), and `main.py` uses
v2 automatically once that file exists.

---

## 2b. Free-for-all mode (FFA)

`AUTODIEP_MODE=ffa` (or `main.py --ffa`) switches the game to something
closer to diep's FFA. Battle royale stays the default, and its experiments
are unaffected.

- **Leveling like diep:** max level 45 with diep's xp table (level 15 =
  788 xp, 30 = 6185, 45 = 23536), a stat point every level up to 28 and
  every 3rd after (33 in all), and upgrades at 15 / 30 / 45. Tier 4 adds
  Triplet (Triple Shot), Ranger (Assassin), Streamliner (Hunter) and
  Annihilator (Destroyer). (Battle royale keeps its compressed 20 levels.)
  Every class matches diepcustom's `TankDefinitions.json` field by field.
  The same goes for traps (24 s, launched at half speed) and drones (4 per
  spawner; they go for the nearest tank or shape within 900 diep units
  when you aren't steering them).
- **Kills and respawns like diep:** a kill gives the score of the victim's
  level (killing a 45 is worth 23536 xp). You respawn after 2 s as a Basic
  at `min(level − 1, ⌊√level × 3.28⌋)` (45 → 22, 30 → 17), at the spot
  farthest from living tanks. The map has no zone, is 3400 px across
  (about 2× the area) and has 2× the shapes.
- **Length:** training worlds reset every 5 minutes; the playable game is
  endless.
- **Rewards** (`rl/br_env.py`, the `if s.FFA:` block): kills, deaths and
  damage dominate, and both kills and deaths scale with level, so a
  high-level tank has a lot to protect and a low-level one little to lose:
  - kill `+4 + 0.22 × victim level`;
  - death `−(2 + 0.22 × your level)` (0.5 per level when levels went to 20);
  - wall `−0.01` per decision touching the arena wall, fading to 0 at
    150 px in (bots had learned to camp the walls);
  - damage `+3` per enemy health bar;
  - health curve as in battle royale;
  - xp `0.004` (5× less);
  - no placement or survival bonus;
  - each life is one training episode.
- **What the bots see:** the same as in battle royale, including their own
  and every visible enemy's level, health, class and weapon, so they can
  judge whether to fight or run. The zone and match-clock inputs are 0.
- **The game:** when you die, it shows who killed you and when you
  respawn. The top right shows your total kills/deaths and the top 5
  scores.

Scripted bots are far too easy in FFA (the battle royale best scores K/D
about 12 against them), so FFA is measured head-to-head instead. 5 tanks
of a checkpoint play 5 tanks of a fixed reference,
`checkpoints/ffa_reference.pt` (the battle royale best when FFA training
started), over 20 complete 5-minute worlds. The score is the K/D ratio
new ÷ reference (1.0 = equal, higher is better).

```sh
caffeinate -is ./venv/bin/python -m rl.br_pipeline ffa1          # FFA training (sets the mode itself)
AUTODIEP_MODE=ffa ./venv/bin/python -m rl.br_eval ffa-h2h NEW OLD # K/D head-to-head
AUTODIEP_MODE=ffa ./venv/bin/python -m rl.br_eval ffa CKPT        # K/D vs 9 scripted bots
./venv/bin/python main.py --ffa                                   # play: uses checkpoints/best_ffa.pt
```

**Class specialists.** Experiments `p1`–`p4` each train one upgrade path:
the trained tanks evolve along it on their own (`--class-path`,
`World.set_class_path`), and old-opponent slots pick their own classes.
In training, half the lives start at a random level 2–45
(`AUTODIEP_SPAWN_LEVELS=0.5`), because a fresh life rarely reaches 45.
Each keeps its own best, `checkpoints/best_ffa_<tag>.pt`:

```sh
caffeinate -is ./venv/bin/python -m rl.br_pipeline p1     # triplet: Twin -> Triple Shot -> Triplet
./venv/bin/python main.py --ffa --bot-class triplet       # play against it (also ranger, streamliner, annihilator)
```

Experiment `ffa1` starts from the battle royale best and trains against
itself plus 3 old snapshots per match (no scripted bots), with the small
capped updates. Its best checkpoint becomes `checkpoints/best_ffa.pt`,
re-checked on 40 more worlds (`checkpoints/best_ffa.json`). Until one
exists, `main.py --ffa` uses the battle royale best.

---

## 2c. Imitation transformer (`rlTransformer/`)

A second kind of bot: a small causal transformer (3 layers, 4 heads, 128
wide, about 650k parameters) that copies recorded play instead of learning
from rewards. Each decision (15 a second) it sees the last 30 states and
actions (2 s) and outputs W/A/S/D, the trigger and an aim direction. Stat
points and classes are fixed: `BUILD` and `CLASS_PATH` in
`rlTransformer/agent.py` (Twin -> Triple Shot -> Triplet).

```sh
./venv/bin/python -m rlTransformer.data 200        # record the best PPO bot (about 1.5 min)
./venv/bin/python -m rlTransformer.train           # base model -> checkpoints/transformer_br.pt (about 7 min)
./venv/bin/python main.py --record auto            # record yourself, with the bot's stats and classes
./venv/bin/python -m rlTransformer.train --data human --init checkpoints/transformer_br.pt \
    --lr 2e-4 --steps 400 --out checkpoints/transformer_me.pt      # add your movement
./venv/bin/python main.py --bots transformer --checkpoint checkpoints/transformer_me.pt
./venv/bin/python -m rlTransformer.eval checkpoints/transformer_me.pt 200                     # vs 9 scripted bots
./venv/bin/python -m rlTransformer.eval checkpoints/transformer_me.pt 60 --vs checkpoints/best.pt  # 5 v 5
./venv/bin/python -m tests.test_transformer
```

- Your recordings only teach **movement**; the base model aims and shoots.
  `--share` (default 0.5) sets how much of the movement is yours: higher
  runs away less, but 1.0 charges until it dies.
- Recordings are in `rlTransformer/data/` (not in git), one file per life
  for yours. Battle royale and FFA are kept apart; add `--ffa` to `main.py` and
  `AUTODIEP_MODE=ffa` to the other commands for FFA.
- **Reinforcement learning:** `./venv/bin/python -m rlTransformer.rl --steps 10000000`
  continues from `transformer_me.pt` with PPO and writes
  `checkpoints/transformer_rl.pt` (run it again to continue; about 5,000 decisions a
  second). Its rewards, `REWARDS` at the top of `rlTransformer/rl.py`, favor
  fighting over hiding: compared with the table above, xp and outliving are
  1/4, damage dealt 2x, kills 5x, and your own health only counts below
  half, and being near or outside the zone's edge costs. `--herders 3`
  trains against bots that try to push it out. Battle royale only.
- **Best bot so far:** `checkpoints/transformer_win.pt`. **Most aggressive:**
  `checkpoints/transformer_aggro_final.pt` (`transformer_aggro_v4.pt` is the same run at
  20M steps). Both use the newer network
  (`TargetNet`, trained by `rlTransformer/aggro.py`), which aims by choosing a
  target:

```sh
# best bot: copy the PPO bot, then learn from placement-heavy rewards
./venv/bin/python -m rlTransformer.aggro imitate --data teacher --steps 3000 --out checkpoints/transformer_strong.pt
AUTODIEP_REWARDS='{"XP_REWARD":0.01,"DEAL_BAR_REWARD":3,"KILL_REWARD":3,"SURVIVE_BONUS":0.4,"HEALTH_C":3,"HEALTH_FULL":1,"PLACE_BONUS":{"1":12,"2":6,"3":4}}' \
  ./venv/bin/python -m rlTransformer.aggro rl --init checkpoints/transformer_strong.pt --out checkpoints/transformer_win.pt \
  --human 0 --herders 0 --rollout 512 --minibatch 512 --lr 3e-5 --steps 30000000

# aggressive bot: transformer_aggro.pt (from your recordings, 5M steps), then bigger batches and more pay for charging
AUTODIEP_REWARDS='{"XP_REWARD":0.005,"DEAL_BAR_REWARD":4,"KILL_REWARD":6,"SURVIVE_BONUS":0,"HEALTH_C":1.5,"HEALTH_FULL":0.5,"DEATH_PENALTY":1,"PLACE_BONUS":{"1":4},"RETREAT_PENALTY":0.06,"ENGAGE_BONUS":0.006}' \
  ./venv/bin/python -m rlTransformer.aggro rl --init checkpoints/transformer_aggro.pt --out checkpoints/transformer_aggro_final.pt \
  --human 0.001 --herders 2 --rollout 512 --minibatch 512 --lr 5e-5 --steps 40000000
```

  Rewards set this way replace the ones at the top of the file. An `--out` that
  exists is continued, so use a new name to start over. The small default
  batches made a good bot steadily worse.
- **Strong early, aggressive at the end:** `checkpoints/transformer_closer_final.pt`
  plays as the best bot until two tanks are left, then as the aggressive one,
  which wins 92% of fully upgraded 1v1s against it. Rebuild it after
  either one changes:

```sh
./venv/bin/python -m rlTransformer.combine checkpoints/transformer_win.pt checkpoints/transformer_aggro_final.pt checkpoints/transformer_closer_final.pt
./venv/bin/python -m rlTransformer.eval checkpoints/transformer_closer_final.pt 300 --vs checkpoints/transformer_win.pt --duel   # final 1v1s only
```

- **Two fixed rules when playing** (`rlTransformer/agent.py`): `ZONE_GUARD`
  walks any transformer bot back when it is within 120 px of the zone's edge, so
  it can't be pushed out (battle royale only), and `TEMPERATURE` (0.1) makes the
  newer bots play their best move almost every time.
- `rlTransformer.play_text` plays a match through text commands, with the
  game frozen in between (for AI agents).

---

## 3. Checking progress

```sh
./venv/bin/python -m rl.br_status                    # run trained most recently: speed, ETA, evals, build, classes
./venv/bin/python -m rl.br_status checkpoints/br_plan
./venv/bin/python -m rl.br_pipeline status           # the chunk table only
tail -f checkpoints/br_plan/pipeline.log             # pipeline events, live
tail -f checkpoints/br_plan/train.log                # raw training lines, live
```

`br_status` also prints the plan's chunk table when the run has one. The
table looks like this (the numbers are made up):

```
  step  steps   vs bots place     win  top-3  level   h2h vs prev (new/old)
  start   0.00M   4.21 ± 0.21   18.0%    55%   14.3   -
     a    5.01M   3.95 ± 0.20   21.5%    61%   15.0   5.21 / 5.79            improving
```

- **place:** average finish vs 9 scripted bots (1 = win, 10 = first out).
  The "±" is the standard error: two numbers closer than about twice it
  are a tie.
- **h2h:** average place of the new vs previous checkpoint in 5 v 5
  matches. 5.5 / 5.5 means equal strength.

---

## 4. Evaluating and comparing checkpoints

```sh
./venv/bin/python -m rl.br_eval bots checkpoints/br_plan/best.pt          # 200 matches vs bots
./venv/bin/python -m rl.br_eval bots checkpoints/br_plan/best.pt 500      # more matches, smaller ±
./venv/bin/python -m rl.br_eval h2h  checkpoints/br_plan/chunk_20012345.pt checkpoints/br_plan/chunk_0.pt
AUTODIEP_NO_CLASSES=1 ./venv/bin/python -m rl.br_eval bots checkpoints/br_2026-11-23_11-31-05/latest.pt
```

Seeds are fixed, so different checkpoints are scored on the same
matches. 200 matches take about 2 minutes. Pre-classes checkpoints need
`AUTODIEP_NO_CLASSES=1`. To compare one against a class checkpoint,
widen it first:

```sh
./venv/bin/python -m rl.br_warmstart checkpoints/br_2026-11-23_11-31-05/latest.pt /tmp/run3_wide.pt
```

---

## 5. Diagnosis

The training lines in `train.log` (and `metrics.csv`) look like:

```
t=  12345678 fps= 9800 ent=0.45 kl=0.0110 ev=+0.78 aim_std=0.044 len= 95.0s lvl=13.9 kills=0.77
```

| Field | Healthy | If not |
|---|---|---|
| `kl` | 0.005–0.02 | Above 0.03 for a while means unstable updates. Use a lower `--lr` (e.g. 1.5e-4), or set `COMMON` in `rl/br_pipeline.py` |
| `clip_frac` (csv) | 0.05–0.2 | Same as `kl` |
| `ev` (value fit) | above 0.5 | Low for the first 1–2M steps after a reward change is normal. If it stays low, the rewards are too noisy |
| `ent` | slowly falling | Can go negative (the aim term); fine. A sudden drop toward deterministic play can be raised with `--entropy-coef` |
| `aim_std` | 0.02–0.1 rad | Below 0.02 rad means aim exploration has frozen |
| `lvl` (self-play) | rising, 12+ | Not farming. Check the XP reward, or whether the health penalty makes them hide |
| `kills` | 0.6–1.0 | Very low means passive bots. Lower `HEALTH_C` |
| `fps` | 8k–16k | Lower means other apps, Low Power Mode, or thermal throttling |

Common patterns in the chunk table:

| Pattern | Likely cause / what to try |
|---|---|
| h2h improving, vs bots flat | Learning to beat itself, not the bots. Use more scripted slots (`STEPS` in `rl/br_pipeline.py`) |
| vs bots improving, h2h worse than 5.5 | Overfitting the bots. Fewer scripted slots, more self-play / old snapshots (step B) |
| both flat from the first chunk | Exploration too low (raise the 0.003 in `COMMON`) or `HEALTH_C` too high |
| level vs bots dropping | Hiding instead of farming. Lower `HEALTH_C` |
| training exits with an error | `checkpoints/br_plan/train.log`, last lines; then rerun the step command |

More detail per run is in `checkpoints/<run>/metrics.csv`, one row per
rollout. Its columns include placement per class (`place_<Class>`), class
share (`cls_<Class>`), average stat build (`stat0..7`), and the in-training
20-match eval (`eval_place_sto`; noisy, so trust `rl.br_eval`).

---

## 6. Training by hand

`rl/br_pipeline.py` just calls `rl/br_train.py`. To run it directly:

```sh
./venv/bin/python -m rl.br_train --timesteps 40000000                        # new run from scratch
./venv/bin/python -m rl.br_train --resume checkpoints/br_plan --timesteps 60000000
./venv/bin/python -m rl.br_train --init-from checkpoints/br_2026-11-23_11-31-05/latest.pt \
    --scripted-slots 4 --selfplay-share 0.25 --sync --entropy-coef 0.003 --entropy-coef-final 0.003
```

Useful flags:

| Flag | What it does |
|---|---|
| `--timesteps N` | Total steps to train to (counted from the run's start, not the resume point) |
| `--resume DIR` | Continue a run (model, optimizer, metrics) |
| `--arch per-class` | New run only: per-class network (resumes keep the saved architecture) |
| `--init-from PT` / `--run-name NAME` | New run starting from a checkpoint's weights / named folder |
| `--scripted-slots K` | The last K tanks of each mixed match are scripted bots |
| `--old-slots K` | K tanks before those are old snapshots of the run (`--old-min-age` steps old) |
| `--selfplay-share F` | Fraction of matches with no scripted / old tanks |
| `--entropy-coef A --entropy-coef-final B` | Exploration bonus, linear from A to B |
| `--sync` | Collect then update in turn (what the plan uses) |
| `--evolve-eps 1` | Random class picks (default). Below 1 mixes in the policy's own choice |
| `--lr`, `--epochs`, `--minibatch-size`, `--clip`, `--gamma`, `--gae-lambda` | PPO settings |

Without `--sync`, training overlaps collection and updates (about 1.5×
faster, with a correction for the one-update lag). It's newer and less
tested.

---

## 7. Files

| Path | What |
|---|---|
| `main.py` | Game launcher |
| `game/` | Game: `world.py` (simulation, collisions), `entities.py` (tanks, bullets, shapes), `tanks.py` (class definitions), `bots.py` (scripted bots), `game.py` (window, input, drawing), `settings.py` (all constants) |
| `video/clips.py` | Record, replay and film matches. Needs `pip install imageio-ffmpeg` |
| `legacy/film.py`, `legacy/september/` | Films and plays the old stages; the original September game and network. Check: `./venv/bin/python -m tests.test_legacy` |
| `rl/br_env.py` | RL environment: observations, actions, **rewards** |
| `rl/br_policy.py` | The networks: dense (2×256 policy + 2×256 value) and per-class (`BRPolicyPerClass`) |
| `rl/br_train.py` | PPO training |
| `rl/br_pipeline.py` | Experiment runner (steps A, B, and later experiments) |
| `rl/br_eval.py` | 200-match / head-to-head evaluation |
| `rl/br_status.py` | Progress summary |
| `rl/br_warmstart.py` | Adapt older checkpoints (pre-classes, fewer classes, smaller hidden layers) to the current inputs without changing how they play; every loader does this on its own |
| `game/tanks.py` | Class definitions (barrels, bullets, upgrade tree). Add new classes at the end of `TANKS` |
| `tests/test_classes.py` | Class tree, firing, evolving and warm-start checks: `AUTODIEP_MODE=ffa ./venv/bin/python -m tests.test_classes` |
| `rl/br_agent.py` | Loads a checkpoint as the game's bots |
| `rlTransformer/` | Imitation transformer (section 2c): `model.py`, `data.py` (recording), `train.py`, `rl.py` (reinforcement learning), `aggro.py` (aggressive bot), `combine.py` (one bot for the match, another for the final), `agent.py` (plays), `eval.py`, `play_text.py` |
| `checkpoints/br_plan/` | The plan's run: `best.pt`, `latest.pt`, `chunk_*.pt` (one per chunk), `step_*.pt` (every save; also the old-opponent pool), `metrics.csv`, `pipeline.json`, `pipeline.log`, `train.log` |
| `checkpoints/best.pt`, `best.json` | Overall best checkpoint (battle royale) and its scores |
| `checkpoints/best_ffa.pt`, `best_ffa.json`, `ffa_reference.pt` | FFA's best, and the fixed FFA reference it's scored against |
| `checkpoints/br_perclass/` | Experiment c's run |
| `checkpoints/br_2026-11-23_11-31-05/` | Run 3 (no classes, 50M steps). The plan starts from it |

`AUTODIEP_NO_CLASSES=1` (or `main.py --no-classes`) switches the whole
game to the pre-classes setup, needed for run 3's checkpoint.
