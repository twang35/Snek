# snek3 — PyTorch

The active era. Read the repository's [`../CLAUDE.md`](../CLAUDE.md) first for the collaboration
rules, the conda envs, the git workflow and the two compute hosts; this file is what is true of
snek3 specifically.

**The design is [`plans/archive/pytorch-port.md`](plans/archive/pytorch-port.md).** It carries the decisions, the
measurements behind them, and the phase gates. Read it before proposing a change to the structure.

**snek2 is frozen.** Copy from it freely — that is what it is for — but never edit it, and never
move a file out of it.

## Environment

```
conda activate snek3          # or /opt/miniconda3/envs/snek3/bin/python directly
```

Python 3.12, torch, numpy 2.x, pygame, matplotlib, pillow, imageio, pytest. **No TensorFlow.**
numpy 2 changed integer-promotion rules (NEP 50), which matters in exactly one place: `VecSnake`'s
packed-uint64 bitboards. Every shift there goes through an explicit `np.uint64` operand for that
reason.

## Layout

| directory | contents | may import pygame? | may import torch? |
|---|---|---|---|
| `env/` | the scalar game: constants, drawing, `Game`, the reference observation builder | **yes, and only here** | no |
| `vectorized/` | `VecSnake` (N games in lockstep, pure numpy) plus the measurement engine and wave | no | no |
| `algos/dqn/`, `algos/ppo/`, `algos/dist/`, `algos/sac/`, `algos/rainbow/`, `algos/bbf/`, `algos/r2d2/`, `algos/ngu/`, `algos/stateful.py` | learning algorithms: the network, the replay, the agent, the collector; `dist/` is the four distributional heads (c51, qrdqn, iqn, fqf) on `dqn/`'s replay and schedules; `sac/` is discrete SAC (`sac`, `sac2`) on `dqn/`'s replay and collector with PPO's actor as the checkpoint; `rainbow/` is Rainbow and Beyond the Rainbow (`rainbow`, `btr`): its own dueling / noisy / residual network under `dist/`'s heads and losses; `bbf/` is Bigger, Better, Faster (`bbf`) whole: a sequential replay with the n-step return summed at sample time, SPR, AdamW, EMA target and the reset cycle, on `rainbow/`'s dueling C51 net and `dqn/`'s collector; `r2d2/` is R2D2 (`r2d2`) whole: a sequence replay of windows with stored LSTM states, a loss-block collector, burn-in and the rescaled n-step target; `ngu/` is Never Give Up (`ngu`): R2D2's pieces with the intrinsic reward (episodic k-NN over an inverse-dynamics embedding of the board, times RND), 32 (β, γ)-conditioned policies in one net and transformed Retrace; `stateful.py` is the `StatefulPolicy` a recurrent checkpoint measures through | no | yes |
| `tools/` | the tools and the libraries behind them: `arch`, `checkpoints`, `restore`, `eval_plan`, `run_report`, charts | no | yes, for checkpoint I/O |
| `desktop/` | the git-bus job queue. stdlib only, imports nothing from this project | no | no |
| `skills/` | the procedures an agent runs often: launching, queueing, stopping, progress updates. Markdown only | | |
| `docs/` | the investigation | | |
| `viewer/` | the chart viewer's source, `index.html` (`manifest.js` beside it is a local build, gitignored), the sweep page `sweep.html` (`sweep.js` likewise, from `tools.sweep_analysis reduce`), and `pages/` -- self-contained pages published to the site root byte for byte (`atlas.html`, the Deep RL Atlas, with its IBM Plex woff2 files under `pages/fonts/` so the page has no external requests; linked from the viewer's header). The desktop builds the GitHub Pages `site` branch from it and both boxes' results feeds (`tools/site_build.py`). No server | | |
| `plans/` | designs | | |
| `tests/` | | | |

**The two columns are invariants, not conventions, and the load-bearing cells are `env/` for torch
and `vectorized/` for both.** `pygame.init()` opens a real CoreAudio stream per process and
`SDL_VIDEODRIVER=dummy` does not affect audio, so keeping the vectorised and eval paths pygame-free
removes the trap instead of guarding against it. `env/constants.py` holds no
pygame objects for the same reason — that is what `env/render.py` is for.

**`vectorized/` sees torch through one function and nothing else.** The engine's seam is a plain
callable of shape `(m, OBS_LEN) float32 -> (m,) int64` (26 values since 2026-09-07), which is what lets the whole measurement stack be
tested against a hand-written heuristic with no framework imported. Do not thread a tensor through
`vectorized/`. `tools/checkpoints.py` and `tools/restore.py` do import torch — they read and write
weights — and that costs nothing, because nothing in the measurement loop calls them.

`tests/test_module_layering.py` asserts both columns in a subprocess.

## Running things

```
cd snek3
PYTHONPATH=. python -u train.py <policy>               # the name doubles as the checkpoint dir
PYTHONPATH=. python -u evaluate.py <policy> [selector]  # stage B: screen:97, 500 eps, 4 shards
PYTHONPATH=. python -u evaluate.py <policy> one         # one checkpoint, in this process
PYTHONPATH=. python -u -m tools.closeout <policy...> --shards 12  # a whole batch's stage B (laptop; the desktop uses 16)
PYTHONPATH=. python -u -m tools.closeout <policy...> --pass hof5000 --shards 12  # its hof5000 re-measure; --pass hof30k after that
PYTHONPATH=. python -u watch.py <policy> [step]         # a live window, follows the newest checkpoint
PYTHONPATH=. python -u record_gif.py <policy|hof>       # -> gifs/, throwaway
PYTHONPATH=. python -m tools.scheduler --shared --queue logs/laptop-queue/   # the shared queue: claim waves, run them, passes, window
PYTHONPATH=. python -m tools.claims show                 # the pool: unclaimed work and each box's holdings
PYTHONPATH=. python -m tools.scheduler --reopen-window   # a fresh chart window from the running scheduler
```

**The snek2 champion converted in one command** and was the reference policy for any A/B **until the 2026-09-07 observation change** (30 -> 26 values, era `obs26-20260907`); the importer now refuses it by width, and it converts only under a checkout of the `b09c616` era:

```
PYTHONPATH=. python tools/import_tf_checkpoint.py \
    ../snek2/hallOfFame/b44a-lowlr7-b29b-ckpt2739000 savedPolicies/b44a-import
```

It is regenerated rather than committed — `savedPolicies/` is gitignored, the source checkpoint is
in git, and the conversion is deterministic. It needs both conda envs: the read half runs as a
subprocess under `snek`, because snek3's env has no TensorFlow and snek2's has no torch.

**Always pass `smoke` for verification runs**, so output is isolated in `savedPolicies/smoke/` and is
safe to delete. Hyperparameters come from `SNEK_*` env vars, so variants run side by side without
editing files.

**Two greps confirm an arm got its config, and one of them is not optional** —
`grep -E 'hyperparameter override:|reward config:'`. The first covers what `train.py` reads through
`tuned()` and is **silent on every knob `env/constants.py` reads at import** (the shaping doses and
gates, the food-distance term, `SNEK_ZERO_OBS`), because those are read before the trainer's config
exists — which is exactly the set a shaping experiment is about. b2's `SNEK_CHASE_SAFE_SHAPING=0.1`
had to be confirmed by reading `/proc/<pid>/environ` on the desktop before `reward config:` existed.
Launching is [`skills/laptop-run`](skills/laptop-run/SKILL.md).

**Training never draws the game.** A display flip costs ~5.2 ms and the game flips once per step — a
round trip to the window server, not our drawing code. `watch.py` and `record_gif.py` are the only
ways to see a game, and they run in their own processes so they cost training nothing.

**It opens no window.** The box's one chart window is the **scheduler's** (`tools/scheduler.py`, via
`tools/window.py`): opened when it launches a wave or a pass, pointed at the wave's charts and then the
pass's through the scheduler's own status file, closed when it exits. Why the arms must not open one
again is in the root [`../CLAUDE.md`](../CLAUDE.md) and [`plans/archive/scheduler.md`](plans/archive/scheduler.md).
`SNEK_CHART_WINDOW=0` turns it off (which is what the test suite and every benchmark do).

## The eval protocol is one stage

| stage | who | selection | episodes |
|---|---|---|---:|
| **A** | the trainer, every 1,000 steps — in-process, or `SNEK_EVAL_QUEUE=1` for shared workers | every checkpoint | 100 |
| **B** | a wave of shard processes, after the arm stops | every checkpoint at **≥97/100** in stage A | 500 |

**Stage B is the selection, and two deeper passes re-measure what it selected.** There is no
tiered selection, no screen/confirm split and no min-achievable gate — so **every stage-B row is full
length and directly comparable**, which was not true of snek2's files. `min_achievable`
is absent, not null with a number to check. What follows stage B is not a stage: the `hof5000` pass
takes every row at ≥99.2/500 to 5,000 episodes, and `hof30k` takes every hof5000 row at ≥99.6/5,000 (99.2 until 2026-09-08; `eta.HOF30K_THRESHOLD`) to
30,000 on seed 7, a seed no selecting pass used — each a separately labelled file beside the
stage-B one, never in place of it. **Those two passes stop a checkpoint early once its target (99.6,
99.8) is arithmetically out of reach** (2026-09-09, `plans/archive/early-stop.md`, `docs/protocol.md`): the row
says so (`abandoned`, `episodes_planned`), nothing selects it, and every pooled statistic is over full
rows. Stage B never stops. **Every batch gets all three automatically**: the
desktop daemon and `tools/scheduler.py` both run `tools.closeout <arms> --pass hof5000` then
`--pass hof30k` after a wave's stage B, and the presets are `closeout.PASSES`.

Four consequences worth holding on to:

- **Stage A is measurement, not a progress readout.** It must run at 100 episodes on every
  checkpoint or a checkpoint exists that no screen can select. That costs **5.3 h of an arm's 8.1 h
  (66%)** — measured, and the cost of the protocol rather than waste. The cause is **lane drain**: one
  checkpoint's 100 episodes start together and the batch empties toward width 1, so the same episodes
  cost 3.3x less inside a streamed wave. **Cutting the episode count does not help** — 4x fewer buys
  1.6x, because the tail is set by episode length. `SNEK_EVAL_QUEUE=1` moves it to shared workers and
  recovers most of it, at a bounded lag on the epsilon schedule; it is off by default, and
  [`docs/running.md`](docs/running.md) states what it changes. See
  [`docs/findings.md`](docs/findings.md).
- **A counted step is not a game move.** `collector.step()` advances *every* lane, so at b2's
  `fork_branches=4` one counted step is **four** game moves, four buffer rows and four gradient steps,
  while `SNEK_MAX_STEPS` counts one. snek2's step was one of each. **Never compare a snek3 step count
  to a snek2 one without the 4x**, and remember that `SNEK_COLLECT_ENVS` and `SNEK_FORK_BRANCHES`
  rescale the x-axis of every chart.
- **`perfect_percent` is not only a report.** It feeds the epsilon refinement schedule, so breaking
  the measurement changes the training. In snek2 a shaping term silenced the perfect-game counter and
  eight arms trained with epsilon pinned at its ceiling for 300k+ steps while reading 0%.
- **The maximum over stage B is a selected high.** A *record* claim needs a fresh measurement of the
  single winner at 1,000+ episodes. snek2's 99.0%/500 champion re-measured at 97.5%/1000, and its
  four best hall-of-fame entries fell a mean 1.4 pp on re-measurement.

## Invariants

[`docs/invariants.md`](docs/invariants.md) holds the nine facts about this game and its measurement
that are cheap to state and expensive to rediscover — the perfect-game definition, the `arch.json`
era guard, the observation conventions, the reward/discount coupling, and the noise floor. **Read it
before changing the observation, the reward, or anything that counts a perfect game.**

## Tests

pytest is installed here, unlike in the `snek` env:

```
cd snek3 && /opt/miniconda3/envs/snek3/bin/python -m pytest -q
```

`conftest.py` puts the project root on `sys.path`, so no `PYTHONPATH` is needed here — unlike the
scripts, which are run as `PYTHONPATH=. python -u train.py`.

**When a change has logic worth pinning down, add a test in the same pass.** Worth a fixture whenever
a change involves a conditional whose branches could later collapse, an index or coordinate
convention, a rule someone could "simplify" without seeing why it exists, or an edge case that took
thinking to get right — if it needed reasoning, it needs a fixture, because the reasoning does not
survive in the diff.

**A passing suite is not coverage of the change you just made. Mutate the implementation and
confirm a test fails** — `skills/mutation-test`, which carries `tools/mutate.py`'s four hazards,
the committed specs, and what a survivor tells you. snek2 took a third signature for its
observation grouper and all 24 existing tests passed before and after, because every fixture was
an open board where old and new answers agree.

**Check the failure *type*.** Thirteen of snek2's tests were dead for two signature generations —
they called a function with an argument it had stopped taking, so they raised `TypeError` rather than
failing an assertion, and a `TypeError` looks like noise if nobody is watching.

**A fixture whose subject cannot violate it is not a fixture.** Two real examples: a frame-rate
fixture asserted a "naive" formula that rounded exactly the way the real one does, so it failed while
the code was right; and a palette fixture asserted a *bound* on frames that only had six colours,
which any cap satisfies, so it passed with the knob ignored.

For refactors, also diff observations against a fixed-seed run — byte-identical output over a few
thousand steps catches what assertions do not.

## Skills

**The procedures live in [`skills/`](skills/) and the facts live in the docs.** Before launching,
queueing, stopping or reporting on anything, use the skill — it carries the commands in order and the
traps that break a run, and it costs nothing until it is invoked.

| skill | for |
|---|---|
| [`progress-update`](skills/progress-update/SKILL.md) | what is running on both boxes, then the doc refresh. Read-only on processes |
| [`laptop-run`](skills/laptop-run/SKILL.md) | start a training, a batch or a stage-B close-out here |
| [`queue-batch`](skills/queue-batch/SKILL.md) | queue work on the shared queue both boxes pull from, pin it, release a stranded wave, pause/retune the desktop |
| [`stop-run`](skills/stop-run/SKILL.md) | kill an arm or a wave on either box, and clean up its children |
| [`desktop-deploy`](skills/desktop-deploy/SKILL.md) | get the box on new code |
| [`desktop-display-fix`](skills/desktop-display-fix/SKILL.md) | the box's monitor is black or slow after a reboot (kernel ahead of its NVIDIA module), or it fell off Wi-Fi |
| [`mutation-test`](skills/mutation-test/SKILL.md) | prove the tests cover a change |

**A skill that fails is a bug in the skill.** Work out what happened, fix it, then edit the skill so
the next session does not hit it — [`skills/README.md`](skills/README.md).

## Docs

| file | contents |
|---|---|
| [`docs/runs.md`](docs/runs.md) | every batch: its config in human terms, why it ran, what it taught. **Start here.** What is *running* is `status.json`, not this file |
| [`docs/protocol.md`](docs/protocol.md) | how to judge a run: metrics, stop criteria, how to launch |
| [`docs/findings.md`](docs/findings.md) | what is established, what is falsified |
| [`docs/results.md`](docs/results.md) | every arm: config, final numbers, verdict |
| [`docs/environment.md`](docs/environment.md) | the game, the observation vector, the reward terms |
| [`docs/invariants.md`](docs/invariants.md) | the nine |
| [`docs/charts.md`](docs/charts.md) | one graph per arm, linked straight from `runs/` |
| [`docs/sweep.md`](docs/sweep.md) | the b9-b21 sweep as pictures: each knob's curve and traces, the levers, the peaks table, the diagnostics. Interactive twin: `viewer/sweep.html` |
| [`docs/running.md`](docs/running.md) | every `SNEK_*` knob and what it does |

The tools behind those entry points, in the order a measurement passes through them:

| module | does |
|---|---|
| `tools/step_selectors.py` | which checkpoints a wave measures. `screen:<n>`, `above:<n>`, `steps:<path>`, `all` — and nothing else |
| `tools/results.py` | where result files live and what they are called. The one place that builds those paths |
| `tools/shard.py` | one process measuring one slice. Resumable, and owns its output file |
| `tools/eval_wave.py` | launches the shards and reads progress off their files. Does no per-episode work |
| `tools/closeout.py` | **a batch's pass, one process: every arm's shards pooled under `--shards`**, each arm merged as it ends. `--pass hof5000` / `hof30k` for the two re-measures. What the desktop dispatches and what an agent types here |
| `tools/scheduler.py` | **the scheduler, both boxes**: batches of desktop specs in waves of 8, each followed by its stage B, hof5000 and hof30k as `<batch>-stageb`, `<batch>-hof5000`, `<batch>-hof30k`, `-w2`, ...; an `eval` spec in a batch directory runs once after the waves. **`--shared --queue <dir>` is how both boxes run**: the directory is the mirror of the waves this box holds on the shared queue, and the scheduler claims the next free wave when nothing held is left, exiting when the pool has none for it. State is the filesystem: resumable, skips a pass every arm already has the file for, adopts a live arm rather than relaunching it, never a ninth trainer, marks a failed pass `.failed-<id>` beside its specs. **Owns the box's chart window and starts the wave's eval workers.** Publishes its status to `runs/.live/.status.json` and (laptop) the `laptop-status` branch; the desktop daemon folds that into `ops-status` as `at_a_glance.laptop_*`. `skills/laptop-run` has the commands |
| `tools/claims.py` | **the shared queue**: both boxes pull waves from `ops`; a wave is claimed by pushing `claims/<batch>/w<N>.json` to the `claims` branch, and git's fast-forward check is the lock -- the loser of a race resets and takes the next wave. Wave numbers are global per batch, a spec's `box` pins it, an eval spec needs its checkpoints on the claiming box, no expiry: a stranded claim is an `attention` line and a human's `release`. `show`, `release`, `seed`. Design: `plans/archive/shared-queue.md` |
| `tools/batch_state.py` | a batch wave by wave across both boxes, from the shared queue's view: which box holds each wave, trained, measuring, closed, unclaimed. What the progress update's state lines read |
| `tools/window.py` | the scheduler's window: open on a launch, close on exit, reopen on request, kill a stale predecessor. The only opener |
| `tools/eval_queue.py` | the stage-A work queue: who writes what, claiming by rename, and why no arm can deadlock on a worker |
| `tools/eval_worker.py` | one process draining that queue for every arm on the box, in streamed rounds |
| `tools/eval_plan.py` | a measured checkpoint as a result row, plus the Wilson interval |
| `tools/compare_results.py` | two result files against each other, with the spread sampling predicts |
| `tools/run_report.py` | stage-A history, its summary block, and `runs/<policy>.md` |
| `tools/progress_chart.py` | `runs/<policy>.png` — one arm's stage-A history |
| `tools/stage_b_chart.py` | a stage-B pass as a picture and a text block: where the record region is |
| `tools/chart_viewer.py` | a live grid of chart PNGs; `--follow` draws what the scheduler's status file names. Reads, never writes, never trains |
| `tools/viewer_manifest.py` | `viewer/manifest.js`: every arm reduced to the docs tables' numbers, for the web viewer |
| `tools/sweep_analysis.py` | **the sweep's reducer**: b9-b21 (`plans/hyperparam-sweep.json`) plus the batches in `plans/sweep-extra.json` (b26, b27), each binned on its own horizon, reduced to `viewer/sweep.json` / `sweep.js` -- per arm the docs numbers plus onset, the late `ppo` diagnostics, binned traces (with the per-bin min, so a one-eval collapse survives), stage-B density over time, hof rows; per cell the four seeds against the reference with an exact Mann-Whitney. `reduce`, `figures`, `peaks`. Read by `viewer/sweep.html` and by `tools/sweep_figures.py`, which draws `charts/sweep/` for `docs/sweep.md` |
| `tools/publish_pages.py` | writes a site — `index.html`, `manifest.js`, `charts/` — from `viewer/` and a runs directory into a target it is given (no default, no local build); `tools/site_build.py` calls it on the desktop to build the `site` branch from both boxes' results feeds, every network cycle. `tools/results_feed.py` is what the scheduler publishes each finished arm and pass through, to `results` (desktop) or `laptop-results`, plus every live arm's picture every ten minutes, so the site shows an arm mid-training whichever box it is on; each feed is one parentless commit rewritten per publish |
| `tools/live_runs.py` | which trainings are running here, stated by the trainings. A pid per arm; beside them the scheduler's `.status.json`, `.reopen-window` and `.durations.json` (how long each pass took here) |
| `tools/eta.py` | the time estimates on `status.json`'s lines and its `remaining` total: a queued arm at the batch's finished arms' wall rate, a running arm at its recent rate plus its overhead, a queued pass at the box's seconds per checkpoint times what its selector will pick (read off the file before it), a running pass from its own progress -- checkpoints measured so far over the time it has run |
| `tools/import_tf_checkpoint.py` | a snek2 TF checkpoint, or a whole arm, converted to torch |
| `tools/prune_runs.py` | reclaims disk from finished work: a merged pass's duplicate shard files, the two dead per-episode arrays, and a closed arm's checkpoints outside the top 25 of stage A and of each pass (`--keep-top`; `--allow-no-stage-b` for an arm whose stage B never ran). Dry run by default |
| `tools/mutate.py` | mutation testing. Use it rather than the shell version — see the four hazards above |
| `tools/fixed_path.py` | **the step-count references**: `fixed-path`, a snake that follows one Hamiltonian cycle of the board, so every game is perfect and costs the whole tour per meal (closed form 2,327.5 steps a game), and `shortcut-path`, the same cycle jumping ahead along it toward the food while that is provably safe and the snake is under 50 long (1,416 a game). `--hof` measures every loadable `hallOfFame/` entry's steps per perfect game beside it, one subprocess each; the eval rows carry no step count, this is where to get one. `docs/findings.md`, 2026-09-16 |

And the training side, which is the other direction — from a knob to an arm:

| module | does |
|---|---|
| `train.py` | the loop, and everything not algorithm-specific: the config, seeding, the sidecar, the checkpoint cadence, stage A and its queue, the chart, the report, the cap |
| `algos/dqn/algo.py` | **the seam `train.py` drives.** DQN's config, its loop body, its schedules' call sites and its resume state, behind fourteen members `train.py` knows by name |
| `algos/dqn/net.py` | the Q network and a greedy `policy_fn`. The only file that decides an initialiser |
| `algos/dqn/agent.py` | double DQN, the target copy, and the exploration shield's action mask |
| `algos/dqn/replay.py` | prioritised replay over a numpy sum tree, with importance weights |
| `algos/dqn/schedules.py` | epsilon and the shield fraction, as pure functions of the eval history |
| `algos/dqn/collect.py` | N lanes in lockstep, n-step windows, and forking. Owns its own loop |
| `algos/ppo/algo.py` | the same seam, PPO's side. A step **is** a transition, and `step_granularity` is a whole rollout — so `SNEK_EVAL_INTERVAL` rounds up to one. Refuses every DQN knob **by name** |
| `algos/ppo/net.py` | the actor **is** `algos/dqn/net.py`'s `QNet`, weight for weight, so a champion's converted weights load into it; plus a 1-output critic on a derived seed, and the three categorical operations |
| `algos/ppo/rollout.py` | the `(T, N)` buffer and GAE. Pure numpy. The `(1 − done)` that gates both the bootstrap and the recursion lives here |
| `algos/ppo/collect.py` | one rollout: every lane steps T times, storing the value and log-prob the policy actually produced. No forking, no shield, no n-step |
| `algos/ppo/agent.py` | the clipped surrogate, the value loss, the entropy bonus, and the epoch loop |
| `algos/ppo/schedules.py` | the entropy coefficient, as a pure function of the step |
| `algos/dist/net.py` | the distributional heads on `QNet`'s trunk -- C51's categorical, QR-DQN's fixed quantiles, IQN's implicit quantile function with the cosine embedding, FQF's fraction proposal -- and the module `tools/restore.py` loads any of the four through; `q_values` is the mean read, `cvar_values` the tail read a `--policy-variant` measures |
| `algos/dist/losses.py` | the projection, the cross-entropy, the quantile Huber and FQF's fraction gradient, per sample |
| `algos/dist/agent.py` | `DistAgent`: `DdqnAgent` with the distributional target (double-Q, or the Munchausen mixture) and loss per head; the priority is the loss |
| `algos/sac/agent.py` | discrete SAC: the soft target over the categorical policy, twin critics (min or double-average, Huber or Q-clipped), the actor's KL loss with the optional entropy-penalty, and the temperature (auto-tuned to a target entropy, or fixed); the six loss functions are module-level so a fixture can hand them a two-action example |
| `algos/sac/algo.py` + `sac2.py`, `net.py` | the seam for `sac` (Christodoulou 2019's values) and `sac2` (Zhou et al. 2022's fixes as defaults), on `dqn/`'s replay and collector with the fork and shield off and the agent sampling from pi; the actor is PPO's `QNet`-as-logits, so the checkpoint restores through `tools/restore.py` with no sidecar field; every DQN, PPO and dist knob refused by name, its own under `SAC_` |
| `algos/dist/algo.py` + `c51.py`, `qrdqn.py`, `iqn.py`, `fqf.py` | one `DqnAlgo` subclass parameterised by the rung, the `SNEK_DIST_*` knobs, the `head` the sidecar records (`arch_fields`); four one-screen modules give each rung its `NAME` in `train.ALGOS` |
| `algos/rainbow/net.py`, `noisy.py` | `RainbowNet`: a trunk (`QNet`'s stack, or BTR's residual MLP with spectral norm inside the blocks, its estimates converged at build) under dueling value/advantage streams, each a 512-wide hidden layer and an output (`stream_width`, the papers' layout) or one linear (BBF's), that are `NoisyLinear` (factorised Gaussian, `active` by name, not by mode) or plain, read as c51, quantile or IQN in the shapes `DistAgent` calls; the sidecar's `trunk` field says which. The greedy read has the noise off |
| `algos/rainbow/agent.py`, `algo.py` + `rainbow.py`, `btr.py` | `RainbowAgent`: `DistAgent`'s plumbing with **its own update** -- the papers' Munchausen target (averaged over actions per quantile), the quantile loss summed over online quantiles, KL (c51) and pairwise-|TD| priorities -- acting with the noise **on**, double-Q or the target's own argmax; `RainbowAlgo`: `DqnAlgo` with the papers' defaults per name (`btr`'s from the authors' code where it and the paper disagree), the noisy flag lifting the epsilon floor, `SNEK_RAINBOW_EPSILON_ZERO_AT`, BTR's geometric epsilon and scheduled warmup, batch-max importance weights (`SNEK_IS_NORMALIZATION`; `mean` in the local cells), Rainbow's beta annealed over the run's cap, and resets refused at construction on a net `resets.partition` cannot split. `algos/dqn/` and `algos/dist/` are imported, never edited (`plans/algoExploration/c-rainbow-btr.md`) |
| `algos/dqn/resets.py` | shrink-and-perturb resets (`ResetSchedule`, `partition` by the `hidden.` name, `shrink_and_perturb`) and BBF's within-cycle anneal (`CycleSchedule`: n-step and γ from the gradient steps since the last reset; `SNEK_RESET_ANNEAL_*`). The DQN-family agents call `maybe_reset` and `maybe_anneal` after every update; `DqnAlgo.apply_cycle` moves the collector's window, its discount and the env's `shaping_discount` together |
| `algos/bbf/replay.py`, `agent.py`, `algo.py` | BBF whole (`plans/algoExploration/d-bbf.md` §7): `SequentialReplay` keeps each lane's rows in play order and sums the n-step return **when a batch is drawn**, at the cycle's n and γ, with K next observations and an in-episode mask for SPR; `BbfAgent` is dueling C51 on `rainbow/`'s net with AdamW, an EMA target, SPR heads (transition, projection, predictor) and the reset that shrinks encoder and transition and replaces the rest; `BbfAlgo` is the seam at the paper's defaults, 1 lane, ε 1 → 0 over 2,001 moves. The checkpoint is the Rainbow net alone (`tools/restore.py` reads `bbf` as `rainbow`); the SPR heads live in `resume.pt`. Built 2026-09-20 to run a few batches and rest |
| `algos/stateful.py` | `StatefulPolicy`: the greedy read of a recurrent checkpoint behind the engine's `policy_fn` seam. The engine calls `begin(rows, fresh, prev_reward)` before every call (duck-typed; a plain callable is unchanged), and the policy carries the cell state, the previous action and the previous reward per absolute lane, zeroed where a lane was reset. `watch.py` and `record_gif.py` call `begin` per step. Group E's seam (`plans/algoExploration/e-r2d2.md` §1), 2026-09-30 |
| `algos/ppo/net.py`'s `RecurrentTower` | `SNEK_PPO_RECURRENT=lstm` or `gru`: trunk -> cell -> head for both towers, state `(n, hidden x {1,2})` flat; `rollout.py` stores each tower's state and the fresh flag per step and yields whole-lane sequence minibatches (`SNEK_PPO_SEQ_MINIBATCH` lanes), `collect.py` carries the states and reads the bootstrap value without advancing one, `agent.py` unrolls both towers per minibatch (truncated BPTT at the rollout). Feed-forward PPO is untouched; the sidecar gains `recurrent` only when set |
| `algos/ngu/net.py`, `intrinsic.py`, `board.py`, `replay.py`, `collect.py`, `agent.py`, `algo.py` | NGU whole (`plans/algoExploration/f-ngu-agent57.md` §1-2): `NguNet` is R2D2's core with the mixture one-hot, the previous action, the previous extrinsic and intrinsic rewards into the LSTM, **plus the intrinsic modules on the same module** -- the embedding f (400 -> 128 -> 32 over the board tensor `board.py` decodes from `VecSnake.board_codes`), its inverse-dynamics classifier, the RND pair and the error statistics -- so one checkpoint restores a policy that recomputes `r^i` (`NguPolicy`, `needs_board`, mixture 0 greedy, `mixture:<i>` variant); `intrinsic.py` is Alg. 1 line for line, the lifelong factor, the per-lane episodic memory (float16 keys, grown with the longest episode) and each lane's snapshot of f; `NguReplay` adds `reward_int`, `prev_reward_int`, `mu` and the board per row and the mixture per window; `NguCollector` computes `r^i` per lane per step, augments the reward at the lane's β, draws a random a_{-1}, writes μ; `NguAgent` is the burn-in agent with the transformed Retrace target (π ε-soft on the online net, values on the target net, the trace to the window's last row) and the two auxiliary Adams on the last 5 pairs a window. Built 2026-10-25 for F1 |
| `algos/r2d2/net.py`, `replay.py`, `collect.py`, `agent.py`, `algo.py` | R2D2 whole (`plans/algoExploration/e-r2d2.md` §2): `R2d2Net` is trunk -> [prev action one-hot, prev reward] -> LSTM 512 (or a dense layer, the feed-forward control) -> dueling 512 streams -> scalar Q or C51 atoms; `SequenceReplay` stores rows once (lane stride) and **windows** over them -- an 80-step loss block (one every 40 steps, the paper's overlap), up to 40 burn-in rows before it, n lookahead rows after, the `(h, c)` at its first row -- sampled onto a fixed grid with `valid`/`fresh` masks, PER alpha 0.9 beta 0.6 max-normalised, new windows at max priority; `Collector` cuts each episode into loss blocks from its first step (0 burn-in at the start, from the zero state) with a per-lane epsilon (the Ape-X ladder, `schedules.apex_epsilons`); `R2d2Agent` burns in online and target from the stored state under `no_grad`, squared TD on the n-step double-Q target under `h()` summed over the block and averaged over the batch, eta-mixed priorities, hard target copy, clip 40; the C51 recipe runs the projected cross-entropy with rescaling off. Built 2026-09-30 for E2 |

**One `train.py` serves every algorithm, and that is a measurement rule rather than a tidiness one.**
An arm's numbers are comparable across algorithms only if the same code screened its checkpoints, ran
the same 100 episodes, wrote the same rows and drew the same chart — so a second algorithm adds a
module and one entry in `train.ALGOS`, never a second trainer.
[`algos/dqn/algo.py`](algos/dqn/algo.py) documents the seam; `tests/test_train.py` asserts it over every entry in
the registry, so `algos/ppo/algo.py` is covered the moment it is added. Two consequences worth knowing:

- **`SNEK_ALGO` selects the algorithm** and an unknown value is refused by name. The knob list now
  spans two files — `train.py` for what is not algorithm-specific, `algos/dqn/algo.py` for the rest — and
  `grep 'hyperparameter override:'` is unaffected, because both read through the same `tuned()`.
- **An eval and a checkpoint land on whole algorithm steps.** DQN's step granularity is 1, so its
  intervals are exactly the constants and **a DQN arm is byte-identical across the seam landing**
  (verified: three arms, every row, the final weights, the step and the transition count). An
  algorithm whose smallest step is a 16,384-transition rollout gets its intervals rounded up to a
  multiple of it, which is what keeps "every checkpoint is screened" true at any width.

**A counted step is not a game move, and now every row says so.** Each eval row and the summary block
carry `transitions` beside `step` — game moves, prefill included. Read that, not `step`, when
comparing anything across a change in `SNEK_COLLECT_ENVS`, `SNEK_FORK_BRANCHES`, or eras.

Keep the split clean: `runs.md` is one entry per batch — config, the registered prediction with
**held** / **falsified** on it once the batch closes, why, what was learned, ~100 words each — plus a
short `## Open` list; live state (box, ETA, what is queued) is `status.json` and is never
written into a doc; results go to `results.md`, conclusions to `findings.md`, anything about *how to
measure or judge* to `protocol.md`. snek2's equivalent grew to 950 lines of interleaved status and
stopped being usable, and snek3's `runs.md` did the same before its 2026-09-10 rewrite.

**Newest at the top of every doc, and of every section inside one.** A batch that closes is written
*above* the batch before it in `results.md`, `charts.md` and `runs.md` (a new batch gets its entry — with the
spec's prediction in its `predicted` row — and its `At a glance` row when it is queued, and its
`Learned` paragraph and the held / falsified verdict when it closes), and a new
finding goes directly under `## Established` in `findings.md`. The
reason is the reader: these files only grow, and the thing worth reading is always the last thing
learned — it should not be a scroll to the bottom to find it. Reference sections that are not
chronological (`Imported policies`, `Reading this table`, `protocol.md`, `running.md`,
`invariants.md`, `environment.md`) keep whatever order reads best and stay put.

**A batch is `b<number>` and there is no second prefix.** The batch regex and the wave grouping key on
it, and a prefix it does not know makes every arm its own batch with its own wave. Arms stay `b<n><letter>-<what-it-changes>[-seed<N>]`, seed N pinned to letter N.

**`docs/charts.md` links `../runs/<policy>.png` directly.** There is no copy step and no separate
chart directory to keep in sync — that duplication is what snek2 needed `refresh_charts.sh` and a
completeness-check snippet for, and it still drifted to 12 undocumented arms. `charts/` holds only
the one-off diagnostic figures a finding refers to.

**Any time you touch the docs or run a progress update, refresh `charts.md` in the same pass** —
whether or not the arms have finished. A running batch with no chart entry is a bug, not a "wait
until it closes" state.

## "Progress update" means look, don't touch

A progress update is **read-only with respect to running processes**: analyse, update docs, report.
**Do not kill, stop or restart any arm** — not even one past its cap, finished-looking, or clearly
failing. Deciding a run is done is the user's call. The procedure is
[`skills/progress-update`](skills/progress-update/SKILL.md).

**Before killing or relaunching any arm, check its wall-clock runtime and step.** Elapsed session
time is not real time — an arm that feels seconds old can have trained for hours. This nearly killed
a 3.5-hour, near-record snek2 arm because the launch "felt recent". Stopping anything goes through
[`skills/stop-run`](skills/stop-run/SKILL.md).

## Reading status

Training runs quiet — one compact line per 10 evals. `SNEK_DEBUG=1` restores verbose output; use it
for debugging, not status. Read status from `runs/<policy>_evals.json`'s precomputed `summary` block.

**`strong_eval_fraction` is the primary metric for whether an arm is healthy** (share of an arm's
evals at ≥80% perfect) — it has the lowest between-seed variance of the candidates. It is a fraction
of each arm's own evals, so **compare only at a common step horizon.** And it is a
*threshold-crossing* statistic, so it rewards noise: it is not comparable across a change in episodes
per eval, where a *rate* is. snek3 runs 100 episodes throughout, so this only bites when comparing
against a snek2 number.

**‡ But it is the wrong metric for "which config produces record checkpoints", and it ranks them
backwards.** Across batch b7's eight network layouts it correlates **−0.79** with ≥98%/500 density;
its best layout was second-worst on records and its worst layout won. 80% perfect sits far below the
region a champion hunt cares about, and the top of the distribution moves independently of it. For
that question use the **stage-A share of evals ≥98%** (+0.80) or `best_perfect30` (+0.71), both free
from the same eval history. `docs/findings.md` has the measurement.

**Use `zero_since`, not `dead_since`, to ask whether an arm is dead now.** `dead_since` is the
earliest sustained-zero stretch and is history; `zero_since` is the current unbroken stretch.
Neither is a verdict — a snek2 arm recovered from 1.2M steps near zero to 63.7 trailing.

## Two rules that are easy to get wrong

- **Never run more than 8 trainers at once on the laptop**, counting human-started ones. Check with
  `ps -Ao pid=,command= | grep '[t]rain.py'`, not `pgrep -f` — see the root file on why a process
  scan both over- and under-reports.
- **This domain is very noisy** — the same snek2 config produced 62.5 and 18.0. Never conclude from a
  single run; repeat promising configs 2-3 times. **n=4 cannot resolve an effect below ~10 pp.**
