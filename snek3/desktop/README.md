# The desktop — `the-claw-den`

A stdlib-only systemd daemon on a dedicated Linux box that runs trainings and evals unattended. It
**imports nothing from this project** and **schedules nothing itself**: it starts `tools/scheduler.py` —
the same scheduler the laptop runs — whenever the shared queue moves, relays the runtime knobs and the
hold, publishes the box's status and the pool, and builds the site. **Both boxes pull from one queue**:
the specs on `ops`, a wave at a time, each box claiming its wave by pushing to the `claims` branch
(`tools/claims.py`, [`../plans/archive/shared-queue.md`](../plans/archive/shared-queue.md)); the scheduler
mirrors the waves this box holds into its own queue directory and claims the next when it has nothing
left. That decoupling is the design's best property: the bus works from anywhere, `ssh` is a convenience,
and the daemon cannot be broken by a change to the trainer or the scheduler. The scheduler's own design is
[`../plans/archive/scheduler.md`](../plans/archive/scheduler.md).

**snek3's daemon owns the box**, but the two eras share the `ops` branch, which is why every spec carries a required `project` field.

| branch | writer | payload |
|---|---|---|
| `ops` | **laptop** | `snek3/desktop/queue/pending/*.json` specs, `snek3/desktop/config/runtime.json` |
| `ops-status` | **desktop** | `status.json` — heartbeat, running jobs, ledger, `at_a_glance` |
| `results` | **desktop's scheduler** (`tools/results_feed.py`) | `results/<job-id>/*`: a finished arm's `.md`, `.png`, `_evals.json`; a finished pass's merged files and pictures; and every live arm's `.png` and `.md` every ten minutes, into the same `results/<policy>/` its finals later overwrite. snek3 jobs only: snek2's were deleted 2026-09-05 (they are on master under `snek2/runs/`). **One parentless commit, rewritten each publish** (since 2026-09-10; the history had reached 372 MB and nothing read it) |
| `laptop-results` | **laptop's scheduler** (the same module) | the same, for the laptop's work |
| `site` | **desktop daemon** (`tools/site_build.py`, every network cycle) | the GitHub Pages viewer, built from both feeds and the box's live charts; a snapshot: each build a commit on the remote's tip (the push is the delta), collapsed to a root daily (2026-10-14) |
| `laptop-status` | **laptop** (`tools/laptop_status.py`, from its scheduler) | the laptop's `status.json`, same `at_a_glance` shape; the daemon reads it each network cycle and publishes it inside its own as `at_a_glance.laptop_running`, `laptop_queued`, `laptop_iso` |
| `claims` | **both schedulers** (`tools/claims.py`) | `claims/<batch>/w<N>.json`: which box holds which wave, with its arms. **The one multi-writer branch, and it is a lock, not a feed**: a plain fast-forward push, and the loser of a race discards its commit and recomputes, so nothing ever merges here either |

One writer per feed branch, so every push there is `--force-with-lease` and nothing ever merges. The
laptop's status reaches `ops-status` *through* the daemon rather than by the laptop writing there, for
exactly that reason. `claims` is the deliberate exception: a compare-and-swap through the server's
fast-forward check, a few hundred bytes per write.

## Queue a job

The procedure — the `ops` worktree, validating a spec against `parse_job` before pushing, the push
and the trigger — is [`../skills/queue-batch`](../skills/queue-batch/SKILL.md). A spec runs on whichever
box claims it first unless its `box` field pins it.

**Pushing to `ops` starts real work on another machine**, so it needs the user's approval for *that*
job — see the root [`CLAUDE.md`](../../CLAUDE.md). The trigger is what makes it start now rather than
within ten minutes:

```
ssh the-claw-den 'Snek/snek3/desktop/trigger'
```

`queue/examples/` holds one worked spec per job type. The fields:

| field | required | means |
|---|---|---|
| `project` | **yes, no default** | must be `snek3`. The guard against `ops`'s ~150 retired snek2 specs |
| `id` | yes | unique; the log name. `b<n><letter>-...` groups arms into a batch |
| `type` | yes | `train`, `smoke`, `benchmark`, `eval` — or the two **actions**, `deploy` and `restart`, which the daemon runs itself on the poll that sees them (below, "Deploy over the bus") |
| `policy` | train/eval | the checkpoint directory name |
| `policies` | eval only | a **wave**: every arm of a batch in one process |
| `max_steps` | no | `SNEK_MAX_STEPS`. Defaults per type for smoke/benchmark |
| `env` | no | any `SNEK_*` knob; wins over the runtime defaults. See [`../docs/running.md`](../docs/running.md) |
| `selector`, `episodes` | eval, no | **omit them.** Absent means `tools/closeout.py`'s own defaults, which *are* the protocol |
| `eval_shards` | no | shard processes for this wave; defaults to the runtime config's 16 |
| `priority` | no | lower runs first, across the whole pool: batches by their lowest spec, then name; within a batch by priority, then id. Default 100 |
| `box` | no | `desktop` or `laptop`: only that box may claim the spec. Absent means either |
| `label` | no | one line for `at_a_glance` |
| `notes` | no | free text, for the reader |

A malformed spec is **recorded against its filename and skipped**, never raised into either scheduler's
loop, so one bad commit cannot stop a box; it shows under `attention`. **`ops` is the queue, and only the
live batches belong on it**: a spec stays claimable until some claim covers it, so a closed batch's specs
are removed from `queue/pending/` when the batch closes (the progress update), not left as a record --
2026-09-06's migration pruned ~400 of them, every one of which the pool would otherwise have offered.

## Read the box — and the laptop

```
git fetch origin ops-status && git show origin/ops-status:status.json
```

`at_a_glance` reads in this order: **`pool` is the shared queue**, then `desktop_running` / `desktop_queued` /
`attention` / `desktop_remaining` are the box, and `laptop_running` / `laptop_queued` / `laptop_remaining` are the
laptop's scheduler, as of `laptop_iso` (the laptop's own clock). The pool is what is unclaimed, by batch
(`b18 training | 16/24 arms | hist8, lr 2.5e-4->0 ...`: the count out of the batch's arms on `ops`, then what
the arms' `label`s share, whole: a line longer than `STATUS_LINE_MAX` (100, `SNEK_STATUS_LINE_MAX`) continues on
indented entries rather than being cut to `...`, so the whole message fits a terminal page), and what each box holds
(`laptop holds b21-w2 (8 arms)`), the daemon's own
read each network cycle (`tools.claims show --json`). The laptop scheduler's last publish before it exits
is **empty**, so empty lists mean an idle laptop, and lines under a `laptop_iso` hours old mean it died —
the two are meant to read differently; a claim held by a box whose status is two hours old is a line under
`attention`. `python -m tools.laptop_status` on the laptop publishes an empty status by hand after a
killed scheduler. The laptop's lines are as fresh as the box's last network cycle: `trigger` refreshes
both now.

**`git fetch` is not optional, and leaving it out is the single most repeated mistake in this
project's history with the desktop.** `git show origin/ops-status:…` reads a local remote-tracking
ref, so without the fetch you are shown an arbitrarily old snapshot *with no indication that it is
old* — and the payload contains a timestamp, so the natural misreading is "the daemon died at 08:33"
when the truth is "my ref is from 08:33". That has produced three false alarms. The ladder, in order:
fetch and re-read; `trigger`, which makes the daemon publish *now* and reports whether it is polling
at all; then `ssh -o ConnectTimeout=8 -o BatchMode=yes`. Only after all three fail is the box worth
calling unreachable.

**A `status.json` up to 10 minutes old is a healthy daemon** — see `git_seconds` below.

Start with `at_a_glance`: one line per running batch with a percentage, one per queued batch-phase,
and an `attention` list for anything needing a human — a failed pass, a stuck push, a rejected spec,
a scheduler that exited non-zero. While the scheduler runs, the lines are **its own** (`runs/.live/
.status.json` on the box, the same file its chart window follows); the daemon adds its attention lines,
the hold notice, and the laptop's lines. Underneath:

| key | means |
|---|---|
| `scheduler` | `alive`, `pid`, `spawned`, `last_exit`, `log`, and `status_iso` — the scheduler's own timestamp |
| `running` | both boxes' running jobs, each tagged `box` (`desktop` or `laptop`, the laptop's folded in from `laptop-status`): `id`, `type`, `policies`, `step`/`max_steps` for an arm. What `tools/viewer_manifest.py` reads to say which arms a pass has reached and on which box |
| `ledger` | `{job id: queued / running / done / failed}`, derived for the tools that read one (`tools/viewer_manifest.py`): `done` when the id is on either results feed, `running` when either box's status lists it, `queued` for the rest on `ops` or claimed; actions and malformed specs from the daemon's own ledger |
| `pool` | the shared queue's `unclaimed`, `held` (per box, each holding with `done`), `status_ages` and the `ops`/`claims` heads it was read at |
| `site` | the last site build: `iso`, `ok`, `seconds`, `note` (the build's last line), `forced`. A failed build is also a line under `attention` |
| `runtime`, `config_notes`, `disk_free_gb`, `head`, `load_avg` | the box |

**The scheduler's state is the filesystem, and the daemon remembers almost nothing.** An arm is finished
when its `_evals.json` has reached the cap, a pass when its merged file exists, a failed pass leaves a
`.failed-<id>` marker beside its spec (`tools/scheduler.py`); the scheduler publishes each to the feed as it
lands. The daemon keeps one small `state.json` beside the ledger: the scheduler's pid and boot id, and the
`ops` and `claims` heads it was last started on. **A scheduler is started when none is alive and either
head has moved, a hold was lifted, a trigger asked, or this box holds an unfinished wave with nothing
running it** (backed off ten minutes after a failed exit). A scheduler that finds nothing to claim exits in
seconds, so "did the queue change" needs no notion of a wave here. A reboot is detected by the boot id:
the scheduler is gone, so the next poll starts a fresh one and every arm resumes from its checkpoint,
every pass from its shard files.

## Tune it while it runs

`config/runtime.json` is committed on `ops` and re-read every network cycle. **A malformed file is
rejected whole and the last known-good config kept** — the box has no ssh backstop in normal
operation, so a bad commit must never be able to wedge it, and a *partially* applied config is worse
than a rejected one because it looks like it worked. Values are then clamped to `host.env`'s
`HARD_MAX_*`, with anything clamped noted in `status.json` rather than raised.

| knob | default | notes |
|---|---:|---|
| `max_trainers` | 8 | the scheduler's `--wave` and `--max-trainers`: arms per wave, and the cap counting anything else on the box |
| `eval_shards` | 16 | the scheduler's `--shards`: the stage-B shard pool, spread over the wave's arms |
| `poll_seconds` | 30 | the local half: mirror the queue, relay the hold, publish what finished. Off-network, so it stays fast |
| `git_seconds` | 600 | the network half: one fetch, one status push, one retry of any local-only commit |
| `git_minute` | 9 | which minute of each `git_seconds` the network half runs at, on the wall clock (:09, :19, ...). The laptop publishes at :08 and the page reloads itself at :00, so a build carries both boxes' latest pictures (`desktop/daemon/cadence.py`) |
| `torch_threads` | 1 | measured, not cautious. `SNEK_TORCH_THREADS` |
| `omp_num_threads` | 1 | same, for numpy's BLAS underneath |
| `nice` | 0 | |
| `disk_min_gb` | 5 | refuse to launch below this much free |
| `paused` / `drain` | false | finish what is running, start nothing new. **Relayed at once** as the scheduler's hold marker, `desktop/runs/.live/.paused` |
| `auto_stage_b` | true | the chain: every wave is followed by its stage B, hof5000 and hof30k — see below. Off is the scheduler's `--no-stage-b` |
| `viewer` | true | the chart window; off reaches the scheduler as `SNEK_CHART_WINDOW=0` |

**Every knob but `paused`/`drain` applies when the scheduler is next started**, because they reach it
as flags and environment at spawn. A scheduler is started, when none is alive, on any of: the mirrored
queue changed, a hold was lifted, `trigger` asked, or work is pending with nothing running it (an arm
short of its cap, or a scheduler that exited non-zero — backed off 10 minutes, so a scheduler that cannot
progress costs one start per backoff, never a loop). A change of `max_trainers` alone does not restart a running one, **and neither does a
pause**: a paused scheduler waits inside its loop and lifting the hold starts a new one only if none is
alive. To put a running scheduler on a new value or new code: pause, wait until `running` is empty,
`kill` the pid `status.json`'s `scheduler.pid` names, unpause — `skills/desktop-deploy` has the steps.


### The automatic chain: training → stage B → hof5000 → hof30k

Every batch gets all three passes without anyone queueing them, and **the scheduler runs the chain**
— on the laptop and on the box, the same code (`tools/scheduler.py`). A batch's arms run in waves of
`max_trainers`; after each wave, `tools.closeout <arms> --pass stageb`, then `hof5000`, then `hof30k`
over that wave's arms, with the ids `b15-stageb`, `b15-hof5000`, `b15-hof30k` for wave 1 and `-w2`,
`-w3`, … after. An `eval` spec in the queue runs once, after the batch's waves, as the command it
spells, and a pass the arm already has the file for is skipped.

| pass | id | selects | episodes | seed | writes |
|---|---|---|---|---:|---|
| stage B | `<batch>-stageb` | `screen:97` — every checkpoint at ≥97/100 in stage A | 500 | 0 | `runs/<arm>_checkpoint_evals.json` |
| hof5000 | `<batch>-hof5000` | `above:99.2` — stage-B rows at ≥99.2/500 | 5,000 | 0 | `…_checkpoint_evals_hof5000.json` |
| hof30k | `<batch>-hof30k` | `above:99.6:hof5000` — hof5000 rows at ≥99.6/5,000 | 30,000 | 7 | `…_checkpoint_evals_hof30k.json` |

**The numbers are in neither the daemon nor the scheduler.** They are `tools/closeout.py`'s `PASSES`;
the scheduler passes the name and the close-out's preset does the rest — snek2's daemon carried five
protocol numbers as a second copy and they drifted. A pass with no candidates in an arm is not an
error: the shards exit at once and an empty labelled file is written, so the next pass selects nothing
in turn.

**Success is required at every hop.** hof5000 selects from the file stage B wrote, so a failed stage B
earns no hof5000. A failed pass is marked `.failed-<id>` beside the batch's specs in the local queue
(`desktop/queue-local/<batch>/`), named under `attention`, and never retried on its own; delete the
marker and the chain resumes from there at the scheduler's next run.

**The scheduler also starts the stage-A eval workers** a wave needs (`tools.eval_queue`), sized from
the wave's specs, before it launches the arms — so a wave never trains against an empty worker pool.

`status.json`'s queue shows a batch's owed passes as **one line**, `b16 evals | … (8 arms) | ~1.1h`;
the running line names the pass that is running and what is left of it (`| ~40m left`). The time
estimates -- and `at_a_glance.desktop_remaining`, the box's total with the clock time it clears -- are
`tools/eta.py`'s: a queued arm at the wall rate of the batch's finished arms (`arch.json` to
`_evals.json` mtime), a running arm at its recent loop rate plus the overhead it has shown, a pass at
the box's own median for that pass (`runs/.live/.durations.json`, written by the scheduler). Both boxes
read alike: `remaining` for the desktop, `laptop_remaining` for the laptop.

### One wave at a time is the scheduler's, and no limit enforces it

The scheduler launches a wave, waits for every arm of it, runs the wave's passes, then launches the
next wave. Nothing new starts until the wave and its passes are done, a freed slot is never backfilled
mid-wave, and trainings and passes therefore never overlap. `max_trainers` only caps how *wide* a
wave is and how many trainers the box may hold counting any launched by hand; `eval_shards` is the
shard pool a pass spreads over its arms. A trainer is 290 MB and the ceiling is threads (Ryzen 7 9700X, 8 cores / 16
SMT threads), so 8 trainers beside the stage-A queue's workers is the same shape as the 16-shard eval
wave.

**Cores are the binding constraint, not memory.** Measured: an eval shard peaks at 202 MB
and a trainer at 290 MB, so a full box is 4.4 GB of 15,030. 16 shards at one intra-op thread each is
the measured optimum, and 18 loses 6-10%; `eval_shards` is clamped to `HARD_MAX_EVAL_SHARDS` (16).

**`max_evals`, `HARD_MAX_EVALS`, `clamp_total_shards` and `HARD_MAX_TRAINERS` do not exist**: an eval job
is a whole wave, wave width is not a safety property (a silently clamped request once ran 4 arms while
looking like 8), and a `runtime.json` naming one of them is rejected whole.

`git_seconds` is separate from `poll_seconds` because at 30 s the box made ~2,880 fetches and ~2,880
pushes to github a day. 600 s cuts both to 144 while costing nothing locally, and `trigger` covers the
case where a batch should start *now*.

## The chart window

**One window per box, owned by the scheduler.** The scheduler opens it at its first launch — `tools.chart_viewer --follow
desktop/runs/.live/.status.json` — repoints it at each wave's arms and then at each pass's, and closes
it when it exits. Nothing else on the box opens a window: not the arms, not the close-outs, not the
daemon. So "a pass is running and there is no window" has one cause now, the scheduler's viewer died
or was closed, and one remedy:

```
ssh the-claw-den 'cd Snek/snek3 && SNEK_RUNS_DIR=~/Snek/snek3/desktop/runs PYTHONPATH=. ~/miniconda3/envs/snek3/bin/python -m tools.scheduler --reopen-window'
```

which drops a request file the running scheduler picks up within a poll. **A window you close stays
closed until the scheduler's next launch**, and closing it is safe: the window reads
a status file and some PNGs, and nothing in a trainer reads it, waits on it or reopens it. A daemon
restart does not touch it (the scheduler is detached); a scheduler restart replaces it (the old one is
killed by pid, after checking the pid is still a viewer).

**The daemon owes the window two things.** `DISPLAY` and `XAUTHORITY` from `host.env` reach the
scheduler's environment — the daemon runs outside the graphical session — and `runtime.json`'s
`viewer: false` reaches it as `SNEK_CHART_WINDOW=0`. Those two keys are the only optional ones in
`host.env`; without them the scheduler runs headless and no window appears.

**The window is sized from the display, not from a number of inches.** It fills 95% x 88% of whatever
screen it opens on — 3086x1951 on this box's 3840x2160 panel. `SNEK_CHART_WINDOW_SCALE` is a fraction of
that budget and `SNEK_CHART_WINDOW_MAX_PX` caps the width, in the scheduler's environment.

## The site

**The Pages viewer is the `site` branch, and this box builds it.** On every network cycle (`git_seconds`,
600) the daemon runs `tools.site_build` on the env python: it fetches `results`, `laptop-results` and
`ops-status`, flattens both feeds into `~/snek-bus/site-build/` (incrementally, by `git diff` since the
commit last flattened, or whole when that commit is gone -- the feeds are snapshots rewritten each
publish), copies this box's own `desktop/runs/` files over them where newer, builds the
manifest and the charts into the `~/snek-bus/site` worktree, amends the branch's one commit and pushes
`--force-with-lease`. A build with nothing moved is skipped; a trigger forces one, so
`ssh the-claw-den 'Snek/snek3/desktop/trigger'` is the "rebuild now" button. By hand, the same writer:

```
ssh the-claw-den 'cd Snek/snek3 && SNEK_RUNS_DIR=~/Snek/snek3/desktop/runs SNEK_SITE_WORKTREE=~/snek-bus/site PYTHONPATH=. ~/miniconda3/envs/snek3/bin/python -m tools.site_build --force'
```

Nobody else pushes to `site`. If the laptop's feed is behind (a push failed there), republish from the
laptop with `tools.results_feed <job-id> <files>` and trigger; if the build is broken, fix `site_build`,
deploy and trigger -- the page is stale meanwhile, by design. `SITE_BRANCH` and `SITE_WORKTREE` in
`host.env` override the defaults (`site`, beside `STATUS_WORKTREE`). Design: `plans/archive/site-publish.md`.

## Set the box up

```
ssh the-claw-den
cd ~/Snek && git fetch origin && git merge --ff-only origin/master

# the worktrees the box writes its branches through, outside the main checkout (the scheduler's
# results feed and the site are made by `gitbus.ensure_worktree` on first use, beside these)
git worktree add /home/claw/snek-bus/status  ops-status
git worktree add /home/claw/snek-bus/results results

cp snek3/desktop/config/host.env.example snek3/desktop/config/host.env   # edit for this box
sudo cp snek3/desktop/systemd/snek3-daemon.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now snek3-daemon
```

`host.env` is **not** in git — only the example is. It holds machine identity (paths, branches, the
two `ops` locations) and the hard ceilings; everything tunable at runtime is in `runtime.json`
instead.

The daemon runs on **base** python, not the conda env, so it can start before `snek3` is built;
`PYTHON_BIN` is the env python, and it is what runs the scheduler and everything under it.
`KillMode=process` means a deploy can restart the daemon mid-batch — the scheduler is launched
detached with `setsid`, it carries on, and the daemon re-adopts it by pid on the next poll. Its log is
`LOG_DIR/scheduler-<stamp>.log`; the arms' and passes' logs are the scheduler's, under
`desktop/runs/../logs` as on the laptop.

**Every job on the box writes under `snek3/desktop/runs/`, gitignored, never `snek3/runs/`.**
`launch.runs_dir(host)` is the one place the path is defined; it goes to the scheduler as
`SNEK_RUNS_DIR` and from there to every arm and pass, and the scheduler publishes a finished job's files
to `results` from the same place. The scheduler's mirror of the waves this box holds is beside it,
`snek3/desktop/queue-local/`, also gitignored; its claims worktree is `~/snek-bus/claims`, beside the
status and results ones (`CLAIMS_WORKTREE`, `CLAIMS_BRANCH` and `BOX` in `host.env` override the
defaults). So the box's checkout of master holds nothing under a path master tracks, and the laptop is
free to commit every chart. A tool run by hand on the box (`tools.scheduler --reopen-window`,
`tools.closeout`) needs `SNEK_RUNS_DIR=~/Snek/snek3/desktop/runs` exported or it looks in the empty
`runs/`.

### Deploy over the bus

```
snek3/desktop/queue_action deploy            # from the laptop: fetch + ff-merge on the box, restart iff desktop/daemon or systemd changed
snek3/desktop/queue_action deploy --restart  # restart regardless
snek3/desktop/queue_action restart           # restart only
```

**A deploy is a job type, not an ssh.** The script commits a `deploy-<stamp>.json`
(`type: deploy`) to `ops`, triggers, and waits for the ledger. The daemon runs actions in the poll that
sees them: **ahead of dispatch, beside running jobs, and under a pause** (a pause is how a deploy that
must not race a wave is done). A deploy runs the box's own `desktop/deploy`, records `head_before`,
`head_after`, the script's last lines and `rc` in the ledger, and restarts when the merge touched
`desktop/daemon/` or `desktop/systemd/` (or the spec says `"restart": true`). A **restart is the daemon
recording the action as done, publishing, and exiting 0**; systemd's `Restart=always` relaunches it in
10 s on the code now in the checkout, and it re-adopts the running scheduler by pid. No sudo anywhere, which is
the point: the laptop's permission classifier refuses `sudo` over ssh, and the box's passwordless sudo
was never the limit. `status.json` now carries `head`, the commit the box runs, so the laptop can check
a deploy landed. A deploy that exits 3 (a differing JSON; nothing touched) is `failed` in the ledger and
under `attention`, and is never retried: fix it and queue a new id.

By hand, if the bus is down: `snek3/desktop/deploy` over ssh (the same fast-forward) plus `sudo systemctl restart snek3-daemon` when `desktop/daemon/*`
changed. Piping it to `tail` hides the failure and its exit code.

## Where the files live: the second disk

Since 2026-12-04 the repository and its worktrees are on the Samsung 980 Pro (916 GB ext4, label
`linux-space`), not the root partition (221 GB), which twice filled and killed a wave.

| path everything uses | what it really is |
|---|---|
| `/mnt/linux-space` | the disk, mounted by UUID from `/etc/fstab` |
| `~/Snek`, `~/snek-bus`, `~/.snek3-laptop` | **symlinks** to the same-named directories on that disk |
| `~/miniconda3`, `~/.snek3-daemon` (ledger, logs) | still on the root partition |

That is the whole of it: one fstab line and three `ln -s`. The project itself knows only `~/Snek`, so a
box with one drive needs neither (the user, 2026-12-04, who had bind mounts replaced with this for
that reason). The systemd unit, `host.env` and git's worktree records keep their `/home/claw/...` paths;
the one visible difference is that `git rev-parse --show-toplevel` and anything else that resolves a
path prints `/mnt/linux-space/Snek`. The fstab line carries `nofail`: with the disk missing the box
still boots and answers ssh, `~/Snek` is a dangling link, and the daemon fails at its
`WorkingDirectory` and retries every 10 s. `df -h ~/Snek/` shows the disk's free space.

## Reach the box from outside the home LAN

`ssh the-claw-den` resolves by mDNS on the home LAN and falls back to the router's port forward when the
mDNS name does not answer, so every ssh command here works from anywhere; the git bus never needed the LAN.
The constraint is **nothing new on the laptop**, so the path is plain OpenSSH through a port forward.

| where | what is in place |
|---|---|
| desktop | `snek3/desktop/harden_ssh.sh` (re-runnable: `ssh the-claw-den 'bash -s' < snek3/desktop/harden_ssh.sh`) — sshd key-only, no root, `AllowUsers claw`, `MaxAuthTries 3`, asserted with `sshd -T` before it touches the firewall; fail2ban (5 failures / 10 min → 1 h, LAN exempt); ufw with the LAN trusted and port 22 rate-limited |
| router | DHCP reservation `192.168.0.79`; port forward WAN **2222** → `192.168.0.79:22`; TP-Link DDNS **`clawden.tplinkdns.com`**. A 100.64–100.127 or 10.x WAN address would mean carrier NAT and the forward could not work |
| laptop | the `Match` block below in `~/.ssh/config` |

```
# BEFORE the Host block: ssh keeps the first value set for an option, so a Match
# placed after it is silently ignored.
Match host the-claw-den !exec "nc -z -w 1 -G 1 the-claw-den.local 22 2>/dev/null"
  HostName clawden.tplinkdns.com
  Port 2222

Host the-claw-den
  HostName the-claw-den.local
  HostKeyAlias the-claw-den
  User claw
  IdentityFile ~/.ssh/snek_desktop
  IdentitiesOnly yes
```

`HostKeyAlias` is shared by both paths, so the fallback does not prompt; `ssh -G the-claw-den` shows which
one is in effect. A DDNS name that `dig` resolves but `ssh` does not is the Mac's negative resolver cache —
`dscacheutil -flushcache`. What stays home-LAN is the box reaching the laptop (only the diagnostic ping in
`plans/laptop-wifi.md`), since the laptop's address is whatever its current network gave it.

**A `deploy` job type covers the commonest off-LAN need without ssh at all** — `queue_action` above.
Named actions only (deploy, restart), never arbitrary shell: anything on that branch runs as `claw` on the box.

## Chrome Remote Desktop shares the monitor's screen

A Chrome Remote Desktop login to the box shows **the same screen as the monitor**, GNOME on display `:0`,
chart window included. Stock CRD on Linux never does that: its host script starts its own Xorg on a spare
display and a desktop session inside it, so a remote login lands on a screen nobody can see, and on this
box that session died anyway, because gdm auto-logs `claw` into GNOME on the console and GNOME refuses a
second session for the same user (`Session manager already running!`, 2026-10-03). The fix is the user's
2023 recipe carried forward: `snek3/desktop/crd_attach_console.py` comments out the server and session
launch in `/opt/google/chrome-remote-desktop/chrome-remote-desktop`, points `DISPLAY` at `:0` with gdm's
`Xauthority`, and lets the host launch without a server of its own. The original is kept beside it as
`.orig`. **A package upgrade rewrites the script**, so after one: run the patch again as root and
restart `chrome-remote-desktop@claw`. `~/.chrome-remote-desktop-session` (`startxfce4`) is left in place as
the fallback a reverted script would use. If the remote screen is black or the connection drops:
`journalctl -u chrome-remote-desktop@claw` and `~/.xsession-errors` on the box.

## What the port changed, and why each one is an incident

| change | the incident behind it |
|---|---|
| a required `project` field | `ops` holds ~150 retired snek2 specs whose `script` would resolve to a TensorFlow trainer that does not exist here |
| one eval stage, not two | `training → closeout → HOF` becomes `training → stage B`, so the `auto_hof` hop, the `-hof` id handling and the legacy phase branch all go. **Partly reversed:** the chain now runs hof5000 and hof30k after stage B — but as deeper *re-measures* of the same protocol's file, named passes of one close-out, not snek2's tiered selection with its own gates and episode counts |
| `publish_results` reports its push, and `push_unpushed` retries | a failed push left the commit local while the ledger said `done` — **indistinguishable from a pass that legitimately found nothing.** It hid four 500-episode result files, one a 98.2% checkpoint, for hours |
| a `failed` eval reaches `attention` | silently never retrying one cost snek2's batch 46 wave 1 its whole measurement |
| no episode count or gate in the launcher | snek2's daemon carried five protocol numbers as a second copy of what `eval_plan.py` defines, and they drifted |
| `clear_stale_locks` | kill the daemon inside a git write and `index.lock` outlives it. Every later publish then fails while jobs keep running — a frozen heartbeat over healthy work, and it needed a human with ssh to delete a file |

Carried across unchanged, each also a documented incident rather than a preference:

- **The wave barrier.** Trainings and evals never overlap, and nothing backfills until a wave drains.
- **`trigger`.** One ssh round trip that forces a fetch, a dispatch and a publish, and reports whether
  the daemon is polling at all — so one command both starts queued work and answers "did it start?".
  Exit 0 healthy, 2 not polling, 1 unreachable.
