# Running S1–S10 on the CBS ResearchGrid

You run everything on the grid yourself; Claude never connects to it. The whole run is one upload, one command and
one download. Every choice in between (which settings a development round picks, which confirmations follow, how
results are graded) is made by rules fixed in advance in `docs/decision_log.md`, so nothing needs your attention
until the end.

## 1. On the Mac: upload the code (terminal 1)

```bash
cd ~/ProtoRL
cluster/upload.sh --inputs
```

- You type your CBS password once.
- It sends a snapshot of the code plus the earlier results the experiments build on (about 250 MB; nothing licensed,
  nothing from SPY or WRDS).
- It ends by printing the folder to use on CBS, for example
  `/shared/share_mala/ymz2108/ProtoRL/code/20261124-abc1234`.

## 2. On the Mac: connect (terminal 2)

```bash
ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 ymz2108@research.gsb.columbia.edu
```

Use the Columbia VPN if you are off campus. `hostname` should say researchint01 (the login node).

## 3. On the login node: build the Python environment (first time only, 10–20 minutes)

```bash
cd /shared/share_mala/ymz2108/ProtoRL/code/<the folder upload.sh printed>
bash cluster/remote/setup_env.sh
```

- It installs Python 3.12, torch with CUDA, and the laptop's exact package versions.
- It also tries Chronos, the pretrained forecaster S6 uses, and downloads its weights. If Chronos can't be
  installed, S6 records it as unavailable and runs everything else.
- If it says uv is missing, run the one line it prints, then this command again.

## 4. On the login node: start everything

```bash
bash cluster/remote/run_all.sh
```

- It finds the free A40 GPUs and cores on researchgpu04 and researchgpu05.
- It measures how many jobs one GPU can share, in about a minute.
- On each node it starts a GPU runner and a CPU runner. Each job is pinned to one GPU, and every runner survives
  your logout.
- It starts the finishing step, which waits for the runners, grades everything and packages the results.
- It ends by printing the run's name, for example `20261124-153000-S_all`.
- If a node asks for your password, type it; each node asks at most once.
- If no GPU is free on 04/05 it starts nothing and says so; run the same command again later.
- You can now `exit`.

## 5. Wait (about 1–3 days)

There is nothing to do. The run is finished when this file exists:
`/shared/share_mala/ymz2108/ProtoRL/runs/<run name>/FINISHED`. The same folder holds `REPORT.md`, a one-page summary
of every pre-registered check.

## 6. On the Mac: download the results

```bash
cd ~/ProtoRL
cluster/download.sh <run name>
```

It fetches the export (password once), checks every file's checksum, and adds the results under `results/` without
overwriting anything. Then tell Claude the results are in; it analyses them and updates the paper.

---

## Optional: look in on it, stop it, restart it

From the login node, inside the same code folder:

```bash
bash cluster/remote/status.sh                         # each runner: running or finished, jobs done/failed/waiting
cat /shared/share_mala/ymz2108/ProtoRL/runs/<run name>/finish.log
bash cluster/remote/stop.sh <run name> drain          # let running jobs finish, start no new one
bash cluster/remote/run_all.sh                        # restart later: every finished job is skipped
```

- A failed job is retried once. If it fails again it is reported in `REPORT.md`; it never blocks a grade.
- Jobs that need it wait for their development round: for example, S2's confirmation waits for the configurations
  its development round chose.
- If a GPU node goes down, run `run_all.sh` again from the login node; finished work is kept.

## What runs

| Step | Jobs | Where | Rough share of the time |
|---|---|---|---|
| S1 robots without privileged information | 12 development, 20 confirmation trainings; 74 scoring, selection and reference jobs | GPU + CPU | Ant trainings, ~2 h each |
| S2 tuned baselines, both robots | 180 development, 280 confirmation trainings | GPU | the largest block |
| S2 VariBAD (the authors' settings, 1e8 frames) | 40 runs on our worlds, 6 for its reproduction check | GPU + 1 core each | the longest single runs: Ant ~10 h |
| S3 three new HalfCheetah worlds | 180 trainings, 60 filter and scoring jobs | GPU + CPU | short runs |
| S5 R12 on fresh M5 panels | 67 | CPU | ~30–60 CPU-hours |
| S6 machine-learning baselines | 63 LightGBM (CPU), 63 LSTM and Chronos (GPU) | both | LightGBM ~0.5 h each |
| S7 regimes on the best forecaster | 12 | GPU | after S6 |
| S8 explanations, S9 runtime, S10 clean rerun | 9 | CPU | short |

The times are estimates, to be confirmed by the GPU benchmark at the start of the run.

## House rules (built into the scripts)

- Only researchgpu04/05 (A40s) by default; `run_all.sh --allow-a100` would add the free GPUs of 06/07. Leave 02
  alone.
- Only GPUs that are idle at launch are used, each job sees only its own GPU, and our processes stay within the
  node's free cores.
- `stop.sh` signals only our own runner, after checking its owner and command.
- Nothing goes through the scheduler.
- The project folder is private (go-rwx). Licensed data never leaves the laptop.
