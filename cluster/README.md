# ProtoRL on the CBS ResearchGrid

You run everything on the grid yourself. Claude never connects to it. Claude prepares the code, the job lists and the
commands below, and analyses the results once you bring them home. The helper scripts automate your usual workflow:
an explicit GPU by UUID, `nohup`, a recorded PID, logs, and an export with checksums.

## 1. Connect, as always

```bash
ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 ymz2108@research.gsb.columbia.edu
```

## 2. Upload a code snapshot (Mac, a second terminal)

```bash
cd ~/ProtoRL
cluster/upload.sh --inputs      # first time: code + the existing results the S experiments read (~250 MB)
cluster/upload.sh               # later, after each commit: code only
```

- You type your password once.
- The snapshot goes to `/shared/share_mala/ymz2108/ProtoRL/code/<date>-<commit>/` and is never edited afterwards. A
  code change means a new commit and a new snapshot, so running jobs keep their code.
- Every snapshot reads and writes the same `results/` folder.
- The project folder is made private (go-rwx).
- Licensed and finance data are never sent.

On CBS, work from inside the snapshot the upload printed:

```bash
cd /shared/share_mala/ymz2108/ProtoRL/code/<date>-<commit>
```

## 3. Build the Python environment (login node, once)

```bash
bash cluster/remote/setup_env.sh          # Python 3.12, the laptop's pinned versions, torch 2.10 with CUDA 12.6 wheels
```

It uses uv; if uv is missing, the script prints the one-line install.

## 4. Find free GPUs (login node)

```bash
bash cluster/remote/probe.sh              # researchgpu04/05; "probe.sh all" adds 02, 06, 07
```

Each GPU is listed as FREE or BUSY, with its UUID, every process on it and that process's owner, plus the node's
cores and load.

## 5. Check one GPU and measure the speed-up (GPU node, once)

```bash
ssh researchgpu04.gsb.columbia.edu
cd /shared/share_mala/ymz2108/ProtoRL/code/<date>-<commit>
bash cluster/remote/verify_env.sh 3       # GPU 3 (a FREE one)
```

This runs the device tests, then times network updates on CPU and GPU, with 1, 2, 4 and 8 jobs sharing the GPU. The
"jobs per GPU" in step 6 is the largest count whose total updates per second still grow. Please send me the printout;
it is also saved in `results/s9/`.

## 6. Launch (on the GPU node)

```bash
bash cluster/remote/launch.sh configs/lanes/s2_dev_ant_gpu.txt 0,1,2,3,4,5,6,7 3 s2dev-ant   # 8 GPUs x 3 jobs
bash cluster/remote/launch.sh configs/lanes/s5_cpu.txt --cpu 12 s5                          # 12 CPU workers
```

- Just before starting, each chosen GPU is checked again. If one is in use, nothing starts.
- Each job sees only its own GPU (`CUDA_VISIBLE_DEVICES=<UUID>`).
- The runner keeps going if your SSH session drops.
- Relaunching the same list skips the jobs already finished.
- **One list, one runner:** never start the same list twice, or on two nodes.

## 7. Watch, stop

```bash
bash cluster/remote/status.sh                         # every runner: alive?, done/listed, failures, last log lines
tail -f /shared/share_mala/ymz2108/ProtoRL/runs/<run>/runner.log
bash cluster/remote/stop.sh <run> drain               # let running jobs finish, start no new one
bash cluster/remote/stop.sh <run> now                 # SIGTERM; unfinished jobs rerun at the next launch
```

Job logs are in `results/lanes/logs/`. Each run's record (PID, host, GPU UUIDs, snapshot, command) is in
`runs/<stamp>-<name>/`.

## 8. Bring results home

```bash
bash cluster/remote/export.sh s1dev s1/dev            # login node: tarball + SHA256SUMS (no model files)
cluster/download.sh s1dev                             # Mac: fetch, verify checksums, merge into results/
```

The download never overwrites a local file.

## The first wave

| Job list | Where | Jobs | Needs |
|---|---|---|---|
| `s2_dev_ant_gpu.txt` | researchgpu04, 8 GPUs | 90 | the largest block (4M-step Ant runs) |
| `s1_dev_gpu.txt` | researchgpu05, 2–3 GPUs | 12 | Ant training first |
| `s2_dev_cheetah_gpu.txt` | researchgpu05, the remaining GPUs | 90 | |
| `s1_dev_cpu.txt` | `--cpu`, 6 workers, either node | 12 | each job waits for its training record |
| `s5_cpu.txt` | `--cpu`, 12 workers | 67 | builds and checks the panels first |
| `s9_cpu.txt` | `--cpu`, 1 worker, after the GPU runs | 2 | a quiet node gives clean timings |

Keep the total number of our processes within the node's free cores (probe shows cores and load).

## House rules

- researchgpu04/05 (A40) first. Use 06/07 (A100) only when idle, and leave them to larger jobs. Leave 02 (V100) alone.
- Never stop a process that is not ours; `stop.sh` checks the PID's owner and command first.
- Don't also submit the same jobs through the scheduler.
- GPU runs are not bit-for-bit reproducible. Within one experiment every arm runs on the same kind of device, and
  every record names its device.
