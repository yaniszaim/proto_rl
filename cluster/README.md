# ProtoRL on the CBS ResearchGrid

Everything runs from the Mac through `cluster/cbs.sh`, over two SSH connections that you open once with your password.
Nothing here stores a password, and nothing is submitted through the scheduler. We run directly on GPU nodes, as
Daksh allowed for our research, with each job pinned to one GPU by UUID.

## Once per session (you)

```bash
# off campus: connect the Columbia VPN first
ssh -F cluster/ssh_config -fN cbs          # login node; type your CBS password
ssh -F cluster/ssh_config -fN cbsfiles     # file-transfer node; password again
cluster/cbs.sh check                       # prints ymz2108, the host, and the project folder (made private: chmod 700)
```

The connections stay open for 12 hours (`ssh -F cluster/ssh_config -O exit cbs` closes one). An SSH timeout is a
network problem. It does not mean a run failed: runners keep going under `nohup`.

## Set up (once, then only when code or requirements change)

```bash
cluster/cbs.sh upload --inputs     # code snapshot -> code/<date>-<commit>/ (never edited later), plus the existing
                                   # results the S experiments read (cluster/inputs.txt; no licensed or SPY data)
cluster/cbs.sh setup               # Python 3.12 + the laptop's pinned versions + torch (CUDA 12.6 wheels) via uv
cluster/cbs.sh probe               # free GPUs on researchgpu04/05 right now ("all" adds 02, 06, 07)
cluster/cbs.sh verify researchgpu04 3    # on GPU 3: imports, device tests, CPU-vs-GPU benchmark
```

A code change means a new commit, then `upload` again. That makes a new version folder; running jobs keep their own
code. Every version reads and writes the same `results/` tree on CBS.

## Run

```bash
cluster/cbs.sh launch researchgpu04 configs/lanes/s1_dev_gpu.txt 0,1,2,3 3 s1dev      # 4 GPUs x 3 jobs
cluster/cbs.sh launch-cpu researchgpu04 configs/lanes/s1_dev_cpu.txt 6 s1dev-cpu      # 6 CPU workers
cluster/cbs.sh status                       # every runner: alive?, jobs done/listed, failures, last log lines
cluster/cbs.sh stop <run> drain             # finish running jobs, start no new one
cluster/cbs.sh stop <run> now               # SIGTERM; unfinished jobs rerun from scratch at the next launch
```

`launch` checks every chosen GPU again just before starting. If one has a process, uses ≥ 1 GiB or ≥ 5% utilisation,
nothing starts. Jobs then see only their own GPU. A relaunch of the same list skips finished jobs. Job logs are in
`results/lanes/logs/`; each run's record (PID, host, GPU UUIDs, version, command, runner log) is in
`runs/<stamp>-<name>/`.

## Bring results home

```bash
cluster/cbs.sh export s1dev s1/dev          # tarball + SHA256SUMS (no .pt/.npy/.npz unless --with-models)
cluster/cbs.sh download s1dev               # fetch, verify checksums, merge into results/ without overwriting
```

## House rules

- Use researchgpu04/05 (A40) first. Use 06/07 (A100) only when they are idle; leave them to larger training jobs.
  Leave 02 (V100) alone. Before a launch, check the node's load (`probe`), and keep our processes within the cores
  that are free.
- Never terminate a process that is not ours. `stop` checks the PID's owner and command first.
- Never upload `deephedging moveable prototypes copy/`, `protohedge-main/`, `.ph_pkg/`, `external/` or any finance
  results (`upload` refuses them). SPY-derived outputs stay on the laptop.
- The project folder is private (chmod 700) inside the shared group storage.
- GPU runs are not bit-reproducible (CUDA's random streams differ from the CPU's). Within one experiment every arm
  runs on the same kind of device, and each record names its device.
