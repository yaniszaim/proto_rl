#!/usr/bin/env python
"""Write the runner's job lists for the S experiments (configs/lanes/s*.txt). Each line names the job's output record
first, so a restarted runner skips finished jobs. GPU lists hold network training; CPU lists hold scoring, data and
timing jobs, and wait (AFTER=) for the training records they need.

  s1_dev_gpu.txt  s1_dev_cpu.txt     S1 development: label-free, filter-free libraries (2 tracker warm-ups x 3 seeds
                                     x 2 robots) and their scoring
  s2_dev_ant_gpu.txt                 S2 development on Ant: 6 learner families x 5 configurations x 3 seeds
  s2_dev_cheetah_gpu.txt             S2 development on HalfCheetah: the same 90 runs
One list is run by one runner only (two runners on the same list would run the same jobs twice).
  s5_cpu.txt                         S5: R12's frozen design on the two fresh M5 panels
  s9_cpu.txt                         S9: runtime of the rules and of the newsvendor method

Usage:  python scripts/make_s_jobs.py [--list s1_dev_gpu ...]   (default: all)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LANES = ROOT / "configs" / "lanes"


def s1_dev() -> tuple[list[str], list[str]]:
    p = yaml.safe_load((ROOT / "configs/s1/s1_protocol.yaml").read_text())
    gpu, cpu = ["# S1 development (seeds 0-2): training on GPUs; scoring in s1_dev_cpu.txt"], \
               ["# S1 development: scoring (CPU), each after its training record exists"]
    for robot in ("ant", "cheetah"):                         # Ant first: it takes longest
        for v in p["tracker"]["variants"]:
            for s in p["seeds"]:
                d = f"results/s1/dev/{robot}/done"
                tr = f"{d}/train_{v}_s{s}.json"
                gpu.append(f"{tr} python scripts/s1_no_privilege.py --robot {robot} --part train --seed {s} --variant {v}")
                cpu.append(f"{d}/rules_{v}_s{s}.json AFTER={tr} PROTORL_DEVICE=cpu python scripts/s1_no_privilege.py "
                           f"--robot {robot} --part rules --seed {s} --variant {v}")
    return gpu, cpu


def s2_dev(robot: str) -> list[str]:
    p = yaml.safe_load((ROOT / "configs/s2/s2_protocol.yaml").read_text())
    fam = {"mlp_belief_td3": "td3", "single_library_td3": "td3", "mlp_belief_sac": "sac", "single_library_sac": "sac",
           "rnn_td3": "rnn_td3", "varibad_td3": "varibad_td3"}
    out = [f"# S2 development on {robot} (seeds 0-2, hard world, budget 1): five configurations per learner family"]
    for robot in (robot,):
        for agent, f in fam.items():
            for c in p["configs"][f]:
                for s in p["seeds"]:
                    key = f"{agent}_hard_{c}_b1_s{s}"
                    out.append(f"results/s2/dev/{robot}/done/{key}.json python scripts/s2_baselines.py --robot {robot} "
                               f"--agent {agent} --world hard --config {c} --seed {s}")
    return out


def s5() -> list[str]:
    out = ["# S5: R12's frozen design on the fresh M5 panels (CPU). Panels built and checked first."]
    out.append("results/s5/panels.json python scripts/s5_fresh_panel.py --build")
    for name in ("m5_fresh_items", "m5_fresh_item_state"):
        for cr in (0.95, 0.7, 0.9):                          # the primary ratio first
            out.append(f"results/s5/{name}/baselines_cr{cr}.csv AFTER=results/s5/panels.json python "
                       f"scripts/s5_fresh_panel.py --dataset {name} --cr {cr} --baselines --workers 4")
            variants = ("k4", "k1", "avg", "map") if cr == 0.95 else ("k4",)
            for v in variants:
                for a in (0.1, 0.3, 0.5, 0.7, 0.9):
                    out.append(f"results/s5/{name}/{v}_cr{cr}_a{a}.csv AFTER=results/s5/panels.json python "
                               f"scripts/s5_fresh_panel.py --dataset {name} --cr {cr} --ours --variant {v} --alpha {a}")
    return out


def s9() -> list[str]:
    return ["# S9: runtime (CPU, one thread each)",
            "results/s9/runtime_robots.done python -c \"import subprocess,sys,pathlib; subprocess.run([sys.executable,'scripts/s9_runtime.py','--part','robots'],check=True); pathlib.Path('results/s9/runtime_robots.done').write_text('ok')\"",
            "results/s9/runtime_newsvendor.done python -c \"import subprocess,sys,pathlib; subprocess.run([sys.executable,'scripts/s9_runtime.py','--part','newsvendor'],check=True); pathlib.Path('results/s9/runtime_newsvendor.done').write_text('ok')\""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", nargs="*", default=None)
    a = ap.parse_args()
    g1, c1 = s1_dev()
    lists = {"s1_dev_gpu": g1, "s1_dev_cpu": c1, "s2_dev_ant_gpu": s2_dev("ant"), "s2_dev_cheetah_gpu": s2_dev("cheetah"),
             "s5_cpu": s5(), "s9_cpu": s9()}
    LANES.mkdir(parents=True, exist_ok=True)
    for name, lines in lists.items():
        if a.list and name not in a.list:
            continue
        (LANES / f"{name}.txt").write_text("\n".join(lines) + "\n")
        print(f"configs/lanes/{name}.txt: {sum(1 for l in lines if l and not l.startswith('#'))} jobs")


if __name__ == "__main__":
    main()
