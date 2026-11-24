#!/usr/bin/env python
"""Write the job lists of the whole S1-S10 run: configs/lanes/S_gpu.txt and S_cpu.txt (and _smoke versions for a
local pipeline check). Every development round, selection, confirmation and analysis job is in them, ordered by
priority (the longest runs first) and chained by dependencies (scripts/lanes.py: AFTER = needs success, DONE = needs
the jobs to have finished, successfully or not, as for selections that use whatever finished). Grading and the final
report are run by cluster/remote/finish.sh once every runner has stopped, so a failed job never blocks a grade.
cluster/remote/run_all.sh splits each list across the free nodes (each part has one runner).

Usage:  python scripts/make_s_jobs.py            (both full lists and both smoke lists)
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LANES = ROOT / "configs" / "lanes"
P = "python"


def s1(smoke: bool):
    base = "results/s1_smoke" if smoke else "results/s1"
    flag = " --smoke" if smoke else ""
    dev_p = yaml.safe_load((ROOT / "configs/s1/s1_protocol.yaml").read_text())
    conf_seeds = yaml.safe_load((ROOT / "configs/s1/s1_confirm.yaml").read_text())["seeds"]
    dev_seeds = dev_p["seeds"][:1] if smoke else dev_p["seeds"]
    conf_seeds = conf_seeds[:2] if smoke else conf_seeds
    gpu, cpu = [], []
    for robot in ("ant", "cheetah"):
        d, c = f"{base}/dev/{robot}", f"{base}/confirm/{robot}"
        rules = []
        for v in dev_p["tracker"]["variants"]:
            for s in dev_seeds:
                tr = f"{d}/done/train_{v}_s{s}.json"
                gpu.append((1, f"{tr} {P} scripts/s1_no_privilege.py --robot {robot} --part train --seed {s} --variant {v}{flag}"))
                ru = f"{d}/done/rules_{v}_s{s}.json"
                rules.append(ru)
                cpu.append((5, f"{ru} AFTER={tr} PROTORL_DEVICE=cpu {P} scripts/s1_no_privilege.py --robot {robot} --part rules "
                               f"--seed {s} --variant {v}{flag}"))
        sel = f"{d}/selection.json"
        cpu.append((6, f"{sel} DONE={','.join(rules)} PROTORL_DEVICE=cpu {P} scripts/s1_no_privilege.py --robot {robot} --part select{flag}"))
        for s in conf_seeds:
            tr = f"{c}/done/train_selected_s{s}.json"
            gpu.append((4, f"{tr} AFTER={sel} {P} scripts/s1_no_privilege.py --robot {robot} --part train --seed {s} "
                           f"--variant selected --phase confirm{flag}"))
            cpu.append((7, f"{c}/done/rules_selected_s{s}.json AFTER={tr} PROTORL_DEVICE=cpu {P} scripts/s1_no_privilege.py "
                           f"--robot {robot} --part rules --seed {s} --variant selected --phase confirm{flag}"))
            cpu.append((3, f"{c}/done/learners_s{s}.json PROTORL_DEVICE=cpu {P} scripts/s1_no_privilege.py --robot {robot} "
                           f"--part learners --seed {s} --phase confirm{flag}"))
            cpu.append((3, f"{c}/done/labelled_s{s}.json PROTORL_DEVICE=cpu {P} scripts/s1_no_privilege.py --robot {robot} "
                           f"--part labelled --seed {s} --phase confirm{flag}"))
    return gpu, cpu


def s2(smoke: bool):
    base = "results/s2_smoke" if smoke else "results/s2"
    flag = " --smoke" if smoke else ""
    p = yaml.safe_load((ROOT / "configs/s2/s2_protocol.yaml").read_text())
    fam = {"mlp_belief_td3": "td3", "single_library_td3": "td3", "mlp_belief_sac": "sac", "single_library_sac": "sac",
           "rnn_td3": "rnn_td3", "varibad_td3": "varibad_td3"}
    dev_seeds = p["seeds"][:1] if smoke else p["seeds"]
    conf_seeds = p["confirm_seeds"][:2] if smoke else p["confirm_seeds"]
    gpu, cpu = [], []
    for robot in ("ant", "cheetah"):
        dev = []
        for agent, f in fam.items():
            for c in (list(p["configs"][f])[:2] if smoke else p["configs"][f]):
                for s in dev_seeds:
                    o = f"{base}/dev/{robot}/done/{agent}_hard_{c}_b1_s{s}.json"
                    dev.append(o)
                    gpu.append((2 if robot == "ant" else 3, f"{o} {P} scripts/s2_baselines.py --robot {robot} --agent {agent} "
                                                           f"--world hard --config {c} --seed {s}{flag}"))
        sel = f"{base}/dev/{robot}/selected.json"
        cpu.append((6, f"{sel} DONE={','.join(dev)} PROTORL_DEVICE=cpu {P} scripts/s2_baselines.py --robot {robot} --select{flag}"))
        for w in p["confirm_worlds"][robot]:
            for s in conf_seeds:
                for agent in fam:
                    budgets = (1, 3) if robot == "cheetah" and agent in ("rnn_td3", "varibad_td3") else (1,)
                    for b in budgets:
                        o = f"{base}/confirm/{robot}/done/{agent}_{w}_selected_b{b}_s{s}.json"
                        gpu.append((4, f"{o} AFTER={sel} {P} scripts/s2_baselines.py --robot {robot} --agent {agent} --world {w} "
                                       f"--config selected --budget {b} --seed {s} --phase confirm{flag}"))
                o = f"{base}/confirm/{robot}/done/varibad_ppo_{w}_official_b1_s{s}.json"
                gpu.append((0 if robot == "ant" else 1, f"{o} {P} scripts/s2_baselines.py --robot {robot} --agent varibad_ppo "
                                                        f"--world {w} --seed {s} --phase confirm{flag}"))
    rep = []
    for agent in ("varibad_ppo", "varibad_ppo_expert"):
        for s in (p["varibad_ppo"]["repro_seeds"][:1] if smoke else p["varibad_ppo"]["repro_seeds"]):
            o = f"{base}/repro/cheetah/done/{agent}_bamdp_official_b1_s{s}.json"
            rep.append(o)
            gpu.append((1, f"{o} {P} scripts/s2_baselines.py --robot cheetah --agent {agent} --world bamdp --seed {s} --phase repro{flag}"))
    cpu.append((6, f"{base}/repro/cheetah/GATE.json DONE={','.join(rep)} PROTORL_DEVICE=cpu {P} scripts/s2_baselines.py "
                   f"--robot cheetah --phase repro --repro-gate{flag}"))
    return gpu, cpu


def s3(smoke: bool):
    base = "results/s3_smoke" if smoke else "results/s3"
    flag = " --smoke" if smoke else ""
    p = yaml.safe_load((ROOT / "configs/s3/s3_protocol.yaml").read_text())
    seeds = p["seeds"][:2] if smoke else p["seeds"]
    gpu, cpu = [], []
    for w in p["worlds"]:
        d = f"{base}/{w}/done"
        for s in seeds:
            libs = [f"{d}/lib_r{r}_s{s}.json" for r in (0, 1)]
            for r in (0, 1):
                gpu.append((3, f"{libs[r]} {P} scripts/s3_worlds.py --world {w} --part library --regime {r} --seed {s}{flag}"))
            filt = f"{d}/filter_s{s}.json"
            cpu.append((5, f"{filt} AFTER={','.join(libs)} PROTORL_DEVICE=cpu {P} scripts/s3_worlds.py --world {w} --part filter "
                           f"--seed {s}{flag}"))
            for a in ("rnn_td3", "varibad_td3"):
                gpu.append((3, f"{d}/learner_{a}_s{s}.json {P} scripts/s3_worlds.py --world {w} --part learner --agent {a} --seed {s}{flag}"))
            for a in ("mlp_belief", "single_library"):
                gpu.append((4, f"{d}/learner_{a}_s{s}.json AFTER={filt} {P} scripts/s3_worlds.py --world {w} --part learner "
                               f"--agent {a} --seed {s}{flag}"))
            cpu.append((7, f"{d}/rules_s{s}.json AFTER={filt} PROTORL_DEVICE=cpu {P} scripts/s3_worlds.py --world {w} --part rules "
                           f"--seed {s}{flag}"))
    return gpu, cpu


def newsvendor(smoke: bool):
    """S5, S6, S7, S8, S9, S10 (no smoke versions: their parts were checked on their own)."""
    gpu, cpu = [], []
    if smoke:
        return gpu, cpu
    import s6_ml_baselines as S6
    cpu.append((0, "results/s5/panels.json PROTORL_DEVICE=cpu python scripts/s5_fresh_panel.py --build"))
    for name in S6.FRESH:
        for cr in (0.95, 0.7, 0.9):
            cpu.append((0, f"results/s5/{name}/baselines_cr{cr}.csv AFTER=results/s5/panels.json PROTORL_DEVICE=cpu python "
                           f"scripts/s5_fresh_panel.py --dataset {name} --cr {cr} --baselines --workers 1"))
            for v in (("k4", "k1", "avg", "map") if cr == 0.95 else ("k4",)):
                for a in (0.1, 0.3, 0.5, 0.7, 0.9):
                    cpu.append((0, f"results/s5/{name}/{v}_cr{cr}_a{a}.csv AFTER=results/s5/panels.json PROTORL_DEVICE=cpu python "
                                   f"scripts/s5_fresh_panel.py --dataset {name} --cr {cr} --ours --variant {v} --alpha {a}"))
    s6_fresh_095 = []
    for panel in S6.FRESH + S6.OLD:
        for cr in S6.CRS:
            for m, vs in S6.VARIANTS.items():
                for v in vs:
                    o = f"results/s6/{panel}/{m}_{v}_cr{cr}.csv"
                    if panel == "m5_fresh_items" and cr == 0.95:
                        s6_fresh_095.append(o)
                    line = f"{o} python scripts/s6_ml_baselines.py --panel {panel} --cr {cr} --method {m} --variant {v}"
                    if m == "lgbm":
                        cpu.append((1 if panel in S6.FRESH else 2, f"{o} PROTORL_DEVICE=cpu {line.split(' ', 1)[1]}"))
                    else:
                        gpu.append((2 if panel in S6.FRESH else 3, line))
    choice = "results/s7/choice.json"
    cpu.append((6, f"{choice} DONE={','.join(s6_fresh_095)} PROTORL_DEVICE=cpu python scripts/s7_regimes_on_forecaster.py --choose"))
    for panel in S6.FRESH:
        for cr in S6.CRS:
            for K in (1, 4):
                gpu.append((5, f"results/s7/{panel}/k{K}_cr{cr}.csv AFTER={choice} python scripts/s7_regimes_on_forecaster.py "
                               f"--panel {panel} --cr {cr} --K {K}"))
    for panel in S6.FRESH:
        cpu.append((4, f"results/s8/orders_{panel}.json PROTORL_DEVICE=cpu python scripts/s8_explanations.py --part orders --panel {panel}"))
        cpu.append((4, f"results/s8/lgbm_{panel}.json PROTORL_DEVICE=cpu python scripts/s8_explanations.py --part lgbm --panel {panel}"))
    cpu.append((4, "results/s8/robots.json PROTORL_DEVICE=cpu python scripts/s8_explanations.py --part robots"))
    for c in ("r12", "a2"):
        cpu.append((4, f"results/s10/check_{c}.json PROTORL_DEVICE=cpu python scripts/s10_rerun.py --check {c}"))
    for part in ("robots", "newsvendor"):
        cpu.append((8, f"results/s9/runtime_{part}.done PROTORL_DEVICE=cpu python scripts/s9_runtime.py --part {part} --done"))
    return gpu, cpu


def write(name: str, jobs: list[tuple[int, str]], header: str) -> int:
    jobs = sorted(jobs, key=lambda j: j[0])                     # priority, stable: the longest runs first
    (LANES / f"{name}.txt").write_text(header + "\n" + "\n".join(line for _, line in jobs) + "\n")
    return len(jobs)


def main() -> None:
    LANES.mkdir(parents=True, exist_ok=True)
    for smoke in (False, True):
        gpu, cpu = [], []
        for part in (s1, s2, s3, newsvendor):
            g, c = part(smoke)
            gpu += g; cpu += c
        tag = "_smoke" if smoke else ""
        n_g = write(f"S_gpu{tag}", gpu, "# S1-S10, GPU jobs (generated by scripts/make_s_jobs.py; do not edit by hand)")
        n_c = write(f"S_cpu{tag}", cpu, "# S1-S10, CPU jobs (generated by scripts/make_s_jobs.py; do not edit by hand)")
        print(f"configs/lanes/S_gpu{tag}.txt: {n_g} jobs; configs/lanes/S_cpu{tag}.txt: {n_c} jobs")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    main()
