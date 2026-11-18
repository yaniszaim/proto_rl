"""X10 checks after the grading (2026-11-18, docs/decision_log.md). NOT pre-registered; read-only (nothing is written).

  overlap   leakage, simulated worlds: no test path of worlds 81-90 equals a training or validation path (SV, BS), built
            exactly as x10_hedge.worlds() builds them.
  splits    leakage, SPY: the date ranges of the training, validation and test episodes, and no episode in two splits
            (dates and counts only; the panel is licensed and nothing from it is printed beyond these).
  posthoc   with the frozen grader's own load/_pair/boot:
              1. every secondary hypothesis at the Bonferroni level for all 18 primary and secondary tests, 4,000 replicates;
              2. ours+val@20 against Deep Hedging with validation selection (BS, SPY), which the D tests do not use;
              3. P-BS on the seeds where ProtoHedge does not fail (utility within 3% of the seed's Deep Hedging);
              4. ours+val@20 against the listed call's delta hedge on SPY, at the primary level.

Usage (TensorFlow environment):  /opt/anaconda3/envs/ph_tf213/bin/python scripts/x10_checks.py [overlap] [splits] [posthoc]
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np


def overlap() -> None:
    import x7_ph_orig as X7
    X7.tf_setup()

    def rows(world):
        p = np.asarray(world.data.features.per_step["price"])
        p = p.reshape(p.shape[0], -1)
        return {hashlib.md5(np.round(r, 10).tobytes()).hexdigest() for r in p}, p.shape[0]

    for name in ("SV", "BS"):
        c = X7.base_config(name, 1, ROOT / "results" / "x10" / "tmp_unused")
        w, v = X7.make_worlds(c)
        X7.TEST_SEEDS = list(range(81, 91))
        tests = X7.test_worlds(name)
        hw, nw = rows(w)
        hv, nv = rows(v)
        print(f"{name}: training {nw} paths ({len(hw)} distinct), validation {nv} ({len(hv)} distinct), "
              f"training-validation shared paths: {len(hw & hv)}")
        allt = set()
        for s, t in zip(X7.TEST_SEEDS, tests):
            ht, nt = rows(t)
            print(f"  test world {s}: {nt} paths, shared with training {len(ht & hw)}, with validation {len(ht & hv)}, "
                  f"with earlier test worlds {len(ht & allt)}")
            allt |= ht


def splits() -> None:
    import pandas as pd
    from protorl.finance.tf_spy_world import load_panel, split_index
    D = load_panel()["dates"]
    prev_end = None
    for s in ("train", "val", "test"):
        i = split_index(D, s)
        d0 = pd.to_datetime(D[i, 0], unit="D")
        d1 = pd.to_datetime(D[i, -1], unit="D")
        gap = f"; gap after the previous split's last end: {(d0.min() - prev_end).days} days" if prev_end is not None else ""
        print(f"{s:5s}: {len(i):5d} episodes, first start {d0.min().date()}, last end {d1.max().date()}{gap}")
        prev_end = d1.max()
    tr, va, te = (set(split_index(D, s)) for s in ("train", "val", "test"))
    print("episodes in two splits:", len(tr & va) + len(tr & te) + len(va & te),
          "; dropped (straddling a boundary):", len(D) - len(tr | va | te))


def posthoc() -> None:
    import x10_hedge as H
    data = {w: H.load(w) for w in ("SV", "BS", "SPY")}
    order, _ = H.spy_test_order("test")
    for lab in data["SPY"][0]:
        for s in data["SPY"][0][lab]:
            data["SPY"][0][lab][s] = data["SPY"][0][lab][s][order]
    refs = {k: v[order] for k, v in H.spy_references("test").items()}
    kind = {"SV": "rel", "BS": "rel", "SPY": "abs"}
    fmt = lambda w, x: f"{x:+.2%}" if kind[w] == "rel" else f"{x:+.1f} bp"

    def row(name, w, a, b, al, thr, level, nb, seeds=None):
        S, A, B = H._pair(data[w][0], a, b, w)
        if seeds is not None:
            keep = [k for k, s in enumerate(S) if s in seeds]
            S, A, B = [S[k] for k in keep], A[keep], B[keep]
        pt, rp, rs = H.boot(A, B, al, kind[w], nb)
        q = (1 - level) / 2
        lo, hi = np.quantile(rs, [q, 1 - q])
        better = sum(H._cv(x, al) > H._cv(y, al) for x, y in zip(A, B))
        bname = b if isinstance(b, str) else "delta hedge"
        print(f"| {name} | {w} | {a} vs {bname} | {H.NAMES[al]} | > {fmt(w, thr)} | {fmt(w, pt)} | "
              f"[{fmt(w, lo)}, {fmt(w, hi)}] | {better}/{len(S)} | {'met' if lo > thr else 'not met'} |", flush=True)

    lvl = 1 - 0.05 / 18
    print(f"## 1. Secondary hypotheses at {lvl:.2%} (Bonferroni over all 18 primary and secondary tests), 4,000 replicates")
    for h in H.SECONDARY:
        row(*h, level=lvl, nb=4000)
    print("\n## 2. Against Deep Hedging with validation selection (95%, 2,000 replicates)")
    for w in ("BS", "SPY"):
        for al, thr in ((.5, -0.005 if w == "BS" else -2.0), (.05, -0.01 if w == "BS" else -5.0)):
            row(f"D-val-{w}", w, "ours+val@20", "dh+val@800", al, thr, level=0.95, nb=2000)
    print("\n## 3. P-BS on the seeds where ProtoHedge did not fail (98.33%, 2,000 replicates)")
    U = data["BS"][1]
    ok = [s for s in sorted(U["ph@800"]) if U["ph@800"][s] >= U["dh@800"][s] - 0.03 * abs(U["dh@800"][s])]
    print("seeds kept:", ok)
    row("P-BS (7 seeds)", "BS", "ours+val@20", "ph@800", .05, -0.01, level=1 - 0.05 / 3, nb=2000, seeds=set(ok))
    print("\n## 4. SPY against the delta hedge (98.33%, 2,000 replicates)")
    for al in (.5, .05):
        row("delta-SPY", "SPY", "ours+val@20", refs["delta"], al, 0.0, level=1 - 0.05 / 3, nb=2000)


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["overlap", "splits", "posthoc"]):
        {"overlap": overlap, "splits": splits, "posthoc": posthoc}[name]()
        print()
