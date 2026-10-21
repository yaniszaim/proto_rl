"""Post-hoc check of Proposition P6, run after I2 and not used to choose anything.

In the AO-E sweep variant with doubled noise, the frozen primary SIW (kappa = 1) is trapped. P6 says
SIW escapes only above kappa_crit = sigma^2 / (2 g^2 a_max^2) (dimensionless form) or
lambda_crit = 2 k sigma^2 / g^2 (constant form). This runs SIW just below and above each threshold on
the I2 evaluation tape (seed 10001) and compares with I2's base-grid Bayes run of that variant.
Output: results/i3/noise2_posthoc.json
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from protorl.envs import load_cells, SwitchingLQ
from protorl.eval import make_tape, rollout
from protorl.references import solve_regime_known
from protorl.actors import FrozenLibraryPolicy

from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])

def run(env_dict, kw):
    env = SwitchingLQ.from_dict(env_dict); sol = solve_regime_known(env)
    return kw, rollout(env, make_tape(env, 4000, seed=10001), FrozenLibraryPolicy(sol, "siw", **kw), track_delays=False).costs

if __name__ == "__main__":
    base = load_cells(f"{ROOT}/configs/i1_cells_frozen.yaml")["AO-E"]
    env = base.replace(sigma=base.sigma * 2.0)
    sol = solve_regime_known(env)
    k = float(sol.D[0][0]); g = env.g[0]
    lam_crit = 2 * k * env.sigma ** 2 / g ** 2; kap_crit = env.sigma ** 2 / (2 * g ** 2 * env.a_max ** 2)
    bayes = np.load(f"{ROOT}/results/i2/episodes/noise2.0/AO-E__bayes.npy")
    kws = [{"kappa": 1.0}, {"kappa": 2.0}, {"lam": 1.0}, {"lam": 0.5}]
    out = {"sigma": env.sigma, "lambda_crit": lam_crit, "kappa_crit": kap_crit, "runs": []}
    with ProcessPoolExecutor(4) as pool:
        for kw, c in pool.map(run, [env.to_dict()] * len(kws), kws):
            d = c - bayes
            out["runs"].append({**kw, "rec": float(d.mean() / bayes.mean()), "rec_se": float(d.std(ddof=1) / np.sqrt(len(d)) / bayes.mean())})
    json.dump(out, open(f"{ROOT}/results/i3/noise2_posthoc.json", "w"), indent=2)
    print(json.dumps(out, indent=2))
