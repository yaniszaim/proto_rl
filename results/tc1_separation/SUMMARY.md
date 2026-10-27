# TC1: the separation curve (case-based policy over (state, belief) vs SIW, ideal libraries)

**Pre-registered:** 3/3 checks hold.

| Check | Pass | Detail |
|---|---|---|
| AO-E_cost_rises_with_smoothness | ✓ | Spearman(hp, REC) = 1.00; widest kernel REC +235% (needs >= 0.9 and >= +200%) |
| AO-U_no_width_matches_siw | ✓ | best kernel REC +19.9% (hp 0.02) vs SIW +1.7%: gap +18.2 points (needs >= +5) |
| AO-E_waiting_at_half_rises_with_smoothness | ✓ | Spearman(hp, share of steps near 50/50) = 0.98; SIW 1.67% vs kernels with hp >= 0.1 60.15%-100.00% |

## AO-E (3.9 switches per episode)

| Policy | REC | Excess cost per switch | Steps near 50/50 | Mean abs action near 50/50 |
|---|---|---|---|---|
| kernel hp=0.02 | +157.4% | 4.148 | 54.6% | 0.015 |
| kernel hp=0.03 | +157.6% | 4.153 | 54.1% | 0.015 |
| kernel hp=0.05 | +160.2% | 4.223 | 55.6% | 0.014 |
| kernel hp=0.08 | +163.6% | 4.313 | 57.4% | 0.013 |
| kernel hp=0.12 | +170.0% | 4.479 | 60.2% | 0.011 |
| kernel hp=0.18 | +190.0% | 5.008 | 70.4% | 0.007 |
| kernel hp=0.27 | +215.1% | 5.668 | 84.7% | 0.003 |
| kernel hp=0.4 | +234.8% | 6.187 | 100.0% | 0.000 |
| kernel hp=0.6 | +234.8% | 6.187 | 100.0% | 0.000 |
| kernel hp=1 | +234.8% | 6.187 | 100.0% | 0.000 |
| siw | +1.7% | 0.046 | 1.7% | 0.843 |
| map | +1.6% | 0.043 | 1.6% | 0.865 |
| avg | +234.8% | 6.187 | 100.0% | 0.000 |
| stakes | +234.8% | 6.187 | 100.0% | 0.000 |
| none | +234.8% | 6.187 | 100.0% | 0.000 |

## AO-U (3.9 switches per episode)

| Policy | REC | Excess cost per switch | Steps near 50/50 | Mean abs action near 50/50 |
|---|---|---|---|---|
| kernel hp=0.02 | +19.9% | 1.341 | 2.3% | 0.612 |
| kernel hp=0.03 | +20.2% | 1.365 | 2.4% | 0.594 |
| kernel hp=0.05 | +20.9% | 1.407 | 2.5% | 0.558 |
| kernel hp=0.08 | +21.5% | 1.447 | 2.7% | 0.499 |
| kernel hp=0.12 | +23.1% | 1.557 | 3.1% | 0.412 |
| kernel hp=0.18 | +27.0% | 1.820 | 4.0% | 0.274 |
| kernel hp=0.27 | +44.5% | 3.001 | 7.7% | 0.134 |
| kernel hp=0.4 | +162.9% | 10.978 | 36.6% | 0.044 |
| kernel hp=0.6 | +296.3% | 19.972 | 91.7% | 0.014 |
| kernel hp=1 | +299.2% | 20.166 | 97.2% | 0.012 |
| siw | +1.7% | 0.117 | 1.5% | 0.876 |
| map | +14.2% | 0.958 | 1.6% | 0.869 |
| avg | +196.5% | 13.244 | 41.9% | 0.047 |
| stakes | +101.0% | 6.806 | 5.2% | 0.337 |
| none | +305.0% | 20.556 | 100.0% | 0.000 |
