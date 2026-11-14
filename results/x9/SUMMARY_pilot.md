# X9 (pilot): case hedgers that store target holdings, on ProtoHedge's original code

Test worlds 41-45; CVaR of per-path gains (higher = less risk). Rows `x@800(X8)` are X8 development's runs on the same paths.

| Agent | Seeds | CVaR50 | CVaR5 | CVaR1 | Mean |
|---|---|---|---|---|---|
| dh@800(X8) | [0, 1, 2] | -0.08955 | -0.1615 | -0.2037 | -0.05850 |
| ph@100 | [0, 1, 2] | -0.09424 | -0.1776 | -0.2267 | -0.05953 |
| ph@800(X8) | [0, 1, 2] | -0.09412 | -0.1836 | -0.2496 | -0.05931 |
| ph_belief@800(X8) | [0, 1, 2] | -0.09153 | -0.1748 | -0.2425 | -0.05901 |
| regime_stakes@800(X8) | [0, 1, 2] | -0.09193 | -0.1739 | -0.2288 | -0.05918 |
| target@100 | [0, 1, 2] | -0.09047 | -0.1640 | -0.2082 | -0.05897 |
| target_belief@100 | [0, 1, 2] | -0.09206 | -0.1717 | -0.2194 | -0.05916 |
| target_res@100 | [0, 1, 2] | -0.09564 | -0.1825 | -0.2352 | -0.05981 |
| target_teacher@100 | [0, 1, 2] | -0.09110 | -0.1677 | -0.2150 | -0.05889 |
| target_teacher_res@0 | [0, 1, 2] | -0.09060 | -0.1623 | -0.2035 | -0.05874 |
| target_teacher_res@100 | [0, 1, 2] | -0.09153 | -0.1690 | -0.2149 | -0.05891 |
| target_teacher_res_belief@100 | [0, 1, 2] | -0.09193 | -0.1708 | -0.2214 | -0.05905 |
| trade_teacher_res@100 | [0, 1, 2] | -0.09228 | -0.1790 | -0.2397 | -0.05892 |

Per seed (CVaR50 / CVaR5 / CVaR1):

| Agent | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| dh@800(X8) | -0.08965 / -0.1616 / -0.2038 | -0.08950 / -0.1619 / -0.2042 | -0.08950 / -0.1609 / -0.2030 |
| ph@100 | -0.08973 / -0.1671 / -0.2156 | -0.10340 / -0.1980 / -0.2459 | -0.08957 / -0.1677 / -0.2187 |
| ph@800(X8) | -0.08939 / -0.1745 / -0.2386 | -0.10351 / -0.2052 / -0.2811 | -0.08947 / -0.1710 / -0.2292 |
| ph_belief@800(X8) | -0.09023 / -0.1674 / -0.2188 | -0.09406 / -0.1716 / -0.2185 | -0.09031 / -0.1855 / -0.2904 |
| regime_stakes@800(X8) | -0.08938 / -0.1714 / -0.2267 | -0.09611 / -0.1837 / -0.2431 | -0.09031 / -0.1665 / -0.2164 |
| target@100 | -0.09010 / -0.1628 / -0.2065 | -0.09091 / -0.1653 / -0.2110 | -0.09039 / -0.1638 / -0.2069 |
| target_belief@100 | -0.09001 / -0.1625 / -0.2055 | -0.09614 / -0.1892 / -0.2454 | -0.09003 / -0.1633 / -0.2074 |
| target_res@100 | -0.09017 / -0.1651 / -0.2110 | -0.10629 / -0.2195 / -0.2889 | -0.09047 / -0.1629 / -0.2057 |
| target_teacher@100 | -0.09141 / -0.1682 / -0.2150 | -0.09082 / -0.1667 / -0.2135 | -0.09106 / -0.1680 / -0.2166 |
| target_teacher_res@0 | -0.09064 / -0.1624 / -0.2034 | -0.09059 / -0.1624 / -0.2039 | -0.09058 / -0.1621 / -0.2033 |
| target_teacher_res@100 | -0.09228 / -0.1723 / -0.2214 | -0.08992 / -0.1637 / -0.2067 | -0.09240 / -0.1710 / -0.2168 |
| target_teacher_res_belief@100 | -0.09297 / -0.1725 / -0.2221 | -0.09031 / -0.1684 / -0.2223 | -0.09252 / -0.1716 / -0.2199 |
| trade_teacher_res@100 | -0.09182 / -0.1829 / -0.2500 | -0.09228 / -0.1747 / -0.2285 | -0.09274 / -0.1794 / -0.2406 |

| Comparison | Metric | Change (+ = less risk) | 95%, paths | Seeds better |
|---|---|---|---|---|
| target@100 vs ph@800(X8) | CVaR50 | +3.88% | [+3.51%, +4.21%] | 1/3 |
| target@100 vs ph@800(X8) | CVaR5 | +10.67% | [+9.59%, +11.60%] | 3/3 |
| target@100 vs ph@800(X8) | CVaR1 | +16.61% | [+14.71%, +18.68%] | 3/3 |
| target@100 vs dh@800(X8) | CVaR50 | -1.03% | [-1.22%, -0.83%] | 0/3 |
| target@100 vs dh@800(X8) | CVaR5 | -1.56% | [-2.11%, -1.06%] | 0/3 |
| target@100 vs dh@800(X8) | CVaR1 | -2.20% | [-3.31%, -1.07%] | 0/3 |
| target@100 vs ph@100 | CVaR50 | +4.00% | [+3.72%, +4.25%] | 1/3 |
| target@100 vs ph@100 | CVaR5 | +7.67% | [+7.09%, +8.23%] | 3/3 |
| target@100 vs ph@100 | CVaR1 | +8.18% | [+7.10%, +9.30%] | 3/3 |
| target_belief@100 vs ph@800(X8) | CVaR50 | +2.20% | [+1.82%, +2.53%] | 1/3 |
| target_belief@100 vs ph@800(X8) | CVaR5 | +6.47% | [+5.37%, +7.49%] | 3/3 |
| target_belief@100 vs ph@800(X8) | CVaR1 | +12.10% | [+10.02%, +14.30%] | 3/3 |
| target_belief@100 vs dh@800(X8) | CVaR50 | -2.80% | [-3.05%, -2.53%] | 0/3 |
| target_belief@100 vs dh@800(X8) | CVaR5 | -6.34% | [-7.08%, -5.69%] | 0/3 |
| target_belief@100 vs dh@800(X8) | CVaR1 | -7.73% | [-9.20%, -6.45%] | 0/3 |
| target_belief@100 vs ph@100 | CVaR50 | +2.31% | [+2.08%, +2.56%] | 1/3 |
| target_belief@100 vs ph@100 | CVaR5 | +3.32% | [+2.74%, +3.88%] | 3/3 |
| target_belief@100 vs ph@100 | CVaR1 | +3.21% | [+2.02%, +4.31%] | 3/3 |
| target_res@100 vs ph@800(X8) | CVaR50 | -1.61% | [-2.01%, -1.20%] | 0/3 |
| target_res@100 vs ph@800(X8) | CVaR5 | +0.59% | [-0.65%, +1.82%] | 2/3 |
| target_res@100 vs ph@800(X8) | CVaR1 | +5.77% | [+3.45%, +8.20%] | 2/3 |
| target_res@100 vs dh@800(X8) | CVaR50 | -6.80% | [-7.22%, -6.39%] | 0/3 |
| target_res@100 vs dh@800(X8) | CVaR5 | -13.02% | [-14.05%, -12.07%] | 0/3 |
| target_res@100 vs dh@800(X8) | CVaR1 | -15.50% | [-17.38%, -13.73%] | 0/3 |
| target_res@100 vs ph@100 | CVaR50 | -1.49% | [-1.71%, -1.25%] | 0/3 |
| target_res@100 vs ph@100 | CVaR5 | -2.75% | [-3.41%, -2.10%] | 2/3 |
| target_res@100 vs ph@100 | CVaR1 | -3.76% | [-5.02%, -2.37%] | 2/3 |
| target_teacher@100 vs ph@800(X8) | CVaR50 | +3.22% | [+2.83%, +3.59%] | 1/3 |
| target_teacher@100 vs ph@800(X8) | CVaR5 | +8.66% | [+7.68%, +9.61%] | 3/3 |
| target_teacher@100 vs ph@800(X8) | CVaR1 | +13.85% | [+11.83%, +15.95%] | 3/3 |
| target_teacher@100 vs dh@800(X8) | CVaR50 | -1.73% | [-1.99%, -1.50%] | 0/3 |
| target_teacher@100 vs dh@800(X8) | CVaR5 | -3.84% | [-4.39%, -3.36%] | 0/3 |
| target_teacher@100 vs dh@800(X8) | CVaR1 | -5.58% | [-6.75%, -4.43%] | 0/3 |
| target_teacher@100 vs ph@100 | CVaR50 | +3.33% | [+2.92%, +3.70%] | 1/3 |
| target_teacher@100 vs ph@100 | CVaR5 | +5.59% | [+4.87%, +6.32%] | 1/3 |
| target_teacher@100 vs ph@100 | CVaR1 | +5.14% | [+3.62%, +6.66%] | 3/3 |
| target_teacher_res@0 vs ph@800(X8) | CVaR50 | +3.74% | [+3.38%, +4.06%] | 1/3 |
| target_teacher_res@0 vs ph@800(X8) | CVaR5 | +11.58% | [+10.64%, +12.49%] | 3/3 |
| target_teacher_res@0 vs ph@800(X8) | CVaR1 | +18.47% | [+16.63%, +20.38%] | 3/3 |
| target_teacher_res@0 vs dh@800(X8) | CVaR50 | -1.18% | [-1.38%, -0.98%] | 0/3 |
| target_teacher_res@0 vs dh@800(X8) | CVaR5 | -0.52% | [-0.92%, -0.13%] | 0/3 |
| target_teacher_res@0 vs dh@800(X8) | CVaR1 | +0.08% | [-0.68%, +0.88%] | 2/3 |
| target_teacher_res@0 vs ph@100 | CVaR50 | +3.85% | [+3.57%, +4.13%] | 1/3 |
| target_teacher_res@0 vs ph@100 | CVaR5 | +8.61% | [+8.05%, +9.26%] | 3/3 |
| target_teacher_res@0 vs ph@100 | CVaR1 | +10.23% | [+9.02%, +11.41%] | 3/3 |
| target_teacher_res@100 vs ph@800(X8) | CVaR50 | +2.75% | [+2.38%, +3.14%] | 1/3 |
| target_teacher_res@100 vs ph@800(X8) | CVaR5 | +7.94% | [+7.02%, +8.93%] | 2/3 |
| target_teacher_res@100 vs ph@800(X8) | CVaR1 | +13.90% | [+12.00%, +16.04%] | 3/3 |
| target_teacher_res@100 vs dh@800(X8) | CVaR50 | -2.22% | [-2.44%, -1.98%] | 0/3 |
| target_teacher_res@100 vs dh@800(X8) | CVaR5 | -4.66% | [-5.20%, -4.13%] | 0/3 |
| target_teacher_res@100 vs dh@800(X8) | CVaR1 | -5.53% | [-6.63%, -4.39%] | 0/3 |
| target_teacher_res@100 vs ph@100 | CVaR50 | +2.87% | [+2.51%, +3.22%] | 1/3 |
| target_teacher_res@100 vs ph@100 | CVaR5 | +4.84% | [+4.16%, +5.60%] | 1/3 |
| target_teacher_res@100 vs ph@100 | CVaR1 | +5.19% | [+3.80%, +6.78%] | 2/3 |
| target_teacher_res_belief@100 vs ph@800(X8) | CVaR50 | +2.33% | [+1.93%, +2.69%] | 1/3 |
| target_teacher_res_belief@100 vs ph@800(X8) | CVaR5 | +6.93% | [+5.99%, +7.87%] | 2/3 |
| target_teacher_res_belief@100 vs ph@800(X8) | CVaR1 | +11.30% | [+9.52%, +13.38%] | 3/3 |
| target_teacher_res_belief@100 vs dh@800(X8) | CVaR50 | -2.66% | [-2.94%, -2.40%] | 0/3 |
| target_teacher_res_belief@100 vs dh@800(X8) | CVaR5 | -5.81% | [-6.49%, -5.14%] | 0/3 |
| target_teacher_res_belief@100 vs dh@800(X8) | CVaR1 | -8.71% | [-10.43%, -7.15%] | 0/3 |
| target_teacher_res_belief@100 vs ph@100 | CVaR50 | +2.44% | [+2.07%, +2.80%] | 1/3 |
| target_teacher_res_belief@100 vs ph@100 | CVaR5 | +3.80% | [+3.10%, +4.56%] | 1/3 |
| target_teacher_res_belief@100 vs ph@100 | CVaR1 | +2.33% | [+0.77%, +3.91%] | 1/3 |
| trade_teacher_res@100 vs ph@800(X8) | CVaR50 | +1.96% | [+1.59%, +2.30%] | 1/3 |
| trade_teacher_res@100 vs ph@800(X8) | CVaR5 | +2.47% | [+1.61%, +3.41%] | 1/3 |
| trade_teacher_res@100 vs ph@800(X8) | CVaR1 | +3.98% | [+2.28%, +5.80%] | 1/3 |
| trade_teacher_res@100 vs dh@800(X8) | CVaR50 | -3.05% | [-3.39%, -2.66%] | 0/3 |
| trade_teacher_res@100 vs dh@800(X8) | CVaR5 | -10.88% | [-11.95%, -9.80%] | 0/3 |
| trade_teacher_res@100 vs dh@800(X8) | CVaR1 | -17.68% | [-20.18%, -15.16%] | 0/3 |
| trade_teacher_res@100 vs ph@100 | CVaR50 | +2.08% | [+1.66%, +2.48%] | 1/3 |
| trade_teacher_res@100 vs ph@100 | CVaR5 | -0.81% | [-1.71%, +0.23%] | 1/3 |
| trade_teacher_res@100 vs ph@100 | CVaR1 | -5.73% | [-7.56%, -3.59%] | 1/3 |
