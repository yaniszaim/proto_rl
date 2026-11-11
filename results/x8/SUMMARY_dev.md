# X8 (dev): regime-aware ProtoHedge on the original code

Test worlds: seeds 41-45; CVaR of the per-path gains (higher = less risk); utility = the gym's CVaR50 utility (the paper's metric).

| World | Agent | Seeds | Utility | CVaR50 | CVaR5 | CVaR1 | Mean | Failures (>3% behind DH) |
|---|---|---|---|---|---|---|---|---|
| SV | dh | 3 | -0.08955 | -0.08955 | -0.16145 | -0.20368 | -0.05850 | 0/3 |
| SV | dh_belief | 3 | -0.08940 | -0.08938 | -0.16189 | -0.20525 | -0.05852 | 0/3 |
| SV | ph | 3 | -0.09417 | -0.09412 | -0.18355 | -0.24963 | -0.05931 | 1/3 (seeds [1]) |
| SV | ph_belief | 3 | -0.09155 | -0.09153 | -0.17485 | -0.24254 | -0.05901 | 1/3 (seeds [1]) |
| SV | regime_avg | 3 | -0.09105 | -0.09101 | -0.17899 | -0.25273 | -0.05859 | 1/3 (seeds [2]) |
| SV | regime_stakes | 3 | -0.09195 | -0.09193 | -0.17387 | -0.22875 | -0.05918 | 1/3 (seeds [1]) |

| World | Comparison | Metric | Change (+ = less risk) | 95%, paths | 95%, seeds and paths | Seeds better |
|---|---|---|---|---|---|---|
| SV | regime_stakes vs ph | CVaR50 | +2.33% | [+2.06%, +2.62%] | [-0.88%, +7.07%] | 2/3 |
| SV | regime_stakes vs ph | CVaR5 | +5.28% | [+4.64%, +5.94%] | [+1.69%, +10.24%] | 3/3 |
| SV | regime_stakes vs ph | CVaR1 | +8.36% | [+6.93%, +9.86%] | [+4.43%, +13.09%] | 3/3 |
| SV | regime_avg vs ph | CVaR50 | +3.31% | [+2.96%, +3.64%] | [-3.21%, +12.66%] | 1/3 |
| SV | regime_avg vs ph | CVaR5 | +2.49% | [+1.48%, +3.45%] | [-8.75%, +13.42%] | 2/3 |
| SV | regime_avg vs ph | CVaR1 | -1.24% | [-3.80%, +1.14%] | [-25.32%, +13.94%] | 2/3 |
| SV | regime_stakes vs regime_avg | CVaR50 | -1.01% | [-1.28%, -0.72%] | [-6.37%, +2.20%] | 2/3 |
| SV | regime_stakes vs regime_avg | CVaR5 | +2.86% | [+1.99%, +3.76%] | [-3.54%, +9.75%] | 2/3 |
| SV | regime_stakes vs regime_avg | CVaR1 | +9.49% | [+7.52%, +11.57%] | [-1.73%, +24.41%] | 2/3 |
| SV | ph_belief vs ph | CVaR50 | +2.75% | [+2.43%, +3.07%] | [-1.14%, +9.04%] | 1/3 |
| SV | ph_belief vs ph | CVaR5 | +4.74% | [+3.84%, +5.64%] | [-7.86%, +16.04%] | 2/3 |
| SV | ph_belief vs ph | CVaR1 | +2.84% | [+0.66%, +5.07%] | [-25.29%, +21.62%] | 2/3 |
| SV | regime_stakes vs ph_belief | CVaR50 | -0.43% | [-0.68%, -0.18%] | [-2.12%, +0.93%] | 1/3 |
| SV | regime_stakes vs ph_belief | CVaR5 | +0.56% | [-0.23%, +1.40%] | [-6.83%, +9.67%] | 1/3 |
| SV | regime_stakes vs ph_belief | CVaR1 | +5.69% | [+3.62%, +7.80%] | [-10.88%, +24.35%] | 1/3 |
| SV | ph vs dh | CVaR50 | -5.11% | [-5.51%, -4.70%] | [-15.47%, +0.35%] | 2/3 |
| SV | ph vs dh | CVaR5 | -13.69% | [-14.97%, -12.49%] | [-26.21%, -6.30%] | 0/3 |
| SV | ph vs dh | CVaR1 | -22.56% | [-25.77%, -19.58%] | [-37.00%, -12.97%] | 0/3 |
| SV | regime_stakes vs dh | CVaR50 | -2.66% | [-2.94%, -2.36%] | [-7.28%, +0.27%] | 1/3 |
| SV | regime_stakes vs dh | CVaR5 | -7.69% | [-8.54%, -6.87%] | [-13.14%, -3.57%] | 0/3 |
| SV | regime_stakes vs dh | CVaR1 | -12.31% | [-14.31%, -10.57%] | [-18.62%, -6.83%] | 0/3 |
| SV | ph_belief vs dh | CVaR50 | -2.21% | [-2.50%, -1.94%] | [-5.04%, -0.57%] | 0/3 |
| SV | ph_belief vs dh | CVaR5 | -8.30% | [-9.46%, -7.23%] | [-14.61%, -3.80%] | 0/3 |
| SV | ph_belief vs dh | CVaR1 | -19.08% | [-22.40%, -16.08%] | [-40.93%, -6.33%] | 0/3 |
| SV | dh_belief vs dh | CVaR50 | +0.18% | [+0.10%, +0.26%] | [+0.03%, +0.37%] | 3/3 |
| SV | dh_belief vs dh | CVaR5 | -0.27% | [-0.46%, -0.08%] | [-0.81%, +0.14%] | 1/3 |
| SV | dh_belief vs dh | CVaR1 | -0.77% | [-1.21%, -0.31%] | [-2.10%, +0.12%] | 1/3 |

Per seed (test CVaR50 / CVaR5):

| World | Seed | dh | dh_belief | ph | ph_belief | regime_avg | regime_stakes |
|---|---|---|---|---|---|---|---|
| SV | 0 | -0.08965 / -0.1616 | -0.08952 / -0.1617 | -0.08939 / -0.1745 | -0.09023 / -0.1674 | -0.09032 / -0.1902 | -0.08938 / -0.1714 |
| SV | 1 | -0.08950 / -0.1619 | -0.08948 / -0.1617 | -0.10351 / -0.2052 | -0.09406 / -0.1716 | -0.09029 / -0.1771 | -0.09611 / -0.1837 |
| SV | 2 | -0.08950 / -0.1609 | -0.08915 / -0.1623 | -0.08947 / -0.1710 | -0.09031 / -0.1855 | -0.09242 / -0.1697 | -0.09031 / -0.1665 |
