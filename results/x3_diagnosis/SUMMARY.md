# X3 diagnosis (exploratory): where the return is won or lost

Replay of X3's rules on its test tape, mean over seeds per 1000-step episode. Transition windows are the first 50 steps of an episode and the 50 steps after each regime switch.

| Agent | Phase | Steps | Return | Gap to oracle | Uncertain steps | Wrong-belief steps | Moving-wrong-way steps | Gait flips | Mean speed |
|---|---|---|---|---|---|---|---|---|---|
| avg | after_switch | 239 | -349 | -32 | 69.6 | 43.0 | 149.3 | 4.6 | 2.26 |
| avg | start | 44 | 99 | -28 | 8.8 | 2.0 | 4.5 | 2.0 | 2.74 |
| avg | steady | 717 | 3165 | -440 | 186.2 | 51.9 | 84.2 | 0.7 | 4.84 |
| avg | total | 1000 | 2915 | -500 | 264.5 | 96.9 | 238.0 | 7.3 | 4.13 |
| map | after_switch | 239 | -338 | -21 | 88.1 | 52.3 | 146.5 | 3.7 | 2.03 |
| map | start | 44 | 111 | -16 | 5.6 | 1.0 | 3.6 | 1.2 | 3.07 |
| map | steady | 717 | 2859 | -745 | 238.3 | 103.4 | 121.0 | 0.1 | 4.47 |
| map | total | 1000 | 2632 | -783 | 332.0 | 156.7 | 271.2 | 5.0 | 3.82 |
| oracle | after_switch | 239 | -317 | +0 | 32.2 | 16.6 | 143.6 | 5.5 | 2.69 |
| oracle | start | 44 | 127 | +0 | 5.1 | 1.0 | 2.2 | 0.0 | 3.40 |
| oracle | steady | 717 | 3605 | +0 | 124.1 | 15.1 | 63.9 | 0.0 | 5.52 |
| oracle | total | 1000 | 3415 | +0 | 161.4 | 32.7 | 209.7 | 5.5 | 4.75 |
| siw | after_switch | 239 | -349 | -32 | 58.1 | 39.5 | 150.5 | 5.5 | 2.35 |
| siw | start | 44 | 110 | -18 | 6.4 | 1.2 | 3.4 | 1.7 | 3.00 |
| siw | steady | 717 | 3319 | -285 | 147.4 | 39.8 | 89.9 | 1.9 | 5.08 |
| siw | total | 1000 | 3080 | -335 | 211.9 | 80.5 | 243.8 | 9.1 | 4.34 |

Steps per episode. Uncertain: the belief in the true regime is between 0.05 and 0.95. Wrong belief: below 0.5. Moving the wrong way: velocity against the true direction. Gait flips: the action changes from nearer one direction's gait to nearer the other's. The oracle acts on the true direction; its belief is the tracker's, computed on its own trajectory. SIW's velocity model is refitted here (torch seed = seed), so its return differs from X3's single fit; the other agents reproduce X3 exactly.
