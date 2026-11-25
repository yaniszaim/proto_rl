#!/bin/bash
# Starts baseline development step 2 (VariBAD-style) once step 1 (recurrent TD3) has finished.
cd /Users/yaniszaim/ProtoRL
while pgrep -f "run_baselines_cheetah.py --world easy hard --variant u1 u2" > /dev/null; do sleep 120; done
exec nice -n 15 python scripts/run_baselines_cheetah.py --agent varibad --world easy hard --variant w16 w16u2 --seeds 0 --out results/bl_dev --workers 2
