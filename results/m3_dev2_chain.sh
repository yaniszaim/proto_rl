#!/bin/bash
cd /Users/yaniszaim/ProtoRL
python scripts/run_m3_label_free.py --seeds 0 1 2 --rules-only --out results/m3_dev_rescore --workers 2
python scripts/run_m3_label_free.py --seeds 0 1 2 --rules-only --out results/m3_x3_rescore --workers 2
python scripts/run_m3_label_free.py --seeds 0 1 2 --train-world hard --out results/m3_dev_hard --workers 3
