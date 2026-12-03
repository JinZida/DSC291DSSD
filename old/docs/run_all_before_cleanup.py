"""Run the experiments in order. Each one reads the results of the ones before it.

    python run_all.py            all of them (some hours on a laptop)
    python run_all.py 04 07      only these

11_finetune.py is not in this list: it needs a GPU (python experiments/11_finetune.py).
"""
import os
import subprocess
import sys

ORDER = ["01_data", "02_folds", "03_old_scores", "04_ladder", "07_foundation_models", "06_targets", "08_why",
         "05_steps", "09_use", "05b_distance", "07b_extra_inputs", "05c_new_year"]

wanted = sys.argv[1:]
for name in ORDER:
    if wanted and name.split("_")[0] not in wanted:
        continue
    print("running", name, flush=True)
    subprocess.run([sys.executable, "-B", f"experiments/{name}.py"], env={**os.environ, "PYTHONPATH": "."}, check=True)
