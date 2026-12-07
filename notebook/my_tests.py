"""My own tests of the RQ3 and RQ4 code. One cell = one question to the code.

Rule: write down what you expect BEFORE you run a cell. A wrong guess is where the understanding is.

Run one cell at a time (VS Code: "Run Cell" above each  # %%  line), or the whole file from the repository folder:
    python notebook/my_tests.py
The set-up takes two small data sets (Malawi 2023 and Zimbabwe Lacuna, about 1,900 open fields), so a test
takes seconds. Print counts, ranks and predictions. Do not print single yields.
"""
# %% set-up (about 10 seconds)
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if ROOT.name == "notebook":
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, "src")
from cropyield import data, models, scores, splits


def load(name, path):
    """Load a script as a module (its file name starts with a number)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


piece31 = load("piece31", "scripts/3_rq3_travel/31_targets.py")        # the three targets, the eight heads
piece41 = load("piece41", "scripts/4_rq4_use/41_visit_lists.py")      # the rules of the visit lists

fields = data.load_fields()                                            # the open fields (folds 1 to 4)
df = fields[fields.data_set.isin(["malawi_2023", "zimbabwe_lacuna"])].reset_index(drop=True)
y = df.yield_t_ha.to_numpy()
cell = df.cell.to_numpy()                                              # village + year + season
inputs, centred = piece31.picture_inputs(df)                           # A1, M, GL and the other five inputs: as they are, and centred in the cells
train, test = splits.country_split(df, "MWI")                          # hold out Malawi; train on Zimbabwe
print(f"{len(df):,} fields; {len(train):,} train; {len(test):,} test")

# %% example: the score "rank inside villages" does not see the level of a village
# Expect: the same number twice. The second prediction adds another constant to each village-season.
p = piece31.fit_all(df, y, inputs, centred, {}, train, test)[0]["GL"]  # {} = no controls; [0] = the predictions
shift = pd.factorize(cell[test])[0] * 10.0                             # 0, 10, 20, ... tonnes, one value per village-season
print("rank inside, GL:                        ", round(scores.rank_inside(y[test], p, cell[test]), 4))
print("rank inside, GL + a constant per village:", round(scores.rank_inside(y[test], p + shift, cell[test]), 4))

# %% test 1 (script 31, make_targets and fit_all): in how many ways does the fit of GLc differ from the fit of GL?
# Hint: targets = piece31.make_targets(df, y, train); look at targets[""] and targets["c"] (rows, target).

# %% test 2 (make_targets): what is the mean of target "c" inside each training village-season?
# And: how many training fields get no "c" target, and why?

# %% test 3 (centre_in_cells): what does a field get that is alone in its village-season?

# %% test 4 (the probe): set every yield outside `train` to 99. Which predictions of fit_all move?

# %% test 5 (the level): a head on tonnes, trained in Zimbabwe, predicts Malawi.
# Compare the mean prediction with the mean yield of the test fields. What does R2 do, and what does the rank do?

# %% test 6 (RQ4, piece 41): piece41.number_of(0.2, 7) = ?   And for a list in random order:
# what share of the weakest fifth does piece41.recall find?
