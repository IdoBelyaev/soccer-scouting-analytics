"""
Minimal repro: numpy + pandas versions and basic ops.
If this crashes (e.g. exit 139), the issue is likely environment / numpy-pandas binaries.

Run: python src/debug_env_numpy_pandas.py
"""

import platform
import sys

print("STEP 0: Python", sys.version, flush=True)
print("STEP 0: platform", platform.platform(), "| machine", platform.machine(), flush=True)

print("STEP 1: importing numpy...", flush=True)
import numpy as np

print("STEP 2: importing pandas...", flush=True)
import pandas as pd

print("STEP 3: numpy version", np.__version__, flush=True)
print("STEP 4: pandas version", pd.__version__, flush=True)

print("STEP 5: small DataFrame...", flush=True)
df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "key": [1, 1, 2]})

print("STEP 6: groupby...", flush=True)
gb = df.groupby("key").sum()
print(gb, flush=True)

print("STEP 7: merge...", flush=True)
df2 = pd.DataFrame({"key": [1, 2], "c": [10, 20]})
merged = df.merge(df2, on="key")
print(merged, flush=True)

print("STEP 8: done. Environment OK for basic numpy/pandas.", flush=True)
