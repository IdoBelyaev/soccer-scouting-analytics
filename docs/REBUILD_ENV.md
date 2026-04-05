# Clean rebuild of Python env (fix NumPy/BLAS segfault)

The crash is **not** our QA logic — it segfaults during `import numpy` (exit 139). Faulthandler points into `numpy.linalg` / `numpy.polynomial`. This is an environment / binary wheel issue (NumPy/BLAS).

**Goal:** Get `python src/debug_env_numpy_pandas.py` to run successfully first. Once that passes, QA should run and you can collect the sanity-check outputs.

---

## One-liner: print platform/arch (run first to avoid wrong wheels)

```bash
python -c "import platform; print(platform.platform(), platform.machine())"
```

Example: `macOS-14.6-arm64-arm-64bit arm64` — use this to confirm you're not pulling x86 wheels on ARM (or vice versa).

---

## Option A (recommended): Fresh conda env

Most stable for NumPy/BLAS on macOS and Linux.

```bash
conda create -n scouting python=3.11 -y
conda activate scouting
conda install -y numpy pandas pyarrow scipy
python src/debug_env_numpy_pandas.py
python src/qa_league_translation_v0.py
```

If you need streamlit and other deps for the app:

```bash
conda activate scouting
pip install streamlit scikit-learn
```

---

## Option B: Clean pip + venv rebuild (delete .venv, recreate, pinned numpy)

Use this if you're on pip + venv and hit the numpy segfault.

```bash
# 1. Delete .venv and recreate
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Upgrade pip / setuptools / wheel
python -m pip install -U pip setuptools wheel

# 3. Install pinned numpy first, then the rest (no cache)
pip install --no-cache-dir "numpy==2.0.2"
pip install --no-cache-dir pandas scipy scikit-learn pyarrow

# 4. Verify numpy/pandas import
python -c "import numpy, pandas; print('OK')"

# 5. Install project requirements and run QA
pip install --no-cache-dir -r requirements.txt
python src/debug_env_numpy_pandas.py
python src/qa_league_translation_v0.py
```

**If it still crashes** after step 4, try forcing binary-only numpy:

```bash
pip uninstall -y numpy
pip install --no-cache-dir --only-binary=:all: numpy
python -c "import numpy, pandas; print('OK')"
```

---

## After debug passes

1. Run QA (with or without `--safe`):  
   `python src/qa_league_translation_v0.py`
2. Paste the league-pair factor table, top 10, random 10, and stability table into `docs/SANITY_CHECK_LEAGUE_TRANSLATION.md` or into chat.
