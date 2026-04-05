# League translation QA – sanity check

## Where the crash happened (when run in this environment)

| Command | Last STEP / last line printed before exit 139 |
|--------|------------------------------------------------|
| `python src/debug_env_numpy_pandas.py` | **STEP 1** (`"importing numpy..."`) – crash during `import numpy`. |
| `python src/qa_league_translation_v0.py` | **Before STEP 0** – version block printed (Python, Platform); crash during numpy import or very early numpy use (faulthandler showed `numpy.linalg.linalg.inv` / `numpy.polynomial.polyfit`). |
| `python src/qa_league_translation_v0.py --safe` | Same as above – crash before STEP 0. |

So in this environment the segfault happens on numpy import or early numpy usage; QA never reaches STEP 0 (project imports) or the data-loading steps.

---

## What was added for sanity checks

1. **League-pair factor table**
   - Sorted by **n transitions (desc)**.
   - **n_unique_players** per league-pair (not just transition count).
   - **Shrinkage toward 1.0** when n is small: `factor_shrunk = factor_raw * min(1, n_pairs/25) + 1.0 * (1 - min(1, n_pairs/25))`. Displayed factors are the shrunk ones; the translation layer uses `factor_shrunk` when present.

2. **Stability table**
   - Unchanged: factors (and n_pairs) at min_minutes = 300, 450, 600, 900.

3. **Spot checks**
   - Unchanged: top 10 by translated goals/90 into PL, random 10, with name, age, minutes, source league, source per90, translated per90.

---

## Paste your QA output here (after fixing the environment)

Once QA runs successfully on your machine, run:

```bash
python src/qa_league_translation_v0.py --safe
# or
python src/qa_league_translation_v0.py
```

Then paste below (or in chat):

### 1. League-pair factor table (sorted by n transitions desc)

```
(paste here)
```

### 2. Top 10 by translated goals/90 into Premier League

```
(paste here)
```

### 3. Random 10 sample

```
(paste here)
```

### 4. Stability table (factors and n_pairs by threshold 300 / 450 / 600 / 900)

```
(paste here)
```

---

## Quick verification checklist

- [ ] Factor table: league pairs sorted by n_transitions descending.
- [ ] Each pair shows n_transitions and n_unique_players.
- [ ] Factors labeled as shrunk when n is small; magnitudes/directions plausible (e.g. &lt; 2.0).
- [ ] Top 10 / random 10: source and translated per90 look consistent with factors.
- [ ] Stability: factors don’t swing wildly across 300/450/600/900.
- [ ] Warnings: small n (&lt; 15) and any absurd values clearly flagged.
