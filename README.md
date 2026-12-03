# Cut retention: does change of direction transfer from the Combine to Sunday?

Entry for the **NFL Big Data Bowl 2027** (theme: Combine to NFL performance).

One measurement — **cut retention**, the fraction of approach speed a player keeps at the bottom
of a directional break — is computed identically with 10 Hz optical tracking in three places:

| Environment | Players | Traces | Median cut retention |
|---|---|---|---|
| 3-cone drill | 159 | 202 | 0.216 |
| Short shuttle | 169 | 220 | 0.105 |
| In-game, 2023–25 | 383 | 60,737 | 0.504 |

## Result

* **Top speed is a trait.** 40-yard-dash top speed correlates with in-game top speed at
  **r = 0.84** (95% CI 0.81–0.87, n = 407). The 10-yard split predicts pass-rush get-off at
  **r = 0.65** (n = 93).
* **Change of direction is not.** Combine cut retention correlates with in-game cut retention at
  **r = 0.11** (CI −0.05–0.27, n = 161), and the 3-cone and short shuttle — two drills that both
  claim to measure cutting — agree with each other at **r = −0.05** (n = 120).

The agility drills describe how a player handled a specific drill geometry on a specific day.
Speed transfers; cutting has to be measured in the environment that matters.

## Files

| File | What it does |
|---|---|
| `notebook.ipynb` | The full pipeline: cut detection, combine features, in-game features, statistics, bootstrap CIs |
| `cut_features_combine.py` | Cut detector applied to `combine_tracking.csv` (3-cone, short shuttle, 40) |
| `cut_features_game.py` | Same detector applied to `game_tracking_{2023,2024,2025}.csv` |
| `results.json` | Every correlation in the study, with bootstrap intervals and sample sizes |
| `figures/` | Figure 1 (transfer), Figure 2 (forest), Figure 3 (drill geometry) |

## Reproducing

Kaggle notebook (public, runs against the competition data):
<https://www.kaggle.com/code/santhoshbalasa/nfl-combine-cut-retention>

Locally, with the competition CSVs in one directory:

```bash
python cut_features_combine.py     # -> feat_cod.parquet, feat_dash.parquet
python cut_features_game.py 2023   # repeat for 2024, 2025
```

The cut detector is the same function in every environment:

```python
CUT_THRESH_DEG = 8.0   # smoothed heading change per 0.1 s frame
MIN_APPROACH   = 2.0   # yd/s

dds = convolve(abs(wrap(diff(dir))), ones(3)/3, mode="same")   # heading change, smoothed
# break = local max of dds above CUT_THRESH_DEG
# retention = min(speed[next 0.9 s]) / max(speed[previous 0.5 s])
```

## Data

Competition data is **not** redistributed here (CC BY-NC 4.0, competition rules). Download it from
the competition page; the notebook reads it from `/kaggle/input/nfl-big-data-bowl-2027`.

## Notes and limits

Cut retention conflates technique, strength and body position, and 10 Hz bounds how precisely the
bottom of a cut can be located. Game samples are uneven (20 to 275 graded plays per player), all
correlations are Spearman with 4,000-resample bootstrap intervals and no multiplicity correction.
The sample is drafted and UDFA prospects from 2023–25 classes who appeared in games, so it is
conditioned on survival.
