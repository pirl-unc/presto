# G1 and G3 on Hitlist v16

Collected 2026-12-28T21:52:23.828163+00:00. Internal validation only. TEST and blind cohorts remain sealed.

| Arm | Last logged step | Saved validation | Median wall s/update | Sampled peak GiB |
|---|---:|---:|---:|---:|
| G1 | 3000 | 3000 | 4.630 | 44.6 |
| G3 | 1100 | 1000 | 5.250 | 38.3 |

Timing uses [optimizer log timestamps](timing.json) after step 25. Intervals crossing validation are excluded. End-to-end runtime also includes setup and evaluation.

G1 with 0 scheduled hard negatives per positive had median sampled times of 3.89 s on ordinary steps (n=36) and 5.02 s on auxiliary steps (n=11).

G1 with 1 scheduled hard negatives per positive had median sampled times of 3.81 s on ordinary steps (n=35) and 6.03 s on auxiliary steps (n=12).

G1 with 2 scheduled hard negatives per positive had median sampled times of 3.60 s on ordinary steps (n=19) and 5.95 s on auxiliary steps (n=6).

G3 with 0 scheduled hard negatives per positive had median sampled times of 4.50 s on ordinary steps (n=34) and 6.12 s on auxiliary steps (n=11).

## Matched validation

| Arm | Step | IC50 I ρ | IC50 II ρ | PPV 1:99 I | PPV 1:99 II |
|---|---:|---:|---:|---:|---:|
| G1 | 500 | 0.5262 | 0.4639 | 0.3745 | 0.2167 |
| G3 | 500 | 0.4021 | 0.4037 | 0.2651 | 0.1750 |
| G1 | 1000 | 0.5679 | 0.5002 | 0.4743 | 0.3000 |
| G3 | 1000 | 0.5261 | 0.4477 | 0.4018 | 0.1917 |
| G1 | 1500 | 0.5669 | 0.5260 | 0.4668 | 0.3000 |
| G1 | 2000 | 0.5908 | 0.5162 | 0.4809 | 0.3583 |
| G1 | 2500 | 0.5673 | 0.5472 | 0.5009 | 0.3667 |
| G1 | 3000 | 0.5600 | 0.5502 | 0.4859 | 0.3833 |

See the [full trajectory](trajectory.csv) for other endpoints. Compare only equal step counts.
