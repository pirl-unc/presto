# G1 and G3 on Hitlist v16

Collected 2026-12-29T01:09:14.193493+00:00. Internal validation only. TEST and blind cohorts remain sealed.

| Arm | Last logged step | Saved validation | Median wall s/update | Sampled peak GiB |
|---|---:|---:|---:|---:|
| G1 | 3000 | 3000 | 4.630 | 44.6 |
| G3 | 3000 | 3000 | 5.740 | 39.7 |

Timing uses [optimizer log timestamps](timing.json) after step 25. Intervals crossing validation are excluded. End-to-end runtime also includes setup and evaluation.

G1 with 0 scheduled hard negatives per positive had median sampled times of 3.89 s on ordinary steps (n=36) and 5.02 s on auxiliary steps (n=11).

G1 with 1 scheduled hard negatives per positive had median sampled times of 3.81 s on ordinary steps (n=35) and 6.03 s on auxiliary steps (n=12).

G1 with 2 scheduled hard negatives per positive had median sampled times of 3.60 s on ordinary steps (n=19) and 5.95 s on auxiliary steps (n=6).

G3 with 0 scheduled hard negatives per positive had median sampled times of 4.50 s on ordinary steps (n=36) and 6.12 s on auxiliary steps (n=11).

G3 with 1 scheduled hard negatives per positive had median sampled times of 4.69 s on ordinary steps (n=35) and 7.60 s on auxiliary steps (n=12).

G3 with 2 scheduled hard negatives per positive had median sampled times of 4.60 s on ordinary steps (n=19) and 7.78 s on auxiliary steps (n=6).

## Matched validation

| Arm | Step | IC50 I ρ | IC50 II ρ | PPV 1:99 I | PPV 1:99 II |
|---|---:|---:|---:|---:|---:|
| G1 | 500 | 0.5262 | 0.4639 | 0.3745 | 0.2167 |
| G3 | 500 | 0.4021 | 0.4037 | 0.2651 | 0.1750 |
| G1 | 1000 | 0.5679 | 0.5002 | 0.4743 | 0.3000 |
| G3 | 1000 | 0.5261 | 0.4477 | 0.4018 | 0.1917 |
| G1 | 1500 | 0.5669 | 0.5260 | 0.4668 | 0.3000 |
| G3 | 1500 | 0.6015 | 0.4951 | 0.4634 | 0.2250 |
| G1 | 2000 | 0.5908 | 0.5162 | 0.4809 | 0.3583 |
| G3 | 2000 | 0.5988 | 0.5203 | 0.4804 | 0.2833 |
| G1 | 2500 | 0.5673 | 0.5472 | 0.5009 | 0.3667 |
| G3 | 2500 | 0.6383 | 0.5455 | 0.4632 | 0.3250 |
| G1 | 3000 | 0.5600 | 0.5502 | 0.4859 | 0.3833 |
| G3 | 3000 | 0.6057 | 0.5699 | 0.4704 | 0.3250 |

See the [full trajectory](trajectory.csv) for other endpoints. Compare only equal step counts.

## Matched structural spans at step 1500

| Panel | Rows | Cores | G1 | G3 product | G3 joint | G1 minus joint, 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| I | 70 | 56 | 69 | 69 | 69 | 0.0% [-5.4%, 5.4%] |
| I overhangs | 1 | 1 | 1 | 1 | 1 | — |
| II | 32 | 17 | 32 | 30 | 30 | 11.8% [0.0%, 29.4%] |
| II without 4GBX | 31 | 16 | 31 | 30 | 30 | 6.2% [0.0%, 18.8%] |
| II N+5 | 1024 | 17 | 946 | 763 | 764 | 22.4% [10.9%, 35.1%] |
| II N+5 without 4GBX | 992 | 16 | 946 | 763 | 764 | 23.8% [12.0%, 36.9%] |
| II C+5 | 1024 | 17 | 957 | 869 | 871 | 4.6% [0.7%, 9.3%] |
| II C+5 without 4GBX | 992 | 16 | 957 | 869 | 871 | 4.9% [0.9%, 9.9%] |
| II either+5 | 2048 | 17 | 1903 | 1632 | 1635 | 13.5% [7.6%, 19.9%] |
| II either+5 without 4GBX | 1984 | 16 | 1903 | 1632 | 1635 | 14.4% [8.3%, 20.9%] |

Cells show exact span counts. Intervals weight cores equally across 4,000 paired resamples. Five-residue extensions measure retention under synthetic perturbations. [Full metrics](registers-01500.json) · [Paired predictions](registers-01500.jsonl.gz)

## Matched structural spans at step 3000

| Panel | Rows | Cores | G1 | G3 product | G3 joint | G1 minus joint, 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| I | 70 | 56 | 69 | 70 | 70 | -1.8% [-5.4%, 0.0%] |
| I overhangs | 1 | 1 | 1 | 1 | 1 | — |
| II | 32 | 17 | 32 | 31 | 31 | 5.9% [0.0%, 17.6%] |
| II without 4GBX | 31 | 16 | 31 | 31 | 31 | 0.0% [0.0%, 0.0%] |
| II N+5 | 1024 | 17 | 971 | 873 | 875 | 14.5% [4.6%, 26.7%] |
| II N+5 without 4GBX | 992 | 16 | 971 | 873 | 875 | 15.4% [4.8%, 27.9%] |
| II C+5 | 1024 | 17 | 960 | 931 | 931 | 2.0% [0.0%, 5.1%] |
| II C+5 without 4GBX | 992 | 16 | 960 | 931 | 931 | 2.1% [0.0%, 5.7%] |
| II either+5 | 2048 | 17 | 1931 | 1804 | 1806 | 8.2% [3.3%, 14.2%] |
| II either+5 without 4GBX | 1984 | 16 | 1931 | 1804 | 1806 | 8.8% [3.6%, 14.8%] |

Cells show exact span counts. Intervals weight cores equally across 4,000 paired resamples. Five-residue extensions measure retention under synthetic perturbations. [Full metrics](registers-03000.json) · [Paired predictions](registers-03000.jsonl.gz)
