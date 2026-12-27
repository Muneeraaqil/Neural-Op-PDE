# Measured results

These files are the recorded outputs of this repository's code. Percentages in the project README are rounded from `full/scores.csv`. Errors in the CSV files are fractions.

## Full run

- Command sequence: `python train.py`, `python evaluate.py`, `python sweep.py`, `python verify.py`
- Environment: `full/environment.txt`
- 45 neural fits plus identity and linear controls for each equation (`full/fits.csv`)
- 900 score rows, 1,080 paired neural contrasts, 75 latency rows, 702 sweep rows

Headline FNO-24 means on 64 rough fields at 256 points, averaged over seeds 11, 23, 37, 41 and 59:

| Equation | Stride | Filtered | Native |
|:--|--:|--:|--:|
| Heat | 0.1332010004 | 0.0629845192 | 0.1131070131 |
| Advection | 0.5162547702 | 0.4340209881 | 0.4350413740 |
| Burgers | 0.1168264114 | 0.0863077261 | 0.1523524597 |

The linear heat control on the same rough native inputs is 0.0022093328.

## Quick run

- Command sequence: `python train.py --quick`, `python evaluate.py --quick`, `python sweep.py --quick`, `python verify.py --quick`
- One seed, two epochs, 16 test fields
- Useful as a pipeline check. The two-epoch neural fits do not reach the full-run errors.
- Linear heat on rough native inputs: 0.0020735081
