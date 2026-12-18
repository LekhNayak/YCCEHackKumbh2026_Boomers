# Live ensemble comparison

Completed 72 configuration and split combinations across the listed datasets.
Each row averages paired ten-round PDS curves. Random uses five matched seeds per mixture.
The gap compares each mixture with its own Random mean. The change in gap subtracts the dynamic gap.
Fresh and previously inspected splits are separate. Larger PDS and smaller MAE are better.

## K562 / fresh

| Ensemble | Splits | PDS ALC-AUC | vs dynamic | Random | Gap | Gap change | Wins vs Random | MAE ALC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamic | 5 | 0.604956 | +0.000000 | 0.605950 | -0.000994 | +0.000000 | 3/5 | 0.113919 |
| capped | 5 | 0.602443 | -0.002513 | 0.601570 | +0.000873 | +0.001867 | 3/5 | 0.111079 |
| dataset_average | 5 | 0.601590 | -0.003366 | 0.600057 | +0.001533 | +0.002527 | 3/5 | 0.110856 |
| conservative | 5 | 0.596256 | -0.008700 | 0.594275 | +0.001981 | +0.002975 | 3/5 | 0.110792 |
| stage1_ratio | 5 | 0.596256 | -0.008700 | 0.594275 | +0.001981 | +0.002975 | 3/5 | 0.110792 |
| kernel_only | 5 | 0.591431 | -0.013524 | 0.587248 | +0.004184 | +0.005177 | 4/5 | 0.112037 |

## K562 / historical

| Ensemble | Splits | PDS ALC-AUC | vs dynamic | Random | Gap | Gap change | Wins vs Random | MAE ALC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dataset_average | 7 | 0.600948 | +0.003482 | 0.598015 | +0.002932 | +0.002223 | 5/7 | 0.112017 |
| dynamic | 7 | 0.597466 | +0.000000 | 0.596757 | +0.000709 | +0.000000 | 6/7 | 0.113544 |
| capped | 7 | 0.596212 | -0.001253 | 0.593924 | +0.002288 | +0.001579 | 6/7 | 0.112059 |
| conservative | 7 | 0.594532 | -0.002934 | 0.591929 | +0.002603 | +0.001894 | 6/7 | 0.111928 |
| stage1_ratio | 7 | 0.594532 | -0.002934 | 0.591929 | +0.002603 | +0.001894 | 6/7 | 0.111928 |
| kernel_only | 7 | 0.587452 | -0.010014 | 0.584851 | +0.002600 | +0.001891 | 5/7 | 0.113186 |

## K562 / all

| Ensemble | Splits | PDS ALC-AUC | vs dynamic | Random | Gap | Gap change | Wins vs Random | MAE ALC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dataset_average | 12 | 0.601215 | +0.000629 | 0.598866 | +0.002349 | +0.002350 | 8/12 | 0.111533 |
| dynamic | 12 | 0.600587 | +0.000000 | 0.600587 | -0.000001 | +0.000000 | 9/12 | 0.113700 |
| capped | 12 | 0.598808 | -0.001778 | 0.597110 | +0.001698 | +0.001699 | 9/12 | 0.111650 |
| conservative | 12 | 0.595250 | -0.005336 | 0.592907 | +0.002344 | +0.002344 | 9/12 | 0.111454 |
| stage1_ratio | 12 | 0.595250 | -0.005336 | 0.592907 | +0.002344 | +0.002344 | 9/12 | 0.111454 |
| kernel_only | 12 | 0.589110 | -0.011477 | 0.585850 | +0.003260 | +0.003261 | 9/12 | 0.112707 |
