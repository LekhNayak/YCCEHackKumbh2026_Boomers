# Live ensemble comparison

Completed 72 configuration and split combinations across the listed datasets.
Each row averages paired ten-round PDS curves. Random uses five matched seeds per mixture.
The gap compares each mixture with its own Random mean. The change in gap subtracts the dynamic gap.
Fresh and previously inspected splits are separate. Larger PDS and smaller MAE are better.

## RPE1 / fresh

| Ensemble | Splits | PDS ALC-AUC | vs dynamic | Random | Gap | Gap change | Wins vs Random | MAE ALC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| capped | 5 | 0.568988 | +0.000000 | 0.564119 | +0.004869 | +0.000000 | 5/5 | 0.158871 |
| dataset_average | 5 | 0.568988 | +0.000000 | 0.564119 | +0.004869 | +0.000000 | 5/5 | 0.158871 |
| dynamic | 5 | 0.568988 | +0.000000 | 0.564119 | +0.004869 | +0.000000 | 5/5 | 0.158871 |
| kernel_only | 5 | 0.568988 | +0.000000 | 0.564119 | +0.004869 | +0.000000 | 5/5 | 0.158871 |
| conservative | 5 | 0.567913 | -0.001075 | 0.563011 | +0.004902 | +0.000033 | 5/5 | 0.157697 |
| stage1_ratio | 5 | 0.564754 | -0.004235 | 0.560507 | +0.004247 | -0.000623 | 5/5 | 0.156734 |

## RPE1 / historical

| Ensemble | Splits | PDS ALC-AUC | vs dynamic | Random | Gap | Gap change | Wins vs Random | MAE ALC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamic | 7 | 0.568000 | +0.000000 | 0.565585 | +0.002415 | +0.000000 | 6/7 | 0.160603 |
| capped | 7 | 0.564990 | -0.003011 | 0.561478 | +0.003512 | +0.001097 | 6/7 | 0.159329 |
| dataset_average | 7 | 0.564990 | -0.003011 | 0.561478 | +0.003512 | +0.001097 | 6/7 | 0.159329 |
| kernel_only | 7 | 0.564990 | -0.003011 | 0.561478 | +0.003512 | +0.001097 | 6/7 | 0.159329 |
| conservative | 7 | 0.564495 | -0.003505 | 0.560380 | +0.004116 | +0.001700 | 7/7 | 0.158059 |
| stage1_ratio | 7 | 0.561822 | -0.006178 | 0.558293 | +0.003529 | +0.001113 | 6/7 | 0.157096 |

## RPE1 / all

| Ensemble | Splits | PDS ALC-AUC | vs dynamic | Random | Gap | Gap change | Wins vs Random | MAE ALC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamic | 12 | 0.568412 | +0.000000 | 0.564974 | +0.003438 | +0.000000 | 11/12 | 0.159881 |
| capped | 12 | 0.566656 | -0.001756 | 0.562578 | +0.004078 | +0.000640 | 11/12 | 0.159138 |
| dataset_average | 12 | 0.566656 | -0.001756 | 0.562578 | +0.004078 | +0.000640 | 11/12 | 0.159138 |
| kernel_only | 12 | 0.566656 | -0.001756 | 0.562578 | +0.004078 | +0.000640 | 11/12 | 0.159138 |
| conservative | 12 | 0.565919 | -0.002493 | 0.561476 | +0.004443 | +0.001005 | 12/12 | 0.157908 |
| stage1_ratio | 12 | 0.563043 | -0.005369 | 0.559216 | +0.003828 | +0.000390 | 11/12 | 0.156945 |
