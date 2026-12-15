
#### leveau / onsets (N = 17 of 17 files)

| system | F | P | R |
|---|---|---|---|
| psym_live | 0.762 [0.658, 0.847]; Δ +0.108 [+0.050, +0.178], p=0.0027, better/worse on 14/2 files | 0.748 [0.625, 0.849]; Δ +0.087 [+0.026, +0.147], p=0.0072, better/worse on 14/2 files | 0.826 [0.770, 0.878]; Δ +0.107 [+0.024, +0.200], p=0.023, better/worse on 12/3 files |
| librosa | 0.654 [0.558, 0.738] | 0.660 [0.547, 0.762] | 0.719 [0.638, 0.795] |

#### gtzan / beats (N = 998 of 999 files)

| system | F | CMLt | AMLt |
|---|---|---|---|
| psym_live | 0.624 [0.607, 0.641]; Δ -0.136 [-0.153, -0.118], p=8.8e-53, better/worse on 276/673 files | 0.439 [0.416, 0.463]; Δ -0.176 [-0.201, -0.151], p=8.8e-35, better/worse on 322/525 files | 0.571 [0.551, 0.591]; Δ -0.233 [-0.253, -0.212], p=8.2e-82, better/worse on 232/701 files |
| psym_offline | 0.697 [0.676, 0.717]; Δ -0.063 [-0.083, -0.043], p=0.0049, better/worse on 486/387 files | 0.548 [0.520, 0.578]; Δ -0.067 [-0.095, -0.040], p=0.27, better/worse on 390/275 files | 0.755 [0.732, 0.777]; Δ -0.050 [-0.071, -0.029], p=0.29, better/worse on 502/307 files |
| librosa | 0.760 [0.743, 0.776] | 0.616 [0.588, 0.642] | 0.804 [0.787, 0.822] |

#### gtzan / tempo (N = 998 of 999 files)

| system | Acc1 | Acc2 |
|---|---|---|
| psym_live | 0.589 [0.558, 0.619]; Δ -0.095 [-0.125, -0.066], p=6.1e-10, better/worse on 71/166 files | 0.777 [0.749, 0.802]; Δ -0.100 [-0.126, -0.075], p=4.8e-14, better/worse on 41/141 files |
| psym_offline | 0.616 [0.586, 0.646]; Δ -0.068 [-0.095, -0.041], p=1.7e-06, better/worse on 66/134 files | 0.798 [0.773, 0.823]; Δ -0.079 [-0.103, -0.055], p=2.6e-10, better/worse on 40/119 files |
| librosa | 0.684 [0.654, 0.713] | 0.877 [0.857, 0.897] |

#### ballroom / beats (N = 698 of 698 files)

| system | F | CMLt | AMLt |
|---|---|---|---|
| psym_live | 0.635 [0.617, 0.653]; Δ -0.085 [-0.107, -0.063], p=1.6e-14, better/worse on 260/435 files | 0.411 [0.384, 0.437]; Δ -0.133 [-0.166, -0.100], p=3.7e-13, better/worse on 280/361 files | 0.565 [0.543, 0.587]; Δ -0.215 [-0.239, -0.192], p=3e-52, better/worse on 186/505 files |
| psym_offline | 0.724 [0.702, 0.744]; Δ +0.004 [-0.021, +0.028], p=1.8e-05, better/worse on 449/228 files | 0.500 [0.464, 0.536]; Δ -0.044 [-0.079, -0.009], p=0.31, better/worse on 317/206 files | 0.761 [0.734, 0.787]; Δ -0.019 [-0.048, +0.010], p=4.4e-06, better/worse on 443/226 files |
| librosa | 0.720 [0.699, 0.741] | 0.544 [0.512, 0.576] | 0.780 [0.760, 0.799] |

#### ballroom / tempo (N = 698 of 698 files)

| system | Acc1 | Acc2 |
|---|---|---|
| psym_live | 0.553 [0.517, 0.590]; Δ -0.106 [-0.143, -0.069], p=9.7e-08, better/worse on 59/133 files | 0.805 [0.775, 0.834]; Δ -0.102 [-0.132, -0.072], p=8e-11, better/worse on 26/97 files |
| psym_offline | 0.556 [0.519, 0.592]; Δ -0.103 [-0.139, -0.066], p=4.8e-08, better/worse on 51/123 files | 0.867 [0.841, 0.891]; Δ -0.040 [-0.070, -0.011], p=0.0084, better/worse on 39/67 files |
| librosa | 0.659 [0.623, 0.693] | 0.907 [0.885, 0.928] |

#### giantsteps_key / key (N = 476 of 600 files)

| system | weighted | correct |
|---|---|---|
| psym_live_majority | 0.436 [0.399, 0.474]; Δ -0.185 [-0.234, -0.136], p=2.5e-11, better/worse on 81/206 files | 0.294 [0.254, 0.334]; Δ -0.216 [-0.271, -0.160], p=2.2e-13, better/worse on 47/150 files |
| psym_live_last | 0.383 [0.346, 0.420]; Δ -0.238 [-0.288, -0.188], p=1.5e-17, better/worse on 81/224 files | 0.248 [0.210, 0.288]; Δ -0.263 [-0.315, -0.208], p=1.7e-18, better/worse on 39/164 files |
| librosa_chroma_kk | 0.621 [0.581, 0.660] | 0.511 [0.466, 0.555] |
