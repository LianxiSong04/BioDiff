# T2. Seizure detection in real clinical EEG across held-out patients

Sources: runs/phase7/focal_chbmit_v2.json, runs/phase7/focal_siena_v2.json (corrected rerun); optional runs/phase7/focal_{chbmit,siena}_v3.json; first run runs/phase7/focal_{chbmit,siena}.json

## T2a. Corrected rerun (v2)

Corrected rerun. CHB-MIT: 23 patients, 19901 windows (4638 ictal), 18 channels, 5 patient folds, pretraining seeds [0, 1, 2, 3, 4, 5, 6, 7], probe seeds [0, 1, 2]; real exponent 1.142; Siena: 14 patients, 3413 windows (768 ictal), 19 channels, 5 patient folds, pretraining seeds [0, 1, 2, 3, 4, 5, 6, 7], probe seeds [0, 1, 2]; real exponent 1.306. AUROC is the per-patient AUROC averaged over patients; joint CI = bootstrap over patients and pretraining seeds together; patient-only CI = bootstrap over patients.

| Pretraining corpus | CHB-MIT AUROC [joint CI] | seed sd | Siena AUROC [joint CI] | seed sd | CHB-MIT bacc [joint CI] | Siena bacc [joint CI] |
|---|---|---|---|---|---|---|
| scratch (no pretraining) | 0.691 [0.642, 0.737] | 0.021 | 0.704 [0.643, 0.765] | 0.037 | 0.615 [0.584, 0.646] | 0.618 [0.586, 0.649] |
| pink 1/f sources through L | 0.704 [0.651, 0.753] | 0.021 | 0.773 [0.726, 0.819] | 0.018 | 0.626 [0.591, 0.659] | 0.666 [0.634, 0.702] |
| pink sources at the real exponent | 0.717 [0.671, 0.763] | 0.008 | 0.772 [0.718, 0.826] | 0.029 | 0.633 [0.599, 0.667] | 0.668 [0.634, 0.703] |
| simulator, background only (no patches) | 0.713 [0.665, 0.761] | 0.011 | 0.783 [0.743, 0.824] | 0.013 | 0.634 [0.601, 0.668] | 0.668 [0.637, 0.702] |
| simulator with its spike and seizure patches | 0.717 [0.664, 0.768] | 0.017 | 0.764 [0.707, 0.819] | 0.018 | 0.636 [0.598, 0.671] | 0.660 [0.628, 0.698] |
| 9 Hz regime prior from noise | 0.714 [0.666, 0.761] | 0.014 | 0.766 [0.713, 0.819] | 0.021 | 0.636 [0.601, 0.670] | 0.659 [0.625, 0.693] |
| 9 Hz regime prior, edit path on the simulator windows | 0.716 [0.670, 0.765] | 0.012 | 0.773 [0.725, 0.815] | 0.015 | 0.632 [0.599, 0.665] | 0.665 [0.636, 0.697] |
| alpha-tamed prior from noise | 0.718 [0.669, 0.765] | 0.015 | 0.777 [0.731, 0.823] | 0.015 | 0.634 [0.600, 0.667] | 0.667 [0.635, 0.704] |
| real interictal EEG of the training-fold patients | 0.763 [0.719, 0.806] | 0.009 | 0.798 [0.756, 0.838] | 0.014 | 0.659 [0.629, 0.689] | 0.675 [0.651, 0.700] |

Pre-registered contrasts:

| Contrast | CHB-MIT AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | CHB-MIT bacc diff [joint CI] | Siena AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | Siena bacc diff [joint CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| sim + patches minus pink@real | +0.000 [-0.025, +0.028] | [-0.021, +0.022] | 5/8 negative | 10/23 | +0.003 [-0.014, +0.020] | -0.008 [-0.033, +0.017] | [-0.020, +0.003] | 6/8 negative | 5/14 | -0.008 [-0.027, +0.013] |
| sim + patches minus sim, no patches | +0.004 [-0.021, +0.029] | [-0.016, +0.025] | 4/8 positive | 13/23 | +0.001 [-0.015, +0.018] | -0.019 [-0.046, +0.006] | [-0.038, -0.002] | 7/8 negative | 2/14 | -0.007 [-0.027, +0.012] |
| 9 Hz/noise minus sim + patches | -0.003 [-0.030, +0.020] | [-0.022, +0.014] | 5/8 negative | 10/23 | +0.001 [-0.016, +0.016] | +0.002 [-0.028, +0.035] | [-0.015, +0.022] | 6/8 positive | 6/14 | -0.001 [-0.023, +0.021] |
| 9 Hz/edit minus sim + patches | -0.001 [-0.022, +0.021] | [-0.015, +0.012] | 5/8 negative | 10/23 | -0.003 [-0.017, +0.011] | +0.009 [-0.016, +0.033] | [-0.006, +0.023] | 6/8 positive | 9/14 | +0.005 [-0.016, +0.024] |
| real interictal minus pink@real | +0.046 [+0.021, +0.072] | [+0.022, +0.071] | 8/8 positive (all agree) | 19/23 | +0.026 [+0.007, +0.046] | +0.026 [-0.012, +0.068] | [+0.003, +0.057] | 6/8 positive | 11/14 | +0.007 [-0.022, +0.034] |

Other contrasts in the files:

| Contrast | CHB-MIT AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | CHB-MIT bacc diff [joint CI] | Siena AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | Siena bacc diff [joint CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| pink minus scratch | +0.013 [-0.016, +0.040] | [-0.003, +0.030] | 5/8 positive | 17/23 | +0.011 [-0.010, +0.031] | +0.069 [+0.030, +0.112] | [+0.040, +0.097] | 8/8 positive (all agree) | 12/14 | +0.048 [+0.020, +0.081] |
| pink@real minus scratch | +0.027 [+0.001, +0.050] | [+0.009, +0.043] | 8/8 positive (all agree) | 18/23 | +0.018 [+0.001, +0.033] | +0.068 [+0.027, +0.115] | [+0.048, +0.088] | 7/8 positive | 13/14 | +0.050 [+0.025, +0.081] |
| sim + patches minus pink | +0.013 [-0.016, +0.043] | [-0.007, +0.036] | 6/8 positive | 12/23 | +0.010 [-0.009, +0.030] | -0.009 [-0.040, +0.021] | [-0.028, +0.010] | 5/8 negative | 6/14 | -0.005 [-0.031, +0.019] |
| sim, no patches minus pink@real | -0.004 [-0.021, +0.013] | [-0.017, +0.009] | 5/8 negative | 11/23 | +0.001 [-0.011, +0.013] | +0.011 [-0.019, +0.041] | [-0.007, +0.027] | 4/8 positive | 9/14 | -0.000 [-0.018, +0.017] |
| 9 Hz/noise minus pink@real | -0.003 [-0.023, +0.018] | [-0.016, +0.010] | 4/8 positive | 10/23 | +0.003 [-0.010, +0.018] | -0.006 [-0.035, +0.025] | [-0.026, +0.014] | 5/8 negative | 6/14 | -0.009 [-0.029, +0.014] |
| 9 Hz/edit minus 9 Hz/noise | +0.002 [-0.019, +0.026] | [-0.011, +0.018] | 4/8 positive | 12/23 | -0.004 [-0.017, +0.011] | +0.007 [-0.023, +0.034] | [-0.016, +0.028] | 6/8 positive | 8/14 | +0.006 [-0.017, +0.026] |
| 9 Hz/edit minus pink@real | -0.001 [-0.024, +0.022] | [-0.020, +0.019] | 5/8 negative | 14/23 | -0.001 [-0.016, +0.013] | +0.000 [-0.029, +0.032] | [-0.013, +0.015] | 6/8 negative | 7/14 | -0.003 [-0.024, +0.019] |
| alpha-tamed/noise minus 9 Hz/noise | +0.004 [-0.013, +0.022] | [-0.008, +0.016] | 5/8 positive | 11/23 | -0.002 [-0.013, +0.010] | +0.011 [-0.009, +0.033] | [+0.001, +0.023] | 6/8 positive | 8/14 | +0.008 [-0.011, +0.028] |
| alpha-tamed/noise minus pink@real | +0.001 [-0.017, +0.021] | [-0.013, +0.015] | 5/8 positive | 12/23 | +0.001 [-0.010, +0.014] | +0.005 [-0.024, +0.036] | [-0.011, +0.023] | 4/8 positive | 7/14 | -0.001 [-0.023, +0.021] |
| real interictal minus sim + patches | +0.046 [+0.012, +0.075] | [+0.021, +0.070] | 8/8 positive (all agree) | 16/23 | +0.024 [-0.001, +0.046] | +0.034 [-0.002, +0.076] | [+0.004, +0.071] | 7/8 positive | 11/14 | +0.014 [-0.013, +0.040] |
| real interictal minus 9 Hz/edit | +0.047 [+0.019, +0.074] | [+0.022, +0.072] | 8/8 positive (all agree) | 17/23 | +0.027 [+0.004, +0.049] | +0.026 [-0.006, +0.062] | [-0.001, +0.059] | 7/8 positive | 11/14 | +0.010 [-0.014, +0.035] |

Corpus spectra under each dataset's montage (exponent, alpha peak over the aperiodic line in log10 units, amplitude in uV):

| Dataset | Arm | Exponent | Alpha peak | Amplitude uV |
|---|---|---|---|---|
| CHB-MIT | pink_synth | 1.010 | -0.003 | 29.708 |
| CHB-MIT | pinkreal_synth | 1.155 | -0.005 | 29.708 |
| CHB-MIT | sim_bg | 1.432 | 0.611 | 1.871 |
| CHB-MIT | sim_nmm | 1.624 | 0.763 | 2.151 |
| CHB-MIT | base_synth | 1.534 | 0.424 | 2.609 |
| CHB-MIT | base_sdedit | 1.624 | 0.611 | 2.773 |
| CHB-MIT | alt_synth | 1.575 | 0.636 | 1.989 |
| CHB-MIT | real_interictal | 1.142 | -0.237 | 29.708 |
| CHB-MIT | real_ictal | 1.565 | 0.027 | 66.350 |
| Siena | pink_synth | 1.008 | 0.003 | 8.102 |
| Siena | pinkreal_synth | 1.326 | -0.005 | 8.102 |
| Siena | sim_bg | 1.432 | 0.608 | 2.151 |
| Siena | sim_nmm | 1.625 | 0.768 | 2.553 |
| Siena | base_synth | 1.536 | 0.424 | 2.957 |
| Siena | base_sdedit | 1.628 | 0.621 | 3.274 |
| Siena | alt_synth | 1.575 | 0.640 | 2.290 |
| Siena | real_interictal | 1.306 | -0.109 | 8.102 |
| Siena | real_ictal | 1.086 | -0.155 | 20.890 |

## T2b. Optional v3 (Phase 6b clean-decimation prior)

v3. CHB-MIT: 23 patients, 19901 windows (4638 ictal), 18 channels, 5 patient folds, pretraining seeds [0, 1, 2, 3, 4, 5, 6, 7], probe seeds [0, 1, 2]; real exponent 1.142; Siena: 14 patients, 3413 windows (768 ictal), 19 channels, 5 patient folds, pretraining seeds [0, 1, 2, 3, 4, 5, 6, 7], probe seeds [0, 1, 2]; real exponent 1.306. AUROC is the per-patient AUROC averaged over patients; joint CI = bootstrap over patients and pretraining seeds together; patient-only CI = bootstrap over patients.

| Pretraining corpus | CHB-MIT AUROC [joint CI] | seed sd | Siena AUROC [joint CI] | seed sd | CHB-MIT bacc [joint CI] | Siena bacc [joint CI] |
|---|---|---|---|---|---|---|
| scratch (no pretraining) | 0.691 [0.642, 0.737] | 0.021 | 0.704 [0.643, 0.765] | 0.037 | 0.615 [0.584, 0.646] | 0.618 [0.586, 0.649] |
| pink 1/f sources through L | 0.704 [0.651, 0.753] | 0.021 | 0.773 [0.726, 0.819] | 0.018 | 0.626 [0.591, 0.659] | 0.666 [0.634, 0.702] |
| pink sources at the real exponent | 0.717 [0.671, 0.763] | 0.008 | 0.772 [0.718, 0.826] | 0.029 | 0.633 [0.599, 0.667] | 0.668 [0.634, 0.703] |
| simulator, background only (no patches) | 0.711 [0.660, 0.760] | 0.009 | 0.780 [0.731, 0.827] | 0.022 | 0.634 [0.599, 0.669] | 0.669 [0.637, 0.701] |
| simulator with its spike and seizure patches | 0.719 [0.675, 0.766] | 0.005 | 0.777 [0.731, 0.821] | 0.013 | 0.635 [0.604, 0.667] | 0.668 [0.638, 0.701] |
| 9 Hz regime prior from noise | 0.709 [0.659, 0.757] | 0.021 | 0.766 [0.715, 0.816] | 0.012 | 0.631 [0.594, 0.667] | 0.659 [0.624, 0.696] |
| 9 Hz regime prior, edit path on the simulator windows | 0.723 [0.675, 0.771] | 0.016 | 0.774 [0.726, 0.823] | 0.015 | 0.637 [0.603, 0.672] | 0.669 [0.638, 0.701] |
| alpha-tamed prior from noise | 0.718 [0.669, 0.765] | 0.015 | 0.778 [0.731, 0.824] | 0.015 | 0.634 [0.600, 0.667] | 0.667 [0.636, 0.704] |
| real interictal EEG of the training-fold patients | 0.763 [0.719, 0.806] | 0.009 | 0.798 [0.756, 0.838] | 0.014 | 0.659 [0.629, 0.689] | 0.675 [0.651, 0.700] |

Pre-registered contrasts:

| Contrast | CHB-MIT AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | CHB-MIT bacc diff [joint CI] | Siena AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | Siena bacc diff [joint CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| sim + patches minus pink@real | +0.002 [-0.020, +0.023] | [-0.016, +0.019] | 4/8 positive | 13/23 | +0.002 [-0.011, +0.016] | +0.005 [-0.024, +0.037] | [-0.010, +0.020] | 4/8 positive | 6/14 | +0.000 [-0.020, +0.023] |
| sim + patches minus sim, no patches | +0.008 [-0.012, +0.032] | [-0.009, +0.028] | 5/8 positive | 11/23 | +0.001 [-0.011, +0.015] | -0.003 [-0.023, +0.018] | [-0.011, +0.006] | 5/8 negative | 6/14 | -0.000 [-0.016, +0.018] |
| 9 Hz/noise minus sim + patches | -0.009 [-0.038, +0.013] | [-0.028, +0.007] | 5/8 negative | 11/23 | -0.004 [-0.022, +0.012] | -0.011 [-0.034, +0.010] | [-0.024, +0.001] | 6/8 negative | 4/14 | -0.009 [-0.024, +0.005] |
| 9 Hz/edit minus sim + patches | +0.004 [-0.014, +0.022] | [-0.006, +0.015] | 5/8 positive | 14/23 | +0.002 [-0.011, +0.015] | -0.003 [-0.025, +0.016] | [-0.016, +0.007] | 4/8 positive | 8/14 | +0.000 [-0.015, +0.015] |
| real interictal minus pink@real | +0.046 [+0.021, +0.072] | [+0.022, +0.071] | 8/8 positive (all agree) | 19/23 | +0.026 [+0.007, +0.046] | +0.026 [-0.012, +0.068] | [+0.003, +0.057] | 6/8 positive | 11/14 | +0.007 [-0.022, +0.034] |

Other contrasts in the files:

| Contrast | CHB-MIT AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | CHB-MIT bacc diff [joint CI] | Siena AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | Siena bacc diff [joint CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| pink minus scratch | +0.013 [-0.016, +0.040] | [-0.003, +0.030] | 5/8 positive | 17/23 | +0.011 [-0.010, +0.031] | +0.069 [+0.030, +0.112] | [+0.040, +0.097] | 8/8 positive (all agree) | 12/14 | +0.048 [+0.020, +0.081] |
| pink@real minus scratch | +0.027 [+0.001, +0.050] | [+0.009, +0.043] | 8/8 positive (all agree) | 18/23 | +0.018 [+0.001, +0.033] | +0.068 [+0.027, +0.115] | [+0.048, +0.088] | 7/8 positive | 13/14 | +0.050 [+0.025, +0.081] |
| sim + patches minus pink | +0.015 [-0.008, +0.038] | [+0.001, +0.031] | 6/8 positive | 16/23 | +0.010 [-0.005, +0.025] | +0.004 [-0.023, +0.029] | [-0.012, +0.022] | 4/8 positive | 8/14 | +0.003 [-0.018, +0.022] |
| sim, no patches minus pink@real | -0.006 [-0.026, +0.010] | [-0.021, +0.007] | 7/8 negative | 12/23 | +0.001 [-0.010, +0.011] | +0.008 [-0.022, +0.039] | [-0.004, +0.020] | 5/8 positive | 9/14 | +0.001 [-0.018, +0.019] |
| 9 Hz/noise minus pink@real | -0.008 [-0.033, +0.014] | [-0.027, +0.008] | 6/8 negative | 13/23 | -0.002 [-0.017, +0.013] | -0.006 [-0.032, +0.021] | [-0.018, +0.005] | 5/8 negative | 8/14 | -0.009 [-0.027, +0.010] |
| 9 Hz/edit minus 9 Hz/noise | +0.014 [-0.013, +0.040] | [-0.001, +0.032] | 6/8 positive | 14/23 | +0.006 [-0.011, +0.022] | +0.008 [-0.012, +0.027] | [-0.001, +0.015] | 5/8 positive | 9/14 | +0.009 [-0.006, +0.027] |
| 9 Hz/edit minus pink@real | +0.006 [-0.017, +0.027] | [-0.009, +0.021] | 5/8 positive | 14/23 | +0.004 [-0.011, +0.018] | +0.001 [-0.026, +0.030] | [-0.009, +0.013] | 4/8 positive | 7/14 | +0.001 [-0.021, +0.019] |
| alpha-tamed/noise minus 9 Hz/noise | +0.009 [-0.012, +0.032] | [-0.007, +0.025] | 5/8 positive | 13/23 | +0.003 [-0.011, +0.019] | +0.011 [-0.008, +0.031] | [-0.001, +0.024] | 5/8 positive | 10/14 | +0.008 [-0.007, +0.023] |
| alpha-tamed/noise minus pink@real | +0.001 [-0.017, +0.021] | [-0.013, +0.015] | 5/8 positive | 12/23 | +0.001 [-0.010, +0.014] | +0.005 [-0.024, +0.036] | [-0.010, +0.023] | 4/8 positive | 7/14 | -0.001 [-0.022, +0.021] |
| real interictal minus sim + patches | +0.045 [+0.018, +0.071] | [+0.020, +0.069] | 8/8 positive (all agree) | 16/23 | +0.024 [+0.003, +0.045] | +0.021 [-0.009, +0.052] | [-0.002, +0.047] | 6/8 positive | 10/14 | +0.006 [-0.023, +0.030] |
| real interictal minus 9 Hz/edit | +0.041 [+0.011, +0.070] | [+0.017, +0.065] | 8/8 positive (all agree) | 16/23 | +0.022 [-0.001, +0.045] | +0.025 [-0.008, +0.060] | [-0.002, +0.056] | 7/8 positive | 10/14 | +0.006 [-0.022, +0.031] |

## T2c. First run (before the Siena 50 Hz fix; three seeds, patient-only CIs)

First run. CHB-MIT: 23 patients, 19878 windows (4635 ictal), 18 channels, 5 patient folds, pretraining seeds [0, 1, 2], probe seeds [0, 1, 2]; real exponent 1.141; Siena: 14 patients, 3377 windows (761 ictal), 19 channels, 5 patient folds, pretraining seeds [0, 1, 2], probe seeds [0, 1, 2]; real exponent 1.378. AUROC is the per-patient AUROC averaged over patients; joint CI = bootstrap over patients and pretraining seeds together; patient-only CI = bootstrap over patients.

| Pretraining corpus | CHB-MIT AUROC [joint CI] | seed sd | Siena AUROC [joint CI] | seed sd | CHB-MIT bacc [joint CI] | Siena bacc [joint CI] |
|---|---|---|---|---|---|---|
| scratch (no pretraining) | 0.689 [0.637, 0.736] | 0.036 | 0.676 [0.623, 0.733] | 0.003 | 0.619 [0.586, 0.651] | 0.618 [0.590, 0.647] |
| pink 1/f sources through L | 0.695 [0.644, 0.745] | 0.015 | 0.769 [0.729, 0.812] | 0.009 | 0.622 [0.590, 0.654] | 0.659 [0.627, 0.698] |
| pink sources at the real exponent | 0.727 [0.684, 0.771] | 0.005 | 0.791 [0.748, 0.838] | 0.007 | 0.639 [0.608, 0.671] | 0.673 [0.642, 0.708] |
| simulator, background only (no patches) | 0.710 [0.664, 0.759] | 0.007 | 0.756 [0.709, 0.805] | 0.021 | 0.632 [0.599, 0.668] | 0.644 [0.612, 0.683] |
| simulator with its spike and seizure patches | 0.708 [0.660, 0.758] | 0.018 | 0.776 [0.735, 0.820] | 0.003 | 0.626 [0.594, 0.658] | 0.658 [0.631, 0.690] |
| 9 Hz regime prior from noise | 0.714 [0.668, 0.759] | 0.008 | 0.777 [0.730, 0.826] | 0.020 | 0.634 [0.600, 0.668] | 0.661 [0.629, 0.698] |
| 9 Hz regime prior, edit path on the simulator windows | 0.715 [0.664, 0.765] | 0.020 | 0.784 [0.740, 0.830] | 0.014 | 0.635 [0.599, 0.670] | 0.670 [0.636, 0.710] |
| alpha-tamed prior from noise | 0.724 [0.677, 0.769] | 0.014 | 0.777 [0.724, 0.828] | 0.032 | 0.637 [0.603, 0.671] | 0.675 [0.637, 0.718] |
| real interictal EEG of the training-fold patients | 0.756 [0.704, 0.806] | 0.009 | 0.725 [0.667, 0.790] | 0.015 | 0.654 [0.620, 0.686] | 0.636 [0.607, 0.670] |

Pre-registered contrasts:

| Contrast | CHB-MIT AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | CHB-MIT bacc diff [joint CI] | Siena AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | Siena bacc diff [joint CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| sim + patches minus pink@real | -0.019 | [-0.043, +0.005] |  | 7/23 | -0.013 [-0.030, +0.004] | -0.015 | [-0.032, +0.002] |  | 4/14 | -0.015 [-0.039, +0.004] |
| sim + patches minus sim, no patches | -0.002 | [-0.019, +0.014] |  | 12/23 | -0.007 [-0.020, +0.005] | +0.020 | [+0.004, +0.036] |  | 10/14 | +0.014 [+0.002, +0.026] |
| 9 Hz/noise minus sim + patches | +0.005 | [-0.017, +0.026] |  | 13/23 | +0.008 [-0.008, +0.025] | +0.001 | [-0.018, +0.021] |  | 6/14 | +0.003 [-0.012, +0.019] |
| 9 Hz/edit minus sim + patches | +0.007 | [-0.013, +0.024] |  | 11/23 | +0.009 [-0.005, +0.024] | +0.008 | [-0.012, +0.029] |  | 9/14 | +0.012 [-0.003, +0.029] |
| real interictal minus pink@real | +0.029 | [+0.005, +0.054] |  | 16/23 | +0.015 [-0.003, +0.034] | -0.065 | [-0.112, -0.021] |  | 3/14 | -0.037 [-0.072, -0.004] |

Other contrasts in the files:

| Contrast | CHB-MIT AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | CHB-MIT bacc diff [joint CI] | Siena AUROC diff [joint CI] | patient-only CI | seeds | patients a>b | Siena bacc diff [joint CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| pink minus scratch | +0.006 | [-0.017, +0.027] |  | 14/23 | +0.003 [-0.012, +0.017] | +0.093 | [+0.053, +0.128] |  | 12/14 | +0.041 [+0.005, +0.079] |
| pink@real minus scratch | +0.039 | [+0.017, +0.061] |  | 17/23 | +0.020 [+0.006, +0.034] | +0.115 | [+0.073, +0.159] |  | 12/14 | +0.055 [+0.027, +0.085] |
| sim + patches minus pink | +0.014 | [-0.009, +0.038] |  | 14/23 | +0.004 [-0.010, +0.018] | +0.007 | [-0.012, +0.027] |  | 9/14 | -0.001 [-0.022, +0.017] |
| sim, no patches minus pink@real | -0.017 | [-0.037, +0.002] |  | 9/23 | -0.006 [-0.020, +0.007] | -0.035 | [-0.054, -0.018] |  | 2/14 | -0.030 [-0.054, -0.007] |
| 9 Hz/noise minus pink@real | -0.014 | [-0.033, +0.003] |  | 11/23 | -0.005 [-0.016, +0.007] | -0.014 | [-0.032, +0.005] |  | 5/14 | -0.012 [-0.032, +0.007] |
| 9 Hz/edit minus 9 Hz/noise | +0.001 | [-0.011, +0.014] |  | 11/23 | +0.001 [-0.006, +0.007] | +0.007 | [-0.019, +0.034] |  | 10/14 | +0.009 [-0.008, +0.025] |
| 9 Hz/edit minus pink@real | -0.012 | [-0.033, +0.008] |  | 12/23 | -0.004 [-0.017, +0.011] | -0.007 | [-0.039, +0.023] |  | 9/14 | -0.003 [-0.036, +0.026] |
| alpha-tamed/noise minus 9 Hz/noise | +0.010 | [-0.008, +0.029] |  | 14/23 | +0.003 [-0.010, +0.016] | +0.000 | [-0.028, +0.029] |  | 9/14 | +0.014 [-0.003, +0.031] |
| alpha-tamed/noise minus pink@real | -0.003 | [-0.021, +0.016] |  | 11/23 | -0.001 [-0.013, +0.011] | -0.014 | [-0.047, +0.019] |  | 6/14 | +0.002 [-0.028, +0.030] |
| real interictal minus sim + patches | +0.048 | [+0.025, +0.071] |  | 19/23 | +0.028 [+0.011, +0.044] | -0.050 | [-0.091, -0.007] |  | 3/14 | -0.021 [-0.047, +0.001] |
| real interictal minus 9 Hz/edit | +0.042 | [+0.024, +0.059] |  | 17/23 | +0.018 [+0.003, +0.035] | -0.058 | [-0.100, -0.019] |  | 2/14 | -0.033 [-0.066, -0.004] |
