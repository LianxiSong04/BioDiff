# T1. Transfer to real HBN: sex balanced accuracy and age Pearson r, every arm of every simulator generation

Held-out set: 3463 windows from 21 subjects; pretraining seeds [0, 1, 2] x probe seeds [0, 1, 2] per arm; 95% subject-level bootstrap CIs. Controls (scratch, pink, pink at the real exponent, real HBN) are cached once and identical across generations.

Sources: runs/phase3/b3_controls.json, runs/phase4/b3_controls.json, runs/phase5/b3_controls.json, runs/phase5/b3_controls_s1.json, runs/phase5/b3_controls_s2.json, runs/phase5/b3_controls_trainstarts.json, runs/phase5/b3_controls_trainstarts_s1.json, runs/phase5/b3_controls_trainstarts_s2.json, runs/phase6/b3_controls.json, runs/phase6b/b3_controls.json

## T1a. Arm scores

Single-seed cells: value [subject CI]. Multi-seed cells: mean over training seeds (population sd); the per-seed values with their CIs are in T1b. Cached controls appear once per generation with their CI even where several seed files were read.

| Generation | Pretraining corpus | Sex balanced accuracy | Age Pearson r | Files read |
|---|---|---|---|---|
| Phase 1 | scratch (no pretraining) | 0.710 [0.603, 0.793] | 0.335 [0.150, 0.477] | 1 |
| Phase 1 | pink 1/f sources through L | 0.803 [0.710, 0.890] | 0.520 [0.312, 0.661] | 1 |
| Phase 1 | pink sources at the real exponent | 0.787 [0.690, 0.873] | 0.492 [0.278, 0.643] | 1 |
| Phase 1 | prior from noise | 0.731 [0.635, 0.838] | 0.421 [0.210, 0.572] | 1 |
| Phase 1 | prior, edit path | 0.756 [0.656, 0.857] | 0.444 [0.214, 0.595] | 1 |
| Phase 1 | refined prior, edit path (corrector) | 0.745 [0.636, 0.852] | 0.435 [0.217, 0.601] | 1 |
| Phase 1 | prior, spectrum tilted, no diffusion | 0.731 [0.641, 0.819] | 0.396 [0.182, 0.542] | 1 |
| Phase 1 | real HBN | 0.785 [0.673, 0.883] | 0.512 [0.270, 0.660] | 1 |
| Broadband | scratch (no pretraining) | 0.710 [0.603, 0.793] | 0.335 [0.150, 0.477] | 1 |
| Broadband | pink 1/f sources through L | 0.803 [0.710, 0.890] | 0.520 [0.312, 0.661] | 1 |
| Broadband | pink sources at the real exponent | 0.787 [0.690, 0.873] | 0.492 [0.278, 0.643] | 1 |
| Broadband | prior from noise | 0.765 [0.668, 0.864] | 0.450 [0.222, 0.612] | 1 |
| Broadband | prior, edit path | 0.776 [0.672, 0.871] | 0.427 [0.210, 0.593] | 1 |
| Broadband | refined prior, edit path (corrector) | 0.773 [0.671, 0.869] | 0.466 [0.244, 0.617] | 1 |
| Broadband | prior, spectrum tilted, no diffusion | 0.769 [0.673, 0.865] | 0.457 [0.226, 0.615] | 1 |
| Broadband | real HBN | 0.785 [0.673, 0.883] | 0.512 [0.270, 0.660] | 1 |
| Alpha-tamed | scratch (no pretraining) | 0.710 [0.603, 0.793] | 0.335 [0.150, 0.477] | 3 |
| Alpha-tamed | pink 1/f sources through L | 0.803 [0.710, 0.890] | 0.520 [0.312, 0.661] | 3 |
| Alpha-tamed | pink sources at the real exponent | 0.787 [0.690, 0.873] | 0.492 [0.278, 0.643] | 3 |
| Alpha-tamed | prior from noise | 0.797 (sd 0.011, 3 seeds) | 0.517 (sd 0.024, 3 seeds) | 3 |
| Alpha-tamed | prior, edit path | 0.783 (sd 0.005, 3 seeds) | 0.509 (sd 0.007, 3 seeds) | 3 |
| Alpha-tamed | refined prior, edit path (corrector) | 0.785 [0.681, 0.879] | 0.496 [0.278, 0.647] | 1 |
| Alpha-tamed | prior, spectrum tilted, no diffusion | 0.795 (sd 0.005, 3 seeds) | 0.519 (sd 0.011, 3 seeds) | 3 |
| Alpha-tamed | real HBN | 0.785 [0.673, 0.883] | 0.512 [0.270, 0.660] | 3 |
| Alpha-tamed | prior, edit path (repeated test-split starts) | 0.781 (sd 0.008, 3 seeds) | 0.482 (sd 0.009, 3 seeds) | 3 |
| Alpha-tamed | refined prior, edit path (repeated test-split starts) | 0.783 [0.676, 0.877] | 0.485 [0.282, 0.636] | 1 |
| 9 Hz regime | scratch (no pretraining) | 0.710 [0.603, 0.793] | 0.335 [0.150, 0.477] | 1 |
| 9 Hz regime | pink 1/f sources through L | 0.803 [0.710, 0.890] | 0.520 [0.312, 0.661] | 1 |
| 9 Hz regime | pink sources at the real exponent | 0.787 [0.690, 0.873] | 0.492 [0.278, 0.643] | 1 |
| 9 Hz regime | prior from noise | 0.790 [0.673, 0.891] | 0.498 [0.285, 0.651] | 1 |
| 9 Hz regime | prior, edit path | 0.794 [0.697, 0.882] | 0.499 [0.293, 0.646] | 1 |
| 9 Hz regime | prior, spectrum tilted, no diffusion | 0.775 [0.666, 0.875] | 0.504 [0.309, 0.648] | 1 |
| 9 Hz regime | real HBN | 0.785 [0.673, 0.883] | 0.512 [0.270, 0.660] | 1 |
| 9 Hz clean (Phase 6b), recalibrated corpus | scratch (no pretraining) | 0.710 [0.603, 0.793] | 0.335 [0.150, 0.477] | 1 |
| 9 Hz clean (Phase 6b), recalibrated corpus | pink 1/f sources through L | 0.803 [0.710, 0.890] | 0.520 [0.312, 0.661] | 1 |
| 9 Hz clean (Phase 6b), recalibrated corpus | pink sources at the real exponent | 0.787 [0.690, 0.873] | 0.492 [0.278, 0.643] | 1 |
| 9 Hz clean (Phase 6b), recalibrated corpus | prior from noise | 0.792 [0.688, 0.887] | 0.519 [0.311, 0.656] | 1 |
| 9 Hz clean (Phase 6b), recalibrated corpus | prior, edit path | 0.789 [0.684, 0.890] | 0.514 [0.305, 0.655] | 1 |
| 9 Hz clean (Phase 6b), recalibrated corpus | prior, spectrum tilted, no diffusion | 0.785 [0.685, 0.874] | 0.508 [0.299, 0.653] | 1 |
| 9 Hz clean (Phase 6b), recalibrated corpus | real HBN | 0.785 [0.673, 0.883] | 0.512 [0.270, 0.660] | 1 |

## T1b. Per training seed, arms with several seeds

| Generation | Pretraining corpus | Seed | Sex [subject CI] | Age r [subject CI] | Source |
|---|---|---|---|---|---|
| Alpha-tamed | scratch (no pretraining) | 0 | 0.710 [0.603, 0.793] | 0.335 [0.150, 0.477] | runs/phase5/b3_controls.json |
| Alpha-tamed | scratch (no pretraining) | 1 | 0.710 [0.603, 0.793] | 0.335 [0.150, 0.477] | runs/phase5/b3_controls_s1.json |
| Alpha-tamed | scratch (no pretraining) | 2 | 0.710 [0.603, 0.793] | 0.335 [0.150, 0.477] | runs/phase5/b3_controls_s2.json |
| Alpha-tamed | pink 1/f sources through L | 0 | 0.803 [0.710, 0.890] | 0.520 [0.312, 0.661] | runs/phase5/b3_controls.json |
| Alpha-tamed | pink 1/f sources through L | 1 | 0.803 [0.710, 0.890] | 0.520 [0.312, 0.661] | runs/phase5/b3_controls_s1.json |
| Alpha-tamed | pink 1/f sources through L | 2 | 0.803 [0.710, 0.890] | 0.520 [0.312, 0.661] | runs/phase5/b3_controls_s2.json |
| Alpha-tamed | pink sources at the real exponent | 0 | 0.787 [0.690, 0.873] | 0.492 [0.278, 0.643] | runs/phase5/b3_controls.json |
| Alpha-tamed | pink sources at the real exponent | 1 | 0.787 [0.690, 0.873] | 0.492 [0.278, 0.643] | runs/phase5/b3_controls_s1.json |
| Alpha-tamed | pink sources at the real exponent | 2 | 0.787 [0.690, 0.873] | 0.492 [0.278, 0.643] | runs/phase5/b3_controls_s2.json |
| Alpha-tamed | prior from noise | 0 | 0.804 [0.704, 0.892] | 0.551 [0.345, 0.681] | runs/phase5/b3_controls.json |
| Alpha-tamed | prior from noise | 1 | 0.782 [0.680, 0.877] | 0.500 [0.291, 0.648] | runs/phase5/b3_controls_s1.json |
| Alpha-tamed | prior from noise | 2 | 0.804 [0.712, 0.889] | 0.501 [0.296, 0.644] | runs/phase5/b3_controls_s2.json |
| Alpha-tamed | prior, edit path (repeated test-split starts) | 0 | 0.773 [0.666, 0.871] | 0.478 [0.269, 0.638] | runs/phase5/b3_controls.json |
| Alpha-tamed | prior, edit path (repeated test-split starts) | 1 | 0.792 [0.690, 0.888] | 0.474 [0.273, 0.636] | runs/phase5/b3_controls_s1.json |
| Alpha-tamed | prior, edit path (repeated test-split starts) | 2 | 0.778 [0.670, 0.873] | 0.494 [0.281, 0.645] | runs/phase5/b3_controls_s2.json |
| Alpha-tamed | prior, spectrum tilted, no diffusion | 0 | 0.789 [0.678, 0.887] | 0.520 [0.311, 0.664] | runs/phase5/b3_controls.json |
| Alpha-tamed | prior, spectrum tilted, no diffusion | 1 | 0.794 [0.693, 0.882] | 0.504 [0.298, 0.650] | runs/phase5/b3_controls_s1.json |
| Alpha-tamed | prior, spectrum tilted, no diffusion | 2 | 0.801 [0.707, 0.890] | 0.531 [0.338, 0.663] | runs/phase5/b3_controls_s2.json |
| Alpha-tamed | real HBN | 0 | 0.785 [0.673, 0.883] | 0.512 [0.270, 0.660] | runs/phase5/b3_controls.json |
| Alpha-tamed | real HBN | 1 | 0.785 [0.673, 0.883] | 0.512 [0.270, 0.660] | runs/phase5/b3_controls_s1.json |
| Alpha-tamed | real HBN | 2 | 0.785 [0.673, 0.883] | 0.512 [0.270, 0.660] | runs/phase5/b3_controls_s2.json |
| Alpha-tamed | prior, edit path | 0 | 0.782 [0.671, 0.881] | 0.500 [0.304, 0.639] | runs/phase5/b3_controls_trainstarts.json |
| Alpha-tamed | prior, edit path | 1 | 0.789 [0.683, 0.881] | 0.513 [0.298, 0.656] | runs/phase5/b3_controls_trainstarts_s1.json |
| Alpha-tamed | prior, edit path | 2 | 0.778 [0.656, 0.881] | 0.516 [0.314, 0.657] | runs/phase5/b3_controls_trainstarts_s2.json |

## T1c. Paired contrasts with subject-level CIs (simulator minus control and the path / refinement contrasts)

| Generation | Seed | Contrast | Sex diff [CI] | Age diff [CI] |
|---|---|---|---|---|
| Phase 1 |  | prior/noise minus pink | -0.072 [-0.118, -0.028] | -0.100 [-0.170, -0.034] |
| Phase 1 |  | prior/noise minus pink@real | -0.056 [-0.095, -0.016] | -0.071 [-0.148, -0.009] |
| Phase 1 |  | prior/edit minus prior/noise | +0.025 [+0.005, +0.043] | +0.024 [-0.031, +0.071] |
| Phase 1 |  | refined/edit minus prior/edit | -0.011 [-0.032, +0.003] | -0.009 [-0.070, +0.063] |
| Phase 1 |  | refined/edit minus prior/noise | +0.014 [-0.022, +0.041] | +0.015 [-0.034, +0.099] |
| Phase 1 |  | tilted minus prior/noise | -0.000 [-0.036, +0.038] | -0.025 [-0.055, +0.007] |
| Phase 1 |  | real HBN minus prior/noise | +0.054 [+0.010, +0.091] | +0.092 [-0.004, +0.161] |
| Phase 1 |  | pink minus scratch | +0.093 [+0.019, +0.180] | +0.186 [+0.094, +0.256] |
| Phase 1 |  | pink@real minus scratch | +0.077 [-0.009, +0.172] | +0.157 [+0.069, +0.226] |
| Broadband |  | prior/noise minus pink | -0.038 [-0.077, -0.006] | -0.071 [-0.130, -0.030] |
| Broadband |  | prior/noise minus pink@real | -0.022 [-0.058, +0.009] | -0.042 [-0.095, +0.000] |
| Broadband |  | prior/edit minus prior/noise | +0.011 [-0.018, +0.035] | -0.023 [-0.052, +0.008] |
| Broadband |  | refined/edit minus prior/edit | -0.003 [-0.021, +0.021] | +0.039 [-0.003, +0.080] |
| Broadband |  | refined/edit minus prior/noise | +0.008 [-0.014, +0.029] | +0.017 [-0.017, +0.053] |
| Broadband |  | tilted minus prior/noise | +0.005 [-0.006, +0.016] | +0.007 [-0.013, +0.029] |
| Broadband |  | real HBN minus prior/noise | +0.020 [-0.016, +0.049] | +0.062 [+0.003, +0.106] |
| Broadband |  | pink minus scratch | +0.093 [+0.019, +0.180] | +0.186 [+0.094, +0.256] |
| Broadband |  | pink@real minus scratch | +0.077 [-0.009, +0.172] | +0.157 [+0.069, +0.226] |
| Alpha-tamed | 0 | prior/noise minus pink | +0.001 [-0.014, +0.015] | +0.031 [-0.007, +0.064] |
| Alpha-tamed | 1 | prior/noise minus pink | -0.021 [-0.048, +0.004] | -0.021 [-0.056, +0.017] |
| Alpha-tamed | 2 | prior/noise minus pink | +0.002 [-0.018, +0.019] | -0.020 [-0.047, +0.008] |
| Alpha-tamed | 0 | prior/noise minus pink@real | +0.017 [-0.008, +0.041] | +0.060 [+0.002, +0.114] |
| Alpha-tamed | 1 | prior/noise minus pink@real | -0.005 [-0.038, +0.030] | +0.008 [-0.013, +0.033] |
| Alpha-tamed | 2 | prior/noise minus pink@real | +0.018 [-0.003, +0.044] | +0.009 [-0.020, +0.042] |
| Alpha-tamed | 0 | prior/edit minus prior/noise (distinct training-split starts) | -0.022 [-0.044, -0.005] | -0.052 [-0.109, +0.011] |
| Alpha-tamed | 1 | prior/edit minus prior/noise (distinct training-split starts) | +0.007 [-0.009, +0.024] | +0.014 [-0.020, +0.046] |
| Alpha-tamed | 2 | prior/edit minus prior/noise (distinct training-split starts) | -0.026 [-0.075, +0.005] | +0.015 [-0.014, +0.040] |
| Alpha-tamed | 0 | prior/edit minus prior/noise (repeated test-split starts) | -0.031 [-0.069, -0.005] | -0.074 [-0.139, -0.008] |
| Alpha-tamed | 1 | prior/edit minus prior/noise (repeated test-split starts) | +0.011 [-0.014, +0.033] | -0.026 [-0.082, +0.033] |
| Alpha-tamed | 2 | prior/edit minus prior/noise (repeated test-split starts) | -0.027 [-0.054, -0.007] | -0.007 [-0.040, +0.024] |
| Alpha-tamed | 0 | refined/edit minus prior/edit (distinct training-split starts) | +0.004 [-0.028, +0.033] | -0.003 [-0.040, +0.020] |
| Alpha-tamed | 0 | refined/edit minus prior/edit (repeated test-split starts) | +0.010 [-0.011, +0.034] | +0.007 [-0.019, +0.032] |
| Alpha-tamed | 0 | refined/edit minus prior/noise (distinct training-split starts) | -0.018 [-0.054, +0.005] | -0.055 [-0.106, +0.001] |
| Alpha-tamed | 0 | refined/edit minus prior/noise (repeated test-split starts) | -0.021 [-0.044, -0.003] | -0.067 [-0.123, -0.007] |
| Alpha-tamed | 0 | tilted minus prior/noise | -0.014 [-0.046, +0.009] | -0.031 [-0.063, +0.010] |
| Alpha-tamed | 1 | tilted minus prior/noise | +0.012 [-0.015, +0.042] | +0.004 [-0.011, +0.018] |
| Alpha-tamed | 2 | tilted minus prior/noise | -0.004 [-0.024, +0.013] | +0.031 [+0.012, +0.048] |
| Alpha-tamed | 0 | real HBN minus prior/noise | -0.019 [-0.056, +0.007] | -0.039 [-0.093, -0.007] |
| Alpha-tamed | 1 | real HBN minus prior/noise | +0.003 [-0.023, +0.026] | +0.013 [-0.059, +0.071] |
| Alpha-tamed | 2 | real HBN minus prior/noise | -0.019 [-0.054, +0.004] | +0.012 [-0.067, +0.065] |
| Alpha-tamed | 0 | pink minus scratch | +0.093 [+0.019, +0.180] | +0.186 [+0.094, +0.256] |
| Alpha-tamed | 1 | pink minus scratch | +0.093 [+0.019, +0.180] | +0.186 [+0.094, +0.256] |
| Alpha-tamed | 2 | pink minus scratch | +0.093 [+0.019, +0.180] | +0.186 [+0.094, +0.256] |
| Alpha-tamed | 0 | pink@real minus scratch | +0.077 [-0.009, +0.172] | +0.157 [+0.069, +0.226] |
| Alpha-tamed | 1 | pink@real minus scratch | +0.077 [-0.009, +0.172] | +0.157 [+0.069, +0.226] |
| Alpha-tamed | 2 | pink@real minus scratch | +0.077 [-0.009, +0.172] | +0.157 [+0.069, +0.226] |
| 9 Hz regime |  | prior/noise minus pink | -0.013 [-0.060, +0.020] | -0.022 [-0.059, +0.019] |
| 9 Hz regime |  | prior/noise minus pink@real | +0.003 [-0.051, +0.043] | +0.007 [-0.014, +0.030] |
| 9 Hz regime |  | prior/edit minus prior/noise | +0.004 [-0.026, +0.050] | +0.001 [-0.028, +0.028] |
| 9 Hz regime |  | tilted minus prior/noise | -0.015 [-0.038, +0.019] | +0.006 [-0.020, +0.034] |
| 9 Hz regime |  | real HBN minus prior/noise | -0.005 [-0.033, +0.034] | +0.014 [-0.067, +0.078] |
| 9 Hz regime |  | pink minus scratch | +0.093 [+0.019, +0.180] | +0.186 [+0.094, +0.256] |
| 9 Hz regime |  | pink@real minus scratch | +0.077 [-0.009, +0.172] | +0.157 [+0.069, +0.226] |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | prior/noise minus pink | -0.011 [-0.043, +0.013] | -0.001 [-0.029, +0.022] |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | prior/noise minus pink@real | +0.005 [-0.025, +0.036] | +0.027 [-0.021, +0.071] |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | prior/edit minus prior/noise | -0.003 [-0.016, +0.015] | -0.005 [-0.032, +0.026] |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | tilted minus prior/noise | -0.007 [-0.032, +0.017] | -0.011 [-0.041, +0.026] |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | real HBN minus prior/noise | -0.007 [-0.026, +0.010] | -0.007 [-0.073, +0.039] |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | pink minus scratch | +0.093 [+0.019, +0.180] | +0.186 [+0.094, +0.256] |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | pink@real minus scratch | +0.077 [-0.009, +0.172] | +0.157 [+0.069, +0.226] |

## T1d. Simulator minus control, mean over training seeds

| Generation | Contrast | Sex diff mean (sd) | Sex CIs including 0 | Age diff mean (sd) | Age CIs including 0 |
|---|---|---|---|---|---|
| Alpha-tamed | prior/noise minus pink | -0.006 (sd 0.011) | 3/3 | -0.003 (sd 0.024) | 3/3 |
| Alpha-tamed | prior/noise minus pink@real | +0.010 (sd 0.011) | 3/3 | +0.026 (sd 0.024) | 2/3 |
