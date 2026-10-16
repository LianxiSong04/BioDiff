# T3. Realism: B1 MMD over the real-vs-real null, B2 spectral errors, and the pretraining-corpus spectra of every B3 arm

## T3a. Generated scalp against held-out real subjects (256 generated windows vs 1024 real per population)

Sources: runs/phase{3,4,5}/gen_benchmarks.json. real LEMON: exponent 1.620, alpha peak 1.305 at 10 Hz; real HBN: exponent 1.760, alpha peak 0.370 at 10 Hz. MMD is reported as a multiple of the real-vs-real null. Alpha peak is log10 power over the aperiodic line; alpha excess is generated minus real.

| Prior | Sampler | Population | MMD / null | Exponent | Exponent error | Alpha peak | Alpha excess over real | Alpha cf error (Hz) | Channel-cov corr |
|---|---|---|---|---|---|---|---|---|---|
| Phase 1 prior | base prior, from noise | LEMON | 3127x | 2.430 | 0.809 | 2.926 | +1.621 | 1.000 | 0.858 |
| Phase 1 prior | refined prior, from noise | LEMON | 2623x | 2.133 | 0.513 | 2.246 | +0.941 | 1.000 | 0.856 |
| Phase 1 prior | refined prior, edit path (corrector) | LEMON | 2026x | 2.104 | 0.483 | 2.286 | +0.981 | 1.000 | 0.853 |
| Phase 1 prior | base prior, from noise | HBN | 2146x | 2.431 | 0.671 | 2.922 | +2.552 | 1.000 | 0.918 |
| Phase 1 prior | refined prior, from noise | HBN | 2163x | 2.251 | 0.491 | 2.082 | +1.712 | 1.000 | 0.914 |
| Phase 1 prior | refined prior, edit path (corrector) | HBN | 1927x | 2.094 | 0.334 | 2.197 | +1.828 | 1.000 | 0.910 |
| Broadband prior | base prior, from noise | LEMON | 2581x | 1.590 | 0.031 | 2.150 | +0.845 | 1.000 | 0.864 |
| Broadband prior | refined prior, from noise | LEMON | 1856x | 1.817 | 0.197 | 1.782 | +0.477 | 1.000 | 0.859 |
| Broadband prior | refined prior, edit path (corrector) | LEMON | 1493x | 1.810 | 0.189 | 1.861 | +0.556 | 1.000 | 0.862 |
| Broadband prior | base prior, from noise | HBN | 2188x | 1.589 | 0.171 | 2.147 | +1.777 | 1.000 | 0.920 |
| Broadband prior | refined prior, from noise | HBN | 2023x | 1.856 | 0.096 | 1.721 | +1.351 | 1.000 | 0.916 |
| Broadband prior | refined prior, edit path (corrector) | HBN | 1851x | 1.813 | 0.053 | 1.827 | +1.457 | 1.000 | 0.917 |
| Alpha-tamed prior | base prior, from noise | LEMON | 2054x | 1.576 | 0.045 | 0.635 | -0.670 | 1.000 | 0.879 |
| Alpha-tamed prior | refined prior, from noise | LEMON | 1865x | 1.695 | 0.075 | 0.798 | -0.507 | 0.000 | 0.862 |
| Alpha-tamed prior | refined prior, edit path (corrector) | LEMON | 1396x | 1.777 | 0.156 | 0.723 | -0.582 | 1.000 | 0.851 |
| Alpha-tamed prior | base prior, from noise | HBN | 2151x | 1.576 | 0.184 | 0.632 | +0.263 | 1.000 | 0.926 |
| Alpha-tamed prior | refined prior, from noise | HBN | 2096x | 1.724 | 0.036 | 0.698 | +0.328 | 0.000 | 0.919 |
| Alpha-tamed prior | refined prior, edit path (corrector) | HBN | 1859x | 1.789 | 0.029 | 0.676 | +0.306 | 1.000 | 0.911 |

## T3b. Pretraining-corpus spectra of every B3 arm under the HBN montage, next to real HBN

Sources: corpus_stats of the b3_controls files listed in T1. Real HBN pretraining corpus: exponent 1.715, alpha peak 0.366. The pink controls and the real corpus are shared across generations and listed once per generation for completeness.

| Generation | Seed | Pretraining corpus | Exponent | |exp - real| | Alpha peak | Alpha excess over real | Amplitude uV | Sex | Age r |
|---|---|---|---|---|---|---|---|---|---|
| Phase 1 |  | pink 1/f sources through L | 1.008 | 0.707 | 0.002 | -0.364 | 9.497 | 0.803 | 0.520 |
| Phase 1 |  | pink sources at the real exponent | 1.751 | 0.036 | -0.012 | -0.378 | 9.497 | 0.787 | 0.492 |
| Phase 1 |  | prior from noise | 2.446 | 0.731 | 2.915 | +2.549 | 2.589 | 0.731 | 0.421 |
| Phase 1 |  | prior, edit path | 2.537 | 0.822 | 2.744 | +2.379 | 2.890 | 0.756 | 0.444 |
| Phase 1 |  | refined prior, edit path (corrector) | 2.090 | 0.375 | 2.198 | +1.832 | 3.049 | 0.745 | 0.435 |
| Phase 1 |  | prior, spectrum tilted, no diffusion | 1.740 | 0.025 | 2.893 | +2.527 | 2.586 | 0.731 | 0.396 |
| Phase 1 |  | real HBN | 1.715 | 0.000 | 0.366 | +0.000 | 9.497 | 0.785 | 0.512 |
| Broadband |  | pink 1/f sources through L | 1.008 | 0.707 | 0.002 | -0.364 | 9.497 | 0.803 | 0.520 |
| Broadband |  | pink sources at the real exponent | 1.751 | 0.036 | -0.012 | -0.378 | 9.497 | 0.787 | 0.492 |
| Broadband |  | prior from noise | 1.593 | 0.122 | 2.145 | +1.779 | 2.789 | 0.765 | 0.450 |
| Broadband |  | prior, edit path | 1.872 | 0.157 | 2.022 | +1.656 | 3.180 | 0.776 | 0.427 |
| Broadband |  | refined prior, edit path (corrector) | 1.816 | 0.101 | 1.833 | +1.467 | 3.311 | 0.773 | 0.466 |
| Broadband |  | prior, spectrum tilted, no diffusion | 1.721 | 0.006 | 2.144 | +1.778 | 2.795 | 0.769 | 0.457 |
| Broadband |  | real HBN | 1.715 | 0.000 | 0.366 | +0.000 | 9.497 | 0.785 | 0.512 |
| Alpha-tamed | 0 | pink 1/f sources through L | 1.008 | 0.707 | 0.002 | -0.364 | 9.497 | 0.803 | 0.520 |
| Alpha-tamed | 1 | pink 1/f sources through L | 1.008 | 0.707 | 0.002 | -0.364 | 9.497 | 0.803 | 0.520 |
| Alpha-tamed | 2 | pink 1/f sources through L | 1.008 | 0.707 | 0.002 | -0.364 | 9.497 | 0.803 | 0.520 |
| Alpha-tamed | 0 | pink sources at the real exponent | 1.751 | 0.036 | -0.012 | -0.378 | 9.497 | 0.787 | 0.492 |
| Alpha-tamed | 1 | pink sources at the real exponent | 1.751 | 0.036 | -0.012 | -0.378 | 9.497 | 0.787 | 0.492 |
| Alpha-tamed | 2 | pink sources at the real exponent | 1.751 | 0.036 | -0.012 | -0.378 | 9.497 | 0.787 | 0.492 |
| Alpha-tamed | 0 | prior from noise | 1.580 | 0.135 | 0.633 | +0.268 | 2.188 | 0.804 | 0.551 |
| Alpha-tamed | 1 | prior from noise | 1.727 | 0.012 | 0.607 | +0.241 | 2.556 | 0.782 | 0.500 |
| Alpha-tamed | 2 | prior from noise | 1.683 | 0.032 | 0.613 | +0.247 | 2.451 | 0.804 | 0.501 |
| Alpha-tamed | 0 | prior, edit path | 1.720 | 0.005 | 0.649 | +0.284 | 2.595 | 0.782 | 0.500 |
| Alpha-tamed | 1 | prior, edit path | 1.718 | 0.003 | 0.648 | +0.282 | 2.597 | 0.789 | 0.513 |
| Alpha-tamed | 2 | prior, edit path | 1.713 | 0.002 | 0.645 | +0.280 | 2.605 | 0.778 | 0.516 |
| Alpha-tamed | 0 | refined prior, edit path (corrector) | 1.800 | 0.085 | 0.681 | +0.315 | 2.715 | 0.785 | 0.496 |
| Alpha-tamed | 0 | prior, spectrum tilted, no diffusion | 1.722 | 0.007 | 0.632 | +0.266 | 2.195 | 0.789 | 0.520 |
| Alpha-tamed | 1 | prior, spectrum tilted, no diffusion | 1.715 | 0.000 | 0.607 | +0.242 | 2.556 | 0.794 | 0.504 |
| Alpha-tamed | 2 | prior, spectrum tilted, no diffusion | 1.716 | 0.001 | 0.612 | +0.247 | 2.452 | 0.801 | 0.531 |
| Alpha-tamed | 0 | real HBN | 1.715 | 0.000 | 0.366 | +0.000 | 9.497 | 0.785 | 0.512 |
| Alpha-tamed | 1 | real HBN | 1.715 | 0.000 | 0.366 | +0.000 | 9.497 | 0.785 | 0.512 |
| Alpha-tamed | 2 | real HBN | 1.715 | 0.000 | 0.366 | +0.000 | 9.497 | 0.785 | 0.512 |
| Alpha-tamed | 0 | prior, edit path (repeated test-split starts) | 1.712 | 0.003 | 0.636 | +0.271 | 2.578 | 0.773 | 0.478 |
| Alpha-tamed | 1 | prior, edit path (repeated test-split starts) | 1.710 | 0.006 | 0.635 | +0.269 | 2.580 | 0.792 | 0.474 |
| Alpha-tamed | 2 | prior, edit path (repeated test-split starts) | 1.705 | 0.010 | 0.632 | +0.266 | 2.588 | 0.778 | 0.494 |
| Alpha-tamed | 0 | refined prior, edit path (repeated test-split starts) | 1.793 | 0.078 | 0.667 | +0.302 | 2.698 | 0.783 | 0.485 |
| 9 Hz regime |  | pink 1/f sources through L | 1.008 | 0.707 | 0.002 | -0.364 | 9.497 | 0.803 | 0.520 |
| 9 Hz regime |  | pink sources at the real exponent | 1.751 | 0.036 | -0.012 | -0.378 | 9.497 | 0.787 | 0.492 |
| 9 Hz regime |  | prior from noise | 1.537 | 0.179 | 0.425 | +0.059 | 2.839 | 0.790 | 0.498 |
| 9 Hz regime |  | prior, edit path | 1.615 | 0.100 | 0.578 | +0.212 | 3.179 | 0.794 | 0.499 |
| 9 Hz regime |  | prior, spectrum tilted, no diffusion | 1.723 | 0.008 | 0.421 | +0.055 | 2.839 | 0.775 | 0.504 |
| 9 Hz regime |  | real HBN | 1.715 | 0.000 | 0.366 | +0.000 | 9.497 | 0.785 | 0.512 |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | pink 1/f sources through L | 1.008 | 0.707 | 0.002 | -0.364 | 9.497 | 0.803 | 0.520 |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | pink sources at the real exponent | 1.751 | 0.036 | -0.012 | -0.378 | 9.497 | 0.787 | 0.492 |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | prior from noise | 1.534 | 0.181 | 0.394 | +0.028 | 2.855 | 0.792 | 0.519 |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | prior, edit path | 1.604 | 0.111 | 0.548 | +0.183 | 3.195 | 0.789 | 0.514 |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | prior, spectrum tilted, no diffusion | 1.724 | 0.009 | 0.389 | +0.023 | 2.858 | 0.785 | 0.508 |
| 9 Hz clean (Phase 6b), recalibrated corpus |  | real HBN | 1.715 | 0.000 | 0.366 | +0.000 | 9.497 | 0.785 | 0.512 |
