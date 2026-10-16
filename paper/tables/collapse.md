# T5. Ten-generation self-retraining of the alpha-tamed prior, six arms

Source: runs/phase5/collapse.json. Generations 10, M-step 400 steps at lr 0.0001, 48 self windows and 24 refinement windows per generation, union operator rank 185 / dark 263. Variance ratios are medians over directions relative to the simulator pool (1.0 = pool level) and relative to generation 0. Downstream probe: within-run sex / age at generation 10 with the paired delta against generation 0 on shared bootstrap draws.

| Arm | Final generation | Observable var / pool (g0 -> g10) | Dark var / pool (g0 -> g10) | Observable var vs g0 (g10) | Dark var vs g0 (g10) | Exponent error (g0 -> g10) | MMD to LEMON (g0 -> g10) | Diversity NN ratio (g0 -> g10) | Sex at g10 (paired delta vs g0 [CI]) | Age r at g10 (paired delta vs g0 [CI]) |
|---|---|---|---|---|---|---|---|---|---|---|
| self-consuming | 10 | 0.698 -> 0.820 | 0.702 -> 0.821 | 1.172 | 1.170 | 0.072 -> 0.055 | 0.667 -> 0.602 | 0.800 -> 0.775 | 0.808 (+0.018 [-0.007, +0.051]) | 0.496 (-0.002 [-0.043, +0.036]) |
| naive EM | 10 | 0.698 -> 0.778 | 0.702 -> 0.849 | 1.087 | 1.218 | 0.072 -> 0.691 | 0.667 -> 0.648 | 0.800 -> 0.824 | 0.762 (-0.027 [-0.086, +0.029]) | 0.505 (+0.006 [-0.086, +0.079]) |
| range-null EM | 10 | 0.698 -> 0.927 | 0.702 -> 0.966 | 1.332 | 1.363 | 0.072 -> 0.143 | 0.667 -> 0.525 | 0.800 -> 0.782 | 0.756 (-0.034 [-0.080, +0.004]) | 0.467 (-0.031 [-0.076, +0.002]) |
| whole-space mixing (25% simulator) | 10 | 0.698 -> 0.630 | 0.702 -> 0.631 | 0.905 | 0.901 | 0.072 -> 0.089 | 0.667 -> 0.675 | 0.800 -> 0.787 | 0.788 (-0.002 [-0.036, +0.037]) | 0.484 (-0.014 [-0.045, +0.030]) |
| projector-only partner | 10 | 0.698 -> 0.617 | 0.702 -> 0.618 | 0.884 | 0.880 | 0.072 -> 0.150 | 0.667 -> 0.678 | 0.800 -> 0.776 | 0.788 (-0.002 [-0.038, +0.033]) | 0.529 (+0.031 [-0.009, +0.082]) |
| evaluation noise (tolerance) | 10 | 0.698 -> 0.694 | 0.702 -> 0.697 | 0.998 | 0.997 | 0.072 -> 0.069 | 0.667 -> 0.672 | 0.800 -> 0.803 | n/a | n/a |

Noise floor from the evaluation-noise arm (max relative change over ten fresh-seed evaluations of the base prior): observable variance 0.010, dark variance 0.010, MMD 0.006, exponent error 0.011. Script decision: range_null_is_remedy = False; criteria = {"a_self_decays": true, "a_self_drifts": true, "b_projector_control": false, "b_projector_anchor": false, "c_range_null_learns": true, "d_not_worse_than_mix": true, "d2_dark_anchor_nearest": true}.

Distance of the generation-10 dark variance from the pool anchor: range-null 0.034, mixing 0.369, projector-only 0.382.
