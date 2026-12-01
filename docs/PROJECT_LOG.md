# BioDiff project log: a diffusion prior over cortical sources behind a fixed lead field

> This file was the repository's `README.md` until 2026-11-30. It is the full
> project record: the thesis, claims 1 to 12 with their result files, the
> script table and the original Phase 1 write-up. Where `paper/paper.md`, the
> files under `paper/` or a script docstring say "README claim N", they mean
> the claims in this file. The short summary is now in the top-level
> `README.md`.

Diffusion as a learned corrector on a biophysical simulator. The repo started
from the concept note *"Forward-Operator-Guided Diffusion for Paired
Source-Scalp EEG Generation"*, whose bet was that `x = L s + eta` is linear and
known, so only a prior over sources needs learning, and that one prior could
both generate paired data and image sources from scalp. What survived that bet
is stated below as the thesis, with each claim's status. The original Phase 1
and 1b write-up is kept verbatim at the end as the record.

## Using this repository

```bash
uv sync --extra dev                      # Python 3.12, PyTorch from the CUDA 12.4 index
uv run python -m pytest tests/ -q        # 58 tests, CPU, about half a minute
```

The condensed manuscript is `paper/condensed/main.pdf`; the long draft with
per-number provenance is `paper/paper.md`. The scripts are numbered in the
order the project ran them (table under "Pipeline and scripts"). The code is
under the MIT license (`LICENSE`). Author and contact: Lianxi Song,
<lxs10998@gmail.com>.

Not in the repository:

- `data/` and `runs/` are gitignored. They hold the simulated corpora, the
  checkpoints and every result file the claims and the paper cite. The scripts
  regenerate them, but a full regeneration is days of GPU time, so the numbers
  cannot be re-read from a fresh clone without rerunning.
- The real datasets. CHB-MIT and Siena are fetched by
  `scripts/30_seizure_ingest.py --download`. LEMON (preprocessed EEG) and HBN
  (the `HBN_EEG_R1` release) are downloaded by hand from their own sites; point the
  ingest scripts at them with `--archives` / `--hbn`, or once with the
  environment variables `BIODIFF_LEMON_DIR` and `BIODIFF_HBN_DIR`. Scripts 22,
  23, 26 and 28 read the HBN participants table from the same `BIODIFF_HBN_DIR`.
- The scratch scripts of the claim 12 audit (`runs/phase7/audit/`): patch
  visibility, the restored-amplitude probe and the spectrum-matching
  counterfactuals. `scripts/34_seizure_feature_audit.py` is the tracked rerun
  of the hand-made-feature part.

## Thesis

BioDiff is diffusion as a learned corrector on a biophysical simulator. A
diffusion prior over cortical sources is trained on a Jansen-Rit simulator
behind a fixed, known lead field. It is refined on real scalp EEG only in the
subspace the scalp can observe, with the rest pinned to the simulator. It is
sampled by editing noised simulator sources rather than by sampling from noise.
The simulator supplies focality and location. Real data supplies spectral shape
where the operator can see it. The edit noise level sets how far a sample moves
from the simulator.

The original promise, source imaging `p(s|x)` from scalp, is a recorded negative
on localization. The corrector measurably improves the realism of generated
scalp EEG. It does not, so far, improve what that EEG is useful for: on the
real downstream tests in the repo, random 1/f sources projected through the same
lead field pretrain an encoder at least as well as any simulator arm, and
refinement adds nothing at a fixed sampling path. Retraining the base prior on
a simulator with a broadband source background fixes the aperiodic spectrum
and reaches parity with the spectrum-matched control. Retraining it on a
simulator whose alpha peak is also brought down to real levels goes further:
sampled from noise, that prior reaches parity with the control and with
real-data pretraining on both targets across three training seeds, the first
simulator arm to do so. A fourth simulator with a slower, less resonant
background lands at the same parity. The corrector adds nothing on top of it, and the edit
path costs accuracy on sex in two of three seeds. On a target the lead field
alone cannot serve, seizure detection in real clinical EEG from two databases,
the simulator's epileptiform patches add nothing over the same simulator
without them, every synthetic arm sits within 0.01 of the shaped-noise
control with joint CIs of about 0.03, and real interictal EEG pretrains
better than all of them (CI above zero on CHB-MIT, point estimate on Siena):
the shortfall is on the synthetic side, not the test's.

## What is fixed and what is learned

Fixed: the lead field for each montage, the Jansen-Rit simulator, and the dark
subspace of each operator. Learned: one diffusion prior over 448 parcels, with a
per-population FiLM, updated only in the row space of the operators it has seen.
Nothing is learned about the inverse.

## Claims

**1. A known operator makes the ill-posedness exact. Established with bounds.**
It does not make imaging well-posed. The simulated source distribution has
intrinsic dimension about 355 in 448 parcels, and every montage's rank is lower,
so scalp data cannot identify the full prior. Twelve operators reach union row
rank 380 of 448, and the common dark subspace is deep midline. The dark-variance
figure is persisted and reproduces: one 64-channel operator leaves 84.4% of
source variance unobserved, the 12-operator ensemble 14.5%. On real data the
operator alone supplies topography: channel-correlation agreement with real
scalp is 0.86 (LEMON) and 0.92 (HBN) for the base prior and is unchanged by
refinement or editing. Bounds: the intrinsic dimension is inflated by the
simulator's independent background oscillators, so the verdict is firm for
montages up to 128 channels and marginal at 343.

**2. Source imaging by diffusion posterior sampling. Negative.**
DPS fits the data to the noise floor (relative residual 0.38) and still
localizes near chance: detection AUC 0.570 vs chance 0.460 vs sLORETA 0.928 on
15 windows, with sLORETA at 0.889 [0.875, 0.902] on 387. The cause is a diffuse
prior (max/median parcel power 7.9 vs about 42 real). It is not plumbing and not
capacity: the denoiser rebuilds a real focal source at relative error 0.001 but
does not create one from noise. No sampler setting fixes it, and a retrain
toward higher noise levels reached only 9.0. Given the location, the model
builds the patch (hit@1 98.8% at w=1; focality recovers 61% of the gap at w=1
and 89% at w=2), which is generation, not imaging. Bounds: posterior calibration
was never measured; DPS was not retested after Phase 1b; the honest dispersion
target is the oracle's 44 mm, not 0, because the linear PSF floor is 35 mm.

**3. Generation by editing simulator starts. Established with bounds.**
Noising a held-out simulator source to sigma_edit 6.8 and denoising with the
base prior gives focality 36.5 (from noise 7.9; noise-only control 1.5), hit@1
1.0, time-course correlation 0.96, relative diversity 0.86. At sigma_edit 2.3
focality equals real (41.9) with diversity 0.40. The operating point used
downstream is 4. Bounds: with the base prior the variation is simulator-manifold,
not biology. The edit rewrites observable and dark components in proportion to
their dimension, so it does not respect the range-null split. The corpus behind
the in-simulation pretraining result in claim 6 was built by the earlier
location-conditioned path with off-patch rescale, not by editing.

**4. Refinement on real scalp in the observable subspace. Established with bounds.**
Range-null EM: E-step by DPS on real scalp, M-step on
`P_obs s_post + (I - P_obs) s_base`. In simulation it learns observable structure
as well as unconstrained EM (correlation 0.51 to 0.66 for both) while holding
dark RMS at the simulator pool level (3.56 to 3.60 vs pool 3.60); unconstrained
EM sits 0.5 below the pool. On real adult EEG (LEMON, 111 subjects, rank 58,
dark 390) it cuts scalp spectrum log-distance 3.23 to 2.41 and raises amplitude
2.75 to 3.19 uV toward the real 3.79; naive EM reaches only 3.04 and shrinks its
dark output 14%. The dark reference is now measured under each real operator:
the simulator pool sits at 3.60 (LEMON), 3.27 (HBN), 2.98 (union), and the base
prior's own samples at 3.19, 2.90, 2.64, about 12% below the simulator in both
subspaces, a global amplitude deficit. The LEMON range-null endpoint of 3.69 is
at the pool level, so the script's "+0.49 DRIFTS" label was convergence onto
the M-step anchor, not erosion. Both naive arms end below both references, the
collapse signature. Bounds: one seed, 48 windows. Neither arm closes observable
amplitude in simulation. DPS can inject only what the denoiser can produce.

**5a. Operator diversity. Established.**
A child 128-channel montage (HBN, 136 subjects) adds a row space disjoint from
LEMON's: union rank 185 = 58 + 127, dark 390 to 263.

**5b. Population conditioning. Bounded.**
A wider subspace is not a filled one. Joint range-null EM on both corpora is
flat on the scalar spectral metric (LEMON 3.22 to 3.24, HBN 5.65 to 5.63)
because adults at 3.8 uV and children at 10.3 uV conflict. Per-block population
FiLM gives each corpus its own branch, but on the Phase 1 base the EM trajectory
shows no stable gain: after four iterations LEMON sits at 3.31 (worse than base;
best 3.09 at iteration 1) and HBN at 5.10 (best 4.98 at iteration 3); two more
iterations swing to 2.59 / 6.45 and then 2.92 / 5.04. On the broadband base
(claim 8) both branches descend together over four iterations with no swing.
Three seeds (run 2026-10-10) size that swing: the four-iteration endpoints are
LEMON 3.31 / 2.60 / 2.55 and HBN 5.10 / 6.37 / 6.62, so the branches end
anti-correlated and the endpoint standard deviation (0.35 LEMON, 0.67 HBN)
exceeds every single-run delta ever reported on this base. The best-per-branch
snapshot is reproducible: LEMON best 2.75 +- 0.24 and HBN best 5.13 +- 0.20
against bases 3.22 and 5.63, so the refinement does improve each population,
but only if each branch is taken at its own best iteration. An EMA of the
weights smooths LEMON (2.80, 2.72) and not HBN (5.82, 6.28). Bounds: 24 windows
per corpus; the no-swing behaviour on the broadband base is one seed.

**6. Utility: realism and transfer to real EEG. Established for realism, bounded for transfer.**
Realism. With the refined conditioned prior as the edit denoiser, spectrum
log-distance to real falls by 0.23 to 0.29 (LEMON) and 0.03 to 0.09 (HBN) at a
cost of 4 to 8 focality points, and the HBN branch fails the focality gate at
sigma_edit 6. Against real held-out subjects the aperiodic exponent error falls
40% on LEMON (0.81 to 0.48) and 50% on HBN (0.67 to 0.33), and MMD over the
real-vs-real null falls from 3127x to 2026x and from 2146x to 1927x.
Transfer. In simulation, pretraining an encoder on the corpus beats scratch on a
spatial task, 0.424 [0.395, 0.453] vs 0.336 [0.308, 0.366], with about 5x label
efficiency; scrambling topography drops it to 0.203; the temporal task is at
chance for every arm. On real HBN (3463 held-out windows from 21 subjects, 3
pretraining seeds, 3 probe seeds, subject-level bootstrap CIs, run 2026-10-09)
the arms score as follows, sex balanced accuracy / age Pearson r:

| Pretraining corpus | Sex | Age r |
|---|---|---|
| scratch | 0.710 | 0.335 |
| pink 1/f sources through L | 0.803 | 0.520 |
| pink sources at the real exponent | 0.787 | 0.492 |
| base prior from noise | 0.731 | 0.421 |
| base prior, edit path | 0.756 | 0.444 |
| refined prior, edit path (the corrector) | 0.745 | 0.435 |
| base prior, spectrum tilted, no diffusion | 0.731 | 0.396 |
| real HBN | 0.785 | 0.512 |

Synthetic pretraining transfers: every synthetic arm beats scratch. The
corrector does not add transfer: at a fixed edit path the refined prior is
within noise of the base prior on both targets (sex -0.011 [-0.032, +0.003],
age -0.009 [-0.070, +0.063]), the edit path itself adds +0.025 [+0.005, +0.043]
on sex only, and the earlier +0.052 age gain (which compared arms differing in
both prior and path, with window-level CIs) does not replicate (+0.015 [-0.034,
+0.099]). Subject-level CIs are about four times wider than the window-level
ones the earlier runs reported. Bounds: one real dataset per population; 21
held-out subjects.

**7. Biophysics beyond the lead field. Negative with the Phase 1 and broadband simulators; parity with the alpha-tamed simulator (claim 9) and on the focal clinical target (claim 12).**
The cheap control wins. Random per-parcel 1/f sources projected through the
same lead field, with no neural mass model, pretrain better than every Phase 1
simulator arm on both targets (base minus pink: sex -0.072 [-0.118, -0.028],
age -0.100 [-0.170, -0.034]) and match real pretraining. The encoder normalizes
each window by one RMS scalar, so amplitude cannot explain this. The spectra
can: the simulator arms carry an alpha peak 2 to 3 log10 units above the
aperiodic line (real: 0.37) on a steep spectrum, so masked reconstruction is
easy (loss 0.08 to 0.10) and teaches little, while broadband arms are hard
(0.13 to 0.28) and transfer. With the broadband base of claim 8 the gap halves:
base minus pink sex -0.038 [-0.077, -0.006], age -0.071 [-0.130, -0.030]; base
minus exponent-matched pink is within noise on both. The verdict depends on the
pretext task (`scripts/26_pretext_compare.py`, run 2026-10-11 and 12 on the
same cached corpora and probes for all three simulators). Under a contrastive
pretext tuned so its loss does not saturate (batch 256, temperature 0.5, 300
epochs), real pretraining is the best arm on both targets (0.80 / 0.41), it
beats the pink control on sex in every cache (+0.053 to +0.061, CIs above
zero), and the simulator arms sit between the two, never below pink. Under a
future-block forecast pretext with a horizon inside the decoder's receptive
field, every arm transfers weakly (0.69 to 0.75 / 0.35 to 0.42) and no
synthetic contrast clears zero. Masked reconstruction remains the pretext with
the strongest transfer (real upper bound 0.785 / 0.512 against 0.80 / 0.41
contrastive and 0.72 / 0.42 forecast), and it is the only pretext under which
the pink control beats a simulator. The defensible statement is that the pink
advantage is specific to masked reconstruction and to simulators with the
alpha excess; the alpha-tamed simulator of claim 9 is never below the control
under any pretext and ties it under masked reconstruction across three seeds. Bounds: one
encoder, one real dataset, and a first contrastive configuration (batch 64,
temperature 0.1) that overfit its 1024 windows and is reported only as a
cautionary comparison.

**8. A less-lowpass base prior. Established for realism, parity for transfer.**
Adding asynchronous 1/f background at the source level (fraction 0.3 of
background power, exponent 1.5, calibrated so the clean projected scalp
exponent is 1.81 against the real 1.78) and retraining for 6000 steps gives a
base prior whose generated scalp exponent is 1.59 (real 1.62 LEMON, 1.76 HBN)
against 2.43 before. MMD over null falls to the lowest values to date: base
2581x / 2188x, corrector 1493x / 1851x. Refinement on it is monotone over four
iterations for both populations (LEMON 4.26 to 3.90, HBN 10.04 to 9.61 on the
scalar metric; that metric sits higher than on the Phase 1 base because it is
dominated by the alpha-to-low-frequency balance, not the tail). Transfer
improves (base 0.765 / 0.450 against 0.731 / 0.421) to parity with the
exponent-matched control. Bounds: refinement now overshoots the exponent (1.82
to 1.86); the alpha peak stays about 2 log10 units above the aperiodic line
against 0.37 real, which is the remaining spectral mismatch; the validation loss
floor rises (0.40 vs 0.13) because the background is unpredictable by design.
Dark reference under the union operator: the broadband simulator pool sits at
3.28 and the retrained prior's own samples at 2.87, again about 13% below its
simulator; refinement moved dark RMS from 2.87 to 3.06 (LEMON branch) and 3.11
(HBN branch), about halfway to the pool anchor, the same convergence seen on
the Phase 1 base and not erosion.

**9. An alpha-tamed base prior. Established on realism; parity on transfer, three seeds.**
Why the simulated alpha peak is about 50 times too dominant was measured
before it was changed (`scripts/27_alpha_diagnostic.py`): the background
parcels are already mutually incoherent at alpha, an incoherent sum reproduces
the scalp peak, and the excess is each Jansen-Rit background parcel's own
alpha-over-aperiodic ratio. Neither a background gain nor a per-parcel phase
jitter can change that, and the jitter's whole effect is a wrap-around
artifact. The only lever is the broadband fraction, which has to reach about
0.95 of background power; a background gain of 0.25 then restores patch
dominance (`configs/phase5_alpha.yaml`: fraction 0.95, exponent 1.5, gain
0.25; calibrated alpha peak +0.67 against the real +0.44, scalp exponent 1.68,
focality 37). The retrained prior's generated scalp has alpha +0.63 (real
+0.37) and exponent 1.58. On the real downstream test, sampled from noise, three training seeds score
0.804 / 0.551, 0.782 / 0.500 and 0.804 / 0.501 (mean 0.797 / 0.517, seed sd
0.011 / 0.024) against the pink control's 0.803 / 0.520, the exponent-matched
control's 0.787 / 0.492, and real pretraining's 0.785 / 0.512. Every paired
contrast against the controls and against real pretraining includes zero in
two of the three seeds; the first seed's age advantage (+0.060 over the
exponent-matched control, +0.039 over real pretraining) did not replicate. The
generated corpora of the three seeds have alpha +0.61 to +0.63 and exponents
1.58 to 1.73. Realism:
the refined prior sampled from noise lands at exponent 1.70 / 1.72 (real 1.62
/ 1.76) with the alpha centre frequency matched, and the corrector reaches the
lowest MMD to date (1396x / 1859x null). Bounds: with starting windows drawn with replacement from about 400 held-out
simulator windows, the edit path cost sex accuracy in two of three seeds; with
1024 distinct starts from the training split (run 2026-10-13) it is within
noise of sampling from noise on age in all three seeds and on sex in two, with
a residual -0.022 [-0.044, -0.005] on sex in seed 0; refinement adds nothing at a fixed path, so the
corrector no longer earns its place on this test; the
background is now 95% shaped noise with a weak 11 Hz alpha (real 9 Hz), so the
simulator's remaining contribution is the focal patches and the spatial
structure of the lead field.

**10. Collapse resistance of the refinement loop. Tested over ten generations; partially supported, with a mechanistic caveat.**
Six arms retrained the alpha-tamed prior on their own output for ten
generations at the same M-step strength (`scripts/28_collapse.py`, run
2026-10-13 to 14): self-consuming, naive EM, range-null EM, whole-space mixing
with 25% simulator windows, a projector-only partner (self samples with the
dark part replaced by simulator windows), and an evaluation-noise arm that
sets the tolerance. No arm collapsed classically. The self-consuming arm
inflated its variance 17% in ten generations, an amplitude ratchet from
sampler bias, and lost diversity; the naive loop's generated spectrum drifted
(aperiodic exponent error 0.07 to 0.69); mixing and the projector-only arm
lost 10 to 12% of their variance; range-null's dark variance ended nearest the
simulator anchor (0.97 of the pool level against 0.62 to 0.85 for the others)
and its distance to real LEMON fell most (MMD 0.667 to 0.525) while its
exponent error rose modestly (0.07 to 0.14). Downstream utility was unchanged
for every arm within subject-level CIs, as expected from a probe that
normalizes amplitude. The script's own decision is "not yet a remedy" because
range-null's dark variance was still converging at generation ten rather than
pinned within the 1% noise floor. The caveat: observable and dark variance
moved together in every arm, and the projector-only arm's dark variance fell
although its dark targets were simulator windows, so the learned model does
not hold the dark subspace independently of its overall gain. The anchor
level range-null reaches may be its real-data targets' amplitude pulling the
whole output up, not a dark-specific pin. Bounds: one base prior, one seed,
ten generations, an M-step too weak to produce classical shrinkage.

**11. A slower, less resonant background regime. Established on realism; parity on transfer, one seed each before and after the decimation fix.**
The frequency shift comes from lower background gains, not from the rate
constants: scaling the rate constants alone at fixed gains is a time stretch
that lowers the loop gain and flips the background into a 5 Hz spike-wave
regime, measured on isolated columns and in-network
(`scripts/29_calibrate_regime.py`), so the simulator now carries per-parcel
rate constants but uses them at their defaults. A background with excitatory
gain 2.2 to 2.8, inhibitory gain 14.5 to 18.5 and drive 220 to 420 resonates
at 9.0 Hz with a per-parcel alpha-over-aperiodic ratio of +1.11 against +3.63
at the Phase 1 point; a background gain of 5.3 restores its amplitude (RMS
2.73 against 2.75) and the Phase 1 focality (45); a 0.6 broadband floor then
puts the clean scalp alpha at +0.62 at 9 Hz with exponent 1.60
(`configs/phase6_regime.yaml`). The retrained prior's generated scalp has
alpha +0.42 against the real +0.37 and exponent 1.54, the closest spectral
match of any prior. On the downstream test, sampled from noise, it scores
0.790 / 0.498 against the pink control's 0.803 / 0.520 and real pretraining's
0.785 / 0.512, with every paired contrast including zero; its edit path with
distinct starts costs nothing (+0.004 / +0.001). Bounds: one training seed;
parity is now the consistent outcome for every spectrally calibrated
simulator on this masked-reconstruction test. Found 2026-10-15 while auditing
claim 12: every window of this corpus, and so every sample of this prior,
starts with a coherent onset transient (first sample about 10 times the
steady source RMS, about 17% of a source window's energy in its first three
samples, 6% at the scalp under the CHB-MIT montage) because the anti-alias decimation zero-padded the Jansen-Rit output
before its millivolt standing offset was removed, and the 5.3 background gain
amplified the step; the Phase 5 corpus (gain 0.25) is clean. The simulator now
edge-replicates (`tests/test_invariants.py`), and `data/regime_clean` is the
same configuration re-simulated without the transient. Because the broadband
floor is referenced to the background RMS, which the transient had inflated
by about half, the clean corpus's floor is about a third weaker: under the
CHB-MIT montage its alpha ratio is +0.76 against +0.58 for the simulator
windows and +0.61 against +0.41 for the background alone, so the floor must be
recalibrated before this prior is retrained. Retrained on a re-simulation of
the clean configuration with the floor recalibrated to fraction 0.80
(`data/phase6b`, `configs/phase6b.yaml`, 2026-10-15 to 16, `runs/phase6b/`): the
recalibration returns the scalp alpha to +0.61 at 9 Hz with exponent 1.59
(the calibration script's own rule proposed 0.70; 0.80 was chosen to match
the transient-laden corpus's +0.615), the generated scalp under the HBN montage
has alpha +0.39 (real +0.37) and exponent 1.53, and the transfer is 0.792 /
0.519 against the pink control's 0.803 / 0.520, the exponent-matched control's
0.787 / 0.492 and real pretraining's 0.785 / 0.512, every contrast including
zero (prior minus pink -0.011 [-0.043, +0.013] / -0.001 [-0.029, +0.022];
edit path with distinct starts -0.003 / -0.005; real minus prior -0.007 /
-0.007). The transient did not set the parity; the numbers above are the
transient-laden prior's and stand as recorded. The Phase 5 prior, whose
corpus is free of the transient, scores within +0.004 / +0.011 of the
transient-laden prior on the seizure target (claim 12).

**12. A target the lead field alone cannot serve: seizure detection in real clinical EEG. Parity with the shaped-noise control, so nothing beyond the lead field; real EEG wins on CHB-MIT and leads on Siena, so the test is not saturated.**
Ictal versus interictal 2 s windows of real scalp EEG from patients with focal
epilepsy, scored across held-out patients: CHB-MIT (23 paediatric patients, 18
bipolar derivations, 19,901 windows of which 4,638 ictal) and Siena (14
adults, 19 average-referenced electrodes, 3,413 windows, 768 ictal). Ingest
(`scripts/30_seizure_ingest.py`, from PhysioNet's AWS mirror): seizure-bearing
records only (125 from the 24 CHB-MIT cases, with chb21 merged into chb01 as
the same child; 25 Siena records, at most two per patient), the annotated
seizures as ictal segments, interictal windows from random 40 s chunks at
least five minutes from any seizure in the same record and capped at three
times the record's ictal windows, 1 to 45 Hz at 250 Hz, and any window with a
channel above 3 mV peak to peak dropped (14% of Siena's candidate ictal
windows against 2% of its interictal ones; 18 and 17 windows on CHB-MIT).
Every synthetic arm goes through the dataset's own lead field, the
19-electrode 10-20 forward model differenced into CHB-MIT's bipolar pairs or
average-referenced for Siena; the Siena simulator and prior arms are the
CHB-MIT source draws re-projected, so only the real data and the pink
controls differ between the two databases. The simulator's active patches are
its spike and seizure regimes, so the raw simulator against the same
simulator with no patches isolates the epileptiform dynamics, and the raw
simulator against exponent-matched pink sources isolates everything the
neural mass model adds beyond the lead field and a 1/f spectrum. Pretraining
and probing as claim 6: masked-block reconstruction on 1,024 windows per arm
for 150 epochs, the real arm re-drawn per fold from the training-fold
patients, frozen encoder, class-weighted linear probe, edit path at sigma_edit
4; five folds over patients so every patient is held out once, eight
pretraining seeds, three probe seeds, per-patient AUROC averaged over patients
(the pooled AUROC keeps the ordering: real 0.744 / 0.782 against 0.689 to
0.703 / 0.748 to 0.772 for the synthetic arms), and a bootstrap over patients
and pretraining seeds jointly on shared draws (`scripts/31_focal_transfer.py`,
run 2026-10-15 after the two defects of experiment 10 were fixed;
`runs/phase7/focal_{chbmit,siena}_v2.json`).

| Pretraining corpus | CHB-MIT AUROC | Siena AUROC |
|---|---|---|
| scratch | 0.691 | 0.704 |
| pink 1/f sources through L | 0.704 | 0.773 |
| pink sources at the real exponent (1.14 / 1.31) | 0.717 | 0.772 |
| simulator, background only (no patches) | 0.713 | 0.783 |
| simulator with its spike and seizure patches | 0.717 | 0.764 |
| 9 Hz regime prior from noise | 0.714 | 0.766 |
| 9 Hz regime prior, edit path on the simulator windows | 0.716 | 0.773 |
| alpha-tamed prior from noise | 0.718 | 0.777 |
| real interictal EEG of the training-fold patients | 0.763 | 0.798 |

Joint CI half-widths are about 0.05 on the arms, 0.02 to 0.03 on the
synthetic-versus-synthetic contrasts and up to 0.04 on Siena's contrasts
against scratch or real. Simulator minus exponent-matched pink: +0.000
[-0.025, +0.028] on CHB-MIT, -0.008 [-0.033, +0.017] on Siena. Patches minus
no patches: +0.004 [-0.021, +0.029] and -0.019 [-0.046, +0.006] (patient-only
CI [-0.038, -0.002]), seven of eight seeds negative on Siena, where the
no-patch simulator is the best synthetic arm. The 9 Hz prior minus the raw
simulator, from noise or by the edit path: within 0.009 on both datasets,
every joint CI including zero and at most six of eight seeds agreeing on the
sign; the alpha-tamed prior sits +0.001 / +0.013 above the raw simulator.
Real minus the exponent-matched control: +0.046 [+0.021, +0.072] on CHB-MIT
(eight of eight seeds, 19 of 23 patients) and +0.026 [-0.012, +0.068] on
Siena (above zero on the patient-only bootstrap, 11 of 14 patients, 0.016
over the best synthetic arm). On balanced accuracy the real advantage is
+0.026 [+0.007, +0.046] on CHB-MIT and +0.007 [-0.022, +0.034] on Siena, and
the patches contrasts are +0.001 and -0.007. Synthetic pretraining beats
scratch by about 0.07 on Siena and by 0.01 to 0.03 on CHB-MIT, where only the
exponent-matched control's gain clears zero (+0.027 [+0.001, +0.050]). The
simulator corpus sits at exponent 1.62 with an alpha ratio of +0.76 against
the real interictal -0.24 / -0.11, so the control, not the simulator, is
spectrally matched to these corpora; matching the simulator corpus to the real
spectrum by a fixed filter leaves it tied with the equally matched control
(0.723 against 0.723, three pretraining seeds, one probe seed, CPU replicate on
the first run's corpora), the reverse, pink sources shaped to the simulator's
spectrum, ties as well (0.715 against 0.719), and spectral distance to real
does not predict AUROC across the synthetic arms. The test is not saturated:
real data wins it on CHB-MIT and leads on Siena. Why the patches do nothing was
audited on the first run's corpora and windows (scripts and numbers in
`runs/phase7/audit/`): the patches are visible at the scalp (median 23 to 24%
of a window's energy under both montages, 61% on the best channel, unchanged
by the edit path), but in a 2 s window a Jansen-Rit spike or seizure patch is
a smooth rhythmic oscillation (source-level excess kurtosis -0.8), and the
real ictal windows are not spiky either (max-channel excess kurtosis 2.0
ictal against 2.3 interictal). The strongest ictal cue in these windows is
amplitude, which per-window log-RMS alone separates at per-patient AUROC
0.82 / 0.83 and which the encoder's RMS normalization removes;
amplitude-free band powers under the same folds and probe score 0.68 / 0.74,
about what the synthetic encoders reach, band powers plus log-RMS 0.81 /
0.86, above the real-pretrained encoder, and the aperiodic exponent alone is
near chance per patient (0.48 / 0.56) with a sign that differs between the
databases. Appending log-RMS to the frozen embeddings (one seed) lifts every
arm to 0.85 to 0.90 and leaves the simulator at or below the control (+0.007
/ -0.028 [-0.056, -0.008]). Bounds: masked-reconstruction pretraining, one
encoder, amplitude-normalized windows, two databases that share their
synthetic samples; the raw-simulator arms use the clean corpus, whose
broadband floor is about a third weaker than the one the 9 Hz prior was
trained on (claim 11), and that prior carries the decimation transient on both
paths while the alpha-tamed prior, whose corpus is free of it, scores within
+0.004 / +0.011 of it, so the transient does not set the priors' parity. The
first run (`runs/phase7/focal_{chbmit,siena}.json`, three seeds, patient-only
CIs) gave the same reads on CHB-MIT, but on Siena the 50 Hz leak had put the
real arm at 0.725, below every synthetic arm (-0.065 [-0.112, -0.021] against
the control), the no-patch simulator below the control (-0.035 [-0.054,
-0.018]) and the patches contrast at +0.020; the re-ingest reversed all three.
Replication with the clean prior (2026-10-16,
`runs/phase7/focal_{chbmit,siena}_v3.json`): the 9 Hz prior retrained on the
clean corpus with its floor recalibrated (claim 11), raw-simulator arms drawn
from that corpus, the same protocol and seeds. CHB-MIT / Siena per-patient
AUROC: simulator with patches 0.719 / 0.777, background only 0.711 / 0.780,
prior from noise 0.709 / 0.766, edit path 0.723 / 0.774, alpha-tamed prior
0.718 / 0.778, exponent-matched control 0.717 / 0.772, real 0.763 / 0.798.
Simulator minus control +0.002 [-0.020, +0.023] / +0.005 [-0.024, +0.037];
patches minus none +0.008 [-0.012, +0.032] / -0.003 [-0.023, +0.018]; each
prior minus the raw simulator at most 0.011; real minus control +0.046
[+0.021, +0.072] / +0.026 [-0.012, +0.068]. Every pre-registered contrast
keeps its joint-CI verdict (the Siena patches contrast's patient-only CI,
below zero in the main run, is [-0.011, +0.006] here). The CHB-MIT arms of
this replication are the Siena run's source draws re-projected, the reverse
of the main run.

## Experiments run on 2026-10-09 to 2026-10-16

1. **Cheap non-biophysical control, plus a base-prior-edit arm and a
   spectral-only arm**, in `scripts/23_b3_controls.py`. Outcome: claims 6 and 7.
2. **References and seeds.** The Stage 0 dark-variance fractions are persisted
   (`scripts/11`); the pool dark RMS under each real operator is measured
   (`scripts/24_dark_reference.py`, claim 4); best-per-branch snapshots and an
   EMA shadow were added to `scripts/18`. Refinement seeds 1 and 2 on the Phase
   1 base: outcome in claim 5b (endpoints not reproducible, best-per-branch
   snapshots are).
3. **Less-lowpass base prior**, `configs/phase4_broadband.yaml` with the
   calibration in `scripts/25_calibrate_broadband.py`. Outcome: claim 8.
4. **Alpha-tamed base prior** (2026-10-11 to 12), diagnosis in
   `scripts/27_alpha_diagnostic.py`, knobs in the simulator, setting in
   `configs/phase5_alpha.yaml`. Outcome: claim 9.
5. **Second and third pretext tasks** (2026-10-11), `scripts/26_pretext_compare.py`
   on the cached corpora. Outcome: claim 7.
6. **Seeds and edit-path starts** (2026-10-12 to 13): two more training seeds
   of the alpha-tamed prior, and edit-path starts drawn without replacement
   from the training split. Outcome: claim 9.
7. **Collapse test** (2026-10-13 to 14), `scripts/28_collapse.py`, six arms
   over ten generations. Outcome: claim 10.
8. **Slower, less resonant background regime** (2026-10-14), per-parcel rate
   constants in the simulator, `scripts/29_calibrate_regime.py`,
   `configs/phase6_regime.yaml`. Outcome: claim 11.
9. **A target the lead field alone cannot serve** (2026-10-15): ictal versus
   interictal windows of real scalp EEG from focal-epilepsy patients (CHB-MIT
   and Siena, `scripts/30_seizure_ingest.py`), with the raw simulator, the
   simulator without its epileptiform patches, three priors and shaped-noise
   controls as pretraining arms (`scripts/31_focal_transfer.py`). Outcome:
   claim 12.
10. **Two defects found by auditing experiment 9** (2026-10-15): a decimation
    edge transient in every simulated window (fixed in the simulator, clean
    corpus `data/regime_clean` from `configs/phase6_clean.yaml`; the Phase 6
    prior retrained on a recalibrated clean corpus as Phase 6b on 2026-10-15
    to 16 lands at the same parity on both targets, claims 11 and 12), and a
    50 Hz mains leak in the first Siena ingest (filter transition band
    narrowed, both datasets re-ingested). Outcome: the numbers in claim 12
    are from the corrected rerun.

## What is next

- Done 2026-10-12 and 13: two more training seeds put claim 9 at parity with
  the control, not above it; drawing the edit-path starts from the training
  split without replacement removes the edit path's age penalty and most of
  its sex penalty.
- Done 2026-10-14: the 9 Hz regime prior (claim 11) lands at the same parity.
- Done 2026-10-15: the focal clinical target (claim 12). Seizure detection in
  real clinical EEG is not saturated (real EEG beats every synthetic arm on
  CHB-MIT and leads on Siena), yet the simulator's epileptiform patches add
  nothing and every synthetic arm sits within 0.01 of the shaped-noise control
  on two databases. The shortfall is on the synthetic side.
- Done 2026-10-16: the Phase 6 prior retrained on a re-simulation of the
  clean configuration with the floor recalibrated (fraction 0.80,
  `configs/phase6b.yaml`) lands at the same parity on sex and age and on seizure
  detection (claims 11 and 12).
- Give the probe something the lead field cannot supply and the simulator
  might. Restoring amplitude to the probe is not it: appending log-RMS to the
  frozen embeddings lifts every arm to 0.85 to 0.90 and leaves the simulator
  at or below the control. The target itself has to change: seizure onset or
  lateralization from the Siena labels, or a source-space task on simulated
  labels.
- Test dark-specific control directly: train on targets whose dark and
  observable amplitudes are scaled independently and check whether the model's
  output follows each; then a longer collapse run (20 or more generations)
  with an M-step strong enough to produce classical shrinkage.
- Fix the contrastive pretext (larger batch, stronger augmentation) so its
  loss does not saturate, and judge the transfer verdict across pretexts again.
- A same-population second montage (adult 128-channel resting data beside
  LEMON) to test operator diversity without the adult/child confound.
- Reopen imaging only if a retrained prior concentrates, against sLORETA 0.889
  on 387 windows and 44 mm dispersion.

## What the project does not claim

Source imaging from real scalp, or any inverse competitive with sLORETA. That
the full 448-dimensional prior can be learned from scalp. That the dark subspace
is correct: only that range-null refinement pins it to the simulator pool in
its training targets; whether the learned model holds it independently of its
overall gain is open (claim 10). Closure of the realism gap. Added
biology from editing with the base prior. That the neural mass model adds
pretraining utility beyond the lead field and a broadband spectrum: with the
alpha-tamed simulator it reaches parity with that control and with real-data
pretraining across three seeds on real sex and age, and on seizure detection
in real clinical EEG its epileptiform patches add nothing while real EEG beats
every synthetic arm on CHB-MIT and leads on Siena (claim 12). That any Phase 3 delta on the Phase 1 base exceeds
run-to-run variation. Any result on more than one real dataset per population
for the sex and age target; the seizure target has two databases.

## Paper

A full draft, built around the control, is in `paper/paper.md` (figures in
`paper/figures/`, tables in `paper/tables/`, both regenerated by
`scripts/32_paper_figures.py`; the writers' open questions in
`paper/OPEN_QUESTIONS.md`, the verified corrections in `paper/REVISIONS.md`).
Every number in it carries an HTML comment naming its result file.

A condensed manuscript for submission (about 4,700 words of main text against
the draft's 10,000, plus a short appendix) is in `paper/condensed/`: `main.tex`,
`refs.bib` and the compiled `main.pdf`. Its three tables and three figures are
rebuilt from the result files by `scripts/33_condensed_figures.py`. Its
hand-made-feature audit was rerun on the corrected ingest on 2026-11-27
(`scripts/34_seizure_feature_audit.py`, `runs/phase7/audit/features_*_v2.json`).
CHB-MIT is unchanged; Siena moved from the first-ingest numbers quoted in
claim 12 and in `paper/paper.md`: log-RMS alone 0.834 to 0.862, amplitude-free
features 0.740 to 0.787, both together 0.862 to 0.886, and the correlation of
spectral distance with AUROC from -0.11 / -0.07 to +0.29 / -0.25 (seven arms,
neither distinguishable from zero). The restored-amplitude probe and the
spectrum-matching counterfactuals were not rerun. The bibliography was written
from memory and then checked entry by entry against publisher and index
records on 2026-11-30.

## Pipeline and scripts

Results under `runs/` and corpora under `data/` are gitignored; every number in
this file was read from those files between 2026-10-08 and 2026-10-16. Run everything with
`uv run python scripts/<name>.py` from the repo root.

| Script | Purpose | Result file |
|---|---|---|
| `01_simulate.py` | Build the forward operator and simulate the NMM source corpus | `data/sources-{train,val,test}.h5` |
| `02_train.py` | Train the diffusion prior over source windows | `runs/{name}/ckpt.pt` |
| `03_evaluate.py` | Phase 1 validation: realism, source recovery, head-model mismatch | `runs/phase1/report.json` |
| `03b_loccond_eval.py` | Phase 1b location-conditioning diagnostic | `runs/phase1_loccond/loccond_report.json` |
| `04a_concentration_gate.py` | Can lowering sigma_max concentrate the prior without a retrain? | `runs/phase1/concentration_gate.json` |
| `04b_localization_ci.py` | Linear baselines with bootstrap CIs on 387 emitting windows | `runs/phase1/localization_ci.json` |
| `04c_coherence_floor.py` | Operator PSF resolution floor | `runs/phase1/coherence_floor.json` |
| `04d_denoiser_vs_sigma.py` | Where the denoiser stops holding focal structure | `runs/phase1/denoiser_vs_sigma.json` |
| `04e_sampler_sweep.py` | Steps and churn sweep | `runs/phase1/sampler_sweep.json` |
| `05a_gen_calibration.py` | G0: calibrate the conditional generator | `runs/phase1_loccond/g0_calibration.json` |
| `05b_posthoc_rescale.py` | G0: close the background gap post hoc | `runs/phase1_loccond/g0_posthoc_rescale.json` |
| `05c_montage_derisk.py` | G1 de-risk: alternate-montage lead fields | log only |
| `06_generate_corpus.py` | G1: labeled multi-montage corpus (--sigma-edit selects the SDEdit path) | `data/corpus/g1.h5` |
| `07_validate_corpus.py` | G2: corpus validation | `data/corpus/g2_validation.json` |
| `08_make_downstream.py` | G3: simulated labeled downstream windows | `data/downstream_biosemi128.h5` |
| `09_pretrain_fm.py` | G3: masked-reconstruction pretraining, one arm per call | `runs/g3/encoder_*.pt` |
| `10_probe_eval.py` | G3: frozen linear probes with CIs | `data/g3_probe.json` |
| `11_phase3_feasibility.py` | Phase 3 Stage 0: identifiability and operator diversity | `runs/phase3/stage0_feasibility.json` |
| `12_phase3_dryrun.py` | Stage 2 dry-run: range-null EM on a simulated shift | `runs/phase3/stage2_dryrun.json` |
| `13_lemon_ingest.py` | LEMON eyes-closed ingestion | `data/lemon_ec.h5` |
| `14_lemon_realism.py` | Base prior vs real LEMON scalp | `runs/phase3/lemon_realism.json` |
| `15_lemon_refine.py` | Range-null EM on real LEMON | `runs/phase3/lemon_refine.json` |
| `16_hbn_ingest.py` | HBN resting-state ingestion | `data/hbn_rest.h5` |
| `17_ensemble_refine.py` | Two-operator (LEMON + HBN) refinement | `runs/phase3/ensemble_refine.json` |
| `18_conditioned_refine.py` | Population-conditioned refinement (per-block FiLM) | `runs/phase3/conditioned_refine*.json, conditioned_prior*.pt` |
| `19_sdedit.py` | SDEdit from NMM starts: focality vs sigma_edit | `runs/phase3/sdedit.json` |
| `20_sdedit_conditioned.py` | Corrector: SDEdit with the refined conditioned prior | `runs/phase3/sdedit_conditioned.json` |
| `21_gen_benchmarks.py` | B1 scalp MMD and B2 aperiodic slope vs real | `runs/phase3/gen_benchmarks*.json` |
| `22_downstream_real.py` | B3 transfer to real HBN sex and age | `runs/phase3/downstream_real.json` |
| `23_b3_controls.py` | B3 with controls: pink-source, base-prior-edit, spectral-only arms, seeds, subject CIs | `runs/phase3/b3_controls.json` |
| `24_dark_reference.py` | Pool and base-prior dark RMS under the real operators | `runs/phase3/dark_reference.json` |
| `25_calibrate_broadband.py` | Sweep broadband fraction, floor exponent, background gain and jitter; report exponent, alpha peak, focality | `runs/phase4/broadband_calibration.json`, `alpha_calibration*.json` |
| `26_pretext_compare.py` | Masked, contrastive and forecast pretexts on the cached B3 corpora, same probes and contrasts | `runs/phase4/pretext_compare.json`, `runs/phase5/pretext_*.json` |
| `27_alpha_diagnostic.py` | Why the simulated alpha peak is too dominant: coherence, amplitude, or per-parcel resonance | `runs/phase4/alpha_diagnostic.json` |
| `28_collapse.py` | Multi-generation self-retraining of the prior: self, naive, range-null, mix, projector-only and noise arms | `runs/phase5/collapse.json` |
| `29_calibrate_regime.py` | Sweep the Jansen-Rit background regime (gains, drive, rate constants) for alpha frequency and resonance | `runs/phase6/regime_calibration*.json` |
| `30_seizure_ingest.py` | Download (PhysioNet AWS mirror) and window CHB-MIT or Siena scalp EEG into ictal / interictal 2 s windows with the montage spec | `data/{chbmit,siena}/windows*.h5` |
| `31_focal_transfer.py` | Focal clinical target: pretraining arms through the dataset's lead field, per-patient AUROC under patient cross-validation, joint patient + seed bootstrap | `runs/phase7/focal_{chbmit,siena}*.json` |
| `32_paper_figures.py` | Rebuild every paper table and figure from the result files (CPU) | `paper/tables/*.md`, `paper/figures/*.png` |
| `33_condensed_figures.py` | Rebuild the condensed manuscript's tables and figures from the result files (CPU) | `paper/condensed/tables/*.tex`, `paper/condensed/figures/*.pdf` |
| `34_seizure_feature_audit.py` | Hand-made-feature audit of the seizure target on the corrected ingest: log-RMS and amplitude-free probes, real-window kurtosis, spectral distance against AUROC (CPU) | `runs/phase7/audit/features_{chbmit,siena}_v2.json` |

## Record: Phases 2 to 3 (July 22 to September 1, 2026)

| Stage | Scripts | Finding |
|---|---|---|
| Phase 2 Stage 0 | 04a to 04e | No sampler setting concentrates the prior. The denoiser holds focality to sigma 10 and snaps diffuse at 20; sampling starts at 80. sLORETA AUC 0.889 [0.875, 0.902] on 387 windows; linear PSF floor 35 mm, oracle dispersion 44 mm. |
| Concentration retrain | `configs/phase2_concentrate.yaml` | Raising p_mean moves the competence edge but not the samples (unconditional focality 7.9 to 9.0; conditional arm worse). Negative. |
| G0 calibration | 05a, 05b | Guidance tunes the peak but background haze is pinned at 1.24x real at every weight. Off-patch rescale fixes it (1.25x to 1.00x, focality overlap 0.34 to 0.72). |
| G1, G2 corpus | 06, 07 | 2000 windows across 5 montages, peak-in-patch 99.6%, 418 of 448 peak parcels. |
| G3 downstream | 08 to 10 | Pretraining on the corpus beats scratch on a spatial task, 0.424 vs 0.336 (CIs disjoint); topography-scrambled ablation 0.203; temporal task at chance for every arm. |
| Phase 3 Stage 0 | 11 | Intrinsic dimension about 355 exceeds every montage rank. A 12-operator ensemble reaches union rank 380; the dark subspace is deep midline. |
| Stage 2 dry-run | 12 | Range-null EM holds dark RMS at the pool level while learning observable structure (0.51 to 0.66); naive EM sits 0.5 below the pool. Observable amplitude not closed by either. |
| LEMON refinement | 13 to 15 | Spectrum log-distance 3.23 to 2.41, amplitude 2.75 to 3.19 uV toward real 3.79; naive EM shrinks its dark output 14%. One seed, 48 windows. |
| Operator diversity | 16, 17 | Union rank 185 = 58 + 127 (disjoint); dark 390 to 263. Joint unconditional EM flat (adult 3.8 uV vs child 10.3 uV conflict). |
| Population conditioning | 18 | Per-block FiLM. Four iterations: LEMON 3.22 to 3.31 (best 3.09 at iter 1), HBN 5.65 to 5.10 (best 4.98 at iter 3). Six iterations swing to 2.59 / 6.45 then 2.92 / 5.04. |
| SDEdit | 19 | Focality 36.5 at sigma_edit 6.8 (from noise 7.9, noise-only control 1.5), hit@1 1.0, diversity 0.86. Usable band 2.3 to 6.8. |
| Corrector | 20 | Refined conditioned prior as edit denoiser: LEMON LSD gain +0.23 to +0.29, HBN +0.03 to +0.09, focality kept to sigma_edit 4. |
| Real benchmarks | 21, 22 | B1/B2: corrector MMD 2026x / 1927x null (base 3127x / 2146x), aperiodic error 0.81 to 0.48 and 0.67 to 0.33. B3 sex 0.659 / 0.758 / 0.749 / 0.792 and age r 0.353 / 0.418 / 0.470 / 0.523 (scratch / base / corrector / real). Six-iteration prior plateaus on the edit path. |
| Thesis experiments (2026-10-09) | 23 to 25, 18 with seeds, `configs/phase4_broadband.yaml` | Pink 1/f sources through L pretrain better than every Phase 1 simulator arm (sex 0.803 vs 0.731, age r 0.520 vs 0.421; paired subject CIs exclude 0); refinement adds nothing at a fixed edit path. Broadband base prior: scalp exponent 1.59 (real 1.62/1.76), lowest MMD to date (corrector 1493x/1851x), monotone refinement, transfer at parity with the exponent-matched control. Dark reference: pool 3.60 vs prior 3.19 under LEMON; the "+0.49 DRIFTS" was convergence to the anchor. Seeds 1 and 2 on the Phase 1 base: endpoints swing (LEMON 3.31 / 2.60 / 2.55, HBN 5.10 / 6.37 / 6.62, sd 0.35 / 0.67), best-per-branch snapshots reproducible (LEMON 2.75 +- 0.24, HBN 5.13 +- 0.20). |
| Alpha taming and pretexts (2026-10-11 to 12) | 25 to 27, `configs/phase5_alpha.yaml` | The alpha excess is each background parcel's own resonance, not coherence or amplitude; only the broadband fraction moves it (0.95 needed). Alpha-tamed prior from noise, three seeds: sex 0.797 +- 0.011 / age 0.517 +- 0.024 vs pink 0.803 / 0.520 and real 0.785 / 0.512 (parity; the seed-0 age win did not replicate); edit path costs sex accuracy in two of three seeds with repeated test-split starts, within noise with distinct train-split starts (seed-0 sex -0.022 remains); corrector MMD 1396x / 1859x. Pretexts: pink's edge is specific to masked reconstruction, but contrastive and forecast barely transfer. |
| Collapse test (2026-10-13 to 14) | 28 | Ten generations, six arms, same M-step strength: no classical collapse; self-consuming inflates 17% and loses diversity; naive EM's exponent error 0.07 to 0.69; mix and projector-only lose 10 to 12%; range-null's dark variance ends nearest the anchor (0.97 of pool) with the best MMD gain (0.667 to 0.525). Observable and dark variance co-move in every arm, so the model does not hold the dark subspace independently of its gain. |
| 9 Hz regime (2026-10-14) | 29, `configs/phase6_regime.yaml` | Per-parcel rate constants added but unused: rate scaling at fixed gains flips the background to 5 Hz spike-wave. Lower gains (A 2.2 to 2.8, B 14.5 to 18.5, p 220 to 420) give 9 Hz at +1.11 resonance; gain 5.3 restores amplitude; floor 0.6. Prior from noise: sex 0.790 / age 0.498, parity with pink 0.803 / 0.520 and real 0.785 / 0.512; corpus alpha +0.42 vs real +0.37, exponent 1.54; edit path costs nothing. |
| Focal clinical target (2026-10-15) | 30, 31, `configs/phase6_clean.yaml` | Seizure detection across held-out patients, CHB-MIT (23) and Siena (14), per-patient AUROC, 8 pretraining seeds, joint patient + seed CIs: every synthetic arm 0.704 to 0.718 (CHB-MIT) and 0.764 to 0.783 (Siena); simulator minus exponent-matched pink +0.000 / -0.008; patches minus no patches +0.004 / -0.019; real interictal EEG 0.763 / 0.798 beats every synthetic arm on CHB-MIT (+0.046, CI above zero) and leads on Siena (+0.026, joint CI includes zero). Audit: the patches carry 23% of scalp energy but no spike morphology; the strongest ictal cue is amplitude, which the encoder normalizes away. Two defects found and fixed: a decimation onset transient in every Phase 6 simulated window (simulator fixed, clean corpus simulated) and a 50 Hz leak in the first Siena ingest, which had put real pretraining below every synthetic arm there. |
| Clean 9 Hz prior (2026-10-15 to 16) | 29, 01, 02, 23, 31, `configs/phase6b.yaml` | Floor recalibrated for the fixed decimation (fraction 0.80: scalp alpha +0.61, exponent 1.59; the script's own rule proposed 0.70), corpus re-simulated, prior retrained (val loss 0.597); the CHB-MIT seizure arms re-run by hand re-projecting the Siena run's source draws. Sex 0.792 / age 0.519, parity with pink 0.803 / 0.520 and real 0.785 / 0.512; seizure detection with all synthetic arms regenerated: simulator minus control +0.002 / +0.005, patches minus none +0.008 / -0.003, real minus control +0.046 / +0.026, the same reads as the transient-laden prior. |

## Record: Phase 1 and 1b (July 2026), verbatim

The text below is the original README, kept as written. Its "Status" and
"next thing to try" sections are superseded by the thesis above.

### Pipeline

```
scripts/01_simulate.py    fsaverage head model -> lead field L
                          Jansen-Rit NMM -> data/sources-{train,val,test}.h5
scripts/02_train.py       diffusion prior over source windows -> runs/{name}/ckpt.pt
scripts/03_evaluate.py    realism + source recovery + cross-head-model -> runs/{name}/report.json
```

```bash
uv sync --extra dev
uv run python scripts/01_simulate.py --config configs/phase1.yaml   # ~16 min
uv run python scripts/02_train.py    --config configs/phase1.yaml   # ~2.8 h (6000 steps)
uv run python scripts/03_evaluate.py --config configs/phase1.yaml
uv run python -m pytest tests/ -q
```

### The pieces

| Module | Role |
|---|---|
| `forward/leadfield.py` | Builds `L` (64 electrodes × 448 parcels) from the fsaverage template via MNE. Fixed physics, never trained. |
| `simulate/jansen_rit.py` | Coupled Jansen-Rit neural mass model, batched on GPU. |
| `simulate/connectome.py` | Geometric surrogate connectome + conduction delays. |
| `simulate/dataset.py` | Samples regimes/patches, writes the HDF5 corpus. |
| `models/score_net.py` | The **only** learned component: U-Net over time + graph conv over cortex. |
| `models/diffusion.py` | EDM preconditioning, loss, Heun sampler. |
| `projection.py` | `x = L·s + η` and the measurement-noise model. |
| `generate.py` | Generation direction: sample prior → project → paired data. |
| `inverse/dps.py` | Inverse direction: diffusion posterior sampling. |
| `inverse/baselines.py` | MNE / sLORETA linear inverses, as comparators. |
| `evaluation/` | Localization, distributional realism. |

### Key facts established while building

These were **measured**, not assumed, and several contradict the obvious guess.

**The inverse problem is genuinely ill-posed, by design.** `aparc_sub` (448
parcels) is the default rather than `aparc` (68). With 64 electrodes and an
average reference, `rank(L) = 63` either way — but 68 parcels leaves a null
space of 5, while 448 leaves **385**. That is the "many sources, few sensors"
regime the prior has to carry. It also means `cond(L)` is a meaningless ~1e16;
the null-space dimension is the number that matters.

**NMM regimes must be tuned inside the coupled network, not on isolated
columns.** An isolated column at `A=5.0, B=40` gives sharp spikes (kurtosis
8.1). Embedded in the network, coupling from firing background neighbours lifts
its effective drive out of the low-drive band the regime needs, and it collapses
below kurtosis 2.2 — ending up *smaller and smoother* than the background it is
meant to stand out from.

**Connectome density is load-bearing.** Parcels tile the cortex at ~10mm
spacing, so neighbour count grows as cutoff². At a 60mm cutoff each parcel
averages input from ~124 others and the coupling term becomes a *global mean
field*, which washes out local dynamics and destroys the epileptiform regimes
(patch kurtosis 27 → 3.5). At 30mm the median in-degree is 27 (~6% density) and
they survive.

**Jansen-Rit has a large DC offset that must be removed.** `y1 - y2` sits at a
standing ~+15 nA·m for alpha and ~−6 for epileptiform regimes, with the signal
riding on top. It is not a physiological dipole — real EEG is AC-coupled — and
left in it both projects to a DC scalp potential no recording has and swamps the
prior's input (the offset is ~6× the fluctuation of interest). It also silently
inflates pooled kurtosis (3.04 vs a true 2.22), which is how an early tuning
pass talked itself into the wrong parameters.

**The measurement noise fixes the simulator's spectral flaw.** Clean `L·s` has a
−4.8 log-log slope; real EEG is −1 to −2. Jansen-Rit is a lowpass system, and
the broadband floor real EEG shows is largely asynchronous background activity —
so generating correlated noise by projecting *random cortical activity through
the same `L`* both gives the right spatial correlation (0.40 inter-channel, vs
0.02 for white sensor noise) and brings the slope to −2.4 (−1.7 at 0 dB SNR).

**13.5% of "active" patches never ignite.** The simulator labels a parcel active
by *intent*; Jansen-Rit has a quiescent fixed point, and patches that land there
emit less power than background (5th percentile: 0.04× background, vs ~39× for
those that fire — whether they ignite depends on network drive, median K=6.2 vs
3.1). Scoring an inverse solver on finding a source that emits no field is not a
hard test but an impossible one. `effective_active_mask` separates intent from
detectability; against it the oracle scores AUC **0.999** rather than 0.874,
which is the clearest sign the *label*, not the method, was at fault. Both are
worth reporting — intent is the clinically meaningful target.

**Memory, not FLOPs, sets the architecture.** Backprop stores every
intermediate, and a 2-hop graph conv holds `x`, `A@x`, `A²@x` plus projections —
~2.8 GB per block, ~42 GB over the net, an instant OOM on 12 GB. Gradient
checkpointing is not optional here. Batch 16 needs 13.8 GB, which does *not*
OOM: it silently spills to shared host memory and collapses to 35 s/step, a 20×
slowdown that looks like a hang.

**The prior learns realism long before it learns focality — and focality is what
matters.** This is the main Phase 1 finding. At 1.86 M parameters the prior
reproduces the spectra (log-spectral distance 0.10 decades), the topography
(inter-channel correlation 0.935), the per-parcel amplitude (std 3.15 vs 2.77
nA·m) and even the per-window peak (34.4 vs 34.4 nA·m) — while generating
sources that are *far too diffuse*:

| | max/median parcel power | parcels holding 50% of power |
|---|---|---|
| NMM (real) | 41.0 | 44 / 448 |
| prior (generated) | 6.3 | 126 / 448 |

Every scalp-space metric passes because both a focal and a diffuse source go
through the same `L` and yield plausible-looking topographies. But a prior that
cannot express a focal patch cannot let the posterior find one, and DPS
localizes at chance (AUC ~0.5 at every `zeta` from 0.001 to 1) even though its
guidance is demonstrably working — the relative data residual falls to 0.344,
the noise floor at these SNRs. **DPS fits the data and still fails to localize**,
which is exactly what 385 null dimensions plus a diffuse prior predicts.

**It is not a capacity problem.** The obvious diagnosis — 1.86 M parameters is
small for a 448×500 field — is wrong, and testable in one step. Hand the
denoiser a *real* focal source plus noise and it reconstructs the focality
essentially exactly:

| input | max/median power | rel. error |
|---|---|---|
| real source (target) | 40.2 | — |
| `denoise(s + noise)`, σ=0.05 | 40.4 | 0.001 |
| `denoise(s + noise)`, σ=0.50 | 41.4 | 0.013 |
| `denoise(s + noise)`, σ=1.00 | 42.6 | 0.029 |

The network represents focal structure fine. It can *preserve* focality when the
noisy input still contains it; what it does not do is **create** it when
sampling from pure noise, where the trajectory must break symmetry and choose
*where* the source goes. That distinction — preserve vs. create — is where the
Phase 1 risk actually lives.

So the suspect list is the sampling trajectory and the objective's balance
across noise levels — *not* model size, and not the operator plumbing. One
hypothesis worth testing directly: the EDM training distribution (σ ~
lognormal(−1.2, 1.2)) puts under 0.2% of its mass above σ=10 while sampling
*starts* at σ=80. That is standard EDM practice and works for images, but images
have nothing like a 6-of-448 sparse support to localize.

**Validation loss cannot referee this, and a seeded validation is why we know.**
`edm_loss` draws its noise levels from a log-normal, so an unseeded 128-sample
validation is far noisier than it looks. Holding the *model fixed* and varying
only the loss-draw seed gives spread 0.034 on `val_loss` and **0.186** on
`val_loss_sigma_hi` — larger than the 0.031 / 0.052 spreads seen *across
training*. An earlier version of this note read a "monotonic degradation at high
σ" off four unseeded points; it was noise, and the claim is withdrawn. What
survives is only that total validation loss is flat near 0.14 from step 1000 on.
`evaluate` now seeds its draws so successive validations score identical sigmas
and the curve compares models rather than random draws.

One further point: `evaluation.realism.focality` belongs in any source-prior
evaluation. Scalp-space metrics are structurally blind to this, and the
focality gap is measured on generated samples directly — it does not depend on
the validation curve at all.

### Status

Phase 1 is a **de-risking exercise**, and its claims are correspondingly narrow:

- "Realistic" here means *distributionally close to held-out NMM simulation*,
  not to real clinical EEG. The prior has only ever seen the simulator's
  manifold. Value over the simulator is a Phase 3/4 question, not one this
  phase can answer.
- The connectome is a **geometric surrogate**, not tractography. Swapping in a
  real connectome touches only `simulate/connectome.py`.
- The head-model mismatch test is real but mild: it is dominated by a gain
  change (27% relative Frobenius, but per-parcel topography cosine still
  0.992), which is what skull-conductivity error actually does. A stronger test
  would use a different subject's anatomy entirely.
- The "spike" regime produces ~4 Hz **rhythmic spike-and-wave**, which is real
  absence/focal morphology, not the sparse isolated interictal spike. It is
  distinguished from the seizure regime by asymmetry (|skew| 0.37 vs 0.14)
  rather than kurtosis.
- sLORETA is a **strong** baseline here (median peak error 0.0mm, AUC 0.896 vs
  the oracle's 0.999). DPS is unlikely to beat it on median peak error; the
  places to look are the p90 tail, spatial dispersion, and the thing a linear
  inverse structurally cannot offer — a calibrated posterior over `p(s|x)` when
  385 of 448 source dimensions are unconstrained by the data.

#### Measured results (6000-step prior, `runs/phase1/report.json`)

Source recovery, matched head model, scored against `effective_active_mask`
(n=15 windows with an emitting source):

| method | peak err (median) | p90 | hit@20mm | detection AUC | dispersion | rel. residual |
|---|---|---|---|---|---|---|
| oracle | 0.0mm | 0.0 | 100% | 0.999 | 44.7mm | — |
| chance | 55.5mm | 89.1 | 0% | 0.460 | 56.3mm | — |
| MNE | 16.5mm | 92.4 | 53% | 0.751 | 51.6mm | — |
| **sLORETA** | **0.0mm** | 72.6 | 67% | **0.928** | 50.8mm | — |
| **DPS** | 41.7mm | 85.9 | 20% | **0.570** | 57.1mm | **0.380** |

Distributional realism, generated vs held-out simulation (n=64): log-spectral
distance 0.25 decades, spectral slope −2.25 vs −2.40, peak-to-peak 15.3 vs 18.2
µV, inter-channel correlation **0.995**, covariance Frobenius 0.096. MMD 0.114
against a null of −0.003 — i.e. still distinguishable, and the band breakdown
says why: theta 0.073 vs 0.238, alpha 0.792 vs 0.582. Too little theta and too
much alpha is the *same* defect seen from scalp space, because the ~4 Hz
spike-wave lives in the focal patches the prior under-generates.

#### What Phase 1 has and hasn't shown

**Shown.** The loop closes and every piece is verified end-to-end: a fixed lead
field, an NMM corpus with ground truth, a trained source prior, generation
through `L`, DPS inversion through the same `L`, and calibrated metrics (oracle
0.0mm / AUC 0.999; chance 0.460). Generated scalp EEG is close to held-out
simulation on every scalp-space measure, and the DPS guidance provably works —
its residual falls to 0.380, the noise floor at these SNRs.

**Not shown.** Useful source recovery. DPS reaches AUC 0.570 against chance
0.460 and sLORETA's 0.928: barely above chance, and well behind a linear
inverse that costs one matrix multiply. It *fits the data* and still fails to
localize, which is exactly what 385 null dimensions plus a diffuse prior
predicts.

This is the honest Phase 1 verdict, and it is what the phase was for: the risk
is now *located*. It is not the operator-in-the-loop idea (plumbing confirmed by
the residual), and it is not model capacity (the denoiser reconstructs real
focal sources at rel_err 0.001). It is that the sampling trajectory does not
create focal structure from noise.

**The next thing to try** — superseded by the Phase 1b diagnostic below, which
answered the question these steps were guessing at. Kept for the record: the
ranking below was wrong in its second item, and the trajectory measurement in
item 1 is what produced the correction.

1. Attack the sampling trajectory, since that is where spatial support gets
   decided. Concretely: log `focality` *along* the trajectory to find the σ at
   which the sampler commits to a diffuse mode; raise `p_mean` so training
   covers the σ range sampling starts from; lower `sigma_max` toward the data's
   real scale.
2. ~~Reweight the objective toward high-amplitude parcels~~ — see Phase 1b: given
   the location, the patch already reaches 83% of real peak power, so it is not
   under-generated and this is not the binding constraint.
3. Only then re-sweep `zeta` and re-run the comparison against sLORETA. Tuning
   guidance against a prior that cannot express the target is wasted effort.

---

### Phase 1b — the location-conditioning diagnostic

    uv run python scripts/02_train.py  --config configs/phase1_loccond.yaml
    uv run python scripts/03b_loccond_eval.py --config configs/phase1_loccond.yaml \
        --n 256 --cfg-n 64 --amp

**Question.** Is the diffuse-prior failure a *location-selection* problem (the
sampler has no reason to prefer any one location and hedges across all of them)
or a *representation* problem (it cannot build a focal source at all)?

**Method.** Identical to the unconditional prior in every respect — architecture,
dataset, EDM schedule, 6000 steps, batch 8, seed — except the score net also
receives a location condition `c`: a geodesic Gaussian bump (σ_geo 12 mm) over
the parcels that actually ignited, injected both as a stem input plane and as
per-parcel FiLM in all 17 blocks. Conditioning dropout of 0.15 makes the *same
weights* serve as their own unconditional baseline, which removes the
"different run" confound, and makes the model CFG-ready.

Cost matched the baseline: 1.95 M params (vs 1.86 M), 1.64 s/step, 7.07 GB peak.

#### Result: outcome A (`runs/phase1_loccond/loccond_report.json`)

Focality of generated sources, n=256 (guidance arms n=64); real target 41.9:

| arm | max/median | parcels@50% | hit@1 | log-spec dist | MMD (null) |
|---|---|---|---|---|---|
| unconditional | 5.73 | 125 | — | 0.248 | 0.093 (−0.000) |
| **conditional w=1** | **27.95** | 77 | **98.8%** | 0.091 | 0.007 (−0.000) |
| conditional w=2 | 37.81 | 52 | 100% | 0.065 | −0.004 (−0.003) |
| conditional w=4 | 45.53 | 32 | 98.4% | 0.046 | −0.004 (−0.003) |
| *real NMM* | *41.89* | *51* | — | — | — |

Told where to put the source, the model puts it there: the peak parcel lands
**inside the conditioned patch 98.8% of the time** (chance 0.4%), with median
*and* p90 geodesic error of 0 mm. Focality recovers 61% of the gap at w=1 and
89% at w=2. So the deficit is location-selection, and the unconditional prior
can be kept.

**Scalp-space realism cannot referee this.** At w=4 the sources are visibly
*over*-focal (45.5 / 32 parcels against real 41.9 / 51) while MMD and
log-spectral distance are the best of any arm. That is the original Phase 1
finding reasserting itself — a too-focal and a correct source pass through the
same `L` — and it means over-sharpening must be judged against real *focality*,
never against MMD. On that basis w=2 is the sweet spot and w=4 overshoots.

#### What the trajectory shows (and corrects)

`focality` along the reverse trajectory peaks at σ≈26 and then falls ~3.6×,
which looks like the sampler losing the source. Logging the ratio's numerator
and denominator separately shows it is not:

| | peak power (nA·m²) | background median | ratio |
|---|---|---|---|
| real NMM | 334 | 7.63 | 43.0 |
| unconditional, final | **54.8** | 10.38 | 5.3 |
| conditional, final | **278** | **10.10** | 27.1 |

Peak power on the conditional trajectory rises *monotonically* 32 → 278 and
never falls; the ratio drops only because background is filled in (0.62 → 10.10)
at the same time. This splits the failure in two:

* **Unconditional failure = patch amplitude.** Peak reaches 54.8 against real
  334 — **6× too weak**. Its background is roughly right. Not told where, the
  model does not build the source at all.
* **Conditional residual = background excess.** Peak reaches 278, **83% of
  real**. Background sits at 10.10 against 7.63, **32% too high**. Correcting
  only the background would give 278/7.63 = 36.4 of the real 43.

This is why the old item 2 above is struck out: loss reweighting toward
high-amplitude parcels targets a patch that under-generates, and given the
location the patch does not under-generate. The residual is background
over-generation, a different and smaller target.

#### Caveats

* Outcome A says CFG/schedule *can* restore focality; it does not show DPS
  clearing sLORETA's AUC 0.928. That is the next measurement, and it is not run
  here.
* The unconditional arm (5.73) is weaker than the separately-trained Phase 1
  prior (7.91) because at 15% dropout it saw the unconditional task a fraction
  as often. It is the right *control* (shared weights) but is not the same
  object as the baseline; both are reported.
* Guidance arms are n=64, so their MMD carries more variance than the n=256 arms.
* `val_loss` here is not comparable to `runs/phase1/history.json`: `evaluate()`
  now re-seeds per batch so the conditional and unconditional arms see identical
  sigmas. The in-run pair (0.1480 vs 0.1492 at step 6000) is comparable; the
  cross-run numbers are not.
* The conditional/unconditional val-loss gap (~1%) is **not** good evidence
  either way. Active parcels are 1.6% of parcels but carry 26% of the power, and
  knowing *where* a patch is does not predict its waveform — so the achievable
  gap is not bounded tightly enough to read. Focality on generated samples is
  the load-bearing measurement, which is why it is primary.
