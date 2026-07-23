# BioDiff — Forward-Operator-Guided Diffusion for Paired Source–Scalp EEG

Phase 1 implementation of the concept note *"Forward-Operator-Guided Diffusion for
Paired Source–Scalp EEG Generation"*.

The central bet: the map from cortical sources to scalp electrodes,
`x = L·s + η`, is **linear and known**, so it does not need to be learned. That
collapses the problem to learning one object — a diffusion prior over cortical
source activity `p(s)` — with the fixed lead field `L` bridging it to scalp
space in both directions:

- **Generate:** `s ~ p(s)` → `x = L·s + η` → emit paired `(s, x)` with exact
  physical consistency and ground-truth labels.
- **Image:** given real `x`, use `L` as the measurement operator to sample
  `p(s | x)` by diffusion posterior sampling.

**Phase 1 scope** is the fully-simulated MVP: prove the core loop at low risk.
Everything here is simulation; no real EEG is involved. See *Status* below for
what is and isn't established.

## Pipeline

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

## The pieces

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

## Key facts established while building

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

## Status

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

### Measured results (6000-step prior, `runs/phase1/report.json`)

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

### What Phase 1 has and hasn't shown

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

## Phase 1b — the location-conditioning diagnostic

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

### Result: outcome A (`runs/phase1_loccond/loccond_report.json`)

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

### What the trajectory shows (and corrects)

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

### Caveats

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
