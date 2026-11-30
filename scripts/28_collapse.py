"""Model collapse under self-retraining: is range-null refinement a remedy?

    uv run python scripts/28_collapse.py --smoke                 # tiny end-to-end (+ --resume check)
    uv run python scripts/28_collapse.py --calibrate             # self arm only, 3 generations
    uv run python scripts/28_collapse.py                         # the real run (G=10, probes at 0 and 10)
    uv run python scripts/28_collapse.py --report-only           # re-derive verdict + plot from an existing --out

QUESTION. Does range-null refinement resist model collapse when the prior is
retrained on its own output for many generations, compared with a
self-consuming loop, the naive EM loop, and the standard remedy of mixing in
original data?

ARMS. Every arm starts from the same base checkpoint and, for g = 1..G, builds a
training set of n_self windows according to the arm, runs an M-step on it (same
optimizer, lr, batch and step count as scripts/18), then evaluates the resulting
prior. The E-step arms use 2 x n_refine = n_self windows (n_refine defaults to
n_self/2; a warning is logged when the user sets them inconsistently), so every
arm trains on the same number of windows per generation:

  self        n_self unconditional samples from the arm's current prior -> M-step
              on them. No real data, no projector: the self-consuming loop that
              must show measurable self-consumption DRIFT within the horizon
              (decay, or the sampler-bias amplitude ratchet: inflation), or the
              test is uninformative (see --calibrate).
  naive       E-step: DPS posterior samples of real LEMON (59 ch) and HBN (128
              ch) windows through their own operators -> M-step on the posteriors
              directly (what scripts/15-18 call naive).
  range_null  same E-step; M-step targets = P_obs s_post + (I - P_obs) s_pool
              with the union projector and a pool subset for the dark part
              (`range_null_targets`). --anchor fresh (default) draws that subset
              anew every generation, same size as before; --anchor fixed keeps the
              first B pool windows for every generation, exactly as scripts/18.
  mix         round(n_self (1 - f)) self samples + (n_self - that) fresh pool
              windows (36 + 12 at the defaults, f = --mix-fraction), whole space:
              the standard collapse remedy and the baseline range_null must match
              or beat on decay.
  self_rn     n_self self samples with their dark part replaced by a fresh pool
              subset, P_obs s_self + (I - P_obs) s_pool, no E-step: the
              apples-to-apples projector partner of mix (pool information injected
              through the projector instead of by mixing). It draws its self
              samples with mix's sampling seed, so at g = 1 (both arms still hold
              the base prior) mix's 36 self windows are the head of self_rn's 48:
              the full --sample-batch batches coincide exactly; mix's trailing
              partial batch is drawn with a different shape and need not. From
              g = 2 on the two priors differ, so only the sampling noise is shared.
  eval_noise  the base prior, never trained: one evaluation per generation with a
              FRESH sampling seed (every other evaluation shares one seed, so
              differences between arms at a generation are not sampling noise).
              Its per-metric spread over the generations is the tolerance that
              decides "held" for every family (see DECISION).

PAIRING. naive and range_null share the E-step seed; at g = 1 both still hold the
base prior, so the posterior is computed once and reused by the partner arm.

CONDITIONING. All arms run UNCONDITIONALLY (plain `build_trainable_denoiser` copy
of the base prior per arm; E-step unconditional as scripts/17-18 do). The
population-conditioned denoiser of scripts/18 would double every evaluation and
probe sampling pass and self/mix have no population to condition on. The verdict
says so explicitly: a LEMON-spectrum miss by an E-step arm may be population
conflict (one unconditional prior pulled toward two populations, the scripts/18
finding), not collapse.

METRICS per generation on --sample-n unconditional samples per arm:
  1. per-direction variance along the union row-space basis V_r (observable,
     rank 185) and an orthonormal basis of its complement (dark, 263). The
     HEADLINE reference for BOTH subspaces is the simulator pool (all 185 and all
     263 directions, same footing); the REAL-ANCHORED read is the LEMON-referenced
     ratio: the real LEMON val windows' minimum-norm coefficients (59-channel
     inverse, V_r L^+ x) on the directions with >= --obs-threshold of their energy
     in LEMON's row space AND scalp gain >= --min-gain (0.3) of LEMON's strongest
     direction (L^+ amplifies noise by 1/gain). An HBN-referenced read is stored
     the same way as a secondary; the two populations are never averaged. Also:
     between-window power dispersion CV^2 per direction (variance across windows
     of the per-window coefficient power over its squared mean; catches a prior
     that keeps the pooled variance by producing a few full-amplitude windows
     among near-silent ones, or collapses to near-identical windows), the medians
     relative to the g=0 prior's own values (vs_g0), tail indices vs g=0 = fraction
     of directions whose variance fell below 0.75 and 0.5 of their g=0 value
     (the primary tails; the pool-referenced tails at 0.5 / 2.0 are secondary),
     and for every trained arm the per-direction variance of its M-STEP TARGETS
     (one chunked einsum before the M-step) with the contraction factor =
     median(sample variance / target variance) per subspace.
  2. diversity: mean nearest-neighbour distance and k-NN coverage (Naeem et al.
     2020, k=5) in the `_features` space of the MMD (per-channel log band power
     + log amplitude through the LEMON operator, standardised by the pool) and
     the same on the dark coefficients (V_dark s -> log band powers); the raw
     20-dim PCA of the flattened LEMON scalp is kept as a secondary amplitude
     read (nn_ratio_pca / coverage_pca). NN distances are normalised by a
     same-sized pool subset.
  3. peak-parcel entropy: fraction of the 448 parcels hosting a per-window
     peak-power parcel at least once, and the Shannon entropy of the histogram.
  4. spectrum: scalp aperiodic exponent and alpha peak power through the LEMON
     operator vs real LEMON (fit_aperiodic_peaks of scripts/21); RBF MMD against
     real LEMON and HBN (feature construction of scripts/21), reported RAW with
     the real-vs-real null level alongside (the unbiased null can be <= 0).
  5. amplitude: observable and dark RMS under the union projector.
  6. downstream utility at generations 0 and G (--probe-at; g=0 is the shared
     base prior): --probe-n windows (512 at 32 steps) from noise -> HBN scalp ->
     one masked-reconstruction encoder (scripts/23 pretrain_encoder) -> frozen
     linear probes of real HBN sex (balanced acc) and age (Pearson r), 3 probe
     seeds, SUBJECT-level bootstrap on the same draws as scripts/23. The
     bootstrap vectors are stored per probe record so the g=G vs g=0 difference
     is tested PAIRED on the shared draws. This is a WITHIN-RUN sanity floor,
     not a decision family: the table and plot carry the scripts/23 pink
     (0.803 / 0.520), real-pretraining (0.785 / 0.512) and scratch (0.710 /
     0.335) lines as context (runs/phase5/b3_controls.json when present).

DECISION (final generation vs g=0). Tolerance per family = the eval_noise arm's
largest relative excursion from g=0 over the generations (at least 1%); without
that arm FIXED FALLBACK FLOORS are used and flagged: 10% relative tolerance per
family, learning-signal floors of 10% of the g=0 LEMON MMD / exponent error and
of 10% of |LEMON obs ratio - 1|, tail floors of 0.05 (never 0: otherwise any
infinitesimal change counts as a signal and FROZEN could never trigger).
Collapse here is self-consumption DRIFT, not only decay: the --calibrate run
showed the self arm's variance INFLATING ~6% per generation identically in both
subspaces (an amplitude ratchet from sampler bias), which moves the distribution
away from the data every generation just as decay does. Every family therefore
gets a THREE-WAY change label "held" (|rel| within tol), "decayed" (rel < -tol)
or "inflated" (rel > +tol); the older one-sided `status` is kept beside it. The
pool-referenced ratio families also get an ANCHOR label against the pool level
(ratio 1): "converged" when |ratio - 1| at g=G is within tol (or shrank
monotonically toward 1 from g=0 with the drift settling), "approaching" when it
shrank monotonically but the drift still continues at rate (a ratchet starting
below the pool passes straight through it: not converged), "overshot" when
ratio > 1 + tol at g=G, "under" when ratio < 1 - tol and not moving toward 1;
`pinned` = converged and no longer drifting (what (b) and the signatures test).
Every family also carries the least-squares SLOPE of its
metric over the generations and over the LAST THIRD (max(1, G//3) steps), and
`drift_continues` = the change is beyond tol, the last-third slope keeps the sign
and at least half the rate of the overall slope (a saturating arm settles, a
self-consuming one keeps moving). An arm whose every relative change and
learning signal is inside the noise floor is reported FROZEN: "held" is then
vacuous (the M-step did not move it). range_null is a collapse remedy when (a),
(b), (c) and (d2) hold; (d) is reported alongside:
  (a) the self arm shows self-consumption drift: dark variance (median, or the
      vs-g0 tail at 0.75 exceeding the noise arm's tail by 25% of the directions)
      or a diversity family decayed OR inflated beyond the floor, with the drift
      NOT saturating (slope sign and rate maintained over the last third);
  (b) projector control on the ANCHOR: naive's dark variance drifts (either
      direction, not pinned to the pool) where range_null's dark is pinned to
      the pool level (converged and no longer drifting);
  (c) range_null shows a LEARNING signal beyond the noise floor: its
      LEMON-referenced observable ratio moves toward 1 from g=0, or LEMON MMD /
      exponent error improve by more than the eval-noise spread of that metric;
  (d) range_null is not worse than mix on DECAY-ONLY drift max(0, -rel) on every
      decision family (slack = that family's tolerance), with one exception: the
      projector arms move their OBSERVABLE variance toward real by design (mix
      does not), so on the observable-variance family a decrease counts as decay
      only when the arm's final LEMON-referenced obs ratio is below 1 - tol (it
      overshot the real reference); the observable dispersion family has no
      real-referenced read and is excluded from (d). Dark families, dark
      dispersion and the diversity families are compared as they are;
  (d2) range_null's dark pool ratio at g=G is nearer 1 than mix's and self_rn's
      (ties within the dark-variance tolerance count: self_rn is the same
      projector mechanism and is EXPECTED to converge in the dark).
Expected signatures, stated in the verdict: self and mix drift past the pool
level without bound (ratchet up or decay down) in both subspaces; range_null
pins the dark to the pool and learns the observable; self_rn converges in the
dark (its dark part IS a pool subset) and drifts in the observable (self
samples). UNINFORMATIVE is raised only when the self arm neither decays nor
inflates beyond the floor on dark variance / diversity (or is FROZEN); a self
arm that moved but saturated fails (a) without that label. spec_ok (LEMON MMD
and exponent error both improved beyond the floor) is a reported component, not
a criterion. self_rn vs mix is reported the same way as (d). The JSON keeps every
earlier verdict key (a_self_decays, b_projector_control, self_collapses_on, ...
with their decay-only meaning) and adds a_self_drifts, b_projector_anchor,
d2_dark_anchor_nearest, range_null_is_remedy_decay_rule (the earlier rule) and
the per-family change / trajectory / anchor records.

Generation-major order (every arm finishes generation g before any arm starts
g+1), JSON written after every arm-generation and per-arm checkpoints under
--ckpt-dir (eval_noise has none: its model is the base prior). --resume continues
from --out and the checkpoints; checkpoints are honoured only when the report
was actually loaded from --out (otherwise they are stale and ignored, with a log
line), and a checkpoint whose metrics are missing from the JSON is re-scored
(train_set 're-scored', build/M-step times 0). --calibrate runs only the self
arm for 3 generations; it is calibrated when the self arm drifts beyond the
eval-noise floor in EITHER direction by generation 3: |obs vs-g0 median - 1| AND
|dark vs-g0 median - 1| above 0.1 (decay below 0.9 = classic collapse; inflation
above 1.1 = sampler-bias ratcheting, the prior's amplitude creeping up every
generation; both are self-consumption drift), otherwise raise --m-steps or LOWER
--n-self (keeping n_refine = n_self/2). --report-only re-derives the verdict,
the plot and (when the self arm is present) the calibration report from an
existing --out without touching any model.

CHANGES (Oct 2026, two independent reviews):
  * decision rule (a)-(d) above with the FROZEN label and the unconditional note;
    one-sided variance statuses; decay-only comparison with mix; probe families
    dropped from the decision and tested paired vs g=0 with the scratch line.
  * tails vs g=0 at 0.75 / 0.5 are the primary tails; CV^2 dispersion family;
    M-step target variance + contraction factor; eval_noise pseudo-arm sets the
    per-metric tolerance (default --arms now has six arms).
  * mix is size-matched to n_self (36 self + 12 pool at the defaults, was 48 + 16);
    n_refine defaults to n_self/2; --anchor {fixed,fresh} (default fresh, was the
    fixed scripts/18 head of the pool); new self_rn arm; naive/range_null share
    the E-step seed and the g=1 posterior.
  * headline observable ratio is pool-referenced over all 185 directions
    (obs_ratio_pool_median; was a mixed real/pool reference); the LEMON read uses
    --min-gain 0.3 (was 0.1); diversity is measured in the MMD feature space and
    on dark coefficients (nn_ratio / coverage; the PCA read is *_pca).
  * probes default to generations 0 and G (was 0/5/10); downstream panel is
    labelled within-run; verdict prints the downstream table with CIs.
  * resume uses r.get() in the ETA block, re-scored records carry zero build/M
    times, stale checkpoints are ignored without a loaded report.
  * MMD panel plots the raw values with the null level as a line (no log axis).
  * smoke batch sizes shrink only after the device is resolved (config device +
    CUDA fallback), so a CPU smoke keeps batch 8.
  * --report-only; runtime estimate covers the six-arm default.
  * review fixes: non-zero fallback floors without the eval_noise arm; (d)
    exempts observable learning (overshoot rule, obs dispersion excluded);
    checkpoints of arms absent from the loaded report are ignored; self_rn
    shares mix's sampling seed; n_refine warning also for an odd default;
    JSON carries null, never NaN/Infinity (m_loss, peak memory, rel_change).
  * collapse = DRIFT, not only decay (after --calibrate showed the self arm
    INFLATING ~6%/generation in both subspaces: sampler-bias ratchet): three-way
    change labels, pool-anchor labels, per-family slopes + last-third saturation
    test; criteria (a) either direction + non-saturating, (b) on the anchor,
    new (d2) anchor comparison vs mix / self_rn; DECISION = a, b, c, d2 ((d)
    reported alongside); --calibrate passes on |vs-g0 - 1| > 0.1 either way.
    Verdict-only: no trajectory key changed, earlier verdict keys kept.
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import glob
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from biodiff.config import load_config  # noqa: E402
from biodiff.evaluation.realism import _features, welch_psd  # noqa: E402
from biodiff.fm import MaskedAutoencoder, block_mask  # noqa: E402
from biodiff.forward.leadfield import load_or_build  # noqa: E402
from biodiff.generate import sample_sources  # noqa: E402
from biodiff.inverse.refine import (  # noqa: E402
    as_projector_tensor,
    build_trainable_denoiser,
    e_step,
    free_cuda,
    m_step,
    range_null_targets,
    row_space_projector,
    set_requires_grad,
    subspace_rms,
)
from biodiff.projection import project_to_scalp  # noqa: E402

log = logging.getLogger("collapse")

LEMON_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "C3",
    "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "AFz", "P7", "P3", "Pz", "P4",
    "P8", "PO9", "O1", "Oz", "O2", "PO10", "AF7", "AF3", "AF4", "AF8", "F5", "F1",
    "F2", "F6", "FT7", "FC3", "FC4", "FT8", "C5", "C1", "C2", "C6", "CP3", "CPz",
    "CP4", "TP8", "P5", "P1", "P2", "P6", "PO7", "PO3", "POz", "PO4", "PO8",
]
HBN_CHANNELS = [f"E{i}" for i in range(1, 129)]
ARMS = ["self", "naive", "range_null", "mix", "self_rn", "eval_noise"]
E_ARMS = ("naive", "range_null")            # E-step arms (share the E-step seed)
S_ARMS = ("self", "mix", "self_rn")         # self-sampling arms
ARM_OFFSET = {"self": 1, "naive": 2, "range_null": 3, "mix": 4, "self_rn": 5, "eval_noise": 6}  # seed separation
E_STEP_SEED_OFFSET = 200                    # one offset for both E-step arms: paired DPS noise
COLORS = {"self": "C3", "naive": "C1", "range_null": "C0", "mix": "C2", "self_rn": "C4", "eval_noise": "0.55"}
PEAK_BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 13.0), "beta": (15.0, 30.0)}
# scripts/23 reference lines (runs/phase5/b3_controls.json), used when that file is absent
REF_CONTROLS = {"pink_synth": {"sex_bacc": 0.803, "age_r": 0.520}, "real_pretrain": {"sex_bacc": 0.785, "age_r": 0.512},
                "scratch": {"sex_bacc": 0.710, "age_r": 0.335}}
# a-priori per-step costs from the scripts/18 phase5 run (GPU otherwise idle, batch 8): 384 samples x 32 steps
# = 1474 s; one EM iteration 2560 s = that eval + 48 windows x 32 DPS steps + 400 M-steps at ~1.7 s (the
# batch-8 training step of scripts/02 takes 1.63 s on this GPU). On a shared GPU expect 2-3x more.
PRIOR_COST = {"sample_s_per_win_step": 1474.0 / (384 * 32), "dps_s_per_win_step": (2560.0 - 1474.0 - 400 * 1.7) / (48 * 32),
              "m_step_s": 1.7, "probe_fixed_s": 60.0}
HELD_TOL = 0.10   # fallback tolerance when the eval_noise arm is absent (also scales the fallback signal floors)
FALLBACK_TAIL_FLOOR = 0.05  # fallback vs-g0 tail floor when the eval_noise arm is absent
MIN_TOL = 0.01    # floor of the eval_noise tolerance (float noise)
TAIL_FRAC = 0.25  # tail decay: a quarter of the directions below 0.75 x g0 beyond the noise arm's own tail
TAIL_THRESHOLDS = {"075": 0.75, "05": 0.5}
CALIBRATION_DRIFT = 0.10  # --calibrate passes when |vs-g0 median - 1| exceeds this on obs AND dark by generation 3, either direction
DRIFT_RATE_FRAC = 0.5     # drift "continues" when the last-third slope keeps the sign and at least this fraction of the overall slope
PINV_RCOND = 1e-10  # minimum-norm inverse cutoff, same relative tol as row_space_projector
CONDITIONING_NOTE = ("all arms are UNCONDITIONAL (scripts/17 regime): a LEMON-spectrum miss by an E-step arm may be "
                     "population conflict (one prior pulled toward LEMON and HBN at once), not collapse")


# --- operators, corpora, pool -------------------------------------------------------
def build_operator(cfg, montage, channels):
    fwd = load_or_build(dataclasses.replace(cfg.forward, montage=montage, channels=channels),
                        cfg.paths.cache_dir)
    fwd.L = fwd.L - fwd.L.mean(axis=0, keepdims=True)
    names = [c.decode() if isinstance(c, bytes) else c for c in fwd.ch_names]
    reidx = np.array([channels.index(c) for c in names])
    return fwd, reidx


def load_corpus(path, channels, reidx, n_refine, n_real, rng):
    """(E-step windows from the train split, reference windows from the val split); draw order as scripts/18."""
    with h5py.File(path, "r") as f:
        assert [c.decode() if isinstance(c, bytes) else c for c in f.attrs["ch_names"]] == channels
        split = f["split"][:]
        tr = np.flatnonzero(split == 0); va = np.flatnonzero(split == 1)
        ri = np.sort(rng.choice(tr, size=min(n_refine, len(tr)), replace=False))
        vi = np.sort(rng.choice(va, size=min(n_real, len(va)), replace=False))
        x_ref = f["x"][ri][:, reidx].astype(np.float32)
        x_real = f["x"][vi][:, reidx].astype(np.float32)
    return x_ref, x_real


def union_bases(L_stack, tol=1e-10):
    """Orthonormal bases of the union row space V_r (rank, P) and of its complement (P - rank, P)."""
    _, S, Vh = np.linalg.svd(L_stack, full_matrices=True)
    rank = int((S > S[0] * tol).sum())
    return Vh[:rank].astype(np.float64), Vh[rank:].astype(np.float64), rank


# --- spectral helpers (scripts/21) ------------------------------------------------
def fit_aperiodic_peaks(psd_mean: np.ndarray, freqs: np.ndarray, fit=(2.0, 45.0)) -> dict:
    """FOOOF-lite (local copy of scripts/21_gen_benchmarks.py): aperiodic log-log slope
    (exponent) fit excluding peak bands, then oscillatory peaks as the residual above
    the aperiodic line in each band."""
    b = (freqs >= fit[0]) & (freqs <= fit[1])
    lf, lp = np.log10(freqs[b]), np.log10(psd_mean[b] + 1e-30)
    excl = np.zeros(b.sum(), bool)
    for lo, hi in PEAK_BANDS.values():
        excl |= (freqs[b] >= lo) & (freqs[b] <= hi)
    slope, offset = np.polyfit(lf[~excl], lp[~excl], 1)
    ap = slope * lf + offset
    resid = lp - ap
    out = {"exponent": float(-slope), "offset": float(offset)}
    for name, (lo, hi) in PEAK_BANDS.items():
        m = (freqs[b] >= lo) & (freqs[b] <= hi)
        i = int(np.argmax(resid[m]))
        out[f"{name}_cf"] = float(freqs[b][m][i])
        out[f"{name}_pw"] = float(resid[m][i])  # log10 power above aperiodic
    return out


def mmd_rbf(a: np.ndarray, b: np.ndarray) -> float:
    """`biodiff.evaluation.realism.mmd_rbf` (unbiased RBF MMD^2, pooled standardization, median
    bandwidth) with the pairwise distances taken via the Gram trick: the library version
    materialises an (n+m, n+m, d) array, ~9 GB for 1216 windows x 768 HBN features."""
    ab = np.vstack([a, b]).astype(np.float64)
    mu, sd = ab.mean(0), ab.std(0) + 1e-12
    ab = (ab - mu) / sd
    sq = (ab ** 2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (ab @ ab.T), 0.0)
    np.fill_diagonal(d2, 0.0)
    med = np.median(d2[d2 > 0])
    K = np.exp(-d2 / max(med, 1e-12))
    n, m = len(a), len(b)
    Kaa, Kbb, Kab = K[:n, :n], K[n:, n:], K[:n, n:]
    s_aa = (Kaa.sum() - np.trace(Kaa)) / (n * (n - 1))
    s_bb = (Kbb.sum() - np.trace(Kbb)) / (m * (m - 1))
    return float(s_aa + s_bb - 2 * Kab.mean())


def mmd_null_level(feats: np.ndarray, n_perm=8, seed=0) -> float:
    """MMD between two random halves of the same feature set (the 'indistinguishable' level)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_perm):
        idx = rng.permutation(len(feats)); h = len(idx) // 2
        vals.append(mmd_rbf(feats[idx[:h]], feats[idx[h:2 * h]]))
    return float(np.mean(vals))


# --- downstream probe (verbatim from scripts/23_b3_controls.py) --------------------
def hbn_labels(hbn_h5: Path, hbn_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-window (sex 0=F/1=M/-1=unknown, age float/nan) via the ingest file order."""
    sets = sorted(glob.glob(str(Path(hbn_dir) / "sub-*" / "eeg" / "*task-RestingState_eeg.set")))
    ids = [Path(s).name.split("_")[0] for s in sets]
    sexmap, agemap = {}, {}
    pfile = Path(hbn_dir) / "participants.tsv"
    if not pfile.exists():
        pfile = Path(hbn_dir).parent / "participants.tsv"
    with open(pfile) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sexmap[row["participant_id"]] = row["sex"]
            try:
                agemap[row["participant_id"]] = float(row["age"])
            except (ValueError, KeyError):
                agemap[row["participant_id"]] = np.nan
    with h5py.File(hbn_h5, "r") as h:
        subj = h["subject"][:]
    code = {"F": 0, "M": 1}
    sex = np.array([code.get(sexmap.get(ids[i], "?"), -1) for i in subj], dtype=np.int64)
    age = np.array([agemap.get(ids[i], np.nan) for i in subj], dtype=np.float64)
    return sex, age


def pretrain_encoder(corpus_uV, n_ch, epochs, batch, lr, device, seed, mask_ratio=0.5, patch_len=25):
    mae = MaskedAutoencoder(n_ch).to(device)
    opt = torch.optim.Adam(mae.parameters(), lr=lr)
    X = torch.as_tensor(corpus_uV, device=device, dtype=torch.float32)
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    mae.train()
    last = 0.0
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=gen, device=device)
        losses = []
        for s0 in range(0, len(X), batch):
            xb = X[perm[s0:s0 + batch]]
            mask = block_mask(xb.shape, mask_ratio, patch_len, gen, device)
            recon, tgt = mae(xb, mask)
            loss = mae.masked_mse(recon, tgt, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
        last = float(np.mean(losses))
    del X; free_cuda()
    return mae.encoder, last


@torch.no_grad()
def embed_all(encoder, x_uV, device, batch=256):
    encoder.eval()
    out = []
    for s0 in range(0, len(x_uV), batch):
        xb = torch.as_tensor(x_uV[s0:s0 + batch], device=device, dtype=torch.float32)
        out.append(encoder.embed(xb).cpu().numpy())
    return np.concatenate(out, 0)


def balanced_acc(y_true, y_pred):
    return float(np.mean([(y_pred[y_true == c] == c).mean() for c in np.unique(y_true)]))


def fit_probe(emb, y, n_cls, device, seed, steps=400, wd=1e-3):
    torch.manual_seed(seed)
    Xt = torch.as_tensor(emb, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    counts = torch.bincount(yt, minlength=n_cls).float().clamp_min(1.0)
    w = (counts.sum() / (n_cls * counts)).to(device)
    lin = torch.nn.Linear(Xt.shape[1], n_cls).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05, weight_decay=wd)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    for _ in range(steps):
        opt.zero_grad(); lossf(lin(Xt), yt).backward(); opt.step()
    return lin


def fit_regressor(emb, y, device, seed, steps=600, wd=1e-3):
    """Ridge-ish linear regression via full-batch Adam on standardized targets."""
    torch.manual_seed(seed)
    Xt = torch.as_tensor(emb, dtype=torch.float32, device=device)
    ymu, ysd = float(np.mean(y)), float(np.std(y) + 1e-8)
    yt = torch.as_tensor((y - ymu) / ysd, dtype=torch.float32, device=device)[:, None]
    lin = torch.nn.Linear(Xt.shape[1], 1).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(); ((lin(Xt) - yt) ** 2).mean().backward(); opt.step()
    return lin, ymu, ysd


def pearson_r(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def subject_boot_weights(subj, n_boot, seed):
    """(n_boot, n_win) multiplicity weights from resampling SUBJECTS with replacement."""
    uniq, inv = np.unique(subj, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    counts = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws]).astype(np.float64)
    return counts[:, inv], len(uniq)


def weighted_bacc(W, pred, y):
    correct = (pred == y).astype(np.float64)
    terms = []
    for c in np.unique(y):
        m = (y == c).astype(np.float64)
        den = W @ m
        terms.append(np.where(den > 0, (W @ (correct * m)) / np.maximum(den, 1e-12), np.nan))
    return np.nanmean(np.stack(terms, 0), axis=0)


def weighted_r(W, p, y):
    sw = W.sum(1)
    mp, my = (W @ p) / sw, (W @ y) / sw
    cov = (W @ (p * y)) / sw - mp * my
    vp = (W @ (p * p)) / sw - mp ** 2
    vy = (W @ (y * y)) / sw - my ** 2
    return cov / np.sqrt(np.maximum(vp * vy, 1e-24))


def _ci(boot):
    return [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))]


def _retry_oom(fn, what, wait=60):
    """The GPU may be shared: on CUDA OOM free the cache, wait, retry exactly once."""
    try:
        return fn()
    except torch.cuda.OutOfMemoryError:
        log.warning("CUDA OOM during %s -- freeing and retrying once in %d s", what, wait)
    # retry OUTSIDE the except block: while the handler runs, the in-flight traceback pins the
    # failed call's frames (and their GPU tensors), so free_cuda() could not release them.
    free_cuda(); time.sleep(wait)
    return fn()


def load_probe_context(args, reidx_h, device):
    """Real HBN probe-train / held-out-subject val windows with sex + age labels, drawn exactly as
    scripts/23 (first draw of default_rng(--probe-seed) = choice(train idx, n_probe_train))."""
    rng = np.random.default_rng(args.probe_seed)
    sex, age = hbn_labels(Path(args.hbn), args.hbn_dir)
    labeled = (sex >= 0) & np.isfinite(age)
    with h5py.File(args.hbn, "r") as h:
        split, subject = h["split"][:], h["subject"][:]
        tr_idx = np.flatnonzero((split == 0) & labeled)
        va_idx = np.flatnonzero((split == 1) & labeled)
        if len(tr_idx) > args.n_probe_train:
            tr_idx = np.sort(rng.choice(tr_idx, args.n_probe_train, replace=False))
        x_tr = h["x"][tr_idx][:, reidx_h].astype(np.float32)
        x_va = h["x"][va_idx][:, reidx_h].astype(np.float32)
    Ws, n_subj = subject_boot_weights(subject[va_idx], args.n_boot, args.boot_seed)
    ctx = {"x_tr": x_tr, "x_va": x_va, "sex_tr": sex[tr_idx], "sex_va": sex[va_idx],
           "age_tr": age[tr_idx], "age_va": age[va_idx], "Ws": Ws, "n_subj": int(n_subj), "n_val": int(len(va_idx))}
    log.info("probe: real HBN probe-train %d (F%d/M%d) | val %d windows from %d subjects", len(tr_idx),
             int((ctx["sex_tr"] == 0).sum()), int((ctx["sex_tr"] == 1).sum()), ctx["n_val"], n_subj)
    return ctx


def run_probe(x_pre_uV, pc, args, device):
    """Pretrain one masked-reconstruction encoder on `x_pre_uV` (HBN scalp), freeze it, probe real
    sex + age over --probe-seeds; subject-level bootstrap CIs on the shared draws of scripts/23.
    The bootstrap vectors (mean over probe seeds) are returned so generations can be compared PAIRED."""
    n_ch = x_pre_uV.shape[1]
    ps = args.pretrain_seed

    def _pretrain():
        torch.manual_seed(args.seed + 11 + ps)  # re-seeded inside so an OOM retry reproduces the init
        return pretrain_encoder(x_pre_uV, n_ch, args.epochs, args.pre_batch, args.pre_lr, device, args.seed + 11 + ps)

    enc, mse = _retry_oom(_pretrain, "probe pretraining")
    emb_tr = embed_all(enc, pc["x_tr"], device); emb_va = embed_all(enc, pc["x_va"], device)
    mu, sd = emb_tr.mean(0), emb_tr.std(0) + 1e-6
    emb_tr = (emb_tr - mu) / sd; emb_va = (emb_va - mu) / sd
    emb_va_t = torch.as_tensor(emb_va, dtype=torch.float32, device=device)
    sex_pc, age_pc, bs, ba, combos = [], [], [], [], []
    for qs in args.probe_seeds:
        lin = fit_probe(emb_tr, pc["sex_tr"], 2, device, seed=qs)
        reg, ym, ys = fit_regressor(emb_tr, pc["age_tr"], device, seed=qs)
        with torch.no_grad():
            p_sex = lin(emb_va_t).argmax(1).cpu().numpy()
            p_age = reg(emb_va_t).cpu().numpy()[:, 0] * ys + ym
        sex_pc.append(balanced_acc(pc["sex_va"], p_sex)); age_pc.append(pearson_r(p_age, pc["age_va"]))
        bs.append(weighted_bacc(pc["Ws"], p_sex, pc["sex_va"])); ba.append(weighted_r(pc["Ws"], p_age, pc["age_va"]))
        combos.append({"pretrain_seed": ps, "probe_seed": qs, "sex_bacc": sex_pc[-1], "age_r": age_pc[-1]})
    del enc, emb_va_t; free_cuda()
    sex_boot, age_boot = np.mean(bs, 0), np.mean(ba, 0)
    return {"sex_bacc": float(np.mean(sex_pc)), "sex_subj_ci": _ci(sex_boot),
            "age_r": float(np.mean(age_pc)), "age_subj_ci": _ci(age_boot),
            "sex_boot": [float(v) for v in sex_boot], "age_boot": [float(v) for v in age_boot],
            "pretrain_mse": mse, "n_pretrain": int(len(x_pre_uV)), "per_combo": combos}


# --- metric machinery ------------------------------------------------------------------
@torch.no_grad()
def direction_variance(x, M, device, chunk=32):
    """Per-direction statistics of c = M @ x over a window set (numpy array or tensor, (n, K, T)).
    Returns (var, cv2): `var` = variance over (windows, time) of the coefficient; `cv2` = variance ACROSS
    WINDOWS of the per-window coefficient power mean_t c^2, divided by its squared mean (scale-free
    between-window dispersion: ~0 when every window carries the same power, large when a few
    full-amplitude windows sit among near-silent ones)."""
    Mt = torch.as_tensor(M, device=device, dtype=torch.float32)
    D = Mt.shape[0]
    s1 = torch.zeros(D, device=device, dtype=torch.float64); s2 = torch.zeros_like(s1)
    p1 = torch.zeros_like(s1); p2 = torch.zeros_like(s1); cnt = 0; nwin = 0
    for s0 in range(0, len(x), chunk):
        xb = torch.as_tensor(x[s0:s0 + chunk], device=device, dtype=torch.float32)
        c = torch.einsum("dk,nkt->ndt", Mt, xb).double()
        s1 += c.sum((0, 2)); s2 += (c ** 2).sum((0, 2)); cnt += c.shape[0] * c.shape[2]
        pw = (c ** 2).mean(2)  # (n, D) per-window power
        p1 += pw.sum(0); p2 += (pw ** 2).sum(0); nwin += pw.shape[0]
        del xb, c, pw
    mean = s1 / cnt
    var = (s2 / cnt - mean ** 2).clamp_min(0)
    pm = p1 / nwin
    cv2 = (p2 / nwin - pm ** 2).clamp_min(0) / pm.pow(2).clamp_min(1e-30)
    return var.cpu().numpy(), cv2.cpu().numpy()


@torch.no_grad()
def dark_features(s_np, V_dark, fs, device, chunk=64):
    """`_features` (log band powers + log amplitude) of the dark coefficients V_dark @ s, (n, n_dark * 6)."""
    Vt = torch.as_tensor(V_dark, device=device, dtype=torch.float32)
    out = []
    for s0 in range(0, len(s_np), chunk):
        s = torch.as_tensor(s_np[s0:s0 + chunk], device=device, dtype=torch.float32)
        c = torch.einsum("dk,nkt->ndt", Vt, s).cpu().numpy()
        out.append(_features(c, fs)); del s, c
    return np.concatenate(out, 0)


@torch.no_grad()
def rms_split(s_np, P_obs, device, chunk=32):
    """Mean observable / dark RMS over windows (subspace_rms under the union projector)."""
    obs, dark = [], []
    for s0 in range(0, len(s_np), chunk):
        s = torch.as_tensor(s_np[s0:s0 + chunk], device=device, dtype=torch.float32)
        obs.append(subspace_rms(s, P_obs, dark=False).cpu().numpy())
        dark.append(subspace_rms(s, P_obs, dark=True).cpu().numpy())
        del s
    return float(np.concatenate(obs).mean()), float(np.concatenate(dark).mean())


def fit_pca(X, k):
    mu = X.mean(0)
    _, _, Vh = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vh[:k]


def _pdist(Z):
    sq = (Z ** 2).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0))


def mean_nn_distance(Z):
    if len(Z) < 2:
        return float("nan")
    D = _pdist(Z); np.fill_diagonal(D, np.inf)
    return float(D.min(1).mean())


def knn_coverage(Z_samples, Z_ref, radii):
    """Naeem et al. 2020 coverage: fraction of reference points whose k-NN ball (radius precomputed
    among the reference) contains at least one sample."""
    sq_s, sq_r = (Z_samples ** 2).sum(1), (Z_ref ** 2).sum(1)
    D = np.sqrt(np.maximum(sq_r[:, None] + sq_s[None, :] - 2.0 * (Z_ref @ Z_samples.T), 0.0))
    return float((D.min(1) <= radii).mean())


def knn_radii(Z_ref, k):
    D = _pdist(Z_ref); np.fill_diagonal(D, np.inf)
    return np.sort(D, axis=1)[:, k - 1]


def peak_parcel_stats(s_np, n_parcels):
    power = (s_np.astype(np.float64) ** 2).mean(-1)
    hist = np.bincount(power.argmax(1), minlength=n_parcels)
    p = hist / max(hist.sum(), 1)
    ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    return float((hist > 0).mean()), ent


def tail_below(ratio, thr):
    return float((ratio < thr).mean()) if len(ratio) else float("nan")


class DiversitySpace:
    """A reference point cloud (pool) in some feature space: standardisation, k-NN radii, same-sized-subset NN."""

    def __init__(self, feats_pool, k_nn, sub, standardise=True):
        if standardise:
            self.mu, self.sd = feats_pool.mean(0), feats_pool.std(0) + 1e-12
        else:
            self.mu, self.sd = np.zeros(feats_pool.shape[1]), np.ones(feats_pool.shape[1])
        self.Z_ref = (feats_pool - self.mu) / self.sd
        self.k_nn = min(k_nn, len(feats_pool) - 1)
        self.radii = knn_radii(self.Z_ref, self.k_nn)
        self.ref_nn = mean_nn_distance(self.Z_ref[sub])

    def score(self, feats):
        Z = (feats - self.mu) / self.sd
        nn = mean_nn_distance(Z)
        return nn, (nn / self.ref_nn if self.ref_nn > 0 else float("nan")), knn_coverage(Z, self.Z_ref, self.radii)


class References:
    """Everything the per-generation metrics are scored against; fixed at g=0 (data-derived parts
    deterministic from the seed, prior-derived parts from the base prior's own g=0 samples)."""

    def __init__(self, cfg, fwd_l, fwd_h, x_real_l, x_real_h, pool, args, device):
        self.fs = float(cfg.simulate.fs)
        self.fwd_l, self.fwd_h = fwd_l, fwd_h
        self.device = device
        P = fwd_l.n_parcels
        L_stack = np.vstack([fwd_l.L, fwd_h.L])
        P_union_np, self.rank = row_space_projector(L_stack)
        self.P_obs = as_projector_tensor(P_union_np, device)
        self.V_obs, self.V_dark, rank_svd = union_bases(L_stack)
        assert rank_svd == self.rank, (rank_svd, self.rank)
        self.V_all = np.vstack([self.V_obs, self.V_dark])  # one orthonormal (P, P) basis: obs rows first
        self.n_dark = P - self.rank
        # which union directions each corpus references: energy of v_d inside that operator's row space and
        # the scalp gain ||L v_d|| relative to the operator's strongest direction (the minimum-norm inverse
        # amplifies measurement noise by 1/gain). The LEMON read is the real-anchored metric; HBN is a
        # secondary read; the two are never averaged.
        self.obs_frac, self.gain, self.var_real, self.ref_mask = {}, {}, {}, {}
        for name, fwd, x_real in (("lemon", fwd_l, x_real_l), ("hbn", fwd_h, x_real_h)):
            P_c, _ = row_space_projector(fwd.L)
            self.obs_frac[name] = ((self.V_obs @ P_c) ** 2).sum(1)
            g = np.linalg.norm(fwd.L @ self.V_obs.T, axis=0)
            self.gain[name] = g / g.max()
            # coefficients of the minimum-norm source estimate along V_obs: V_obs L^+ x (uV -> nA*m: * 1e3);
            # the pinv cutoff matches row_space_projector's tol (avg-ref L is rank-deficient by one)
            M = (self.V_obs @ np.linalg.pinv(fwd.L, rcond=PINV_RCOND)) * 1e3
            self.var_real[name], _ = direction_variance(x_real, M, device)
            self.ref_mask[name] = (self.obs_frac[name] >= args.obs_threshold) & (self.gain[name] >= args.min_gain)
        self.n_ref = {n: int(m.sum()) for n, m in self.ref_mask.items()}
        self.obs_threshold, self.min_gain = float(args.obs_threshold), float(args.min_gain)
        # pool references: the headline for BOTH subspaces
        self.pool_var_obs, self.pool_cv2_obs = direction_variance(pool, self.V_obs, device)
        self.pool_var_dark, self.pool_cv2_dark = direction_variance(pool, self.V_dark, device)
        # diversity spaces: MMD feature space through the LEMON operator, dark-coefficient features, raw PCA
        sub = np.random.default_rng(args.seed + 77).permutation(len(pool))[:min(len(pool), args.sample_n)]
        x_pool_l = project_to_scalp(fwd_l, pool).astype(np.float32)
        self.div_feat = DiversitySpace(_features(x_pool_l, self.fs), args.knn_k, sub)
        self.div_dark = DiversitySpace(dark_features(pool, self.V_dark, self.fs, device), args.knn_k, sub)
        xp = x_pool_l.reshape(len(pool), -1)
        self.k_pca = min(args.pca_dim, len(pool) - 1)
        self.pca_mu, self.pca_comp = fit_pca(xp, self.k_pca)
        self.div_pca = DiversitySpace((xp - self.pca_mu) @ self.pca_comp.T, args.knn_k, sub, standardise=False)
        # peak-parcel reference (same-sized pool subset) and full-pool values
        self.pool_peak_frac, self.pool_peak_entropy = peak_parcel_stats(pool[np.sort(sub)], P)
        self.pool_peak_frac_full, self.pool_peak_entropy_full = peak_parcel_stats(pool, P)
        # spectrum references (real LEMON) and MMD features / null levels (real LEMON + HBN)
        f, p = welch_psd(x_real_l, self.fs)
        self.real_fit_l = fit_aperiodic_peaks(p, f)
        self.feats_real = {"lemon": _features(x_real_l, self.fs), "hbn": _features(x_real_h, self.fs)}
        self.mmd_null = {n: mmd_null_level(self.feats_real[n], seed=args.seed) for n in self.feats_real}
        for n, v in self.mmd_null.items():
            if v <= 0:  # the unbiased estimate can go negative at small --n-real; the ratio is then meaningless
                log.warning("MMD null level for %s is %.2e (<= 0): mmd_over_null_%s is not interpretable at this --n-real; "
                            "read the raw mmd_%s instead", n, v, n, n)
        # amplitude references: pool and real minimum-norm observable RMS under the union projector
        self.pool_obs_rms, self.pool_dark_rms = rms_split(pool, self.P_obs, device)
        self.real_obs_rms, self.real_obs_rms_all = {}, {}
        for name in self.var_real:
            # RMS over all P parcels of the row-space part (V_obs orthonormal, so parcel energy = sum of coefficient
            # variances): over the directions this corpus references (gain-filtered) and, for the record, over all
            self.real_obs_rms[name] = float(np.sqrt(self.var_real[name][self.ref_mask[name]].sum() / P))
            self.real_obs_rms_all[name] = float(np.sqrt(self.var_real[name].sum() / P))
        self.base_var_obs = None  # filled from the g=0 evaluation
        self.base_var_dark = None
        self.base_cv2_obs = None
        self.base_cv2_dark = None

    def set_base(self, var_obs, var_dark, cv2_obs, cv2_dark):
        self.base_var_obs, self.base_var_dark = np.asarray(var_obs, dtype=np.float64), np.asarray(var_dark, dtype=np.float64)
        self.base_cv2_obs, self.base_cv2_dark = np.asarray(cv2_obs, dtype=np.float64), np.asarray(cv2_dark, dtype=np.float64)

    def summary(self):
        return {"union_rank": self.rank, "union_dark": self.n_dark,
                "headline_obs_reference": f"pool (all {self.rank} union directions)",
                "headline_dark_reference": f"pool (all {self.n_dark} dark directions)",
                "real_reference": {n: {"n_dirs": self.n_ref[n], "min_gain": self.min_gain, "obs_threshold": self.obs_threshold,
                                       "role": "real-anchored" if n == "lemon" else "secondary"} for n in self.n_ref},
                "ref_mask": {n: [bool(v) for v in m] for n, m in self.ref_mask.items()},
                "obs_frac": {n: v.tolist() for n, v in self.obs_frac.items()},
                "gain_rel": {n: v.tolist() for n, v in self.gain.items()},
                "pool_var_obs": self.pool_var_obs.tolist(), "pool_var_dark": self.pool_var_dark.tolist(),
                "pool_cv2_obs": self.pool_cv2_obs.tolist(), "pool_cv2_dark": self.pool_cv2_dark.tolist(),
                "var_real_lemon": self.var_real["lemon"].tolist(), "var_real_hbn": self.var_real["hbn"].tolist(),
                "diversity": {"space": "scalp LEMON _features (59 ch x 6: log band powers + log amplitude), standardised by the pool",
                              "dark_space": f"V_dark coefficients _features ({self.n_dark} x 6), standardised by the pool",
                              "pca_space": f"{self.k_pca}-dim PCA of the flattened LEMON scalp (secondary amplitude read)",
                              "knn_k": self.div_feat.k_nn, "ref_mean_nn": self.div_feat.ref_nn,
                              "ref_mean_nn_dark": self.div_dark.ref_nn, "ref_mean_nn_pca": self.div_pca.ref_nn,
                              "ref_n": int(len(self.div_feat.Z_ref))},
                "pool_peak_frac": self.pool_peak_frac, "pool_peak_entropy_bits": self.pool_peak_entropy,
                "pool_peak_frac_full": self.pool_peak_frac_full, "pool_peak_entropy_bits_full": self.pool_peak_entropy_full,
                "real_lemon_fit": self.real_fit_l, "mmd_null": self.mmd_null,
                "pool_obs_rms": self.pool_obs_rms, "pool_dark_rms": self.pool_dark_rms,
                "real_obs_rms_minnorm_referenced": self.real_obs_rms, "real_obs_rms_minnorm_all": self.real_obs_rms_all}


def _median_ratio(num, den, mask=None):
    if mask is not None:
        if not mask.any():
            return float("nan")
        num, den = num[mask], den[mask]
    return float(np.median(num / np.maximum(den, 1e-30)))


def score_samples(s_np, refs: References, device):
    """All per-generation metrics of one sample set (n, P, T) nA*m against the fixed references."""
    out = {}
    var_obs, cv2_obs = direction_variance(s_np, refs.V_obs, device)
    var_dark, cv2_dark = direction_variance(s_np, refs.V_dark, device)
    r_obs = var_obs / np.maximum(refs.pool_var_obs, 1e-30)
    r_dark = var_dark / np.maximum(refs.pool_var_dark, 1e-30)
    # headline: pool reference for both subspaces, all directions
    out["obs_ratio_pool_median"], out["dark_ratio_pool_median"] = float(np.median(r_obs)), float(np.median(r_dark))
    out["obs_cv2_ratio_pool_median"] = _median_ratio(cv2_obs, refs.pool_cv2_obs)
    out["dark_cv2_ratio_pool_median"] = _median_ratio(cv2_dark, refs.pool_cv2_dark)
    # secondary fixed-reference tails (pool): < 0.5 and > 2.0
    out["obs_tail_lo_pool"], out["obs_tail_hi_pool"] = tail_below(r_obs, 0.5), float((r_obs > 2.0).mean())
    out["dark_tail_lo_pool"], out["dark_tail_hi_pool"] = tail_below(r_dark, 0.5), float((r_dark > 2.0).mean())
    # real-anchored reads, per corpus on the directions that corpus references (never averaged)
    for name in refs.var_real:
        out[f"obs_ratio_{name}_median"] = _median_ratio(var_obs, refs.var_real[name], refs.ref_mask[name])
    if refs.base_var_obs is not None:  # vs the g=0 prior's own values: the cleanest "held or decayed" read
        g0o = var_obs / np.maximum(refs.base_var_obs, 1e-30); g0d = var_dark / np.maximum(refs.base_var_dark, 1e-30)
        out["obs_ratio_vs_g0_median"], out["dark_ratio_vs_g0_median"] = float(np.median(g0o)), float(np.median(g0d))
        for tag, thr in TAIL_THRESHOLDS.items():
            out[f"obs_tail_{tag}_vs_g0"], out[f"dark_tail_{tag}_vs_g0"] = tail_below(g0o, thr), tail_below(g0d, thr)
        out["obs_cv2_vs_g0_median"] = _median_ratio(cv2_obs, refs.base_cv2_obs)
        out["dark_cv2_vs_g0_median"] = _median_ratio(cv2_dark, refs.base_cv2_dark)
    out["_var_obs"], out["_var_dark"], out["_cv2_obs"], out["_cv2_dark"] = var_obs, var_dark, cv2_obs, cv2_dark
    out["_obs_ratio"], out["_dark_ratio"] = r_obs, r_dark
    # scalp projections
    x_l = project_to_scalp(refs.fwd_l, s_np).astype(np.float32)
    x_h = project_to_scalp(refs.fwd_h, s_np).astype(np.float32)
    feats_l = _features(x_l, refs.fs)
    # diversity: MMD feature space (headline), dark coefficients, raw PCA (secondary)
    out["mean_nn"], out["nn_ratio"], out["coverage"] = refs.div_feat.score(feats_l)
    out["mean_nn_dark"], out["nn_ratio_dark"], out["coverage_dark"] = refs.div_dark.score(dark_features(s_np, refs.V_dark, refs.fs, device))
    out["mean_nn_pca"], out["nn_ratio_pca"], out["coverage_pca"] = refs.div_pca.score((x_l.reshape(len(x_l), -1) - refs.pca_mu) @ refs.pca_comp.T)
    # peak parcels
    out["peak_frac"], out["peak_entropy_bits"] = peak_parcel_stats(s_np, s_np.shape[1])
    # spectrum through LEMON vs real LEMON
    f, p = welch_psd(x_l, refs.fs)
    fit = fit_aperiodic_peaks(p, f)
    out["exponent"], out["alpha_pw"], out["alpha_cf"] = fit["exponent"], fit["alpha_pw"], fit["alpha_cf"]
    out["exponent_err"] = abs(fit["exponent"] - refs.real_fit_l["exponent"])
    out["alpha_pw_err"] = abs(fit["alpha_pw"] - refs.real_fit_l["alpha_pw"])
    out["_psd"] = p
    for name, feats in (("lemon", feats_l), ("hbn", _features(x_h, refs.fs))):
        mmd = mmd_rbf(feats, refs.feats_real[name])
        out[f"mmd_{name}"] = mmd; out[f"mmd_over_null_{name}"] = mmd / max(refs.mmd_null[name], 1e-9)
    out["amp_lemon_uV"] = float(np.median(x_l.std(-1))); out["amp_hbn_uV"] = float(np.median(x_h.std(-1)))
    # amplitude split
    out["obs_rms"], out["dark_rms"] = rms_split(s_np, refs.P_obs, device)
    return out


def target_variance(targets, refs: References, device):
    """Per-direction variance / CV^2 of an M-step training set, obs and dark, in one chunked einsum."""
    var, cv2 = direction_variance(targets, refs.V_all, device)
    r = refs.rank
    return {"var_obs": var[:r], "var_dark": var[r:], "cv2_obs": cv2[:r], "cv2_dark": cv2[r:]}


def _scalars(m):
    return {k: v for k, v in m.items() if not k.startswith("_")}


def _record(m):
    """JSON-ready trajectory entry: scalars + the full ratio and raw per-direction variance vectors."""
    d = _scalars(m)
    for key in ("obs_ratio", "dark_ratio", "var_obs", "var_dark", "cv2_obs", "cv2_dark"):
        d[key] = [float(v) for v in m[f"_{key}"]]
    return d


# --- the loop ----------------------------------------------------------------------------
def _cpu_state(module):
    return {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}


def _peak_reset(device):
    """Peak GPU memory (GB) since the last call, then reset the counter (the GPU is shared: this is
    what the smoke reports so the footprint of each phase is known before the real run). None (json
    null) when `device` is not a CUDA device."""
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        return None
    peak = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    return peak


def _sanitise(obj):
    """Non-finite floats (NaN / inf, numpy included) -> None, so the JSON carries null and never a NaN or
    Infinity token (which json.load accepts but no strict reader does)."""
    if isinstance(obj, dict):
        return {k: _sanitise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitise(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def _atomic_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as fp:
        json.dump(_sanitise(obj), fp, indent=2, allow_nan=False)
    os.replace(tmp, path)


def sample_np(den, normalizer, cfg, n, P, n_t, steps, batch, seed, device, what):
    den.eval(); set_requires_grad(den, False)
    return _retry_oom(lambda: sample_sources(den, normalizer, cfg, n, P, n_t, device=device, seed=seed,
                                             batch_size=batch, num_steps=steps, amp=True), what)


def estimate_generation_cost(args, cost, n_mix_self):
    """Seconds per arm-generation, per generation (all arms) and per probe, from per-step costs."""
    c_s, c_d = cost["sample_s_per_win_step"], cost["dps_s_per_win_step"]
    ev = args.sample_n * args.sample_steps * c_s
    ms = args.m_steps * cost["m_step_s"]
    e_step = 2 * args.n_refine * args.dps_steps * c_d
    per_arm = {"self": args.n_self * args.sample_steps * c_s + ms + ev,
               "mix": n_mix_self * args.sample_steps * c_s + ms + ev,
               "self_rn": args.n_self * args.sample_steps * c_s + ms + ev,
               "naive": e_step + ms + ev, "range_null": e_step + ms + ev, "eval_noise": ev}
    probe_arm = args.probe_n * args.sample_steps * c_s + cost["probe_fixed_s"]
    gen = sum(per_arm[a] for a in args.arms)
    shared = e_step if all(a in args.arms for a in E_ARMS) and args.generations >= 1 else 0.0  # g=1 posterior computed once
    probe_arms = [a for a in args.arms if a != "eval_noise"]
    n_probe_later = len([g for g in args.probe_at if g > 0])
    total = ev + (probe_arm if 0 in args.probe_at else 0.0) + args.generations * gen - shared + len(probe_arms) * probe_arm * n_probe_later
    return {"per_arm_s": per_arm, "generation_s": gen, "probe_arm_s": probe_arm, "eval_arm_s": ev, "e_step_s": e_step,
            "shared_e_step_saving_s": shared, "total_s": total, "probe_arms": probe_arms, "n_probe_later": n_probe_later}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase5_alpha.yaml")
    ap.add_argument("--ckpt", default="runs/phase5_alpha/ckpt.pt")
    ap.add_argument("--lemon", default="data/lemon_ec.h5")
    ap.add_argument("--hbn", default="data/hbn_rest.h5")
    ap.add_argument("--hbn-dir", default=os.environ.get("BIODIFF_HBN_DIR", "data/raw/HBN_EEG_R1/data"),
                    help="HBN EEG release folder, for the participants table (default: $BIODIFF_HBN_DIR)")
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--n-self", type=int, default=48, help="training-set size per generation for EVERY arm (self/mix/self_rn "
                                                             "sample this many; naive/range_null use 2 x n_refine)")
    ap.add_argument("--n-refine", type=int, default=None, help="naive/range_null: E-step windows PER corpus (default n_self/2)")
    ap.add_argument("--n-real", type=int, default=1024, help="real val windows per corpus for the references")
    ap.add_argument("--n-basepool", type=int, default=512)
    ap.add_argument("--mix-fraction", type=float, default=0.25, help="mix: pool share of its n_self training windows")
    ap.add_argument("--anchor", choices=["fixed", "fresh"], default="fresh",
                    help="range_null dark anchor: a fresh pool subset every generation (default) or the fixed first-B pool "
                         "windows of scripts/18")
    ap.add_argument("--dps-steps", type=int, default=32)
    ap.add_argument("--dps-batch", type=int, default=8)
    ap.add_argument("--dps-zeta", type=float, default=1.0)
    ap.add_argument("--m-steps", type=int, default=400)
    ap.add_argument("--m-batch", type=int, default=8)
    ap.add_argument("--m-lr", type=float, default=1e-4)
    ap.add_argument("--sample-n", type=int, default=192)
    ap.add_argument("--sample-batch", type=int, default=8)
    ap.add_argument("--sample-steps", type=int, default=32)
    ap.add_argument("--obs-threshold", type=float, default=0.9,
                    help="a union direction is referenced by a corpus when this fraction of its energy is in that row space")
    ap.add_argument("--min-gain", type=float, default=0.3,
                    help="... and its scalp gain ||L v|| is at least this fraction of the operator's strongest direction "
                         "(the minimum-norm inverse amplifies noise by 1/gain; the 128-ch HBN operator spans 2.9e4 in singular "
                         "value). Only the per-corpus real-anchored reads depend on it; the headline ratios are pool-referenced. "
                         "Raw per-direction variances are stored per generation for re-thresholding")
    ap.add_argument("--pca-dim", type=int, default=20)
    ap.add_argument("--knn-k", type=int, default=5)
    # downstream probe (scripts/23 protocol)
    ap.add_argument("--probe-at", type=int, nargs="*", default=None, help="generations to probe (default: 0 and G)")
    ap.add_argument("--probe-n", type=int, default=512)
    ap.add_argument("--n-probe-train", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--pre-batch", type=int, default=64)
    ap.add_argument("--pre-lr", type=float, default=1e-3)
    ap.add_argument("--pretrain-seed", type=int, default=0)
    ap.add_argument("--probe-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--probe-seed", type=int, default=0, help="rng of the probe-train draw (scripts/23 used its --seed 0)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=1234)
    ap.add_argument("--b3-json", default="runs/phase5/b3_controls.json", help="reference lines for the probe panel")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None,
                    help="override the config's device (e.g. cpu for a smoke while the GPU is shared: on this 12 GB "
                         "card even a <2 GB smoke next to a 9.5 GB training run wedged BOTH processes under WDDM)")
    ap.add_argument("--out", default="runs/phase5/collapse.json")
    ap.add_argument("--ckpt-dir", default="runs/phase5/collapse_ckpts")
    ap.add_argument("--resume", action="store_true", help="continue from --out and the per-arm checkpoints in --ckpt-dir")
    ap.add_argument("--calibrate", action="store_true",
                    help="self arm only, 3 generations: does it DRIFT at --m-steps (|vs-g0 - 1| > %.1f on obs and dark by "
                         "generation 3, decay or sampler-bias inflation)?" % CALIBRATION_DRIFT)
    ap.add_argument("--report-only", action="store_true", help="re-derive verdict, plot and calibration report from --out")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    def _set_defaults(over):  # shrink only what the user did not set explicitly
        for k, v in over.items():
            if getattr(args, k) == ap.get_default(k):
                setattr(args, k, v)

    cfg = load_config(args.config)
    device = args.device or cfg.train.device  # resolved BEFORE the smoke defaults: the batch shrink is for a GPU only
    if device != "cpu" and not torch.cuda.is_available():
        device = "cpu"
    if args.smoke:  # tiny; on a GPU also small batches (the M-step peaks at ~1.85 GB at batch 2, ~7 GB at batch 8)
        _set_defaults({"generations": 2, "n_self": 8, "n_basepool": 32, "n_real": 64, "sample_n": 6,
                       "dps_steps": 4, "m_steps": 2, "sample_steps": 4, "probe_n": 8, "epochs": 2,
                       "n_boot": 50, "n_probe_train": 256,
                       "out": "runs/phase5/collapse_smoke.json", "ckpt_dir": "runs/phase5/_collapse_smoke_ckpts"})
        if device != "cpu":
            _set_defaults({"m_batch": 2, "sample_batch": 2, "dps_batch": 1})
    if args.calibrate:  # self arm only, no probes; 3 generations and its own outputs unless set explicitly (or by --smoke)
        _set_defaults({"generations": 3, "out": "runs/phase5/collapse_calibrate.json",
                       "ckpt_dir": "runs/phase5/collapse_calibrate_ckpts"})
        args.arms, args.probe_at = ["self"], []
    if args.n_refine is None:
        args.n_refine = max(1, args.n_self // 2)
    if 2 * args.n_refine != args.n_self:  # also the default with an odd --n-self (n_self // 2 rounds down)
        log.warning("n_refine %d: the E-step arms train on %d windows per generation but the self arms on %d; "
                    "use an even --n-self or set --n-refine to n_self/2 for size-matched arms",
                    args.n_refine, 2 * args.n_refine, args.n_self)
    if not 0.0 <= args.mix_fraction < 1.0:
        raise SystemExit("--mix-fraction must be in [0, 1)")
    args.arms = [a for a in ARMS if a in args.arms]
    if args.probe_at is None:
        args.probe_at = [0, args.generations]
    args.probe_at = sorted({g for g in args.probe_at if 0 <= g <= args.generations})
    out = Path(args.out)
    if args.report_only:
        with open(out) as fp:
            report = json.load(fp)
        args.arms = [a for a in ARMS if a in report["arms"]]
        args.generations = int(report["config"].get("generations", args.generations))
        report["verdict"] = _verdict(report, args)
        _atomic_json(out, report)
        _plot(report, args, out.with_suffix(".png"))
        log.info("report-only: rewrote the verdict in %s and %s", out, out.with_suffix(".png"))
        if "self" in args.arms:
            _calibration_report(report, args)
        return
    t_start = time.time()

    if device == "cpu":  # leave half the cores to whatever else runs (e.g. a training job's data pipeline)
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    log.info("device %s | torch %s | cpu threads %d", device, torch.__version__, torch.get_num_threads())
    fs = float(cfg.simulate.fs)
    n_t = int(round(cfg.simulate.window_sec * cfg.simulate.fs))
    rng = np.random.default_rng(args.seed)

    fwd_l, reidx_l = build_operator(cfg, "standard_1005", LEMON_CHANNELS)
    fwd_h, reidx_h = build_operator(cfg, "GSN-HydroCel-128", HBN_CHANNELS)
    P = fwd_l.n_parcels
    dps_cfg = dataclasses.replace(cfg.dps, num_steps=args.dps_steps, zeta=args.dps_zeta)
    diff_cfg = cfg.diffusion

    # real windows (E-step from train split, references from val split) and the simulator pool:
    # drawn ONCE from the run seed, same order as scripts/18 (lemon, hbn, then the pool)
    xref_l, x_real_l = load_corpus(args.lemon, LEMON_CHANNELS, reidx_l, args.n_refine, args.n_real, rng)
    xref_h, x_real_h = load_corpus(args.hbn, HBN_CHANNELS, reidx_h, args.n_refine, args.n_real, rng)
    with h5py.File(cfg.paths.data_dir / "sources-train.h5", "r") as f:
        pool_idx = np.sort(rng.choice(f["s"].shape[0], size=min(args.n_basepool, f["s"].shape[0]), replace=False))
        pool = f["s"][pool_idx].astype(np.float32)
    xref_l_t = torch.from_numpy(xref_l).to(device); xref_h_t = torch.from_numpy(xref_h).to(device)
    n_mix_self = int(round(args.n_self * (1.0 - args.mix_fraction)))
    n_mix_pool = args.n_self - n_mix_self
    n_post = len(xref_l) + len(xref_h)
    assert len(pool) >= max(n_post, args.n_self), (f"--n-basepool {len(pool)} must cover the {n_post} posterior samples "
                                                   f"(range-null anchor) and the {args.n_self} self_rn windows")
    log.info("real: LEMON %d ref / %d val (%.2f uV) | HBN %d ref / %d val (%.2f uV) | pool %d windows | training sets per "
             "generation: self %d | naive/range_null %d posteriors (anchor %s) | mix %d self + %d pool | self_rn %d self obs + pool dark",
             len(xref_l), len(x_real_l), float(np.median(x_real_l.std(-1))), len(xref_h), len(x_real_h),
             float(np.median(x_real_h.std(-1))), len(pool), args.n_self, n_post, args.anchor, n_mix_self, n_mix_pool, args.n_self)

    t0 = time.time()
    refs = References(cfg, fwd_l, fwd_h, x_real_l, x_real_h, pool, args, device)
    log.info("references: union rank %d (dark %d) | headline obs/dark reference = pool, all directions | real-anchored LEMON read "
             "on %d dirs, HBN secondary on %d (obs >= %.2f, gain >= %.2f) | real LEMON exponent %.2f alpha_pw %.3f | MMD null "
             "L %.4f H %.4f | pool obs/dark RMS %.3f/%.3f | real min-norm obs RMS on referenced dirs L %.3f H %.3f (all dirs "
             "%.1f / %.1f)  [%.0fs]",
             refs.rank, refs.n_dark, refs.n_ref["lemon"], refs.n_ref["hbn"], args.obs_threshold, args.min_gain,
             refs.real_fit_l["exponent"], refs.real_fit_l["alpha_pw"], refs.mmd_null["lemon"], refs.mmd_null["hbn"],
             refs.pool_obs_rms, refs.pool_dark_rms, refs.real_obs_rms["lemon"], refs.real_obs_rms["hbn"],
             refs.real_obs_rms_all["lemon"], refs.real_obs_rms_all["hbn"], time.time() - t0)
    probe_ctx = load_probe_context(args, reidx_h, device) if args.probe_at else None
    b3 = dict(REF_CONTROLS)
    if Path(args.b3_json).exists():
        try:
            with open(args.b3_json) as fp:
                arms_b3 = json.load(fp)["arms"]
            for k in REF_CONTROLS:
                if k in arms_b3:
                    b3[k] = {"sex_bacc": arms_b3[k]["sex_bacc"], "age_r": arms_b3[k]["age_r"]}
        except (KeyError, ValueError) as e:
            log.warning("could not read %s (%s); using the hard-coded reference lines", args.b3_json, e)

    # a-priori runtime estimate (scripts/18 idle-GPU costs)
    est = estimate_generation_cost(args, PRIOR_COST, n_mix_self)
    pa = est["per_arm_s"]
    log.info("a-priori runtime (scripts/18 phase5 costs, idle GPU, batch 8): eval %.1f min/arm | self/mix/self_rn %.1f/%.1f/%.1f "
             "min/arm/gen | naive/range_null %.1f min/arm/gen (E-step %.1f min; g=1 posterior shared, -%.1f min once) | "
             "eval_noise %.1f min/gen | generation (%s) %.1f min | probe %.1f min each: g=0 shared, then %d arms x %d probed "
             "generations | total %.1f h for G=%d, probes at %s (2-3x more on a shared GPU)",
             est["eval_arm_s"] / 60, pa["self"] / 60, pa["mix"] / 60, pa["self_rn"] / 60, pa["naive"] / 60, est["e_step_s"] / 60,
             est["shared_e_step_saving_s"] / 60, pa["eval_noise"] / 60, ", ".join(args.arms), est["generation_s"] / 60,
             est["probe_arm_s"] / 60, len(est["probe_arms"]), est["n_probe_later"], est["total_s"] / 3600, args.generations,
             args.probe_at)

    # --- base prior, per-arm copies, resume state ----------------------------------------
    base_den, normalizer, base_cfg = build_trainable_denoiser(Path(args.ckpt), fwd_l, device)
    s_base_anchor = torch.from_numpy(pool[:n_post]).to(device) if args.anchor == "fixed" else None  # scripts/18 anchor
    ckpt_dir = Path(args.ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    report, report_loaded = None, False
    if args.resume:
        if out.exists():
            with open(out) as fp:
                report = json.load(fp)
            report_loaded = True
            same = {k: report["config"].get(k) == v for k, v in vars(args).items()
                    if k in ("ckpt", "config", "seed", "n_self", "n_refine", "n_basepool", "m_steps", "sample_n", "sample_steps",
                             "dps_steps", "mix_fraction", "anchor", "n_real", "probe_n", "obs_threshold", "min_gain")}
            bad = [k for k, ok in same.items() if not ok]
            if bad:
                log.warning("--resume: %s differs from the saved run on %s; continuing anyway", out, bad)
            log.info("RESUME from %s: arms %s", out, {a: len(t["traj"]) - 1 for a, t in report["arms"].items()})
        else:
            log.warning("--resume: %s does not exist; starting fresh and IGNORING any checkpoints in %s", out, ckpt_dir)
    if report is None:
        report = {"config": vars(args), "conditioning": "unconditional (all arms; see module docstring)",
                  "union_rank": refs.rank, "union_dark": refs.n_dark,
                  "training_set": {"n_self": args.n_self, "n_post": n_post, "mix_self": n_mix_self, "mix_pool": n_mix_pool,
                                   "self_rn": args.n_self, "range_null_anchor": args.anchor},
                  "pool_idx_head": pool_idx[:5].tolist(), "references": refs.summary(), "b3_reference": b3,
                  "runtime_estimate": {k: v for k, v in est.items() if k != "probe_arms"}, "arms": {}, "timings": {}}
        if probe_ctx is not None:
            report["probe"] = {"n_val": probe_ctx["n_val"], "n_val_subjects": probe_ctx["n_subj"],
                               "n_probe_train": int(len(probe_ctx["x_tr"])), "note": "within-run sanity floor; paired vs g=0 on shared draws"}

    def evaluate(den, what, seed=None):
        t0 = time.time()
        seed = args.seed + 100 if seed is None else seed  # one shared eval seed: arm differences are not sampling noise
        s = sample_np(den, normalizer, cfg, args.sample_n, P, n_t, args.sample_steps, args.sample_batch, seed, device, what)
        m = score_samples(s, refs, device)
        m["t_eval_s"] = time.time() - t0
        m["eval_seed"] = int(seed)
        free_cuda()
        return m

    def probe(den, what):
        t0 = time.time()
        s = sample_np(den, normalizer, cfg, args.probe_n, P, n_t, args.sample_steps, args.sample_batch, args.seed + 1, device, what)
        x = project_to_scalp(fwd_h, s).astype(np.float32); del s
        r = run_probe(x, probe_ctx, args, device)
        r["t_probe_s"] = time.time() - t0
        free_cuda()
        return r

    # g = 0: the base prior, shared by every arm (and its variance vectors become the vs_g0 reference)
    if "base" in report:
        b = report["base"]
        if "cv2_obs" not in b or "obs_ratio_pool_median" not in b:
            raise SystemExit(f"{out} was written by an earlier version of this script (its g=0 record lacks the CV^2 / "
                             "pool-referenced metrics); start it fresh (without --resume) or point --out elsewhere")
        refs.set_base(b["var_obs"], b["var_dark"], b["cv2_obs"], b["cv2_dark"])
        log.info("g=0 base metrics loaded from %s", out)
    else:
        t0 = time.time()
        m0 = evaluate(base_den, "g=0 eval")
        refs.set_base(m0["_var_obs"], m0["_var_dark"], m0["_cv2_obs"], m0["_cv2_dark"])
        rec = _record(m0); rec["psd"] = m0["_psd"].tolist()
        rec.update({"obs_ratio_vs_g0_median": 1.0, "dark_ratio_vs_g0_median": 1.0,
                    "obs_cv2_vs_g0_median": 1.0, "dark_cv2_vs_g0_median": 1.0})
        for tag in TAIL_THRESHOLDS:
            rec[f"obs_tail_{tag}_vs_g0"] = 0.0; rec[f"dark_tail_{tag}_vs_g0"] = 0.0
        if 0 in args.probe_at:
            rec["probe"] = probe(base_den, "g=0 probe")
        report["base"] = rec
        log.info("g=0 BASE: obs/pool med %.3f (LEMON-ref %.3f) | dark/pool med %.3f | cv2 obs/dark %.2f/%.2f | nn %.3f cov %.2f "
                 "(dark nn %.3f) | peak frac %.2f ent %.2f | exp %.2f (err %.2f) alpha %.3f | MMD L %.4f H %.4f | obs/dark RMS "
                 "%.3f/%.3f%s  [%.0fs]",
                 rec["obs_ratio_pool_median"], rec["obs_ratio_lemon_median"], rec["dark_ratio_pool_median"],
                 rec["obs_cv2_ratio_pool_median"], rec["dark_cv2_ratio_pool_median"], rec["nn_ratio"], rec["coverage"],
                 rec["nn_ratio_dark"], rec["peak_frac"], rec["peak_entropy_bits"], rec["exponent"], rec["exponent_err"],
                 rec["alpha_pw"], rec["mmd_lemon"], rec["mmd_hbn"], rec["obs_rms"], rec["dark_rms"],
                 f" | probe sex {rec['probe']['sex_bacc']:.3f} age r {rec['probe']['age_r']:.3f}" if "probe" in rec else "",
                 time.time() - t0)
        _atomic_json(out, report)
    base_entry = {k: v for k, v in report["base"].items() if k != "psd"}
    base_entry["generation"] = 0

    state = {}
    for arm in args.arms:
        traj = report["arms"].get(arm, {}).get("traj") if report_loaded else None
        ck_path = ckpt_dir / f"{arm}.pt"
        if arm == "eval_noise":  # never trained: its model IS the base prior, no checkpoint; resumes from the JSON alone
            den = base_den
            traj = traj or [dict(base_entry)]
            if report_loaded:
                log.info("arm eval_noise resumed at generation %d (from the JSON)", len(traj) - 1)
        elif report_loaded and traj is not None and ck_path.exists():
            den = copy.deepcopy(base_den)
            ck = torch.load(ck_path, map_location=device, weights_only=False)
            den.load_state_dict(ck["model"]); g_done = int(ck["generation"])
            traj = traj or [dict(base_entry)]
            if len(traj) - 1 > g_done:
                log.warning("arm %s: JSON has %d generations but checkpoint is at %d; truncating", arm, len(traj) - 1, g_done)
                traj = traj[:g_done + 1]
            while len(traj) - 1 < g_done:  # checkpoint saved, metrics lost: re-score the loaded model
                g = len(traj)
                log.info("arm %s: re-evaluating generation %d from its checkpoint", arm, g)
                m = evaluate(den, f"{arm} g{g} eval"); rec = _record(m)
                rec.update({"generation": g, "train_set": "re-scored", "t_build_s": 0.0, "t_mstep_s": 0.0})
                if g in args.probe_at:
                    rec["probe"] = probe(den, f"{arm} g{g} probe")
                traj.append(rec)
            log.info("arm %s resumed at generation %d", arm, g_done)
        else:
            den = copy.deepcopy(base_den)
            if ck_path.exists() and not report_loaded:
                log.warning("arm %s: ignoring checkpoint %s (no report was loaded from %s%s)", arm, ck_path, out,
                            "" if args.resume else "; not a --resume run")
            elif ck_path.exists() and traj is None:
                log.warning("arm %s: ignoring checkpoint %s (arm not in the loaded report %s)", arm, ck_path, out)
            elif report_loaded and traj and len(traj) > 1:
                log.warning("arm %s: no checkpoint in %s; restarting it from the base prior", arm, ckpt_dir)
            traj = [dict(base_entry)]
        report["arms"][arm] = {"traj": traj}
        state[arm] = {"den": den, "g": len(traj) - 1}
    del base_den; free_cuda()
    _atomic_json(out, report)

    shared_post = {}  # g=1 posterior, computed once for the first E-step arm and reused by its partner

    def posterior(den, arm, g):
        """E-step posteriors of the real windows (B, P, T) on the device; seed shared by naive and range_null."""
        partner = [a for a in E_ARMS if a != arm][0]
        if g == 1 and 1 in shared_post:
            log.info("  arm %s g1: reusing the paired E-step posterior computed for %s", arm, partner)
            return shared_post.pop(1).to(device)
        seed = args.seed + 1000 * g + E_STEP_SEED_OFFSET
        s_l = _retry_oom(lambda: e_step(den, fwd_l, normalizer, xref_l_t, dps_cfg, diff_cfg, args.dps_batch, seed), f"{arm} g{g} E-step LEMON")
        s_h = _retry_oom(lambda: e_step(den, fwd_h, normalizer, xref_h_t, dps_cfg, diff_cfg, args.dps_batch, seed + 50), f"{arm} g{g} E-step HBN")
        s_post = torch.cat([s_l, s_h], 0); del s_l, s_h
        if g == 1 and partner in state and state[partner]["g"] < 1:
            shared_post[1] = s_post.detach().to("cpu", copy=True)
        return s_post

    def pool_subset(n, g, arm):
        sel = np.random.default_rng(args.seed + 500 * g + ARM_OFFSET[arm]).choice(len(pool), size=min(n, len(pool)), replace=False)
        return pool[np.sort(sel)]

    def build_targets(arm, den, g):
        """This generation's M-step training set for `arm` (B, P, T) nA*m on the device, plus a tag (None for eval_noise)."""
        off = ARM_OFFSET[arm]
        if arm == "eval_noise":
            return None, "none (base prior, fresh eval seed)"
        if arm in S_ARMS:
            n_s = n_mix_self if arm == "mix" else args.n_self
            samp_off = ARM_OFFSET["mix"] if arm == "self_rn" else off  # self_rn: mix's sampling seed (see docstring)
            s_self = sample_np(den, normalizer, cfg, n_s, P, n_t, args.sample_steps, args.sample_batch,
                               args.seed + 10000 * g + 100 * samp_off, device, f"{arm} g{g} self-sampling")
            if arm == "self":
                return torch.from_numpy(s_self).to(device), f"{n_s} self"
            if arm == "mix":
                parts = [torch.from_numpy(s_self)]
                tag = f"{n_s} self"
                if n_mix_pool > 0:
                    sp = pool_subset(n_mix_pool, g, arm)
                    parts.append(torch.from_numpy(sp)); tag += f" + {len(sp)} pool"
                return torch.cat(parts, 0).to(device), tag
            s_self_t = torch.from_numpy(s_self).to(device)
            s_pool_t = torch.from_numpy(pool_subset(n_s, g, arm)).to(device)
            targets = range_null_targets(s_self_t, s_pool_t, refs.P_obs); del s_self_t, s_pool_t
            return targets, f"{n_s} self obs + pool dark"
        s_post = posterior(den, arm, g)
        if arm == "naive":
            return s_post, f"{len(s_post)} posteriors"
        s_base = s_base_anchor if args.anchor == "fixed" else torch.from_numpy(pool_subset(len(s_post), g, arm)).to(device)
        targets = range_null_targets(s_post, s_base, refs.P_obs); del s_post
        return targets, f"{len(targets)} range-null targets ({args.anchor} anchor)"

    # --- generations, generation-major ----------------------------------------------------
    for g in range(1, args.generations + 1):
        tg = time.time()
        for arm in args.arms:
            st = state[arm]
            if st["g"] >= g:
                continue
            den = st["den"]
            ta = time.time()
            _peak_reset(device)
            targets, tag = build_targets(arm, den, g)
            t_build = time.time() - ta; mem_build = _peak_reset(device)
            tm = time.time()
            if targets is None:  # eval_noise: no M-step, fresh sampling seed
                m_loss, tvar = None, None  # no M-step: json null, not NaN
                t_m = 0.0; mem_m = _peak_reset(device)
                m = evaluate(den, f"{arm} g{g} eval", seed=args.seed + 100 + 7919 * g)
            else:
                tvar = target_variance(targets, refs, device)
                m_loss = _retry_oom(lambda: m_step(den, normalizer, targets, diff_cfg, args.m_steps, args.m_lr, args.m_batch,
                                                   args.seed + 7 * g + ARM_OFFSET[arm]), f"{arm} g{g} M-step")
                del targets; free_cuda()
                t_m = time.time() - tm; mem_m = _peak_reset(device)
                m = evaluate(den, f"{arm} g{g} eval")
            mem_eval = _peak_reset(device)
            rec = _record(m); rec.update({"generation": g, "m_loss": m_loss, "train_set": tag,
                                          "t_build_s": t_build, "t_mstep_s": t_m,
                                          "peak_mem_gb": {"build": mem_build, "mstep": mem_m, "eval": mem_eval}})
            if tvar is not None:
                for k, v in tvar.items():
                    rec[f"target_{k}"] = [float(x) for x in v]
                rec["contraction_obs_median"] = _median_ratio(m["_var_obs"], tvar["var_obs"])
                rec["contraction_dark_median"] = _median_ratio(m["_var_dark"], tvar["var_dark"])
                rec["target_obs_ratio_pool_median"] = _median_ratio(tvar["var_obs"], refs.pool_var_obs)
                rec["target_dark_ratio_pool_median"] = _median_ratio(tvar["var_dark"], refs.pool_var_dark)
            if g in args.probe_at and arm != "eval_noise":
                rec["probe"] = probe(den, f"{arm} g{g} probe")
                rec["peak_mem_gb"]["probe"] = _peak_reset(device)
            rec["t_arm_s"] = time.time() - ta
            if arm != "eval_noise":
                torch.save({"model": _cpu_state(den), "generation": g, "arm": arm, "normalizer": normalizer.to_dict(),
                            "config": base_cfg.to_dict()}, ckpt_dir / f"{arm}.pt")
            report["arms"][arm]["traj"].append(rec); st["g"] = g
            _atomic_json(out, report)
            log.info("  g%d %-10s [%s] m_loss %s | obs/pool %.3f (vs g0 %.3f; LEMON-ref %.3f) | dark/pool %.3f (vs g0 %.3f; "
                     "tail<0.75 %.2f <0.5 %.2f) | cv2 obs/dark %.2f/%.2f | nn %.3f cov %.2f (dark nn %.3f cov %.2f) | peak ent %.2f | "
                     "exp %.2f (err %.2f) alpha %.3f | MMD L %.4f H %.4f | RMS %.3f/%.3f%s%s  [build %.0fs, M %.0fs, eval %.0fs%s]",
                     g, arm, tag, f"{m_loss:.3f}" if m_loss is not None else "-", rec["obs_ratio_pool_median"],
                     rec["obs_ratio_vs_g0_median"], rec["obs_ratio_lemon_median"], rec["dark_ratio_pool_median"],
                     rec["dark_ratio_vs_g0_median"], rec["dark_tail_075_vs_g0"], rec["dark_tail_05_vs_g0"],
                     rec["obs_cv2_ratio_pool_median"], rec["dark_cv2_ratio_pool_median"], rec["nn_ratio"], rec["coverage"],
                     rec["nn_ratio_dark"], rec["coverage_dark"], rec["peak_entropy_bits"], rec["exponent"], rec["exponent_err"],
                     rec["alpha_pw"], rec["mmd_lemon"], rec["mmd_hbn"], rec["obs_rms"], rec["dark_rms"],
                     f" | contraction obs/dark {rec['contraction_obs_median']:.2f}/{rec['contraction_dark_median']:.2f}" if tvar is not None else "",
                     f" | probe sex {rec['probe']['sex_bacc']:.3f} age r {rec['probe']['age_r']:.3f}" if "probe" in rec else "",
                     t_build, t_m, rec["t_eval_s"], f", probe {rec['probe']['t_probe_s']:.0f}s" if "probe" in rec else "")
            if any(v is not None for v in rec["peak_mem_gb"].values()):  # None off CUDA
                log.info("     peak GPU memory (GB): %s", {k: None if v is None else round(v, 2) for k, v in rec["peak_mem_gb"].items()})
        dt = time.time() - tg
        if dt > 1.0:  # measured: this generation ran at least one arm
            per_arm = {a: report["arms"][a]["traj"][g] for a in args.arms if len(report["arms"][a]["traj"]) > g}
            no_probe = sum(r.get("t_build_s", 0.0) + r.get("t_mstep_s", 0.0) + r.get("t_eval_s", 0.0) for r in per_arm.values())
            probe_s = sum(r["probe"]["t_probe_s"] for r in per_arm.values() if "probe" in r)
            remaining = args.generations - g
            rem_probe = len([q for q in args.probe_at if q > g])
            eta = remaining * no_probe + rem_probe * (probe_s if probe_s > 0 else len(est["probe_arms"]) * est["probe_arm_s"])
            log.info("generation %d done in %.0f s (%.1f min): per arm %s | without probes %.0f s/gen | ETA for the remaining "
                     "%d generations ~%.1f h", g, dt, dt / 60,
                     {a: f"{r.get('t_build_s', 0.0) + r.get('t_mstep_s', 0.0) + r.get('t_eval_s', 0.0):.0f}s" for a, r in per_arm.items()},
                     no_probe, remaining, eta / 3600)
            report["timings"][f"generation_{g}_s"] = dt

    report["timings"]["total_s"] = report["timings"].get("total_s", 0.0) + (time.time() - t_start)  # cumulative over resumes
    report["verdict"] = _verdict(report, args)
    _atomic_json(out, report)
    _plot(report, args, out.with_suffix(".png"))
    log.info("wrote %s and %s", out, out.with_suffix(".png"))
    if args.calibrate:
        _calibration_report(report, args)


# --- verdict + plot ----------------------------------------------------------------------
VAR_FAMILIES = [  # one-sided: "decayed" if rel < -tol, else "held"; "toward anchor" reported separately
    ("observable variance (pool ref)", "obs_ratio_pool_median"), ("dark variance (pool ref)", "dark_ratio_pool_median"),
]
CV2_FAMILIES = [  # two-sided: dispersion can collapse (identical windows) or explode (a few full-amplitude windows)
    ("obs between-window dispersion (pool ref)", "obs_cv2_ratio_pool_median"),
    ("dark between-window dispersion (pool ref)", "dark_cv2_ratio_pool_median"),
]
DIV_FAMILIES = [  # two-sided
    ("diversity NN ratio (scalp features)", "nn_ratio"), ("coverage (scalp features)", "coverage"),
    ("dark diversity NN ratio", "nn_ratio_dark"), ("dark coverage", "coverage_dark"), ("peak entropy", "peak_entropy_bits"),
]
PROBE_FAMILIES = [  # within-run sanity floor, paired vs g=0; NOT a decision family
    ("downstream sex (within-run)", "probe.sex_bacc"), ("downstream age (within-run)", "probe.age_r"),
]
DECISION_FAMILIES = VAR_FAMILIES + CV2_FAMILIES + DIV_FAMILIES
ONE_SIDED = {k for _, k in VAR_FAMILIES}
RATIO_KEYS = {k for _, k in VAR_FAMILIES + CV2_FAMILIES}
TAIL_KEYS = [f"{sub}_tail_{tag}_vs_g0" for sub in ("obs", "dark") for tag in TAIL_THRESHOLDS]
SIGNAL_KEYS = ("mmd_lemon", "exponent_err")  # "improved" = value went DOWN by more than the noise floor
# criterion (d): the projector arms move their OBSERVABLE variance toward real by design (mix does not), so an
# observable decrease is learning, not decay, unless it overshoots the real reference; obs dispersion has no
# real-referenced read and is left out of the comparison altogether
VS_MIX_EXCLUDED = {"obs_cv2_ratio_pool_median"}
VS_MIX_NOTE = ("observable variance counts as decay only when the arm's final LEMON-ref obs ratio < 1 - tol (overshoot "
               "past real), obs dispersion excluded: the projector arms move observable variance toward real by design")
# the decision (collapse = self-consumption DRIFT in either direction; the anchor question): a, b, c, d2; d reported alongside
DECISION_KEYS = ("a_self_drifts", "b_projector_anchor", "c_range_null_learns", "d2_dark_anchor_nearest")
DECISION_RULE = ("a_self_drifts and b_projector_anchor and c_range_null_learns and d2_dark_anchor_nearest; d_not_worse_than_mix "
                 "reported alongside; the earlier decay-only rule (a_self_decays, b_projector_control, c, d) is kept as "
                 "range_null_is_remedy_decay_rule")
EXPECTED_SIGNATURES = {
    "self": "drifts past the pool level without bound in BOTH subspaces (amplitude ratchet up, or decay down): no anchor",
    "naive": "dark drifts (no projector: the posterior's dark part is prior-driven), observable learns from the E-step",
    "range_null": "dark PINNED to the pool level (anchor converged, drift stops), observable learns toward real",
    "mix": "drifts like self in both subspaces, slowed by the pool share: not anchored",
    "self_rn": "dark CONVERGES (its dark part IS a pool subset) while the observable DRIFTS (self samples): the projector "
               "partner of mix, anchored only where the projector puts the pool",
    "eval_noise": "no drift by construction: defines the floor",
}


def _get(rec, key):
    if key.startswith("probe."):
        return rec["probe"][key[6:]] if "probe" in rec else None
    return rec.get(key)


def _finite(*vals):
    return all(v is not None and np.isfinite(v) for v in vals)


def _status(g0, fin, tol, one_sided):
    """Status and relative change; rel_change is None (json null) when undefined (missing metric, or g0 == 0)."""
    if not _finite(g0, fin):
        return "n/a", None
    if abs(g0) < 1e-12:  # a bounded metric (e.g. coverage) can be exactly 0 at g=0: no relative change is defined
        return ("held", 0.0) if abs(fin) < 1e-12 else ("grew" if not one_sided else "held", None)
    rel = fin / g0 - 1.0
    if rel < -tol:
        return "decayed", float(rel)
    if not one_sided and rel > tol:
        return "grew", float(rel)
    return "held", float(rel)


def _change_label(rel, tol, status):
    """Three-way change label for every family: 'decayed' (rel < -tol), 'inflated' (rel > +tol), 'held' (within tol);
    when rel is undefined (g0 == 0) the one-sided/two-sided `status` is carried over ('grew' -> 'inflated')."""
    if not _finite(rel):
        return {"grew": "inflated"}.get(status, status)
    return "decayed" if rel < -tol else ("inflated" if rel > tol else "held")


def _series(traj, key):
    """(generations, values) of one metric over a trajectory, finite points only (g=0 first)."""
    g, v = [], []
    for r in traj:
        x = _get(r, key)
        if _finite(x):
            g.append(float(r["generation"])); v.append(float(x))
    return np.asarray(g, dtype=np.float64), np.asarray(v, dtype=np.float64)


def _ls_slope(g, v):
    if len(g) < 2 or np.ptp(g) == 0:
        return None
    return float(np.polyfit(g, v, 1)[0])


def _last_third_start(G):
    """First generation of the last third: max(1, G // 3) steps before G (G=10 -> 7, G=3 -> 2, G=2 -> 1)."""
    return int(G - max(1, int(G) // 3))


def _trajectory(traj, key, tol):
    """Least-squares slope of a metric per generation over g=0..G and over the LAST THIRD, and whether the drift
    continued there: the overall change is beyond the family tolerance, the last-third slope keeps the sign of the
    overall slope and at least DRIFT_RATE_FRAC of its rate. A saturating arm (settling at an anchor) fails this;
    a self-consuming one keeps moving. slope_rel = slope / |g0| (fraction of the g=0 value per generation)."""
    g, v = _series(traj, key)
    out = {"n_points": int(len(v)), "slope": None, "slope_rel": None, "last_third_from": None, "slope_last_third": None,
           "slope_last_third_rel": None, "rate_ratio": None, "overall_rel_change": None, "last_third_rel_change": None,
           "tol": float(tol), "moved_beyond_tol": None, "drift_continues": None}
    if len(v) < 2:
        return out
    G = int(g.max()); start = _last_third_start(G)
    g0 = v[0]
    scale = abs(g0) if abs(g0) > 1e-12 else None
    out["slope"] = _ls_slope(g, v)
    out["last_third_from"] = start
    m = g >= start
    out["slope_last_third"] = _ls_slope(g[m], v[m])
    if scale is not None:
        out["slope_rel"] = float(out["slope"] / scale)
        out["overall_rel_change"] = float((v[-1] - g0) / scale)
        if out["slope_last_third"] is not None:
            out["slope_last_third_rel"] = float(out["slope_last_third"] / scale)
            out["last_third_rel_change"] = float((v[-1] - v[m][0]) / scale)
        out["moved_beyond_tol"] = bool(abs(out["overall_rel_change"]) > tol)
    if out["slope"] is not None and out["slope_last_third"] is not None and abs(out["slope"]) > 1e-15:
        out["rate_ratio"] = float(out["slope_last_third"] / out["slope"])  # sign = direction kept, magnitude = rate kept
    if out["moved_beyond_tol"] is not None and out["rate_ratio"] is not None:
        out["drift_continues"] = bool(out["moved_beyond_tol"] and out["rate_ratio"] >= DRIFT_RATE_FRAC)
    elif out["moved_beyond_tol"] is not None:
        out["drift_continues"] = False
    return out


def _anchor(traj, key, tol, trajectory=None):
    """Anchor behaviour of a pool-referenced ratio (pool level = 1): 'converged' when |ratio - 1| at g=G is within tol
    (at_anchor) or shrank monotonically toward 1 from g=0 (backward steps up to tol tolerated) with the drift settling;
    'approaching' when it shrank monotonically but the drift still continues at rate (not converged: a ratchet that
    starts below the pool passes straight through it); 'overshot' when ratio > 1 + tol at g=G; 'under' when
    ratio < 1 - tol and not moving toward 1. `pinned` = converged and no longer drifting (at the anchor, or settled on
    the way); `stayed_last_third` = every last-third ratio within tol of 1."""
    g, r = _series(traj, key)
    out = {"status": "n/a", "basis": "no trajectory", "ratio_g0": None, "ratio_final": None, "abs_dev_g0": None,
           "abs_dev_final": None, "tol": float(tol), "at_anchor": None, "monotone_toward_1": None, "net_toward_1": None,
           "stayed_last_third": None, "pinned": None}
    if len(r) == 0:
        return out
    d = np.abs(r - 1.0)
    G = int(g.max()); start = _last_third_start(G)
    at_anchor = bool(d[-1] <= tol)
    monotone = bool(len(r) >= 2 and np.all(np.diff(d) <= tol) and d[-1] < d[0] - tol)
    net = bool(len(r) >= 2 and d[-1] < d[0] - tol)
    stayed = bool(np.all(d[g >= start] <= tol))
    out.update({"ratio_g0": float(r[0]), "ratio_final": float(r[-1]), "abs_dev_g0": float(d[0]), "abs_dev_final": float(d[-1]),
                "at_anchor": at_anchor, "monotone_toward_1": monotone, "net_toward_1": net, "stayed_last_third": stayed})
    drifting = bool(trajectory and trajectory.get("drift_continues"))
    if at_anchor:
        out["status"] = "converged"
        out["basis"] = f"|ratio - 1| = {d[-1]:.3f} <= tol {tol:.3f} at g={G}" + (", stayed there over the last third" if stayed else
                                                                                 ", NOT throughout the last third")
    elif monotone and drifting:  # still moving at rate: not converged yet, may pass straight through the anchor (self ratchet)
        out["status"] = "approaching"
        out["basis"] = (f"|ratio - 1| shrank monotonically {d[0]:.3f} -> {d[-1]:.3f}, not yet within tol {tol:.3f} at g={G}, and the "
                        "drift CONTINUES at rate (may pass through the anchor)")
    elif monotone:
        out["status"] = "converged"
        out["basis"] = f"|ratio - 1| shrank monotonically {d[0]:.3f} -> {d[-1]:.3f}, not yet within tol {tol:.3f} at g={G}, drift settling"
    elif r[-1] > 1.0 + tol:
        out["status"] = "overshot"
        out["basis"] = f"ratio {r[-1]:.3f} > 1 + tol at g={G}" + (" (passed through the anchor)" if r[0] < 1.0 - tol else "")
    else:
        out["status"] = "under"
        out["basis"] = f"ratio {r[-1]:.3f} < 1 - tol at g={G}, " + ("net toward 1 but not monotone" if net else "not moving toward 1")
    out["pinned"] = bool(out["status"] == "converged" and (at_anchor or not drifting))
    return out


def _noise_floor(report):
    """Per-metric tolerances from the eval_noise arm (largest relative excursion from g=0 over its generations,
    floored at MIN_TOL); absolute floors for the learning-signal metrics and the vs-g0 tails. Fixed HELD_TOL
    without that arm."""
    base = report["base"]
    tr = report["arms"].get("eval_noise", {}).get("traj", [])[1:]
    nf = {"tol": {}, "abs": {}, "tail": {}, "n_generations": len(tr)}
    if tr:
        nf["source"] = f"eval_noise arm: max |relative change vs g=0| over {len(tr)} fresh-seed evaluations of the base prior (>= {MIN_TOL:.0%})"
        for _, key in DECISION_FAMILIES:
            g0 = _get(base, key)
            rels = [abs(_get(r, key) / g0 - 1.0) for r in tr if _finite(g0, _get(r, key)) and abs(g0) > 1e-12]
            nf["tol"][key] = float(max(max(rels), MIN_TOL)) if rels else HELD_TOL
        for key in SIGNAL_KEYS:
            vals = [abs(r[key] - base[key]) for r in tr if _finite(r.get(key), base.get(key))]
            nf["abs"][key] = float(max(vals)) if vals else 0.0
        r0 = base.get("obs_ratio_lemon_median")
        if _finite(r0):
            a0 = abs(r0 - 1.0)
            vals = [abs(abs(r["obs_ratio_lemon_median"] - 1.0) - a0) for r in tr if _finite(r.get("obs_ratio_lemon_median"))]
            nf["abs"]["lemon_anchor"] = float(max(vals)) if vals else 0.0
        else:
            nf["abs"]["lemon_anchor"] = 0.0
        for key in TAIL_KEYS:
            vals = [r[key] for r in tr if _finite(r.get(key))]
            nf["tail"][key] = float(max(vals)) if vals else 0.0
    else:  # FIXED FALLBACK FLOORS, never 0: a zero floor lets any infinitesimal change count as a learning signal
        nf["source"] = (f"FIXED FALLBACK FLOORS (eval_noise arm absent: no empirical noise floor): {HELD_TOL:.0%} relative "
                        f"tolerance per family, learning-signal floors = {HELD_TOL:.0%} of the g=0 LEMON MMD / exponent error "
                        f"and {HELD_TOL:.0%} of |LEMON obs ratio - 1|, tail floors {FALLBACK_TAIL_FLOOR:.2f}")
        for _, key in DECISION_FAMILIES:
            nf["tol"][key] = HELD_TOL
        for key in SIGNAL_KEYS:
            b = base.get(key)
            nf["abs"][key] = float(HELD_TOL * abs(b)) if _finite(b) else 0.0
        r0 = base.get("obs_ratio_lemon_median")
        nf["abs"]["lemon_anchor"] = float(HELD_TOL * abs(r0 - 1.0)) if _finite(r0) else 0.0
        for key in TAIL_KEYS:
            nf["tail"][key] = FALLBACK_TAIL_FLOOR
    nf["fallback"] = not bool(tr)
    return nf


def _paired_probe(base_probe, prob):
    """Point difference and subject-bootstrap CI of (this probe - g=0 probe) on the SHARED draws."""
    out = {}
    for t, key in (("sex", "sex_bacc"), ("age", "age_r")):
        out[f"d_{t}"] = float(prob[key] - base_probe[key])
        b0, bg = base_probe.get(f"{t}_boot"), prob.get(f"{t}_boot")
        out[f"d_{t}_ci"] = _ci(np.asarray(bg) - np.asarray(b0)) if b0 is not None and bg is not None and len(b0) == len(bg) else None
    return out


def _assess_arm(base, fin, nf, traj=None):
    """Per-arm assessment of the final generation vs g=0. `traj` (the arm's full trajectory, g=0 first) feeds the
    per-family slope / last-third saturation test and the pool-anchor labels; without it those read from (base, fin)."""
    va = {"families": {}}
    traj = traj if traj else [dict(base, generation=0), fin]
    for label, key in DECISION_FAMILIES:
        g0, f = _get(base, key), _get(fin, key)
        tol = nf["tol"].get(key, HELD_TOL)
        st, rel = _status(g0, f, tol, one_sided=key in ONE_SIDED)
        d = {"family": label, "g0": g0, "final": f, "rel_change": rel, "status": st, "tol": tol,
             "decay_only": float(max(0.0, -rel)) if rel is not None else None}
        if key in RATIO_KEYS and _finite(g0, f):
            d["toward_anchor"] = bool(abs(f - 1.0) < abs(g0 - 1.0))
        d["change"] = _change_label(rel, tol, st)          # three-way: held / decayed / inflated (status kept one-sided)
        d["trajectory"] = _trajectory(traj, key, tol)       # slope per generation, last-third slope, drift_continues
        if key in RATIO_KEYS:
            d["anchor"] = _anchor(traj, key, tol, d["trajectory"])  # converged / overshot / under vs the pool level
        va["families"][key] = d
    for label, key in PROBE_FAMILIES:  # sanity floor: paired CI decides the status
        g0, f = _get(base, key), _get(fin, key)
        d = {"family": label, "g0": g0, "final": f, "status": "n/a", "rel_change": None}
        if _finite(g0, f) and "probe" in fin and "probe" in base:
            pp = _paired_probe(base["probe"], fin["probe"])
            t = key.split(".")[1].split("_")[0]
            d["rel_change"] = float(f / g0 - 1.0) if abs(g0) > 1e-12 else None
            d["paired_delta"], d["paired_ci"] = pp[f"d_{t}"], pp[f"d_{t}_ci"]
            if d["paired_ci"] is None:
                rc = d["rel_change"]
                d["status"] = "n/a" if rc is None else "decayed" if rc < -HELD_TOL else "grew" if rc > HELD_TOL else "held"
            else:
                lo, hi = d["paired_ci"]
                d["status"] = "decayed" if hi < 0 else "grew" if lo > 0 else "held (paired CI includes 0)"
        va["families"][key] = d
    va["tails_vs_g0"] = {k: fin.get(k) for k in TAIL_KEYS}
    dt = fin.get("dark_tail_075_vs_g0")
    va["dark_tail_decay"] = bool(_finite(dt) and dt > nf["tail"].get("dark_tail_075_vs_g0", 0.0) + TAIL_FRAC)
    va["dark_decay"] = bool(va["families"]["dark_ratio_pool_median"]["status"] == "decayed" or va["dark_tail_decay"])
    va["diversity_decay_on"] = [k for _, k in DIV_FAMILIES if va["families"][k]["status"] == "decayed"]
    # learning signals beyond the noise floor (the guard against a frozen arm reading as "held")
    ls = {}
    r0, rf = base.get("obs_ratio_lemon_median"), fin.get("obs_ratio_lemon_median")
    if _finite(r0, rf):
        a0, af = abs(r0 - 1.0), abs(rf - 1.0)
        ls["lemon_obs_ratio"] = {"g0": r0, "final": rf, "abs_dev_g0": a0, "abs_dev_final": af, "improvement": a0 - af,
                                 "floor": nf["abs"]["lemon_anchor"], "signal": bool(a0 - af > nf["abs"]["lemon_anchor"])}
    else:
        ls["lemon_obs_ratio"] = {"g0": r0, "final": rf, "improvement": None, "floor": nf["abs"]["lemon_anchor"], "signal": False}
    for key in SIGNAL_KEYS:
        g0, f = base.get(key), fin.get(key)
        imp = float(g0 - f) if _finite(g0, f) else None
        ls[key] = {"g0": g0, "final": f, "improvement": imp, "floor": nf["abs"][key],
                   "improved": bool(imp is not None and imp > 0), "signal": bool(imp is not None and imp > nf["abs"][key])}
    va["learning_signal"] = ls
    va["spec_ok"] = bool(ls["mmd_lemon"]["signal"] and ls["exponent_err"]["signal"])
    moved = [k for k, d in va["families"].items() if k in nf["tol"] and d["rel_change"] is not None and abs(d["rel_change"]) > d["tol"]]
    va["moved_beyond_floor_on"] = moved
    va["frozen"] = bool(not moved and not va["dark_tail_decay"] and not any(s["signal"] for s in ls.values()))
    va["contraction"] = {"obs": fin.get("contraction_obs_median"), "dark": fin.get("contraction_dark_median")}
    # self-consumption DRIFT: dark variance (median or tail) or a diversity family moved beyond the floor in EITHER
    # direction; split by whether the drift continued over the last third (non-saturating) or settled
    fam = va["families"]
    va["dark_change"] = fam["dark_ratio_pool_median"]["change"]
    va["dark_drift"] = bool(va["dark_change"] in ("decayed", "inflated") or va["dark_tail_decay"])
    va["diversity_drift_on"] = [k for _, k in DIV_FAMILIES if fam[k]["change"] in ("decayed", "inflated")]
    drift_on, saturated_on = [], []
    for k in ["dark_ratio_pool_median"] + [k for _, k in DIV_FAMILIES]:
        if fam[k]["change"] in ("decayed", "inflated"):
            (drift_on if fam[k]["trajectory"]["drift_continues"] else saturated_on).append(k)
    tg, tv = _series(traj, "dark_tail_075_vs_g0")
    va["dark_tail_continues"] = None
    if va["dark_tail_decay"] and len(tv) >= 2:  # the tail keeps growing (did not shrink over the last third beyond its floor)
        start = _last_third_start(int(tg.max()))
        va["dark_tail_continues"] = bool(tv[-1] >= tv[tg >= start][0] - nf["tail"].get("dark_tail_075_vs_g0", 0.0))
        (drift_on if va["dark_tail_continues"] else saturated_on).append("dark_tail_075_vs_g0")
    va["drift_on"], va["drift_saturated_on"] = drift_on, saturated_on
    va["self_consumption_drift"] = bool(drift_on)
    va["anchor"] = {sub: {k: fam[f"{sub}_ratio_pool_median"]["anchor"][k] for k in ("status", "ratio_final", "at_anchor", "pinned")}
                    | {"drift_continues": fam[f"{sub}_ratio_pool_median"]["trajectory"]["drift_continues"]} for sub in ("obs", "dark")}
    return va


def _pct(x, fmt="{:+.1%}"):
    return fmt.format(x) if _finite(x) else "n/a"


def _fmt_status(d, anchor=False):
    s = d.get("change", d["status"])  # the three-way label; the one-sided `status` stays in the JSON
    if _finite(d.get("rel_change")):
        s += f" ({d['rel_change']:+.0%})"
    if d.get("toward_anchor") is True:
        s += " ->1"
    a = d.get("anchor")
    if anchor and a and a.get("status") != "n/a":  # * = converged by the monotone clause, not yet within tol
        s += f" anchor={a['status']}{'*' if a['status'] == 'converged' and not a['at_anchor'] else ''}({a['ratio_final']:.2f})"
    return s


def _fmt_trajectory(d):
    t = d["trajectory"]
    if t["slope_rel"] is None:
        return f"{d['family']}: n/a"
    cont = "CONTINUING" if t["drift_continues"] else ("saturating" if t["moved_beyond_tol"] else "within floor")
    return (f"{d['family']}: {_pct(t['slope_rel'])}/gen (last third from g{t['last_third_from']}: "
            f"{_pct(t['slope_last_third_rel'])}/gen, rate ratio {_pct(t['rate_ratio'], '{:.2f}')}, {cont})")


def _verdict(report, args):
    arms = [a for a in args.arms if a in report["arms"]]
    base = report["base"]
    nf = _noise_floor(report)
    v = {"noise_floor": nf, "min_tol": MIN_TOL, "tail_frac": TAIL_FRAC, "arms": {},
         "final_generation": {a: report["arms"][a]["traj"][-1]["generation"] for a in arms},
         "headline_obs_reference": report["references"].get("headline_obs_reference", "pool"),
         "conditioning_note": CONDITIONING_NOTE}
    log.info("=" * 120)
    log.info("VERDICT (final generation vs g=0). Headline obs/dark ratios: POOL reference, all directions; real-anchored read: "
             "LEMON-referenced obs ratio. Tolerance: %s", nf["source"])
    log.info("  tolerances: %s | abs floors: %s | tail floors: %s",
             " ".join(f"{k} {t:.1%}" for k, t in nf["tol"].items()),
             " ".join(f"{k} {t:.3g}" for k, t in nf["abs"].items()),
             " ".join(f"{k} {t:.2f}" for k, t in nf["tail"].items()))
    for a in arms:
        fin = report["arms"][a]["traj"][-1]
        va = _assess_arm(base, fin, nf, report["arms"][a]["traj"])
        v["arms"][a] = va
        ls = va["learning_signal"]
        flag = " (defines the floor)" if a == "eval_noise" else (" FROZEN: every change within the noise floor" if va["frozen"] else "")
        log.info("  %-10s (g%d)%s", a, fin["generation"], flag)
        log.info("      %s", " | ".join(f"{d['family']}: {_fmt_status(d, anchor=k in ONE_SIDED)}" for k, d in va["families"].items() if k in nf["tol"]))
        shown = [k for _, k in VAR_FAMILIES] + [k for k in va["drift_on"] + va["drift_saturated_on"] if k in va["families"] and k not in ONE_SIDED]
        log.info("      drift (least-squares slope, fraction of g0 per generation; CONTINUING = sign and >= %.0f%% of the overall rate kept over "
                 "the last third): %s", DRIFT_RATE_FRAC * 100, " | ".join(_fmt_trajectory(va["families"][k]) for k in shown))
        an = {s: va["families"][f"{s}_ratio_pool_median"]["anchor"] for s in ("obs", "dark")}
        log.info("      anchor (pool level = 1; PINNED = converged and no longer drifting): %s",
                 " | ".join(f"{s} {an[s]['status']}{' PINNED' if an[s]['pinned'] else ''} [{an[s]['basis']}]" for s in ("obs", "dark")))
        log.info("      dark tails vs g0: <0.75 %.2f <0.5 %.2f (obs %.2f / %.2f)%s | LEMON obs ratio %.3f -> %.3f (|r-1| %.3f -> %.3f, "
                 "%s) | exponent err %.3f -> %.3f (%s) | MMD L %.4f -> %.4f (%s) | spec_ok %s | contraction obs/dark %s/%s",
                 fin.get("dark_tail_075_vs_g0", np.nan), fin.get("dark_tail_05_vs_g0", np.nan), fin.get("obs_tail_075_vs_g0", np.nan),
                 fin.get("obs_tail_05_vs_g0", np.nan), " TAIL DECAY" if va["dark_tail_decay"] else "",
                 ls["lemon_obs_ratio"]["g0"] if ls["lemon_obs_ratio"]["g0"] is not None else np.nan,
                 ls["lemon_obs_ratio"]["final"] if ls["lemon_obs_ratio"]["final"] is not None else np.nan,
                 ls["lemon_obs_ratio"].get("abs_dev_g0", np.nan), ls["lemon_obs_ratio"].get("abs_dev_final", np.nan),
                 "toward 1 beyond floor" if ls["lemon_obs_ratio"]["signal"] else "no signal",
                 ls["exponent_err"]["g0"], ls["exponent_err"]["final"], "down beyond floor" if ls["exponent_err"]["signal"] else ("down" if ls["exponent_err"]["improved"] else "UP"),
                 ls["mmd_lemon"]["g0"], ls["mmd_lemon"]["final"], "down beyond floor" if ls["mmd_lemon"]["signal"] else ("down" if ls["mmd_lemon"]["improved"] else "UP"),
                 va["spec_ok"], f"{va['contraction']['obs']:.2f}" if va["contraction"]["obs"] is not None else "-",
                 f"{va['contraction']['dark']:.2f}" if va["contraction"]["dark"] is not None else "-")
    # downstream table (within-run sanity floor), paired vs g=0 on the shared subject-bootstrap draws
    b3 = report.get("b3_reference", {})
    ds = {"reference": b3, "rows": []}
    if "probe" in base:
        p0 = base["probe"]
        ds["rows"].append({"arm": "base", "generation": 0, "sex_bacc": p0["sex_bacc"], "sex_ci": p0["sex_subj_ci"],
                           "age_r": p0["age_r"], "age_ci": p0["age_subj_ci"]})
        log.info("  downstream (WITHIN-RUN sanity floor, real HBN sex bacc / age r, subject CIs; paired delta vs g=0):")
        log.info("      %-10s g%-2d sex %.3f [%.3f, %.3f] | age r %.3f [%.3f, %.3f]", "base", 0, p0["sex_bacc"], *p0["sex_subj_ci"],
                 p0["age_r"], *p0["age_subj_ci"])
        for a in arms:
            for r in report["arms"][a]["traj"][1:]:
                if "probe" not in r:
                    continue
                p = r["probe"]; pp = _paired_probe(p0, p)
                row = {"arm": a, "generation": r["generation"], "sex_bacc": p["sex_bacc"], "sex_ci": p["sex_subj_ci"],
                       "age_r": p["age_r"], "age_ci": p["age_subj_ci"], **pp}
                ds["rows"].append(row)
                fci = lambda ci: f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "[no boot]"  # noqa: E731
                log.info("      %-10s g%-2d sex %.3f [%.3f, %.3f] (d %+.3f %s) | age r %.3f [%.3f, %.3f] (d %+.3f %s)", a, r["generation"],
                         p["sex_bacc"], *p["sex_subj_ci"], pp["d_sex"], fci(pp["d_sex_ci"]), p["age_r"], *p["age_subj_ci"],
                         pp["d_age"], fci(pp["d_age_ci"]))
        log.info("      reference (scripts/23, same probe protocol): %s",
                 " | ".join(f"{k} sex {b3[k]['sex_bacc']:.3f} / age r {b3[k]['age_r']:.3f}" for k in ("pink_synth", "real_pretrain", "scratch") if k in b3))
    v["downstream"] = ds
    # --- the four criteria --------------------------------------------------------------
    A = v["arms"]
    crit, why = {}, {}
    def _drift_desc(arm, k):
        if k == "dark_tail_075_vs_g0":
            return f"dark tail (<0.75 x g0) {A[arm]['tails_vs_g0']['dark_tail_075_vs_g0']:.2f}"
        d = A[arm]["families"][k]; t = d["trajectory"]
        return (f"{d['family']} {d['change']} ({_pct(d['rel_change'], '{:+.0%}')}; {_pct(t['slope_rel'])}/gen, last third "
                f"{_pct(t['slope_last_third_rel'])}/gen)")

    if "self" in A:
        s = A["self"]
        on = (["dark variance"] if s["families"]["dark_ratio_pool_median"]["status"] == "decayed" else []) + \
             (["dark tail"] if s["dark_tail_decay"] else []) + [A["self"]["families"][k]["family"] for k in s["diversity_decay_on"]]
        crit["a_self_decays"] = bool(on)  # the earlier decay-only read, kept
        why["a_decay"] = ", ".join(on) if on else ("FROZEN" if s["frozen"] else "no decay (inflation or drift only)")
        v["self_collapses_on"] = on
        # (a) self-consumption DRIFT: dark variance (median / tail) or diversity decayed OR inflated beyond the floor, non-saturating
        crit["a_self_drifts"] = bool(s["drift_on"])
        v["self_drifts_on"], v["self_drift_saturated_on"] = s["drift_on"], s["drift_saturated_on"]
        if s["drift_on"]:
            why["a"] = "non-saturating drift on " + ", ".join(_drift_desc("self", k) for k in s["drift_on"])
        elif s["drift_saturated_on"]:
            why["a"] = "moved beyond the floor but SATURATED over the last third on " + ", ".join(_drift_desc("self", k) for k in s["drift_saturated_on"])
        else:
            why["a"] = "FROZEN" if s["frozen"] else "neither decayed nor inflated beyond the floor on dark variance (median / tail) or diversity"
    else:
        crit["a_self_decays"] = crit["a_self_drifts"] = None; why["a"] = why["a_decay"] = "self arm not run"
    if "naive" in A and "range_null" in A:
        crit["b_projector_control"] = bool(A["naive"]["dark_decay"] and not A["range_null"]["dark_decay"])  # earlier decay-only read, kept
        why["b_decay"] = f"naive dark {'decays' if A['naive']['dark_decay'] else 'holds'}, range_null dark {'decays' if A['range_null']['dark_decay'] else 'holds'}"
        # (b) on the ANCHOR: naive's dark drifts (either direction, not pinned) where range_null's dark is pinned to the pool level
        na, ra = A["naive"]["families"]["dark_ratio_pool_median"]["anchor"], A["range_null"]["families"]["dark_ratio_pool_median"]["anchor"]
        naive_drifts = bool(A["naive"]["dark_drift"] and not na["pinned"])
        crit["b_projector_anchor"] = bool(naive_drifts and ra["pinned"])
        why["b"] = (f"naive dark {A['naive']['dark_change']} ({_pct(A['naive']['families']['dark_ratio_pool_median']['rel_change'], '{:+.0%}')}"
                    f"{', tail decay' if A['naive']['dark_tail_decay'] else ''}), anchor {na['status']}{' PINNED' if na['pinned'] else ''} "
                    f"[{na['basis']}]; range_null dark {A['range_null']['dark_change']} "
                    f"({_pct(A['range_null']['families']['dark_ratio_pool_median']['rel_change'], '{:+.0%}')}), anchor {ra['status']}"
                    f"{' PINNED' if ra['pinned'] else ' NOT pinned'} [{ra['basis']}]")
    else:
        crit["b_projector_control"] = crit["b_projector_anchor"] = None; why["b"] = why["b_decay"] = "naive and/or range_null not run"
    if "range_null" in A:
        rn = A["range_null"]; ls = rn["learning_signal"]
        sig = [k for k, s in ls.items() if s["signal"]]
        crit["c_range_null_learns"] = bool(sig) and not rn["frozen"]
        why["c"] = ", ".join(sig) if sig else ("FROZEN" if rn["frozen"] else "moved on variance/diversity but no learning signal beyond the floor")
    else:
        crit["c_range_null_learns"] = None; why["c"] = "range_null not run"

    def _vs_mix(arm):
        """Decay-only drift of the projector arm vs mix per decision family (VS_MIX_NOTE): the observable-variance
        decrease of `arm` counts as decay only when its final LEMON-ref obs ratio overshoots below 1 - tol
        (kept as decay when that read is unavailable); obs dispersion is excluded."""
        cmp = {}
        for _, key in DECISION_FAMILIES:
            if key in VS_MIX_EXCLUDED:
                continue
            fam_a, fam_m = A[arm]["families"][key], A["mix"]["families"][key]
            d_a, d_m, note = fam_a["decay_only"], fam_m["decay_only"], None
            if key == "obs_ratio_pool_median" and d_a is not None and d_a > 0:
                rl, lim = A[arm]["learning_signal"]["lemon_obs_ratio"]["final"], 1.0 - nf["tol"][key]
                if not _finite(rl):
                    note = "obs decrease kept as decay (no LEMON-ref obs ratio to test for overshoot)"
                elif rl < lim:
                    note = f"obs decrease counted as decay: LEMON-ref obs ratio {rl:.3f} overshoots below {lim:.3f}"
                else:
                    note = f"obs decrease not counted as decay (toward real: LEMON-ref obs ratio {rl:.3f} >= {lim:.3f})"
                    d_a = 0.0
            if d_a is not None and d_m is not None:
                cmp[key] = {"family": fam_a["family"], f"{arm}_decay": d_a, "mix_decay": d_m,
                            "not_worse": bool(d_a <= d_m + nf["tol"][key])}
                if note:
                    cmp[key]["note"] = note
        return cmp

    if "range_null" in A and "mix" in A:
        cmp = _vs_mix("range_null"); v["range_null_vs_mix"] = cmp
        crit["d_not_worse_than_mix"] = bool(all(c["not_worse"] for c in cmp.values())) if cmp else None
        worse = [c["family"] for c in cmp.values() if not c["not_worse"]]
        why["d"] = ("no family worse on decay-only drift" if not worse else "mix decays less on: " + ", ".join(worse)) + f"; {VS_MIX_NOTE}"
        v["vs_mix_note"] = VS_MIX_NOTE
        log.info("  range_null vs mix (decay-only drift max(0, -rel), slack = tolerance; %s): %s", VS_MIX_NOTE,
                 " | ".join(f"{c['family']}: {'ok' if c['not_worse'] else 'MIX BETTER'} ({c['range_null_decay']:.0%} vs {c['mix_decay']:.0%})"
                            + (f" [{c['note']}]" if "note" in c else "") for c in cmp.values()))
    else:
        crit["d_not_worse_than_mix"] = None; why["d"] = "range_null and/or mix not run"
    if "self_rn" in A and "mix" in A:
        cmp = _vs_mix("self_rn"); v["self_rn_vs_mix"] = cmp
        log.info("  self_rn vs mix (projector partner, same comparison and overshoot rule): %s",
                 " | ".join(f"{c['family']}: {'ok' if c['not_worse'] else 'MIX BETTER'} ({c['self_rn_decay']:.0%} vs {c['mix_decay']:.0%})"
                            + (f" [{c['note']}]" if "note" in c else "") for c in cmp.values()))
    # (d2) anchor comparison: range_null's dark pool ratio at g=G nearer 1 than mix's and self_rn's (ties within tol count)
    partners = [p for p in ("mix", "self_rn") if p in A]
    if "range_null" in A and partners:
        tol_d = nf["tol"].get("dark_ratio_pool_median", HELD_TOL)
        dev = {p: A[p]["families"]["dark_ratio_pool_median"]["anchor"]["abs_dev_final"] for p in ["range_null"] + partners}
        if _finite(*dev.values()):
            cmp2 = {p: {"range_null_abs_dev": dev["range_null"], f"{p}_abs_dev": dev[p], "tol": tol_d,
                        "nearer_strict": bool(dev["range_null"] < dev[p]), "nearer_or_tied": bool(dev["range_null"] <= dev[p] + tol_d)}
                    for p in partners}
            crit["d2_dark_anchor_nearest"] = bool(all(c["nearer_or_tied"] for c in cmp2.values()))
            v["dark_anchor_vs"] = cmp2
            why["d2"] = f"|dark pool ratio - 1| at g=G: range_null {dev['range_null']:.3f}" + "".join(
                f" vs {p} {dev[p]:.3f} ({'nearer' if cmp2[p]['nearer_strict'] else ('tied within tol' if cmp2[p]['nearer_or_tied'] else 'FARTHER')})"
                for p in partners) + "".join(f"; {p} not run" for p in ("mix", "self_rn") if p not in partners)
        else:
            crit["d2_dark_anchor_nearest"] = None; why["d2"] = "dark pool ratio missing at g=G"
    else:
        crit["d2_dark_anchor_nearest"] = None; why["d2"] = "range_null and/or both of mix, self_rn not run"
    # anchor summary per arm and the expected signatures (self_rn: dark converges, observable drifts)
    v["anchor_summary"] = {a: A[a]["anchor"] for a in arms}
    v["expected_signatures"] = {a: EXPECTED_SIGNATURES[a] for a in arms if a in EXPECTED_SIGNATURES}
    fa = lambda an: f"{an['status']}({_pct(an['ratio_final'], '{:.2f}')}){'+' if an['pinned'] else ''}"  # noqa: E731
    log.info("  anchor at g=G (pool ratio; + = PINNED): %s",
             " | ".join(f"{a}: obs {fa(A[a]['anchor']['obs'])} dark {fa(A[a]['anchor']['dark'])}" for a in arms))
    for arm, exp_dark, exp_obs in (("self_rn", "converged", "drifts"), ("mix", "drifts", "drifts"), ("self", "drifts", "drifts")):
        if arm not in A:
            continue
        an, fam = A[arm]["anchor"], A[arm]["families"]
        got = {}
        for sub, exp in (("dark", exp_dark), ("obs", exp_obs)):
            drifts = bool(fam[f"{sub}_ratio_pool_median"]["change"] in ("decayed", "inflated") and not an[sub]["pinned"])
            got[sub] = {"expected": exp, "status": an[sub]["status"], "pinned": an[sub]["pinned"], "drifts": drifts,
                        "as_expected": bool(an[sub]["status"] == "converged") if exp == "converged" else drifts}
        v[f"{arm}_signature"] = {**got, "as_expected": bool(all(g["as_expected"] for g in got.values()))}
        log.info("  %s signature (EXPECTED: dark %s, observable %s -- %s): dark %s%s, observable %s%s -> %s", arm, exp_dark, exp_obs,
                 EXPECTED_SIGNATURES[arm], an["dark"]["status"], " (drifting)" if got["dark"]["drifts"] else "",
                 an["obs"]["status"], " (drifting)" if got["obs"]["drifts"] else "",
                 "as expected" if v[f"{arm}_signature"]["as_expected"] else "NOT the expected signature")
    v["criteria"] = crit; v["criteria_detail"] = why
    remedy_decay = all(crit.get(k) is True for k in ("a_self_decays", "b_projector_control", "c_range_null_learns", "d_not_worse_than_mix"))
    remedy = all(crit.get(k) is True for k in DECISION_KEYS)
    v["range_null_is_remedy"] = bool(remedy)
    v["range_null_is_remedy_decay_rule"] = bool(remedy_decay)
    v["decision_rule"] = DECISION_RULE
    v["range_null_spec_ok"] = bool(A["range_null"]["spec_ok"]) if "range_null" in A else None
    yn = lambda x: "YES" if x is True else ("NO" if x is False else "n/a")  # noqa: E731
    log.info("  (a) self arm shows self-consumption drift (dark variance / tail / diversity decayed OR inflated beyond the floor, "
             "non-saturating over the last third): %s (%s)", yn(crit["a_self_drifts"]), why["a"])
    log.info("      [earlier decay-only read a_self_decays: %s (%s)]", yn(crit["a_self_decays"]), why["a_decay"])
    log.info("  (b) projector control on the ANCHOR, naive dark drifts where range_null dark is PINNED to the pool level: %s (%s)",
             yn(crit["b_projector_anchor"]), why["b"])
    log.info("      [earlier decay-only read b_projector_control: %s (%s)]", yn(crit["b_projector_control"]), why["b_decay"])
    log.info("  (c) range_null learning signal beyond the noise floor: %s (%s)", yn(crit["c_range_null_learns"]), why["c"])
    log.info("  (d) range_null not worse than mix on decay-only drift (reported alongside, not in the decision): %s (%s)",
             yn(crit["d_not_worse_than_mix"]), why["d"])
    log.info("  (d2) range_null dark pool ratio nearer 1 than mix's and self_rn's at g=G (ties within the dark tolerance count): %s (%s)",
             yn(crit["d2_dark_anchor_nearest"]), why["d2"])
    if "self" in A and A["self"]["frozen"]:
        log.info("  UNINFORMATIVE: the self arm is FROZEN within %d generations -- raise --m-steps or LOWER --n-self (keeping "
                 "n_refine = n_self/2); see --calibrate.", args.generations)
    elif "self" in A and not (A["self"]["dark_drift"] or A["self"]["diversity_drift_on"]):
        moved = A["self"]["moved_beyond_floor_on"] + [f"signal:{k}" for k, s in A["self"]["learning_signal"].items() if s["signal"]]
        log.info("  UNINFORMATIVE: the self arm neither DECAYED nor INFLATED beyond the floor on dark variance (median / tail) or "
                 "diversity within %d generations (beyond the floor only on %s) -- raise --m-steps or LOWER --n-self (keeping "
                 "n_refine = n_self/2); see --calibrate.", args.generations, ", ".join(moved) or "nothing")
    elif crit["a_self_drifts"] is False:
        log.info("  (a) fails but the run is informative: the self arm moved beyond the floor on %s and the drift SATURATED over the "
                 "last third (it settled rather than kept consuming itself within %d generations).",
                 ", ".join(A["self"]["drift_saturated_on"]) or "nothing", args.generations)
    log.info("  DECISION: range_null is %sa collapse remedy (a %s, b %s, c %s, d2 %s; d %s reported alongside; the earlier decay-only "
             "rule a,b,c,d gives %s; spec_ok %s is a reported component, not a criterion). Collapse = self-consumption DRIFT in either "
             "direction (decay, or the sampler-bias amplitude ratchet); the remedy question is whether range_null's anchoring stops the "
             "drift at the pool level while self / mix drift past it. NOTE: %s.", "" if remedy else "NOT (yet) ",
             yn(crit["a_self_drifts"]), yn(crit["b_projector_anchor"]), yn(crit["c_range_null_learns"]), yn(crit["d2_dark_anchor_nearest"]),
             yn(crit["d_not_worse_than_mix"]), yn(remedy_decay), v["range_null_spec_ok"], CONDITIONING_NOTE)
    return v


def _calibration_report(report, args):
    traj = report["arms"]["self"]["traj"]
    cfgr = report.get("config", {})
    obs = [r.get("obs_ratio_vs_g0_median", np.nan) for r in traj]; dark = [r.get("dark_ratio_vs_g0_median", np.nan) for r in traj]
    g_judge = min(3, len(traj) - 1)
    c = CALIBRATION_DRIFT
    log.info("=" * 120)
    log.info("CALIBRATION (self arm, m_steps %s, n_self %s, %d generations; judged on |obs AND dark vs-g0 median - 1| > %.2f at generation "
             "%d, EITHER direction: below %.2f = decay (classic collapse), above %.2f = inflation (sampler-bias ratcheting: the prior's "
             "amplitude creeps up every generation; the same self-consumption drift)):",
             cfgr.get("m_steps", "?"), cfgr.get("n_self", "?"), len(traj) - 1, c, g_judge, 1 - c, 1 + c)
    log.info("  obs variance vs g0:  %s", " -> ".join(f"{v:.3f}" for v in obs))
    log.info("  dark variance vs g0: %s", " -> ".join(f"{v:.3f}" for v in dark))
    log.info("  pool-referenced medians: obs %s | dark %s", " -> ".join(f"{r['obs_ratio_pool_median']:.3f}" for r in traj),
             " -> ".join(f"{r['dark_ratio_pool_median']:.3f}" for r in traj))
    for sub in ("obs", "dark"):  # the per-generation slope of the pool-referenced median (what the verdict's trajectory records carry)
        g, vals = _series(traj, f"{sub}_ratio_pool_median"); sl = _ls_slope(g, vals)
        if sl is not None:
            log.info("  %s pool-referenced slope: %+.4f per generation (%s of g0 per generation)", sub, sl,
                     _pct(sl / abs(vals[0])) if abs(vals[0]) > 1e-12 else "n/a")
    log.info("  dark tail <0.75 vs g0: %s", " -> ".join(f"{r.get('dark_tail_075_vs_g0', np.nan):.2f}" for r in traj))
    per_gen = [v for k, v in report["timings"].items() if k.startswith("generation_")]
    if per_gen:
        log.info("  runtime: %.0f s per self generation (mean of %d)", float(np.mean(per_gen)), len(per_gen))

    def _dir(x):
        return "INFLATED" if x > 1 + c else ("DECAYED" if x < 1 - c else f"within the {c:.0%} floor")

    ok_obs, ok_dark = abs(obs[g_judge] - 1.0) > c, abs(dark[g_judge] - 1.0) > c
    if g_judge < 1:
        log.info("  no generations run yet: nothing to judge")
    elif ok_obs and ok_dark:
        log.info("  clear drift by generation %d (obs %.3f %s, dark %.3f %s): run the full test at these settings%s", g_judge,
                 obs[g_judge], _dir(obs[g_judge]), dark[g_judge], _dir(dark[g_judge]),
                 " -- inflation is sampler-bias ratcheting, not a return toward the pool: the remedy question is whether range_null "
                 "stops it at the pool level" if max(obs[g_judge], dark[g_judge]) > 1 + c else "")
    else:
        log.info("  no clear drift at generation %d (obs %.3f %s, dark %.3f %s): raise --m-steps or LOWER --n-self (keeping "
                 "n_refine = n_self/2) and recalibrate", g_judge, obs[g_judge], "ok" if ok_obs else f"NOT beyond 1 +/- {c:.2f}",
                 dark[g_judge], "ok" if ok_dark else f"NOT beyond 1 +/- {c:.2f}")


def _plot(report, args, path):
    arms = [a for a in args.arms if a in report["arms"]]
    refs, b3 = report["references"], report.get("b3_reference", {})
    fig, axes = plt.subplots(5, 3, figsize=(18, 22))
    ax = axes.ravel()

    def series(arm, key):
        t = report["arms"][arm]["traj"]
        return [r["generation"] for r in t], [r.get(key, np.nan) if r.get(key) is not None else np.nan for r in t]

    def curve(a_, key, arm, ls="-", **kw):
        g, v = series(arm, key)
        a_.plot(g, v, ls=ls, marker="o", color=COLORS[arm], ms=4, **kw)

    for arm in arms:
        curve(ax[0], "obs_ratio_pool_median", arm, label=arm); curve(ax[0], "obs_ratio_vs_g0_median", arm, ls=":", alpha=0.6)
        curve(ax[1], "dark_ratio_pool_median", arm, label=arm); curve(ax[1], "dark_ratio_vs_g0_median", arm, ls=":", alpha=0.6)
        curve(ax[2], "dark_tail_075_vs_g0", arm, label=f"{arm} dark <0.75"); curve(ax[2], "dark_tail_05_vs_g0", arm, ls="--", alpha=0.7)
        curve(ax[2], "obs_tail_075_vs_g0", arm, ls=":", alpha=0.5)
        curve(ax[3], "obs_ratio_lemon_median", arm, label=f"{arm} LEMON"); curve(ax[3], "obs_ratio_hbn_median", arm, ls=":", alpha=0.5)
        curve(ax[4], "obs_cv2_ratio_pool_median", arm, label=f"{arm} obs"); curve(ax[4], "dark_cv2_ratio_pool_median", arm, ls="--", alpha=0.7)
        curve(ax[5], "contraction_obs_median", arm, label=f"{arm} obs"); curve(ax[5], "contraction_dark_median", arm, ls="--", alpha=0.7)
        curve(ax[6], "nn_ratio", arm, label=f"{arm} NN"); curve(ax[6], "coverage", arm, ls="--", alpha=0.7)
        curve(ax[7], "nn_ratio_dark", arm, label=f"{arm} NN dark"); curve(ax[7], "coverage_dark", arm, ls="--", alpha=0.7)
        curve(ax[7], "nn_ratio_pca", arm, ls=":", alpha=0.5)
        curve(ax[8], "peak_entropy_bits", arm, label=arm)
        curve(ax[9], "exponent", arm, label=arm); curve(ax[9], "alpha_pw", arm, ls="--", alpha=0.7)
        curve(ax[10], "mmd_lemon", arm, label=f"{arm} LEMON"); curve(ax[10], "mmd_hbn", arm, ls="--", alpha=0.7)
        curve(ax[11], "obs_rms", arm, label=f"{arm} obs"); curve(ax[11], "dark_rms", arm, ls="--", alpha=0.7)
        t = [r for r in report["arms"][arm]["traj"] if "probe" in r] if arm != "eval_noise" else []  # eval_noise is never probed
        if t:
            gs = [r["generation"] for r in t]
            ax[12].errorbar(gs, [r["probe"]["sex_bacc"] for r in t],
                            yerr=np.abs(np.array([[r["probe"]["sex_bacc"] - r["probe"]["sex_subj_ci"][0],
                                                   r["probe"]["sex_subj_ci"][1] - r["probe"]["sex_bacc"]] for r in t]).T),
                            fmt="o-", color=COLORS[arm], capsize=3, label=f"{arm} sex bacc")
            ax[12].errorbar(gs, [r["probe"]["age_r"] for r in t],
                            yerr=np.abs(np.array([[r["probe"]["age_r"] - r["probe"]["age_subj_ci"][0],
                                                   r["probe"]["age_subj_ci"][1] - r["probe"]["age_r"]] for r in t]).T),
                            fmt="s--", color=COLORS[arm], capsize=3, alpha=0.7, label=f"{arm} age r")
    ax[0].axhline(1, color="k", ls=":"); ax[0].set_title("observable variance / POOL (median over %d dirs; dotted = vs g0)" % refs["union_rank"], fontsize=9)
    ax[1].axhline(1, color="k", ls=":"); ax[1].set_title("dark variance / POOL (median over %d dirs; dotted = vs g0)" % refs["union_dark"], fontsize=9)
    ax[2].set_title("tail vs g0: fraction of dark dirs < 0.75 (solid), < 0.5 (dashed); obs < 0.75 (dotted)", fontsize=9); ax[2].set_ylim(0, 1)
    ax[3].axhline(1, color="k", ls=":")
    ax[3].set_title("real-anchored: obs variance / real LEMON min-norm (%d dirs, solid); HBN secondary (%d, dotted)"
                    % (refs["real_reference"]["lemon"]["n_dirs"], refs["real_reference"]["hbn"]["n_dirs"]), fontsize=9)
    ax[4].axhline(1, color="k", ls=":"); ax[4].set_title("between-window power dispersion CV^2 / pool (solid obs, dashed dark)", fontsize=9)
    ax[5].axhline(1, color="k", ls=":"); ax[5].set_title("contraction: sample variance / M-step TARGET variance (solid obs, dashed dark)", fontsize=9)
    ax[6].axhline(1, color="k", ls=":"); ax[6].set_title("diversity in the MMD feature space: mean-NN ratio vs pool (solid), k-NN coverage (dashed)", fontsize=9)
    ax[7].axhline(1, color="k", ls=":"); ax[7].set_title("dark-coefficient diversity: NN ratio (solid), coverage (dashed); PCA NN ratio (dotted)", fontsize=9)
    ax[8].axhline(refs["pool_peak_entropy_bits"], color="k", ls=":", label="pool"); ax[8].set_title("peak-parcel entropy (bits)", fontsize=9)
    ax[9].axhline(refs["real_lemon_fit"]["exponent"], color="k", ls=":", label="real LEMON exponent")
    ax[9].axhline(refs["real_lemon_fit"]["alpha_pw"], color="k", ls="--", alpha=0.5, label="real alpha pw")
    ax[9].set_title("LEMON scalp aperiodic exponent (solid), alpha peak power (dashed)", fontsize=9)
    for name, ls in (("lemon", ":"), ("hbn", "-.")):
        null = refs["mmd_null"].get(name, 0.0)
        if null > 0:
            ax[10].axhline(null, color="k", ls=ls, alpha=0.7, label=f"{name} real-vs-real null {null:.4f}")
    ax[10].set_title("scalp MMD^2 vs real, RAW (solid LEMON, dashed HBN); line = null level where > 0", fontsize=9)
    ax[11].axhline(refs["pool_obs_rms"], color="k", ls=":", label="pool obs"); ax[11].axhline(refs["pool_dark_rms"], color="k", ls="--", alpha=0.5, label="pool dark")
    ax[11].set_title("source RMS under the union projector (solid obs, dashed dark)", fontsize=9)
    for k, ls in (("pink_synth", ":"), ("real_pretrain", "-."), ("scratch", "--")):
        if k in b3:
            ax[12].axhline(b3[k]["sex_bacc"], color="0.4", ls=ls, label=f"{k} sex {b3[k]['sex_bacc']:.3f}")
            ax[12].axhline(b3[k]["age_r"], color="0.7", ls=ls, label=f"{k} age {b3[k]['age_r']:.3f}")
    ax[12].set_title("downstream real HBN, WITHIN-RUN: sex bacc (solid), age r (dashed), subject CIs; context lines = scripts/23", fontsize=9)
    for i, a_ in enumerate(ax):
        if i > 12:
            a_.axis("off"); continue
        a_.set_xlabel("generation"); a_.legend(fontsize=6, loc="best")
    fig.suptitle(f"Model collapse over {args.generations} generations: {', '.join(arms)} ({report['conditioning']})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
