"""Configuration objects for the BioDiff Phase 1 pipeline.

Configs are plain dataclasses with YAML round-tripping. Every stage of the
pipeline (forward model, simulator, score net, diffusion, DPS) reads its
settings from the corresponding sub-config, so a single YAML file fully
determines a run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_origin, get_type_hints

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PathsConfig:
    """Filesystem layout. Relative paths resolve against the repo root."""

    data: str = "data"
    cache: str = "data/cache"
    runs: str = "runs"

    def _resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else REPO_ROOT / path

    @property
    def data_dir(self) -> Path:
        return self._resolve(self.data)

    @property
    def cache_dir(self) -> Path:
        return self._resolve(self.cache)

    @property
    def runs_dir(self) -> Path:
        return self._resolve(self.runs)

    def mkdirs(self) -> None:
        for d in (self.data_dir, self.cache_dir, self.runs_dir):
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class ForwardConfig:
    """Head model and lead field.

    The lead field is the fixed bridge `x = L @ s`. `variant` selects a
    perturbed head model so evaluation can use a *different* L than training
    (guarding against inversion crime).
    """

    subject: str = "fsaverage"
    montage: str = "standard_1020"
    # Electrode set. `None` uses every montage channel that survives the
    # head-model check; otherwise an explicit list of channel names.
    channels: list[str] | None = None
    spacing: str = "oct5"  # source-space decimation for the dipole grid
    # `aparc_sub` (448 cortical parcels) is the default rather than the coarser
    # `aparc` (68). With 64 electrodes and an average reference, L has rank 63
    # either way -- but 68 parcels leaves a null space of only 5, which would
    # make the inverse problem look far easier than EEG source imaging really
    # is. At 448 parcels the null space is 385: the "many sources, few sensors"
    # regime the prior actually has to carry.
    parcellation: str = "aparc_sub"
    # BEM conductivities (scalp, skull, brain) in S/m. The skull value is the
    # dominant source of head-model uncertainty, so it is what `variant` moves.
    conductivity: tuple[float, float, float] = (0.3, 0.006, 0.3)
    # Named head-model variant: "default" or "mismatch" (perturbed skull
    # conductivity + inflated scalp), used only for cross-head-model eval.
    variant: str = "default"
    # Fixed dipole orientation (normal to cortical surface). Free orientation
    # would triple the source dimension; Phase 1 keeps it fixed.
    fixed_orientation: bool = True


@dataclass
class ConnectomeConfig:
    """Structural connectivity driving inter-parcel coupling in the NMM.

    This is a *geometric surrogate* for a tractography connectome: cortico-
    cortical connection density falls off with distance, plus strong homotopic
    links between mirrored parcels. It is not a real diffusion-MRI connectome
    (no such thing ships with the fsaverage template at `aparc_sub`
    resolution), and swapping in a real one is a clean Phase-2+ upgrade.
    """

    # Exponential distance-decay length for local connectivity, in mm. Chosen
    # relative to the ~10mm median nearest-neighbour parcel spacing so that
    # coupling spans a few parcels rather than one.
    decay_mm: float = 12.0
    # Connections beyond this are dropped. This is a load-bearing number, not a
    # cosmetic one: parcels tile the cortical sheet at ~10mm spacing, so the
    # neighbour count grows as cutoff^2. At 60mm each parcel averages input from
    # ~124 others, which makes the coupling term a *global mean field* -- it
    # washes out local structure and drags every parcel to the same operating
    # point, destroying the epileptiform regimes entirely (measured: patch
    # kurtosis collapses 27 -> 3.5). At 30mm the median in-degree is 27 (~6%
    # density, in the right range for a real connectome) and local dynamics
    # survive.
    cutoff_mm: float = 30.0
    homotopic_weight: float = 0.3  # strength of mirror-parcel links
    conduction_speed_m_s: float = 6.0  # sets delays from distance
    callosal_detour: float = 1.6  # homotopic fibres are longer than the straight line
    max_delay_ms: float = 40.0  # ring-buffer bound; longer delays are clipped
    self_connection: float = 0.0  # local recurrence is already inside Jansen-Rit


@dataclass
class SimulateConfig:
    """Jansen-Rit neural mass model source simulator (the DeepSIF-style engine)."""

    fs: float = 250.0  # sampling rate of the emitted source signal, Hz
    window_sec: float = 2.0  # length of each source window
    warmup_sec: float = 2.0  # discarded transient, dropped before recording
    # Integration step, ms. Jansen-Rit's fastest time constant is a=100/s
    # (tau=10ms), so 0.5ms integrates it with room to spare; the high-gain
    # spiking regimes are what demand the margin.
    dt_ms: float = 0.5

    n_train: int = 8192
    n_val: int = 512
    n_test: int = 512

    # How many independent source patches are driven into an epileptiform
    # regime in a given window. These patches are the ground truth that source
    # recovery is scored against.
    n_active_min: int = 1
    n_active_max: int = 3
    # A patch is a seed parcel grown by this many hops on the cortical
    # adjacency graph. Real epileptic generators span several cm^2 of cortex --
    # a single-parcel point source would be both unphysical and unfairly easy
    # to localize.
    # At mean graph degree ~5.8, 1 hop grows a seed to ~7 parcels. With 448
    # parcels over ~1800 cm^2 of cortex (~4 cm^2 each), that is a 4-28 cm^2
    # generator -- the right size for an epileptic focus. 2 hops would reach
    # ~30 parcels (>100 cm^2), which is not a focal source any more.
    patch_hops_min: int = 0
    patch_hops_max: int = 1
    # Global coupling scale on the structural connectome. Multiplies a mean
    # presynaptic firing rate (0-5 pulses/s after row-normalization), so it must
    # be O(10) to matter against a background drive of O(100) pulses/s. The
    # upper bound is capped at 10 because coupling competes directly with the
    # low drive the epileptiform regimes need: patch kurtosis runs ~12.8 at K=3
    # but ~2.3 at K=6. Spanning [2, 10] deliberately keeps both -- sharp
    # spike-and-wave at the low end, rhythmic discharge at the high end -- which
    # is diversity the prior should see, not a defect.
    global_coupling_min: float = 2.0
    global_coupling_max: float = 10.0
    # Fraction of active patches that are seizure-like rather than spiking.
    p_seizure: float = 0.3

    # --- Dynamical regimes ---------------------------------------------------
    # Each regime is (A, B, p): excitatory gain mV, inhibitory gain mV, and the
    # uniform background drive band in pulses/s. These operating points were
    # found by sweeping the A-B-p grid *inside the coupled network* and
    # inspecting waveform morphology, not by reading them off a table.
    #
    # Tuning them on isolated columns -- the obvious thing to do -- gives values
    # that are simply wrong once the network is switched on: an embedded patch
    # receives coupling from firing background neighbours, which lifts its
    # effective drive out of the low-drive band the epileptiform regimes live
    # in. The isolated optimum (A=5.0, B=40) collapses in-network, leaving the
    # patch *smaller* and *smoother* than the background it must stand out from.
    #
    # Note `p` differs *per regime*, not just per window -- the epileptiform
    # regimes exist only at low drive. That is why drive is a per-parcel
    # quantity throughout.
    #
    # All figures below are measured per-parcel on DC-removed output. Do not
    # trust kurtosis measured by pooling parcels together: differing per-parcel
    # DC offsets inflate it badly (3.04 vs a true 2.22 on identical data), which
    # is exactly how an earlier tuning pass talked itself into the wrong values.

    # Classic Jansen-Rit operating point -> ~11 Hz alpha, ~2.7 nA*m std, kurtosis ~1.8.
    background_A: tuple[float, float] = (3.0, 3.6)
    background_B: tuple[float, float] = (20.0, 24.0)
    background_p: tuple[float, float] = (120.0, 320.0)

    # ~4 Hz rhythmic spike-and-wave discharge: a sharp transient with a slow
    # inhibitory rebound, repeating. Strong B is what buys the "wave" half, and
    # shows up as asymmetry (|skew| ~0.37 vs ~0.14 for `seizure`) rather than as
    # kurtosis. Clinically this is absence/focal spike-wave morphology; it is
    # *not* the sparse isolated interictal spike, which this model does not
    # currently produce in-network.
    spike_A: tuple[float, float] = (5.3, 5.7)
    spike_B: tuple[float, float] = (48.0, 52.0)
    spike_p: tuple[float, float] = (30.0, 150.0)

    # ~4.4 Hz sustained symmetric rhythmic discharge: seizure-like. Same
    # excitation, weaker inhibition than `spike` -- B is the knob that switches
    # spike-and-wave into a sustained discharge.
    seizure_A: tuple[float, float] = (5.3, 5.7)
    seizure_B: tuple[float, float] = (43.0, 47.0)
    seizure_p: tuple[float, float] = (30.0, 150.0)

    # Conversion from Jansen-Rit membrane potential (mV) to dipole moment
    # (nA*m). The lead field is in V/(A*m), so this sets the scalp amplitude.
    # Calibrated so background alpha lands at physiological scalp microvolts.
    source_scale_nAm_per_mV: float = 2.0

    # --- Asynchronous broadband background (Phase 4) ------------------------
    # Jansen-Rit is a lowpass system: the clean projected scalp has a log-log
    # slope near -4.8 where real EEG sits at -1 to -2 (HBN aperiodic exponent
    # ~1.76, LEMON ~1.62, the base prior's generated scalp ~2.4). The scalp-level
    # measurement noise (`projection.make_noise`) papers over this for the
    # *observations*, but the source prior never sees broadband, and DPS can only
    # inject what the denoiser can produce. So the broadband floor is added here,
    # at the SOURCE level, as asynchronous 1/f activity on every parcel, scaled
    # per window so that it carries `background_1f_fraction` of the resulting
    # background-parcel power (0 = off, which reproduces the Phase 1 corpus
    # bit-for-bit). The patch sits ~40x above background, so it keeps dominating;
    # `scripts/25_calibrate_broadband.py` picks the fraction against the real
    # scalp exponent and checks that focality survives.
    background_1f_fraction: float = 0.0
    background_1f_exponent: float = 1.0  # power ~ 1/f^exponent

    # --- Background shaping (Phase 4b) --------------------------------------
    # Even with the floor, the clean projected scalp carries an alpha peak ~+2
    # log10 units above the aperiodic line where real HBN scalp sits at ~+0.4
    # (scripts/23 corpus stats), and the B3 controls showed that masked
    # reconstruction of such a near-sinusoid teaches an encoder little. Both
    # knobs act on the NON-active parcels only (the patches keep their waveforms
    # and mutual coherence), after DC removal and nA*m scaling and BEFORE the
    # broadband floor, so `background_1f_fraction` keeps its meaning relative
    # to the shaped background. Defaults reproduce the Phase 1 / Phase 4 corpora
    # bit-for-bit. `scripts/25_calibrate_broadband.py --gains --jitters-ms`
    # sweeps them.
    #
    # What they can and cannot do (scripts/27_alpha_diagnostic.py, Oct 2026):
    # the background parcels are already mutually INCOHERENT at alpha (pooled
    # MSC 0.0046 against a 0.0044 permutation null; an analytic incoherent sum
    # reproduces the raw scalp alpha_pw), and the scalp alpha_pw simply mirrors
    # each parcel's own alpha-over-aperiodic ratio (+2.2 at the source, +2.0 at
    # the scalp for the f=0.3 corpus). So neither knob fixes alpha_pw: jitter
    # keeps every parcel's spectrum and there is no coherence left to remove
    # (-0.05 measured, mostly the wrap-around seam), and gain is rescaled away
    # by the floor. The lever for alpha_pw is `background_1f_fraction` (f=0.9
    # gives +0.96; scripts/25 high-fraction run) or the Jansen-Rit background
    # operating point. The knobs stay because they move what they were built
    # to move.
    #
    # `background_gain` multiplies the non-active parcels, i.e. the patch-vs-
    # background balance: with f=0.3, max/median focality 43 -> 122 at 0.5 and
    # -> 490 at 0.25. That is the natural partner of a high floor fraction,
    # which dilutes patch dominance (focality 5.5 at f=0.9).
    background_gain: float = 1.0
    # `background_phase_jitter_ms` rolls every non-active parcel by its own
    # random circular shift, uniform in [0, jitter_ms]: each parcel's spectrum
    # is kept exactly and only the inter-parcel phase relations change (200 ms
    # spans ~2 alpha cycles). Measured to be a no-op on alpha_pw for this
    # simulator (see above); available for a coupling regime that does
    # synchronise the background.
    background_phase_jitter_ms: float = 0.0

    # --- Background rate constants (Phase 6) ---------------------------------
    # The levers above all act on the Jansen-Rit background AFTER it is
    # simulated; these move the background regime itself. Every column shares
    # the global PSP rate constants a=100/s (excitatory) and b=50/s (inhibitory,
    # `jansen_rit.JRParams`), and a column's alpha frequency scales with them:
    # the simulated peak sits at ~11 Hz where real EEG peaks at ~9 Hz (HBN
    # children) to ~10 Hz (LEMON adults), and each background parcel is a sharp
    # resonator (source-level alpha-over-aperiodic +3.6 log10 at the Phase 1
    # settings), which is why `background_1f_fraction` had to reach 0.95 to
    # bring the scalp peak down to the real +0.44. These two ranges give each
    # NON-active parcel its own (a, b), drawn uniformly per parcel from a
    # seed-derived stream that leaves the window specs (A, B, p, K, patches)
    # untouched, so a corpus with a different background regime is still the
    # Phase 1 corpus window-for-window. Active (epileptiform) parcels always
    # keep the global constants, so the spike/seizure regimes are unchanged.
    # Lowering both by a factor s at fixed A, B, p is a time stretch by 1/s
    # together with effective gains A/s, B/s (the PSP integral is A/a), so a
    # slower background is also a slightly more excitable one unless
    # `background_A` is lowered with it; `scripts/29_calibrate_regime.py`
    # sweeps rate scale x background_A x background_p and then the floor
    # fraction at the chosen regime. Defaults (degenerate ranges at the global
    # constants) take the original scalar code path and reproduce every earlier
    # corpus bit-for-bit.
    background_a_rate: tuple[float, float] = (100.0, 100.0)
    background_b_rate: tuple[float, float] = (50.0, 50.0)

    n_delay_bins: int = 8
    sim_batch: int = 512  # windows simulated in parallel on the GPU
    device: str = "cuda"


@dataclass
class ModelConfig:
    """Geometry-aware score network over (n_parcels x time) source windows.

    The U-Net downsamples time only; the 448 parcels are carried at full
    resolution at every level and mixed by graph convolution instead. Pooling a
    cortical graph would need a learned or precomputed coarsening -- real
    complexity for no clear gain, since the graph convolutions already spread
    information across the cortex.

    Sizing is memory-bound, not FLOP-bound: a `(B, C, P, T)` activation at
    C=128, B=64 is 7.3 GB *per tensor*. Halving time while doubling channels
    holds both activation size (0.46 GB at B=16) and graph-conv cost (51 GFLOP)
    constant across levels, which is why `base_channels` is a modest 32.

    Counting *stored* activations rather than live ones is what actually sets
    the batch size. Backprop retains every intermediate, and a 2-hop GraphConv
    holds `x`, `A@x`, `A^2@x` plus each projection -- ~6 tensors, ~2.8 GB per
    block, ~39 GB over the whole net. Measured: 42 GB, an instant OOM on a 12 GB
    card. Hence `grad_checkpoint`, which stores only block boundaries and
    recomputes the rest in backward, for roughly +30% step time.
    """

    base_channels: int = 32
    ch_mult: tuple[int, ...] = (1, 2, 4)  # per temporal resolution: 500 -> 250 -> 125
    blocks_per_level: int = 2
    # Propagation hops per graph conv. One is enough: the net stacks 17 blocks,
    # so the composed receptive field is already ~17 hops over a 448-node graph
    # of mean degree 5.8 -- i.e. effectively global. A second hop per block buys
    # nothing but costs 11% of step time.
    graph_hops: int = 1
    temporal_kernel: int = 5
    noise_embed_dim: int = 128
    dropout: float = 0.0
    # Non-negotiable at this activation size; see the note above. Costs ~30%
    # step time and saves ~35 GB.
    grad_checkpoint: bool = True


@dataclass
class ConditionConfig:
    """Location conditioning for the diagnostic run (see `biodiff.conditioning`).

    Off by default: the Phase 1 prior is unconditional, and this must stay a
    strictly opt-in addition so the baseline architecture is unchanged when it
    is not requested.
    """

    # "none" or "location". Anything else is rejected at model build time.
    kind: str = "none"
    # "soft_field" (geodesic Gaussian bump) or "binary" (hard active mask).
    encoding: str = "soft_field"
    # Width of the geodesic bump, mm. Parcels tile at ~10mm, and a patch is a
    # seed grown 0-1 hops (~7 parcels, ~30mm across), so 12mm makes the field
    # decay over roughly the scale of one patch: informative about location
    # without being a pixel-exact copy of the mask. This is a knob -- if the
    # result is ambiguous between "conditioning under-used" and "still diffuse",
    # sweep it before drawing a conclusion.
    sigma_geo_mm: float = 12.0
    # Probability of dropping the condition during training, which makes the
    # *same weights* serve as their own unconditional baseline (removing the
    # confound of comparing against a separately-trained prior) and makes the
    # model classifier-free-guidance-ready.
    dropout: float = 0.15
    # Width of the per-parcel conditioning embedding fed to each block's FiLM.
    embed_dim: int = 32
    # Draw the condition from parcels that actually emit, not merely intended
    # ones. See `conditioning.effective_active_mask_torch`.
    use_effective_mask: bool = True
    ignition_factor: float = 3.0


@dataclass
class DiffusionConfig:
    """EDM-style (Karras et al.) diffusion in source space."""

    sigma_data: float = 1.0  # set from data statistics at training time
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = 7.0  # sampling schedule curvature
    p_mean: float = -1.2  # training noise-level distribution (log-normal)
    p_std: float = 1.2
    num_steps: int = 64  # sampler steps
    s_churn: float = 0.0  # stochasticity in the sampler


@dataclass
class TrainConfig:
    # Measured on a 12 GB RTX 4080 Laptop: batch 8 peaks at ~7.1 GB and runs
    # ~1.7 s/step. Batch 16 needs 13.8 GB, which does not OOM but silently
    # spills into shared host memory and collapses to 35 s/step -- a 20x
    # slowdown that looks like a hang, not an error. Do not raise this without
    # re-measuring.
    batch_size: int = 8
    lr: float = 2e-4
    weight_decay: float = 0.0
    # ~1024 steps/epoch at batch 8 over 8192 windows, so this is ~12 epochs.
    max_steps: int = 12_000
    warmup_steps: int = 500
    ema_decay: float = 0.9995
    log_every: int = 100
    val_every: int = 1000
    ckpt_every: int = 1000
    grad_clip: float = 1.0
    amp: bool = True  # bf16 autocast
    device: str = "cuda"
    # 0 on Windows: h5py handles are not fork-safe and spawn re-imports make
    # workers cost more than the (GPU-bound) loading they save.
    num_workers: int = 0


@dataclass
class DPSConfig:
    """Diffusion posterior sampling for the inverse direction, p(s | x)."""

    # Step size on the likelihood gradient. DPS normalizes the gradient by the
    # residual norm; `zeta` scales that normalized step.
    #
    # Swept over [0.001, 1] against a step-1000 prior: the relative data
    # residual falls monotonically 1.30 -> 0.344 as zeta rises, and 0.344 is
    # the noise floor at these SNRs -- so 1.0 fits the data about as well as the
    # noise allows. Detection AUC was ~0.5 at *every* zeta, which is why this is
    # not a tuning problem: guidance was already doing its job, and what failed
    # was the prior's ability to pick among the many sources that fit equally
    # well. Worth re-sweeping against a fully-trained prior.
    zeta: float = 1.0
    num_steps: int = 128
    # Measurement noise std assumed by the likelihood. Reporting only -- the DPS
    # residual normalization already absorbs the noise scale into `zeta`.
    sigma_measurement: float | None = None
    n_posterior_samples: int = 16  # posterior samples per observation


@dataclass
class NoiseConfig:
    """Measurement noise / artifacts added at projection time (the `eta` in x = Ls + eta)."""

    snr_db_min: float = 0.0
    snr_db_max: float = 20.0
    # Fraction of noise power that is spatially-correlated biological noise
    # (vs. white sensor noise).
    correlated_fraction: float = 0.5
    # Pink (1/f) exponent for the temporal spectrum of the correlated noise.
    pink_exponent: float = 1.0


@dataclass
class Config:
    seed: int = 0
    name: str = "phase1"
    paths: PathsConfig = field(default_factory=PathsConfig)
    forward: ForwardConfig = field(default_factory=ForwardConfig)
    connectome: ConnectomeConfig = field(default_factory=ConnectomeConfig)
    simulate: SimulateConfig = field(default_factory=SimulateConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    condition: ConditionConfig = field(default_factory=ConditionConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    dps: DPSConfig = field(default_factory=DPSConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)

    @property
    def run_dir(self) -> Path:
        return self.paths.runs_dir / self.name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return _from_dict(cls, raw)


def _from_dict(cls: type, raw: dict[str, Any]) -> Any:
    """Recursively build a (possibly nested) dataclass from a plain dict.

    Tuple-typed fields are coerced from the lists YAML produces, so a config
    survives a save/load round-trip unchanged.

    Types come from `get_type_hints`, not `field.type`: this module uses
    `from __future__ import annotations`, which leaves `field.type` as the
    *string* "PathsConfig" rather than the class. Branching on the string
    silently falls through to the else-branch, so every nested config would load
    as a raw dict and blow up on first attribute access.
    """
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        # Hard error, not a warning. A stale key is silent by nature: the YAML
        # still parses, training still runs, and the setting you thought you
        # changed simply does nothing. A config saved before a refactor will
        # happily carry dead fields (`channels`, `depth`) alongside a live
        # `batch_size: 64` that no longer fits in memory -- the failure surfaces
        # much later as an OOM, with nothing pointing back at the config.
        raise ValueError(
            f"{cls.__name__}: unknown config key(s) {sorted(unknown)}. "
            f"Known keys: {sorted(known)}. "
            "The config file is probably stale -- regenerate it."
        )

    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in raw:
            continue
        value = raw[f.name]
        ftype = hints.get(f.name, f.type)
        if is_dataclass(ftype) and isinstance(value, dict):
            kwargs[f.name] = _from_dict(ftype, value)
        elif isinstance(value, list) and _is_tuple_type(ftype):
            kwargs[f.name] = tuple(value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def _is_tuple_type(annotation: Any) -> bool:
    return get_origin(annotation) is tuple or annotation is tuple


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    """Load a config from YAML (or defaults), applying dotted-key overrides.

    >>> load_config("configs/phase1.yaml", **{"train.max_steps": 100})
    """
    cfg = Config.load(path) if path is not None else Config()
    for key, value in overrides.items():
        _set_dotted(cfg, key, value)
    return cfg


def _set_dotted(cfg: Any, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    target = cfg
    for p in parts[:-1]:
        target = getattr(target, p)
    if not hasattr(target, parts[-1]):
        raise AttributeError(f"unknown config key: {dotted}")
    setattr(target, parts[-1], value)
