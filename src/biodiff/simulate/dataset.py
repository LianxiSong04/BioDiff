"""Generate the simulated source-window corpus that the diffusion prior trains on.

Each window is a `(n_parcels, n_times)` array of cortical dipole moments, built
by running the coupled Jansen-Rit network with most parcels in the background
alpha regime and a few *patches* driven into an epileptiform one. The patch
membership is recorded as ground truth, which is what makes source-recovery
evaluation possible at all.

Windows are written to HDF5 rather than held in memory: the default corpus is
~7 GB, and training streams from it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal
from tqdm import tqdm

from biodiff.config import Config
from biodiff.forward.leadfield import ForwardOperator
from biodiff.projection import pink_noise
from biodiff.simulate.connectome import Connectome, build_connectome, discretize_delays, grow_patch
from biodiff.simulate.jansen_rit import JansenRitNetwork, JRParams

log = logging.getLogger(__name__)

REGIME_NAMES = ("spike", "seizure")
REGIME_SPIKE, REGIME_SEIZURE = 0, 1


@dataclass
class WindowSpec:
    """Per-window sampled parameters and the ground truth they imply."""

    A: np.ndarray  # (n_parcels,) excitatory gain, mV
    B: np.ndarray  # (n_parcels,) inhibitory gain, mV
    p_lo: np.ndarray  # (n_parcels,) drive band lower bound, pulses/s
    p_hi: np.ndarray  # (n_parcels,)
    K: float  # global coupling
    active_mask: np.ndarray  # (n_parcels,) bool -- the ground-truth source support
    seed_idx: np.ndarray  # (max_active,) int32, -1 padded
    seed_regime: np.ndarray  # (max_active,) int8, -1 padded
    # (n_parcels,) PSP rate constants, 1/s. Background parcels draw from
    # `background_a_rate` / `background_b_rate`; active parcels hold the global
    # `JRParams` constants. Equal to the global constants everywhere by default.
    a_rate: np.ndarray | None = None
    b_rate: np.ndarray | None = None


def rate_ranges_are_global(cfg: Config, params: JRParams | None = None) -> bool:
    """True when the background rate ranges collapse onto the global constants.

    That is the condition under which `simulate_dataset` leaves `a_rate` /
    `b_rate` out of `JansenRitNetwork.simulate` and the original scalar code
    runs (the Phase 1 / 4 / 5 corpora, bit-for-bit).
    """
    p = params or JRParams()
    sc = cfg.simulate
    return tuple(sc.background_a_rate) == (p.a, p.a) and tuple(sc.background_b_rate) == (p.b, p.b)


def _check_rate_range(name: str, lohi: tuple[float, float]) -> None:
    if len(lohi) != 2 or not (0.0 < lohi[0] <= lohi[1]):
        raise ValueError(f"simulate.{name} must be (lo, hi) with 0 < lo <= hi in 1/s, got {lohi}")


def _sample_window(
    cfg: Config,
    adjacency,
    n_parcels: int,
    rng: np.random.Generator,
    rng_rate: np.random.Generator | None = None,
    params: JRParams | None = None,
) -> WindowSpec:
    """Draw one window's parameters.

    `rng` carries the Phase 1 stream (gains, drive, patches, coupling). The
    background rate constants come from `rng_rate` (falling back to `rng`) and
    only when their range is non-degenerate: a degenerate range needs no draw,
    so the defaults consume nothing and the Phase 1 stream is untouched.
    `params` supplies the global constants the active parcels keep.
    """
    sc = cfg.simulate
    max_active = sc.n_active_max
    p_glob = params or JRParams()

    def u(lohi: tuple[float, float], size=None) -> np.ndarray:
        return rng.uniform(lohi[0], lohi[1], size=size)

    # Background everywhere, sampled per parcel so no two parcels are identical.
    A = u(sc.background_A, n_parcels)
    B = u(sc.background_B, n_parcels)
    p_lo = np.full(n_parcels, sc.background_p[0])
    p_hi = np.full(n_parcels, sc.background_p[1])

    # Per-parcel PSP rate constants for the background regime (Phase 6). Drawn
    # from their own stream so the specs above stay paired with the defaults.
    def rate(name: str, lohi: tuple[float, float]) -> np.ndarray:
        _check_rate_range(name, lohi)
        if lohi[0] == lohi[1]:
            return np.full(n_parcels, float(lohi[0]))
        g = rng_rate if rng_rate is not None else rng
        return g.uniform(lohi[0], lohi[1], size=n_parcels)

    a_rate = rate("background_a_rate", sc.background_a_rate)
    b_rate = rate("background_b_rate", sc.background_b_rate)

    n_act = rng.integers(sc.n_active_min, sc.n_active_max + 1)
    seeds = rng.choice(n_parcels, size=n_act, replace=False)

    active_mask = np.zeros(n_parcels, dtype=bool)
    seed_idx = np.full(max_active, -1, dtype=np.int32)
    seed_regime = np.full(max_active, -1, dtype=np.int8)

    for i, seed in enumerate(seeds):
        hops = int(rng.integers(sc.patch_hops_min, sc.patch_hops_max + 1))
        patch = grow_patch(adjacency, int(seed), hops)
        is_seizure = rng.random() < sc.p_seizure
        regime = REGIME_SEIZURE if is_seizure else REGIME_SPIKE
        A_r = sc.seizure_A if is_seizure else sc.spike_A
        B_r = sc.seizure_B if is_seizure else sc.spike_B
        p_r = sc.seizure_p if is_seizure else sc.spike_p

        # One (A, B, p) draw for the whole patch: a patch stands for a single
        # generator, so its parcels must share an operating point. Sampling per
        # parcel would make the patch an incoherent mixture of regimes.
        A[patch] = u(A_r)
        B[patch] = u(B_r)
        p_lo[patch], p_hi[patch] = p_r[0], p_r[1]
        # The epileptiform regimes were tuned at the global rate constants and
        # must not move with the background regime.
        a_rate[patch], b_rate[patch] = p_glob.a, p_glob.b
        active_mask[patch] = True
        seed_idx[i] = seed
        seed_regime[i] = regime

    return WindowSpec(
        A=A, B=B, p_lo=p_lo, p_hi=p_hi,
        K=float(u((sc.global_coupling_min, sc.global_coupling_max))),
        active_mask=active_mask, seed_idx=seed_idx, seed_regime=seed_regime,
        a_rate=a_rate, b_rate=b_rate,
    )


def _decimate(x: torch.Tensor, factor: int, numtaps_per_factor: int = 8) -> torch.Tensor:
    """Anti-alias and downsample along the last axis, on-device.

    A plain stride would fold the Jansen-Rit spike transients' high-frequency
    content back into the EEG band, so a linear-phase FIR runs first. The filter
    is symmetric and padded by its group delay, making the result zero-phase --
    important because we are about to ask a model to learn spike *morphology*,
    and a phase-distorting filter would smear exactly that.
    """
    if factor == 1:
        return x
    numtaps = numtaps_per_factor * factor + 1  # odd -> integer group delay
    h = signal.firwin(numtaps, 1.0 / factor)
    kernel = torch.tensor(h, device=x.device, dtype=x.dtype)[None, None, :]

    batch, n, t = x.shape
    flat = x.reshape(batch * n, 1, t)
    # Edge-replicate rather than zero-pad. Jansen-Rit's output rides on a standing
    # offset of several mV (removed per window only AFTER this filter), so a zero
    # pad presents the FIR with an offset-sized step at each edge and the window
    # starts with a coherent transient of about -0.44, +0.08, -0.02 times the
    # offset in its first samples (found 2026-10-15 in the Phase 6 corpus, where
    # the background gain of 5.3 made it 10x the steady source RMS). A unit-DC-gain
    # FIR on a replicated edge passes a constant through unchanged.
    pad = numtaps // 2
    flat = F.pad(flat, (pad, pad), mode="replicate")
    out = F.conv1d(flat, kernel, stride=factor)
    return out.reshape(batch, n, -1)


def shape_background(
    y: np.ndarray,
    active_mask: np.ndarray,
    gain: float,
    jitter_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Scale and/or phase-jitter the NON-active parcels of a batch of source windows.

    `y`: (bs, n_parcels, n_times) DC-removed sources; `active_mask`: (bs,
    n_parcels) bool, the designed patch membership. Active parcels are returned
    bit-identical, so the patches keep their waveforms and their mutual
    coherence. With `gain == 1` and `jitter_samples == 0` the input object is
    returned untouched and `rng` is not consumed (Phase 1 reproduced bit-for-bit).

    `gain` multiplies every non-active parcel (a float32 times 0.5 is exact, so
    the test "gain 0.5 halves the background RMS" holds to the bit).

    `jitter_samples` > 0 rolls every non-active parcel circularly along time by
    its own integer shift, uniform in [0, jitter_samples]. A circular shift is a
    permutation of the samples, so each parcel's power spectrum (the full-window
    periodogram) is exactly preserved -- only the phase relations BETWEEN parcels
    change. It was built to test whether the scalp alpha excess comes from the
    connectome-coupled background parcels adding coherently (~N^2) where the
    asynchronous floor adds incoherently (~N). `scripts/27_alpha_diagnostic.py`
    found that it does not: the background parcels are already incoherent at
    alpha (pooled MSC at the permutation null), and the scalp alpha_pw mirrors
    each parcel's own alpha-over-aperiodic ratio, so the jitter moves alpha_pw
    by ~-0.05 at most -- mostly the wrap-around seam a roll creates (the window
    is not periodic), which the diagnostic measures against a same-shift
    control. The knob is kept for a coupling regime that does synchronise the
    background; the lever for alpha_pw is the floor fraction (see config).

    The shifts are drawn for every parcel of the batch, (bs, n_parcels), so the
    `rng` stream advances by a shape-determined amount whatever the mask holds;
    shifts on active parcels are discarded.
    """
    if gain < 0.0:
        raise ValueError(f"background_gain must be >= 0, got {gain}")
    if jitter_samples < 0:
        raise ValueError(f"jitter_samples must be >= 0, got {jitter_samples}")
    if gain == 1.0 and jitter_samples == 0:
        return y
    y = np.asarray(y)
    active_mask = np.asarray(active_mask, dtype=bool)
    bs, n_parcels, n_times = y.shape
    if active_mask.shape != (bs, n_parcels):
        raise ValueError(f"active_mask shape {active_mask.shape} != {(bs, n_parcels)}")
    out = np.array(y, copy=True)  # keeps dtype; active rows are never written
    bg = ~active_mask
    if jitter_samples > 0:
        shifts = rng.integers(0, int(jitter_samples) + 1, size=(bs, n_parcels))
        t = np.arange(n_times)
        for i in range(bs):
            rows = np.flatnonzero(bg[i])
            if rows.size == 0:
                continue
            idx = (t[None, :] - shifts[i, rows, None]) % n_times  # == np.roll(row, shift)
            out[i, rows] = np.take_along_axis(y[i, rows], idx, axis=-1)
    if gain != 1.0:
        out[bg] *= out.dtype.type(gain) if np.issubdtype(out.dtype, np.floating) else gain
    return out


def add_broadband_background(
    y: np.ndarray,
    active_mask: np.ndarray,
    frac: float,
    exponent: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add asynchronous 1/f background to every parcel of a batch of source windows.

    `y`: (bs, n_parcels, n_times) DC-removed sources in nA*m; `active_mask`:
    (bs, n_parcels) bool, the designed patch membership. Returns a new array
    (float64) with the broadband component added; with `frac == 0` the input is
    returned untouched and `rng` is not consumed, so the Phase 1 corpus is
    reproduced bit-for-bit.

    Per window, the component is pink noise (`projection.pink_noise`, unit
    variance per parcel, DC bin zero) scaled so its per-parcel RMS equals
    `alpha * r_bg`, where `r_bg` is that window's median RMS over NON-active
    parcels and `alpha = sqrt(frac / (1 - frac))`. The resulting background
    power is `r_bg^2 / (1 - frac)`, of which the broadband part is exactly
    `frac`. It goes on the active parcels too: a background floor that
    stopped at the patch boundary would be an unphysical spatial label, and
    the patch is ~40x above background, so it keeps dominating (checked by the
    calibration script).

    Independent per parcel, deliberately: this stands for the asynchronous
    activity the neural mass model cannot produce, not for coupled dynamics.
    Spatial correlation at the scalp then comes from the lead field alone,
    exactly as `projection.make_noise` builds the biological noise.
    """
    if not 0.0 <= frac < 1.0:
        raise ValueError(f"background_1f_fraction must be in [0, 1), got {frac}")
    if frac == 0.0:
        return y
    y = np.asarray(y)
    active_mask = np.asarray(active_mask, dtype=bool)
    bs, n_parcels, n_times = y.shape
    if active_mask.shape != (bs, n_parcels):
        raise ValueError(f"active_mask shape {active_mask.shape} != {(bs, n_parcels)}")

    rms = np.sqrt((y.astype(np.float64) ** 2).mean(axis=-1))  # (bs, n_parcels)
    r_bg = np.empty(bs)
    for i in range(bs):
        bg = rms[i][~active_mask[i]]
        # Fall back to all parcels if a window somehow has no background parcel.
        r_bg[i] = np.median(bg) if bg.size else np.median(rms[i])

    alpha = np.sqrt(frac / (1.0 - frac))
    z = pink_noise((bs, n_parcels, n_times), exponent, rng)  # unit std per parcel, no DC
    return y + z * (alpha * r_bg)[:, None, None]


def build_network(cfg: Config, fwd: ForwardOperator) -> tuple[JansenRitNetwork, Connectome]:
    """Assemble the connectome and NMM network for this forward operator."""
    conn = build_connectome(fwd.centroids, fwd.parcel_names, cfg.connectome)
    conn = discretize_delays(conn, cfg.simulate.dt_ms)
    log.info("%s", conn.summary())
    net = JansenRitNetwork(
        conn.W,
        conn.delay_steps,
        dt_ms=cfg.simulate.dt_ms,
        device=cfg.simulate.device,
        n_delay_bins=cfg.simulate.n_delay_bins,
    )
    return net, conn


def simulate_dataset(
    cfg: Config,
    fwd: ForwardOperator,
    out_path: str | Path,
    n_windows: int,
    seed: int,
    net: JansenRitNetwork | None = None,
) -> Path:
    """Simulate `n_windows` source windows and stream them to HDF5.

    Returns the path written.
    """
    sc = cfg.simulate
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fs_int = 1000.0 / sc.dt_ms
    factor = fs_int / sc.fs
    if abs(factor - round(factor)) > 1e-9:
        raise ValueError(
            f"integration rate {fs_int} Hz must be an integer multiple of "
            f"output rate {sc.fs} Hz (got factor {factor})"
        )
    factor = int(round(factor))

    n_steps = int(round((sc.window_sec + sc.warmup_sec) * fs_int))
    record_from = int(round(sc.warmup_sec * fs_int))
    n_times = int(round(sc.window_sec * sc.fs))
    n_parcels = fwd.n_parcels

    if net is None:
        net, _ = build_network(cfg, fwd)

    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=sc.device)
    gen.manual_seed(int(seed))
    # The broadband floor draws from its own stream, derived from the same seed
    # rather than taken from `rng`: pulling it from `rng` would shift every
    # later batch's window specs, so a corpus with the floor would no longer be
    # the same windows as one without it. Kept separate, `data/broadband` is
    # the Phase 1 corpus window-for-window plus the floor -- which is what makes
    # a base-vs-broadband prior comparison paired instead of a redraw.
    rng_1f = np.random.default_rng([int(seed), 0x1F])
    if not 0.0 <= sc.background_1f_fraction < 1.0:
        raise ValueError(f"simulate.background_1f_fraction must be in [0, 1), got {sc.background_1f_fraction}")
    # Background shaping (gain / phase jitter of the non-active parcels) draws
    # from a third seed-derived stream for the same reason: a shaped corpus must
    # stay the Phase 1 corpus window-for-window, and must not shift the floor's
    # draws either. Consumed only when the jitter is on.
    rng_bg = np.random.default_rng([int(seed), 0x2A])
    if sc.background_gain < 0.0:
        raise ValueError(f"simulate.background_gain must be >= 0, got {sc.background_gain}")
    if sc.background_phase_jitter_ms < 0.0:
        raise ValueError(f"simulate.background_phase_jitter_ms must be >= 0, got {sc.background_phase_jitter_ms}")
    jitter_samples = int(round(sc.background_phase_jitter_ms * sc.fs / 1000.0))
    # Background rate constants (Phase 6): a fourth seed-derived stream for the
    # per-parcel (a, b) draws, so a corpus with a slower background regime keeps
    # the same window specs as the default one. The per-parcel tensors are
    # handed to the NMM only when the ranges differ from the global constants;
    # with the defaults the original scalar code runs (bit-for-bit).
    _check_rate_range("background_a_rate", sc.background_a_rate)
    _check_rate_range("background_b_rate", sc.background_b_rate)
    rng_rate = np.random.default_rng([int(seed), 0x3C])
    per_parcel_rates = not rate_ranges_are_global(cfg, net.p)

    log.info(
        "simulating %d windows -> %s (%d parcels x %d samples @ %.0f Hz, %.2f GB)",
        n_windows, out_path, n_parcels, n_times, sc.fs,
        n_windows * n_parcels * n_times * 4 / 1e9,
    )

    with h5py.File(out_path, "w") as f:
        ds = f.create_dataset(
            "s", shape=(n_windows, n_parcels, n_times), dtype=np.float32,
            chunks=(1, n_parcels, n_times), compression="lzf",
        )
        d_mask = f.create_dataset("active_mask", shape=(n_windows, n_parcels), dtype=np.uint8)
        d_seed = f.create_dataset("seed_idx", shape=(n_windows, sc.n_active_max), dtype=np.int32)
        d_reg = f.create_dataset("seed_regime", shape=(n_windows, sc.n_active_max), dtype=np.int8)
        d_K = f.create_dataset("K", shape=(n_windows,), dtype=np.float32)

        f.attrs["fs"] = sc.fs
        f.attrs["window_sec"] = sc.window_sec
        f.attrs["n_parcels"] = n_parcels
        f.attrs["parcel_names"] = np.array(fwd.parcel_names, dtype=h5py.string_dtype())
        f.attrs["regime_names"] = np.array(REGIME_NAMES, dtype=h5py.string_dtype())
        f.attrs["source_scale_nAm_per_mV"] = sc.source_scale_nAm_per_mV
        f.attrs["background_1f_fraction"] = sc.background_1f_fraction
        f.attrs["background_1f_exponent"] = sc.background_1f_exponent
        f.attrs["background_gain"] = sc.background_gain
        f.attrs["background_phase_jitter_ms"] = sc.background_phase_jitter_ms
        f.attrs["background_phase_jitter_samples"] = jitter_samples
        f.attrs["background_a_rate"] = np.asarray(sc.background_a_rate, dtype=np.float64)
        f.attrs["background_b_rate"] = np.asarray(sc.background_b_rate, dtype=np.float64)
        f.attrs["rate_constants_per_parcel"] = bool(per_parcel_rates)
        f.attrs["seed"] = seed
        f.attrs["units"] = "nA*m"

        for start in tqdm(range(0, n_windows, sc.sim_batch), desc=out_path.stem, unit="batch"):
            bs = min(sc.sim_batch, n_windows - start)
            specs = [
                _sample_window(cfg, fwd.adjacency, n_parcels, rng, rng_rate=rng_rate, params=net.p)
                for _ in range(bs)
            ]

            def stack(attr: str) -> torch.Tensor:
                return torch.tensor(
                    np.stack([getattr(sp, attr) for sp in specs]),
                    device=sc.device, dtype=torch.float32,
                )

            rate_kw = {"a_rate": stack("a_rate"), "b_rate": stack("b_rate")} if per_parcel_rates else {}
            y = net.simulate(
                n_steps,
                A=stack("A"), B=stack("B"),
                K=torch.tensor([[sp.K] for sp in specs], device=sc.device, dtype=torch.float32),
                p_lo=stack("p_lo"), p_hi=stack("p_hi"),
                generator=gen, record_from=record_from,
                **rate_kw,
            )
            y = _decimate(y, factor)[:, :, :n_times]

            # Remove the DC offset per parcel per window. Jansen-Rit's `y1 - y2`
            # sits at a large standing operating point (~+15 nA*m for the alpha
            # regime, ~-6 for the epileptiform ones) with the signal of interest
            # riding on top. That offset is not a physiological dipole: real EEG
            # is AC-coupled and high-pass filtered, so a sustained DC current
            # would never be recorded. Left in, it would (a) project through L
            # into a DC scalp potential no real recording has, and (b) dominate
            # the data the prior sees -- the offset is ~6x the background
            # fluctuation it is supposed to be learning. Subtracting the
            # temporal mean is exactly what a DC-blocking filter does, and is
            # the mildest option: it removes 0 Hz and nothing else.
            y = y - y.mean(dim=-1, keepdim=True)

            # mV -> nA*m, the unit the lead field expects (modulo the nano).
            y = y * sc.source_scale_nAm_per_mV

            y_np = y.cpu().numpy()
            active = np.stack([sp.active_mask for sp in specs])
            # Background shaping (Phase 4b; off by default): gain and/or phase
            # jitter on the NON-active parcels, BEFORE the broadband floor so the
            # floor is scaled against the shaped background and
            # `background_1f_fraction` keeps its meaning. See `shape_background`.
            if sc.background_gain != 1.0 or jitter_samples > 0:
                y_np = shape_background(y_np, active, sc.background_gain, jitter_samples, rng_bg)
            # Asynchronous broadband floor at the source (Phase 4; off by
            # default). Seed-derived stream, so the corpus stays reproducible
            # and paired with the fraction-0 one; see `add_broadband_background`.
            if sc.background_1f_fraction > 0:
                y_np = add_broadband_background(
                    y_np, active, sc.background_1f_fraction, sc.background_1f_exponent, rng_1f,
                )

            ds[start : start + bs] = y_np.astype(np.float32)
            d_mask[start : start + bs] = active.astype(np.uint8)
            d_seed[start : start + bs] = np.stack([sp.seed_idx for sp in specs])
            d_reg[start : start + bs] = np.stack([sp.seed_regime for sp in specs])
            d_K[start : start + bs] = np.array([sp.K for sp in specs], dtype=np.float32)

    log.info("wrote %s", out_path)
    return out_path
