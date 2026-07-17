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
from biodiff.simulate.connectome import Connectome, build_connectome, discretize_delays, grow_patch
from biodiff.simulate.jansen_rit import JansenRitNetwork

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


def _sample_window(
    cfg: Config,
    adjacency,
    n_parcels: int,
    rng: np.random.Generator,
) -> WindowSpec:
    sc = cfg.simulate
    max_active = sc.n_active_max

    def u(lohi: tuple[float, float], size=None) -> np.ndarray:
        return rng.uniform(lohi[0], lohi[1], size=size)

    # Background everywhere, sampled per parcel so no two parcels are identical.
    A = u(sc.background_A, n_parcels)
    B = u(sc.background_B, n_parcels)
    p_lo = np.full(n_parcels, sc.background_p[0])
    p_hi = np.full(n_parcels, sc.background_p[1])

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
        active_mask[patch] = True
        seed_idx[i] = seed
        seed_regime[i] = regime

    return WindowSpec(
        A=A, B=B, p_lo=p_lo, p_hi=p_hi,
        K=float(u((sc.global_coupling_min, sc.global_coupling_max))),
        active_mask=active_mask, seed_idx=seed_idx, seed_regime=seed_regime,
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
    out = F.conv1d(flat, kernel, stride=factor, padding=numtaps // 2)
    return out.reshape(batch, n, -1)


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
        f.attrs["seed"] = seed
        f.attrs["units"] = "nA*m"

        for start in tqdm(range(0, n_windows, sc.sim_batch), desc=out_path.stem, unit="batch"):
            bs = min(sc.sim_batch, n_windows - start)
            specs = [_sample_window(cfg, fwd.adjacency, n_parcels, rng) for _ in range(bs)]

            def stack(attr: str) -> torch.Tensor:
                return torch.tensor(
                    np.stack([getattr(sp, attr) for sp in specs]),
                    device=sc.device, dtype=torch.float32,
                )

            y = net.simulate(
                n_steps,
                A=stack("A"), B=stack("B"),
                K=torch.tensor([[sp.K] for sp in specs], device=sc.device, dtype=torch.float32),
                p_lo=stack("p_lo"), p_hi=stack("p_hi"),
                generator=gen, record_from=record_from,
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

            ds[start : start + bs] = y.cpu().numpy().astype(np.float32)
            d_mask[start : start + bs] = np.stack([sp.active_mask for sp in specs]).astype(np.uint8)
            d_seed[start : start + bs] = np.stack([sp.seed_idx for sp in specs])
            d_reg[start : start + bs] = np.stack([sp.seed_regime for sp in specs])
            d_K[start : start + bs] = np.array([sp.K for sp in specs], dtype=np.float32)

    log.info("wrote %s", out_path)
    return out_path
