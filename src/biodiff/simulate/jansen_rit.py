"""Coupled Jansen-Rit neural mass model over the cortical parcellation.

Each parcel is one Jansen-Rit cortical column (Jansen & Rit, 1995): three
interacting subpopulations -- pyramidal cells, excitatory interneurons,
inhibitory interneurons -- whose pyramidal membrane potential `y1 - y2` is the
quantity that produces the cortical dipole. Parcels are coupled along the
structural connectome with distance-dependent conduction delays.

Why Jansen-Rit: it is the model the DeepSIF lineage uses, it produces realistic
alpha rhythm at its classic operating point, and raising the excitatory gain
`A` carries it through a bifurcation into epileptiform spiking. That single
knob gives us both "background" and "active" parcels within one mechanism,
which is what makes ground-truth source labels meaningful.

Implementation notes
--------------------
Everything is vectorized over `(batch, parcels)` in torch so whole batches of
windows simulate in parallel on the GPU. The state is 6 tensors of shape
`(batch, n_parcels)`; integration is stochastic Heun.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class JRParams:
    """Jansen-Rit constants at their standard values.

    `A`/`B` are excluded: they are the per-parcel, per-window knobs that select
    the dynamical regime, and are passed to `simulate` instead. `a`/`b` are the
    global rate constants; `simulate` can override them per parcel (`a_rate`,
    `b_rate`) to move the background alpha frequency without touching the
    epileptiform regimes.
    """

    a: float = 100.0  # excitatory PSP rate constant, 1/s (tau = 10 ms)
    b: float = 50.0  # inhibitory PSP rate constant, 1/s (tau = 20 ms)
    C: float = 135.0  # base intra-column connectivity
    e0: float = 2.5  # half of max firing rate, 1/s
    v0: float = 6.0  # sigmoid midpoint, mV
    r: float = 0.56  # sigmoid steepness, 1/mV

    @property
    def C1(self) -> float:
        return self.C

    @property
    def C2(self) -> float:
        return 0.8 * self.C

    @property
    def C3(self) -> float:
        return 0.25 * self.C

    @property
    def C4(self) -> float:
        return 0.25 * self.C


def _sigmoid(v: torch.Tensor, p: JRParams) -> torch.Tensor:
    """Population firing rate as a function of mean membrane potential.

    `S(v) = 2*e0 / (1 + exp(r*(v0 - v)))`, saturating at `2*e0` = 5 pulses/s.
    Written via `torch.sigmoid` rather than a literal `exp`: the high-gain
    spiking regimes drive `v` far from `v0`, where a naive `exp` overflows to
    inf in fp32 and poisons the state with NaN instead of saturating.
    """
    return 2.0 * p.e0 * torch.sigmoid(p.r * (v - p.v0))


class JansenRitNetwork:
    """A delayed, coupled network of Jansen-Rit columns.

    Parameters
    ----------
    W : (n, n)
        Row-normalized structural connectivity; `W[i, j]` = influence of `j` on `i`.
    delay_steps : (n, n) int
        Conduction delay in integration steps.
    dt_ms : float
        Integration step.
    n_delay_bins : int
        Distinct delays are quantized to this many levels. The exact delay
        matrix would need one gather per (i, j) pair per step, which is
        hopelessly slow; binning turns the delayed coupling into a handful of
        dense matmuls per step. With delays spanning 0-40 ms, 8 bins gives ~5 ms
        resolution -- well inside the uncertainty on conduction speed itself
        (the 6 m/s figure is good to maybe a factor of two), so the
        approximation is cheaper than the parameter it approximates.
    """

    def __init__(
        self,
        W: np.ndarray,
        delay_steps: np.ndarray,
        dt_ms: float,
        device: str | torch.device = "cuda",
        n_delay_bins: int = 8,
        params: JRParams | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.p = params or JRParams()
        self.device = torch.device(device)
        self.dtype = dtype
        self.dt = dt_ms / 1000.0  # seconds
        self.n = W.shape[0]

        max_delay = int(delay_steps.max())
        # Bin edges span the observed delay range; bin k carries representative
        # delay `bin_delays[k]`.
        n_bins = max(1, min(n_delay_bins, max_delay + 1))
        edges = np.linspace(0, max_delay + 1e-6, n_bins + 1)
        bin_idx = np.clip(np.digitize(delay_steps, edges) - 1, 0, n_bins - 1)
        bin_delays = np.rint(0.5 * (edges[:-1] + edges[1:])).astype(np.int64)

        # W_bins[k, i, j] = W[i, j] if that edge falls in delay bin k else 0.
        W_bins = np.zeros((n_bins, self.n, self.n), dtype=np.float64)
        for k in range(n_bins):
            W_bins[k] = np.where(bin_idx == k, W, 0.0)
        # Drop bins with no edges (common when delays cluster). A fully
        # uncoupled network empties every bin, so keep one to preserve the
        # invariant that there is always at least one buffer slot to write to.
        keep = W_bins.reshape(n_bins, -1).any(axis=1)
        if not keep.any():
            keep[0] = True
        W_bins, bin_delays = W_bins[keep], bin_delays[keep]

        # Transposed once here so the hot loop is `buf @ Wt` with no transpose.
        self.Wt = torch.tensor(
            W_bins.transpose(0, 2, 1).copy(), device=self.device, dtype=dtype
        )
        self.bin_delays = torch.tensor(bin_delays, device=self.device)
        self.buf_len = int(bin_delays.max()) + 1
        log.info(
            "JansenRitNetwork: %d parcels, %d delay bins (delays %s steps), buffer %d steps",
            self.n, len(bin_delays), bin_delays.tolist(), self.buf_len,
        )

    def _coupling(self, buf: torch.Tensor, t: int) -> torch.Tensor:
        """Delayed network input: `sum_j W[i,j] * fire_j(t - delay_ij)`.

        Returns (batch, n) mean presynaptic firing rate arriving at each parcel.
        """
        out = torch.zeros_like(buf[0])
        for k in range(self.Wt.shape[0]):
            idx = (t - int(self.bin_delays[k])) % self.buf_len
            out = out + buf[idx] @ self.Wt[k]
        return out

    def _deriv(
        self,
        y: tuple[torch.Tensor, ...],
        coupling: torch.Tensor,
        drive: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        a: float | torch.Tensor | None = None,
        b: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Right-hand side of the six first-order Jansen-Rit equations.

        `a`, `b` are the PSP rate constants: `None` means the global scalars
        `p.a` / `p.b` (the Phase 1 path, bit-for-bit), a `(batch, n)` tensor
        gives every parcel its own value. The two paths run the same expression
        with the same operand order -- `2 * p.a` and `p.a**2` are Python floats
        either way, so the scalar path issues exactly the tensor-times-scalar
        ops of the original code -- and a tensor equal to the scalar everywhere
        reproduces it to the bit (a float32 multiply has one answer whichever
        operand is the tensor).
        """
        y0, y1, y2, y3, y4, y5 = y
        p = self.p
        if a is None:
            a = p.a
        if b is None:
            b = p.b
        Aa, Bb = A * a, B * b
        two_a, a2 = 2 * a, a**2
        two_b, b2 = 2 * b, b**2
        # Pyramidal output firing rate -- the column's output, and what both the
        # local loops and the rest of the network see.
        fire = _sigmoid(y1 - y2, p)
        dy0 = y3
        dy3 = Aa * fire - two_a * y3 - a2 * y0
        dy1 = y4
        # External drive, local excitatory feedback, and delayed network input
        # all enter as presynaptic firing rates on the pyramidal excitatory PSP.
        dy4 = Aa * (drive + p.C2 * _sigmoid(p.C1 * y0, p) + coupling) - two_a * y4 - a2 * y1
        dy2 = y5
        dy5 = Bb * (p.C4 * _sigmoid(p.C3 * y0, p)) - two_b * y5 - b2 * y2
        return dy0, dy1, dy2, dy3, dy4, dy5

    def _rate_tensor(self, x: torch.Tensor | None, shape: tuple[int, int], name: str):
        """Validate an optional per-parcel rate-constant tensor; `None` stays `None`."""
        if x is None:
            return None
        x = torch.as_tensor(x, device=self.device, dtype=self.dtype)
        if x.shape != shape:
            raise ValueError(f"{name} must have shape {shape} (batch, n_parcels), got {tuple(x.shape)}")
        if not bool((x > 0).all()):
            raise ValueError(f"{name} must be strictly positive (1/s)")
        return x

    @torch.no_grad()
    def simulate(
        self,
        n_steps: int,
        A: torch.Tensor,
        B: torch.Tensor,
        K: torch.Tensor,
        p_lo: torch.Tensor,
        p_hi: torch.Tensor,
        generator: torch.Generator | None = None,
        record_from: int = 0,
        a_rate: torch.Tensor | None = None,
        b_rate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate the network and return pyramidal membrane potential.

        Parameters
        ----------
        n_steps : total integration steps, including warmup
        A, B : (batch, n) synaptic gains in mV
        K : (batch, 1) global coupling scale
        p_lo, p_hi : (batch, 1) bounds of the uniform background drive, pulses/s
        record_from : first step to record; earlier steps are discarded warmup
        a_rate, b_rate : optional (batch, n) per-parcel PSP rate constants in
            1/s (excitatory / inhibitory). `None` uses the global `params.a` /
            `params.b` for every parcel through the original scalar code; a
            tensor gives each parcel its own time scale. A column's alpha
            frequency scales with its rate constants, so lowering both moves
            the background resonance down (see `SimulateConfig.background_a_rate`).
            Scaling a and b by `s` at fixed A, B, p is a time stretch by 1/s
            together with gains A/s, B/s (the PSP integral is A/a), so the two
            knobs are not independent of the gain ranges.

        Returns
        -------
        (batch, n, n_recorded) tensor of `y1 - y2` in mV.
        """
        batch = A.shape[0]
        dev, dt = self.device, self.dt
        shape = (batch, self.n)
        a_rate = self._rate_tensor(a_rate, shape, "a_rate")
        b_rate = self._rate_tensor(b_rate, shape, "b_rate")

        # Start from the fixed point at zero PSP plus a small random kick, so
        # the batch does not begin perfectly synchronized (which would take a
        # long warmup to break).
        y = tuple(
            torch.randn(shape, device=dev, dtype=self.dtype, generator=generator) * 0.1
            for _ in range(6)
        )
        buf = torch.zeros((self.buf_len, *shape), device=dev, dtype=self.dtype)

        n_rec = n_steps - record_from
        out = torch.empty((batch, self.n, n_rec), device=dev, dtype=self.dtype)

        for t in range(n_steps):
            # Jansen & Rit drive p(t) as uniform noise, resampled every step.
            u = torch.rand(shape, device=dev, dtype=self.dtype, generator=generator)
            drive = p_lo + (p_hi - p_lo) * u

            coupling = K * self._coupling(buf, t)

            # Stochastic Heun: predict with Euler, correct with the average of
            # the two slopes. The drive is held fixed across the step -- it is a
            # noise input, not a smooth function of time, so re-drawing it in
            # the corrector would change the effective noise level.
            d1 = self._deriv(y, coupling, drive, A, B, a_rate, b_rate)
            y_pred = tuple(yi + dt * di for yi, di in zip(y, d1))
            d2 = self._deriv(y_pred, coupling, drive, A, B, a_rate, b_rate)
            y = tuple(yi + 0.5 * dt * (a + b) for yi, a, b in zip(y, d1, d2))

            v = y[1] - y[2]
            buf[t % self.buf_len] = _sigmoid(v, self.p)
            if t >= record_from:
                out[:, :, t - record_from] = v

        if not torch.isfinite(out).all():
            n_bad = int((~torch.isfinite(out)).any(dim=(1, 2)).sum())
            raise RuntimeError(
                f"NMM diverged in {n_bad}/{batch} windows -- reduce dt_ms or the gain ranges"
            )
        return out
