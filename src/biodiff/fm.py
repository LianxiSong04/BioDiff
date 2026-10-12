"""A minimal EEG encoder + masked-reconstruction pretraining, for the G3 test.

G3 asks the one question that justifies the whole generation track: does
pretraining an EEG model on the synthetic corpus help a downstream task -- and
does it help *more* on spatial/morphological tasks than temporal ones, which is
what would show the injected volume-conduction physics is doing the work.

The model is deliberately minimal (the "CNN + linear probe" arm). The encoder's
first layer is a joint spatio-temporal `Conv1d(C -> F)`: its filters are indexed
by electrode, so they *can* learn topography -- and that is exactly what the
channel-permutation ablation destroys, letting the ladder attribute any lift to
the physics rather than to pretraining in general. Downstream evaluation freezes
the encoder and fits a linear probe on a pooled embedding, so what is compared
across arms is representation quality, not fine-tuning capacity.

Normalization is per-window global RMS, never per-channel: the across-channel
amplitude pattern *is* the topographic signal the spatial task reads, and
per-channel z-scoring would erase it.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def rms_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale each window by one scalar (RMS over channels AND time).

    Preserves the relative amplitude *between* channels -- the topography -- while
    removing the arbitrary global gain that varies window to window. `x`: (B, C, T).
    """
    rms = x.pow(2).mean(dim=(-2, -1), keepdim=True).clamp_min(eps).sqrt()
    return x / rms


def block_mask(shape: tuple[int, int, int], mask_ratio: float, patch_len: int,
               generator: torch.Generator, device) -> torch.Tensor:
    """(B, C, T) bool mask, True where hidden. Masks (channel, time-patch) blocks.

    Blocks rather than single samples so reconstruction cannot be won by trivial
    interpolation: a hidden (channel, time-patch) must be filled from *other
    channels* (topography) and surrounding time (dynamics), which is the
    structure we want the encoder to learn.
    """
    b, c, t = shape
    n_patch = (t + patch_len - 1) // patch_len
    m = torch.rand(b, c, n_patch, generator=generator, device=device) < mask_ratio
    return m.repeat_interleave(patch_len, dim=2)[:, :, :t]


class ConvEncoder(nn.Module):
    """(B, C, T) -> latent (B, F3, T'); first conv mixes channels (topography)."""

    def __init__(self, n_channels: int, widths: tuple[int, int, int] = (32, 64, 128),
                 kernels: tuple[int, int, int] = (25, 15, 9)):
        super().__init__()
        f1, f2, f3 = widths
        k1, k2, k3 = kernels
        self.conv1 = nn.Conv1d(n_channels, f1, k1, stride=2, padding=k1 // 2)
        self.conv2 = nn.Conv1d(f1, f2, k2, stride=2, padding=k2 // 2)
        self.conv3 = nn.Conv1d(f2, f3, k3, stride=2, padding=k3 // 2)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(f1), nn.BatchNorm1d(f2), nn.BatchNorm1d(f3)
        self.act = nn.GELU()
        self.embed_dim = 2 * f3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        x = self.act(self.bn3(self.conv3(x)))
        return x

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Frozen-encoder embedding for the linear probe: mean+std over time."""
        z = self.forward(rms_normalize(x))
        return torch.cat([z.mean(dim=-1), z.std(dim=-1)], dim=-1)


class ConvDecoder(nn.Module):
    """Mirror of ConvEncoder: latent (B, F3, T') -> reconstruction (B, C, T)."""

    def __init__(self, n_channels: int, widths: tuple[int, int, int] = (32, 64, 128),
                 kernels: tuple[int, int, int] = (25, 15, 9)):
        super().__init__()
        f1, f2, f3 = widths
        k1, k2, k3 = kernels
        self.up3 = nn.ConvTranspose1d(f3, f2, k3, stride=2, padding=k3 // 2, output_padding=0)
        self.up2 = nn.ConvTranspose1d(f2, f1, k2, stride=2, padding=k2 // 2, output_padding=1)
        self.up1 = nn.ConvTranspose1d(f1, n_channels, k1, stride=2, padding=k1 // 2, output_padding=1)
        self.bn3, self.bn2 = nn.BatchNorm1d(f2), nn.BatchNorm1d(f1)
        self.act = nn.GELU()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = self.act(self.bn3(self.up3(z)))
        z = self.act(self.bn2(self.up2(z)))
        return self.up1(z)


class MaskedAutoencoder(nn.Module):
    """Encoder + decoder trained to reconstruct masked (channel, time) blocks."""

    def __init__(self, n_channels: int, widths=(32, 64, 128), kernels=(25, 15, 9)):
        super().__init__()
        self.encoder = ConvEncoder(n_channels, widths, kernels)
        self.decoder = ConvDecoder(n_channels, widths, kernels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xn = rms_normalize(x)
        x_in = xn.masked_fill(mask, 0.0)
        recon = self.decoder(self.encoder(x_in))
        return recon, xn  # decode target is the normalized (unmasked) signal

    @staticmethod
    def masked_mse(recon: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        diff2 = (recon - target).pow(2) * mask
        return diff2.sum() / mask.sum().clamp_min(1.0)


def channel_permute(x: np.ndarray, seed: int) -> np.ndarray:
    """Per-window channel permutation -- the physics-ablation transform.

    Scrambles which electrode is which, independently per window, so no
    *consistent* topography survives across the corpus. Every channel's own time
    series (and thus its spectrum) is untouched, so the only thing removed is the
    across-channel spatial structure the lead field imposes. A model pretrained
    on this can still learn temporal/spectral regularities but cannot learn
    volume conduction.
    """
    rng = np.random.default_rng(seed)
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = x[i][rng.permutation(x.shape[1])]
    return out


# --- alternative pretexts (scripts/26_pretext_compare.py) ------------------------------
# Appended for the pretext comparison; nothing above is changed, so the masked-block
# arms of scripts 22/23 keep their exact behaviour. Two pretexts on the same encoder:
#   forecast     masked reconstruction whose mask is the FUTURE (one block, all channels)
#   contrastive  SimCLR instance discrimination: two augmented views of a window must
#                map closer to each other than to the other 2B-2 views in the batch


def future_mask(shape: tuple[int, int, int], future_frac: float, device) -> torch.Tensor:
    """(B, C, T) bool mask hiding the last `future_frac` of samples of EVERY channel.

    The forecast pretext: with every channel hidden over the same block, nothing can be
    filled in from other channels at the same time, so the encoder must extrapolate the
    dynamics forward from the visible past instead of interpolating across the montage.
    """
    b, c, t = shape
    n_future = int(round(future_frac * t))
    m = torch.zeros(b, c, t, dtype=torch.bool, device=device)
    if n_future > 0:
        m[:, :, t - n_future:] = True
    return m


class ProjectionHead(nn.Module):
    """2-layer MLP (in -> hidden -> out, ReLU) on top of ConvEncoder.embed() (SimCLR).

    The contrastive loss is taken on the projection; the downstream probe reads the
    embedding underneath, exactly as for the reconstruction pretexts.
    """

    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """NT-Xent over the 2B views of a batch: z1[i] and z2[i] are the two views of window
    i (positives); every other view in the batch is a negative. Cosine similarity /
    temperature, self-similarity excluded, mean cross-entropy over the 2B anchors."""
    b = z1.shape[0]
    z = torch.nn.functional.normalize(torch.cat([z1, z2], 0), dim=1)
    sim = z @ z.t() / temperature
    sim = sim.masked_fill(torch.eye(2 * b, device=z.device, dtype=torch.bool), float("-inf"))
    target = torch.cat([torch.arange(b, 2 * b), torch.arange(0, b)]).to(z.device)
    return torch.nn.functional.cross_entropy(sim, target)


def make_view_generators(seed: int, device) -> tuple[torch.Generator, ...]:
    """One seeded generator per augmentation (shift, channel dropout, noise, scaling), so
    each random stream is reproducible on its own and independent of the others."""
    gens = []
    for k in range(4):
        g = torch.Generator(device=device)
        g.manual_seed(int(seed) * 10 + 1 + k)
        gens.append(g)
    return tuple(gens)


def augment_view(x: torch.Tensor, gens: tuple[torch.Generator, ...], shift_max: int = 125,
                 chan_drop: float = 0.1, noise_frac: float = 0.1,
                 scale_range: tuple[float, float] = (0.8, 1.2)) -> torch.Tensor:
    """One random view of an rms-normalized batch (B, C, T):
      * circular time shift, uniform in [-shift_max, shift_max] samples, per window;
      * additive Gaussian noise with std = noise_frac * the window's RMS (of `x`);
      * per-channel amplitude scaling, uniform in scale_range;
      * channel dropout: exactly round(chan_drop * C) channels per window set to zero.
    Dropout is applied LAST so a dropped channel is exactly zero in the view (noise or
    scaling after it would turn "missing electrode" into "noisy electrode").
    `gens` are the four generators from make_view_generators (shift, drop, noise, scale).
    """
    g_shift, g_drop, g_noise, g_scale = gens
    b, c, t = x.shape
    dev = x.device
    shift = torch.randint(-shift_max, shift_max + 1, (b, 1, 1), generator=g_shift, device=dev)
    idx = (torch.arange(t, device=dev).view(1, 1, t) - shift) % t  # v[..., j] = x[..., j - s]
    v = torch.gather(x, 2, idx.expand(b, c, t))
    rms = x.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
    v = v + noise_frac * rms * torch.randn(v.shape, generator=g_noise, device=dev)
    lo, hi = scale_range
    v = v * (lo + (hi - lo) * torch.rand(b, c, 1, generator=g_scale, device=dev))
    n_drop = int(round(chan_drop * c))
    if n_drop > 0:
        order = torch.rand(b, c, generator=g_drop, device=dev).argsort(dim=1)
        drop = torch.zeros(b, c, dtype=torch.bool, device=dev).scatter_(1, order[:, :n_drop], True)
        v = v.masked_fill(drop[:, :, None], 0.0)
    return v
