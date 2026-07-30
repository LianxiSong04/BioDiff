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
