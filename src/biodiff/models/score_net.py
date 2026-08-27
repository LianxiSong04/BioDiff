"""Geometry-aware score network over cortical source windows.

The network sees a source window as `(batch, channels, parcels, time)` and mixes
along the two axes with different machinery, because they have different
structure:

* **Time** is a regular grid -> ordinary strided 1-D convolutions, arranged as a
  U-Net.
* **Parcels** are a graph, not a sequence -> graph convolution over the cortical
  adjacency built in `forward.leadfield`.

Treating the parcels as an unordered vector (a plain linear layer) would throw
away the anatomy, and treating them as a 1-D sequence would be worse than
useless: parcel index order is alphabetical-by-name, so a 1-D convolution over
it would mix `bankssts` with `caudalanteriorcingulate` purely because of how
FreeSurfer names things. The adjacency graph is the real neighbourhood
structure, and it is known a priori -- so we hand it to the model rather than
making it learn it from scratch.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from torch.utils.checkpoint import checkpoint

from biodiff.config import ConditionConfig, ModelConfig


def normalized_adjacency(adj: sparse.csr_matrix) -> torch.Tensor:
    """Symmetrically normalized adjacency with self-loops: `D^-1/2 (A + I) D^-1/2`.

    The standard GCN propagation operator. Normalizing keeps the spectral radius
    at ~1 so repeated propagation neither explodes nor vanishes, and the
    self-loop preserves a parcel's own state alongside its neighbours'.
    """
    A = sparse.csr_matrix(adj, dtype=np.float64)
    A = ((A + A.T) > 0).astype(np.float64)  # force symmetry
    A = A + sparse.eye(A.shape[0])
    deg = np.asarray(A.sum(axis=1)).ravel()
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D = sparse.diags(d_inv_sqrt)
    return torch.tensor((D @ A @ D).toarray(), dtype=torch.float32)


class NoiseEmbedding(nn.Module):
    """Fourier features of `log(sigma)`, then an MLP.

    Diffusion models condition on a continuous noise level spanning several
    orders of magnitude (0.002 to 80 here). Feeding the raw scalar gives the
    network almost no resolution; random Fourier features of its log spread it
    across a wide band the MLP can actually use.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        half = dim // 2
        # Fixed (not learned) frequencies: standard practice, and it keeps the
        # embedding stable across training.
        self.register_buffer("freqs", torch.randn(half) * 4.0)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, log_sigma: torch.Tensor) -> torch.Tensor:
        ang = log_sigma[:, None] * self.freqs[None, :] * 2 * np.pi
        emb = torch.cat([ang.sin(), ang.cos()], dim=1)
        return self.mlp(emb)


class GraphConv(nn.Module):
    """Multi-hop graph convolution over the cortical parcel graph.

    Computes `sum_k proj_k(A_hat^k x)` for k = 0..hops. Each hop gets its own
    1x1 projection and the results are summed rather than concatenated: a
    concatenation would trip the channel count by `hops+1` and, at 0.46 GB per
    activation, that memory is not available.
    """

    def __init__(self, channels: int, hops: int) -> None:
        super().__init__()
        self.hops = hops
        self.projs = nn.ModuleList(
            [nn.Conv2d(channels, channels, kernel_size=1) for _ in range(hops + 1)]
        )
        # Start as a near-identity residual contribution: zero-init the final
        # combination so early training is not disrupted by random graph mixing.
        for p in self.projs[1:]:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

    def forward(self, x: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        # x: (B, C, P, T); A_hat: (P, P)
        out = self.projs[0](x)
        h = x
        for k in range(1, self.hops + 1):
            # Mix across parcels independently at every (batch, channel, time).
            h = torch.einsum("pq,bcqt->bcpt", A_hat, h)
            out = out + self.projs[k](h)
        return out


class STBlock(nn.Module):
    """Residual spatio-temporal block: temporal conv -> graph conv, FiLM-conditioned.

    Carries two FiLM modulations that differ in what they vary over:

    * **noise level** -- one scale/shift per channel, shared across all parcels
      and times, since sigma is a single scalar for the window.
    * **location** (optional) -- one scale/shift per channel *and parcel*, static
      over time. Location is by definition a spatial signal, so collapsing it to
      a per-channel scalar the way the noise embedding does would discard the
      only thing it says.
    """

    def __init__(
        self, in_ch: int, out_ch: int, emb_dim: int, cfg: ModelConfig,
        cond_dim: int = 0, n_pop: int = 0,
    ) -> None:
        super().__init__()
        k = cfg.temporal_kernel
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        # kernel (1, k) mixes along time only, leaving the parcel axis to the
        # graph conv. Avoids reshaping between (B,C,P,T) and (B*P,C,T).
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=(1, k), padding=(0, k // 2))
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)  # FiLM scale and shift
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.graph = GraphConv(out_ch, cfg.graph_hops)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        )
        # Zero-init the output path so the block starts as identity -- a standard
        # trick that makes deep residual diffusion nets trainable from step 0.
        nn.init.zeros_(self.graph.projs[0].weight)
        nn.init.zeros_(self.graph.projs[0].bias)

        # Per-parcel conditioning FiLM. Zero-init as well, so a conditional model
        # begins training as an exact copy of the unconditional architecture and
        # has to *earn* any use of the location signal -- which keeps the
        # comparison honest if it turns out to ignore it.
        self.cond_proj = None
        if cond_dim > 0:
            self.cond_proj = nn.Conv2d(cond_dim, out_ch * 2, kernel_size=1)
            nn.init.zeros_(self.cond_proj.weight)
            nn.init.zeros_(self.cond_proj.bias)

        # Per-population FiLM: an *independent* per-channel scale/shift for this
        # block, selected by the global population id. Unlike routing population
        # through the shared noise-embedding offset -- which forces every block's
        # population modulation to be a linear image of one vector through the
        # noise pathway's own weights, so the populations compete for shared
        # capacity and oscillate -- this gives each population its own free
        # modulation at every block. Zero-init, so a fresh population-conditioned
        # net is an exact copy of the base prior and pop=None reproduces it.
        self.pop_film = None
        if n_pop > 0:
            self.pop_film = nn.Embedding(n_pop, out_ch * 2)
            nn.init.zeros_(self.pop_film.weight)

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor,
        A_hat: torch.Tensor,
        cemb: torch.Tensor | None = None,
        pop: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(emb)[:, :, None, None].chunk(2, dim=1)
        if self.cond_proj is not None and cemb is not None:
            # cemb: (B, cond_dim, P, 1) -> (B, 2*out_ch, P, 1); broadcasts over time.
            c_scale, c_shift = self.cond_proj(cemb).chunk(2, dim=1)
            scale = scale + c_scale
            shift = shift + c_shift
        if self.pop_film is not None and pop is not None:
            p_scale, p_shift = self.pop_film(pop)[:, :, None, None].chunk(2, dim=1)
            scale = scale + p_scale
            shift = shift + p_shift
        h = self.norm2(h) * (1 + scale) + shift
        h = self.graph(self.dropout(F.silu(h)), A_hat)
        return h + self.skip(x)


class ScoreNet(nn.Module):
    """U-Net over the time axis with graph convolutions over the cortex.

    Input and output are both `(batch, n_parcels, n_times)`; the channel axis is
    internal.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        adjacency: sparse.csr_matrix,
        cond_cfg: ConditionConfig | None = None,
        n_populations: int | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer("A_hat", normalized_adjacency(adjacency))
        self.n_parcels = self.A_hat.shape[0]

        kind = (cond_cfg.kind if cond_cfg is not None else "none").lower()
        if kind not in ("none", "location"):
            raise ValueError(f"unknown condition kind {kind!r}; expected 'none' or 'location'")
        self.conditional = kind == "location"
        cond_dim = cond_cfg.embed_dim if self.conditional else 0

        emb_dim = cfg.noise_embed_dim
        self.embed = NoiseEmbedding(emb_dim)

        # Optional population conditioning (e.g. adult LEMON vs child HBN),
        # orthogonal to the per-parcel location condition. Delivered as an
        # independent per-population FiLM *inside every block* (see STBlock),
        # NOT as a single offset to the shared noise embedding: routing it through
        # the noise pathway couples both populations to one vector and the noise
        # weights, so they compete for shared capacity and oscillate. Per-block
        # FiLM gives each population its own free modulation everywhere; zero-init
        # keeps a fresh net identical to the base prior, and pop=None reproduces it.
        self.n_pop = int(n_populations) if n_populations else 0
        n_pop = self.n_pop
        chans = [cfg.base_channels * m for m in cfg.ch_mult]

        # Two conditioning planes, not one: the location field itself and a
        # validity flag. When the condition is dropped both go to zero, which is
        # distinguishable from "conditioned on a location far from this parcel"
        # (field 0, flag 1). Without the flag those two cases are identical
        # inputs with different correct answers, and the model would have to
        # treat every unconditional sample as a claim that nothing is active
        # anywhere.
        self.cond_encoder = (
            nn.Sequential(
                nn.Conv2d(2, cond_dim, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(cond_dim, cond_dim, kernel_size=1),
            )
            if self.conditional
            else None
        )

        self.stem = nn.Conv2d(3 if self.conditional else 1, chans[0], kernel_size=1)
        if self.conditional:
            # Zero the stem's *conditioning* input channels, matching the
            # zero-init on each block's cond FiLM. Without this the model is not
            # unconditional at initialization -- the FiLM path is silenced but
            # the input-plane path is live from step 0, so a fresh conditional
            # net already responds to location. That would undercut the
            # diagnostic's central comparison: the conditional and unconditional
            # arms are supposed to differ only by what the model *learned* to do
            # with `c`, not by an architectural head start.
            nn.init.zeros_(self.stem.weight[:, 1:])

        # --- encoder ---
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_chans: list[int] = [chans[0]]
        ch = chans[0]
        for lvl, c in enumerate(chans):
            blocks = nn.ModuleList()
            for _ in range(cfg.blocks_per_level):
                blocks.append(STBlock(ch, c, emb_dim, cfg, cond_dim, n_pop))
                ch = c
                skip_chans.append(ch)
            self.down_blocks.append(blocks)
            if lvl < len(chans) - 1:
                self.downsamples.append(
                    nn.Conv2d(ch, ch, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))
                )
                skip_chans.append(ch)

        # --- middle ---
        self.mid1 = STBlock(ch, ch, emb_dim, cfg, cond_dim, n_pop)
        self.mid2 = STBlock(ch, ch, emb_dim, cfg, cond_dim, n_pop)

        # --- decoder ---
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for lvl, c in reversed(list(enumerate(chans))):
            blocks = nn.ModuleList()
            for _ in range(cfg.blocks_per_level + 1):
                blocks.append(STBlock(ch + skip_chans.pop(), c, emb_dim, cfg, cond_dim, n_pop))
                ch = c
            self.up_blocks.append(blocks)
            if lvl > 0:
                self.upsamples.append(
                    nn.ConvTranspose2d(ch, ch, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))
                )

        self.out_norm = nn.GroupNorm(min(8, ch), ch)
        self.out_conv = nn.Conv2d(ch, 1, kernel_size=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _run(
        self,
        blk: STBlock,
        h: torch.Tensor,
        emb: torch.Tensor,
        A: torch.Tensor,
        cemb: torch.Tensor | None = None,
        pop: torch.Tensor | None = None,
    ):
        """Apply a block, optionally recomputing its internals in backward.

        Keyed on `is_grad_enabled` alone, deliberately *not* on `self.training`.
        DPS runs the denoiser in eval mode but with grad enabled, because it
        needs `d(s_hat_0)/d(s_t)` -- so gating on `training` would switch
        checkpointing off in precisely the case that most needs it (~21 GB at
        batch 8, an OOM). Plain inference runs under `no_grad`, where this is
        False and no recompute is paid for.
        """
        if self.cfg.grad_checkpoint and torch.is_grad_enabled():
            return checkpoint(blk, h, emb, A, cemb, pop, use_reentrant=False)
        return blk(h, emb, A, cemb, pop)

    def _cond_planes(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None,
        cond_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        """(B, 2, P, 1): the location field and its validity flag.

        `cond=None` means the whole batch is unconditional; `cond_valid` drops
        individual samples, which is what training-time conditioning dropout
        needs (a per-batch switch would correlate the drop with everything else
        in the batch).
        """
        B, P = x.shape[0], x.shape[1]
        if cond is None:
            return x.new_zeros(B, 2, P, 1)
        if cond.shape != (B, P):
            raise ValueError(f"cond must be (B, {P}), got {tuple(cond.shape)}")
        field = cond.to(x.dtype)
        flag = (
            x.new_ones(B)
            if cond_valid is None
            else cond_valid.to(x.dtype).to(x.device).reshape(B)
        )
        field = field * flag[:, None]
        return torch.stack([field, flag[:, None].expand(B, P)], dim=1)[..., None]

    def forward(
        self,
        x: torch.Tensor,
        log_sigma: torch.Tensor,
        cond: torch.Tensor | None = None,
        cond_valid: torch.Tensor | None = None,
        pop: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: (B, P, T), cond: (B, P) or None, pop: (B,) long or None -> (B, P, T)."""
        if x.shape[1] != self.n_parcels:
            raise ValueError(f"expected {self.n_parcels} parcels, got {x.shape[1]}")
        if cond is not None and not self.conditional:
            raise ValueError("model was built unconditional but a `cond` was passed")
        if pop is not None and self.n_pop == 0:
            raise ValueError("model was built without population conditioning but `pop` was passed")
        emb = self.embed(log_sigma)
        A = self.A_hat

        cemb = None
        if self.conditional:
            planes = self._cond_planes(x, cond, cond_valid)  # (B, 2, P, 1)
            cemb = self.cond_encoder(planes)  # (B, cond_dim, P, 1)
            # Also hand it to the stem alongside the signal. The FiLM path
            # modulates existing features; this one lets location enter as a
            # feature in its own right, which is the cheaper of the two routes
            # for the network to find early in training.
            x_in = torch.cat([x[:, None], planes.expand(-1, -1, -1, x.shape[-1])], dim=1)
        else:
            x_in = x[:, None]

        h = self.stem(x_in)  # (B, C, P, T)
        skips = [h]
        for lvl, blocks in enumerate(self.down_blocks):
            for blk in blocks:
                h = self._run(blk, h, emb, A, cemb, pop)
                skips.append(h)
            if lvl < len(self.downsamples):
                h = self.downsamples[lvl](h)
                skips.append(h)

        h = self._run(self.mid2, self._run(self.mid1, h, emb, A, cemb, pop), emb, A, cemb, pop)

        for i, blocks in enumerate(self.up_blocks):
            for blk in blocks:
                h = self._run(blk, torch.cat([h, skips.pop()], dim=1), emb, A, cemb, pop)
            if i < len(self.upsamples):
                h = self.upsamples[i](h)

        h = self.out_conv(F.silu(self.out_norm(h)))
        return h[:, 0]

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
