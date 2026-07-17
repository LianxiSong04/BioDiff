"""Build the parcellated EEG lead field `L` from a template head model.

The lead field is the fixed, known linear operator in `x = L @ s + eta`. Phase 1
builds it once from the fsaverage template (an ICBM152-space average brain) and
caches it; nothing here is ever trained.

Conventions
-----------
* **Fixed dipole orientation.** Each cortical vertex carries a single dipole
  normal to the cortical surface, so a source is one scalar per vertex rather
  than a 3-vector. This is the standard physiological constraint (pyramidal
  cells are oriented along the cortical column) and keeps the source dimension
  equal to the parcel count.
* **Parcel lead field = mean of member vertex lead fields.** A parcel column is
  the field produced by uniformly activating that patch of cortex. Because
  neighbouring gyral and sulcal vertices have opposing normals, this averaging
  reproduces genuine folding-induced cancellation: some parcels are
  intrinsically hard to see from the scalp. That is real EEG physics and we
  deliberately keep it rather than sign-flipping it away -- it is exactly the
  volume-conduction structure this project exists to inject. The alternative
  (`mode="mean_flip"`) aligns vertex signs first and is available for
  comparison.
* **Average reference.** EEG is only defined up to a reference. MNE returns the
  EEG forward under an average reference, so `L` columns sum to ~0 across
  channels and the operator is consistent with average-referenced data.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mne
import numpy as np
from scipy import sparse

from biodiff.config import ForwardConfig

log = logging.getLogger(__name__)

# Labels in the FreeSurfer annotations that are not real cortical parcels.
_NON_CORTICAL = ("unknown", "corpuscallosum", "medial_wall", "???")


@dataclass
class ForwardOperator:
    """A parcellated lead field plus the cortical geometry it is defined on.

    Attributes
    ----------
    L : (n_channels, n_parcels) float64
        The lead field. `x = L @ s` maps parcel source amplitudes (in nAm) to
        scalp potentials (in volts).
    ch_names : list[str]
        Electrode names, matching the rows of `L`.
    parcel_names : list[str]
        Parcel names, matching the columns of `L`.
    adjacency : (n_parcels, n_parcels) sparse bool
        Cortical parcel adjacency graph, from surface topology. This is the
        geometry the score network's graph convolutions run on.
    centroids : (n_parcels, 3) float64
        Parcel centroid positions in metres, used for localization error.
    ch_pos : (n_channels, 3) float64
        Electrode positions in head coordinates, in metres.
    meta : dict
        Provenance: head-model variant, conductivities, parcellation, etc.
    """

    L: np.ndarray
    ch_names: list[str]
    parcel_names: list[str]
    adjacency: sparse.csr_matrix
    centroids: np.ndarray
    ch_pos: np.ndarray
    meta: dict

    @property
    def n_channels(self) -> int:
        return self.L.shape[0]

    @property
    def n_parcels(self) -> int:
        return self.L.shape[1]

    def project(self, s: np.ndarray) -> np.ndarray:
        """Project source activity to the scalp: `x = L @ s`.

        Parameters
        ----------
        s : (..., n_parcels, n_times)
            Source amplitudes. Leading batch dimensions are allowed.
        """
        if s.shape[-2] != self.n_parcels:
            raise ValueError(
                f"expected {self.n_parcels} parcels in axis -2, got {s.shape[-2]}"
            )
        return np.einsum("cp,...pt->...ct", self.L, s)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            L=self.L,
            ch_names=np.array(self.ch_names, dtype=object),
            parcel_names=np.array(self.parcel_names, dtype=object),
            adjacency=self.adjacency.toarray(),
            centroids=self.centroids,
            ch_pos=self.ch_pos,
            meta=np.array([self.meta], dtype=object),
        )
        log.info("saved forward operator -> %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "ForwardOperator":
        d = np.load(path, allow_pickle=True)
        return cls(
            L=d["L"],
            ch_names=list(d["ch_names"]),
            parcel_names=list(d["parcel_names"]),
            adjacency=sparse.csr_matrix(d["adjacency"]),
            centroids=d["centroids"],
            ch_pos=d["ch_pos"],
            meta=d["meta"][0],
        )

    def rank(self, tol: float = 1e-10) -> int:
        """Numerical rank of `L`.

        Capped at `n_channels - 1` by the average reference, which removes one
        degree of freedom no matter how many electrodes are used.
        """
        sv = np.linalg.svd(self.L, compute_uv=False)
        return int((sv > sv[0] * tol).sum())

    def summary(self) -> str:
        col_norms = np.linalg.norm(self.L, axis=0)
        sv = np.linalg.svd(self.L, compute_uv=False)
        rank = int((sv > sv[0] * 1e-10).sum())
        # Report the conditioning of the *observable* subspace only. The full
        # spectrum's trailing singular values are numerically zero -- the
        # average reference makes L rank-deficient by construction -- so a naive
        # cond(L) is ~1e16 and says nothing. The number that matters for the
        # inverse problem is the null-space dimension: that many source
        # configurations are completely invisible at the scalp, and the prior is
        # the only thing that can resolve them.
        return (
            f"ForwardOperator[{self.meta.get('variant', '?')}] "
            f"L: {self.n_channels} channels x {self.n_parcels} parcels\n"
            f"  column norm (parcel visibility): "
            f"min={col_norms.min():.3e} median={np.median(col_norms):.3e} "
            f"max={col_norms.max():.3e} (ratio {col_norms.max() / col_norms.min():.1f}x)\n"
            f"  rank={rank}  null-space dim={self.n_parcels - rank}  "
            f"cond(observable)={sv[0] / sv[rank - 1]:.1f}\n"
            f"  adjacency: {self.adjacency.nnz // 2} undirected parcel edges, "
            f"mean degree {self.adjacency.sum(axis=1).mean():.1f}"
        )


def _head_model_variant(cfg: ForwardConfig) -> dict:
    """Resolve a named head-model variant into concrete perturbations.

    The `mismatch` variant exists so evaluation can invert under a *different*
    `L` than the prior was trained/generated with. Without this, source-recovery
    numbers are an inversion crime: the same operator on both sides makes the
    problem artificially easy and the result says nothing about real use, where
    the true head geometry is never the template.

    Skull conductivity is the perturbation of choice because it is the single
    largest source of head-model error in practice -- reported brain:skull
    conductivity ratios span roughly 15:1 to 80:1 across the literature, so a
    template's 50:1 guess can be wrong by a factor of ~2 in either direction.
    Electrode positions are jittered on top, standing in for digitization error
    and cap placement drift.
    """
    if cfg.variant == "default":
        return {"conductivity": tuple(cfg.conductivity), "electrode_jitter_m": 0.0}
    if cfg.variant == "mismatch":
        cond = list(cfg.conductivity)
        cond[1] = cond[1] * 1.8  # skull: 0.006 -> 0.0108 S/m (ratio 50:1 -> 28:1)
        return {"conductivity": tuple(cond), "electrode_jitter_m": 0.005}
    raise ValueError(f"unknown head-model variant: {cfg.variant!r}")


def _build_info(cfg: ForwardConfig, jitter_m: float, seed: int = 0) -> mne.Info:
    """Create an `Info` carrying the electrode montage."""
    montage = mne.channels.make_standard_montage(cfg.montage)
    ch_names = cfg.channels if cfg.channels is not None else _default_channels(montage)
    missing = sorted(set(ch_names) - set(montage.ch_names))
    if missing:
        raise ValueError(f"channels not in montage {cfg.montage!r}: {missing}")

    info = mne.create_info(ch_names, sfreq=1000.0, ch_types="eeg")
    info.set_montage(montage)

    if jitter_m > 0:
        # Displace electrodes on the scalp to mimic digitization/placement error.
        rng = np.random.default_rng(seed)
        for ch in info["chs"]:
            ch["loc"][:3] += rng.normal(0, jitter_m, 3)
    return info


def _default_channels(montage: mne.channels.DigMontage) -> list[str]:
    """A standard 64-channel 10-20 subset.

    The montage ships far more positions than a real cap uses (including
    face/neck points that sit outside the BEM). This is the conventional
    64-channel extended 10-20 set.
    """
    names = [
        "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8",
        "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
        "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
        "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
        "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8",
        "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
        "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz",
        "FT9", "FT10",
    ]
    available = set(montage.ch_names)
    return [n for n in names if n in available]


def _get_bem(cfg: ForwardConfig, subjects_dir: Path, conductivity: tuple, cache_dir: Path):
    """Load or compute the BEM solution for the requested conductivities.

    fsaverage ships a precomputed 3-layer solution at the default
    (0.3, 0.006, 0.3) S/m, which we reuse verbatim. Any other conductivity
    requires solving the BEM ourselves -- slow, so it is cached.
    """
    bem_dir = subjects_dir / cfg.subject / "bem"
    default_cond = (0.3, 0.006, 0.3)

    if np.allclose(conductivity, default_cond):
        sol = bem_dir / f"{cfg.subject}-5120-5120-5120-bem-sol.fif"
        if sol.exists():
            log.info("using shipped BEM solution (default conductivity)")
            return mne.read_bem_solution(sol, verbose=False)

    key = "-".join(f"{c:.5g}" for c in conductivity)
    cached = cache_dir / f"bem-sol-{cfg.subject}-{key}.fif"
    if cached.exists():
        log.info("using cached BEM solution for conductivity %s", key)
        return mne.read_bem_solution(cached, verbose=False)

    log.info("solving BEM for conductivity %s (slow, will cache)", key)
    surfs = mne.read_bem_surfaces(
        bem_dir / f"{cfg.subject}-5120-5120-5120-bem.fif", verbose=False
    )
    # read_bem_surfaces returns surfaces ordered inner_skull -> outer_skull ->
    # outer_skin, matching MNE's (brain, skull, scalp) conductivity ordering.
    if len(surfs) != len(conductivity):
        raise RuntimeError(f"expected {len(conductivity)} BEM surfaces, got {len(surfs)}")
    for surf, cond in zip(surfs, conductivity):
        surf["sigma"] = float(cond)
    bem = mne.make_bem_solution(surfs, verbose=False)
    cache_dir.mkdir(parents=True, exist_ok=True)
    mne.write_bem_solution(cached, bem, overwrite=True, verbose=False)
    return bem


def _parcel_projection(
    labels: list[mne.Label],
    src: mne.SourceSpaces,
) -> tuple[sparse.csr_matrix, list[str], np.ndarray]:
    """Build the vertex -> parcel averaging matrix.

    Returns
    -------
    P : (n_src_vertices, n_parcels) sparse
        Column `k` holds `1/|parcel_k|` on the vertices of parcel `k`, so
        `L_vertex @ P` averages member vertex lead fields.
    names : list[str]
        Parcel names in column order.
    centroids : (n_parcels, 3)
        Parcel centroid positions in metres.
    """
    vertno = [s["vertno"] for s in src]
    rr = [s["rr"] for s in src]
    offsets = [0, len(vertno[0])]
    n_src = len(vertno[0]) + len(vertno[1])

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    names: list[str] = []
    centroids: list[np.ndarray] = []

    for label in labels:
        base = label.name.rsplit("-", 1)[0].lower()
        if base in _NON_CORTICAL:
            continue
        hemi_idx = 0 if label.hemi == "lh" else 1
        # Vertices of this label that actually exist in the decimated source space.
        _, idx_in_vertno, _ = np.intersect1d(
            vertno[hemi_idx], label.vertices, return_indices=True
        )
        if len(idx_in_vertno) == 0:
            log.debug("parcel %s has no source-space vertices, skipping", label.name)
            continue

        src_idx = idx_in_vertno + offsets[hemi_idx]
        k = len(names)
        rows.append(src_idx)
        cols.append(np.full(len(src_idx), k))
        vals.append(np.full(len(src_idx), 1.0 / len(src_idx)))
        names.append(label.name)
        centroids.append(rr[hemi_idx][vertno[hemi_idx][idx_in_vertno]].mean(axis=0))

    if not names:
        raise RuntimeError("no parcels survived intersection with the source space")

    P = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_src, len(names)),
    )
    return P, names, np.asarray(centroids)


def _parcel_adjacency(src: mne.SourceSpaces, P: sparse.csr_matrix) -> sparse.csr_matrix:
    """Lift vertex-level surface adjacency to parcel-level adjacency.

    Two parcels are adjacent iff any of their member vertices are neighbours on
    the cortical surface. Hemispheres stay disconnected, which is anatomically
    right for a surface graph -- callosal connections are *structural*
    connectivity, not surface adjacency, and belong to the simulator's
    connectome rather than the score network's geometry.
    """
    vertex_adj = mne.spatial_src_adjacency(src, verbose=False)
    binary = (P > 0).astype(np.float64)
    parcel_adj = binary.T @ vertex_adj @ binary
    parcel_adj = (parcel_adj > 0).astype(np.int8)
    parcel_adj.setdiag(0)
    parcel_adj.eliminate_zeros()
    return sparse.csr_matrix(parcel_adj)


def build_forward_operator(
    cfg: ForwardConfig,
    cache_dir: Path,
    mode: Literal["mean", "mean_flip"] = "mean",
) -> ForwardOperator:
    """Compute the parcellated lead field from the template head model."""
    variant = _head_model_variant(cfg)
    conductivity = variant["conductivity"]

    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    subjects_dir = fs_dir.parent

    info = _build_info(cfg, variant["electrode_jitter_m"])
    src = mne.read_source_spaces(fs_dir / "bem" / f"{cfg.subject}-ico-5-src.fif", verbose=False)
    bem = _get_bem(cfg, subjects_dir, conductivity, cache_dir)
    trans = fs_dir / "bem" / f"{cfg.subject}-trans.fif"

    log.info(
        "computing forward solution: %d electrodes, %d source vertices",
        len(info["ch_names"]),
        sum(s["nuse"] for s in src),
    )
    fwd = mne.make_forward_solution(
        info, trans=trans, src=src, bem=bem, eeg=True, meg=False, mindist=5.0, verbose=False
    )
    if cfg.fixed_orientation:
        fwd = mne.convert_forward_solution(
            fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=False
        )
    L_vertex = fwd["sol"]["data"]  # (n_channels, n_src_vertices)

    # `make_forward_solution` may drop source vertices closer than `mindist` to
    # the inner skull, so parcellate against the *forward's* source space.
    src_used = fwd["src"]
    labels = mne.read_labels_from_annot(
        cfg.subject, parc=cfg.parcellation, subjects_dir=subjects_dir, verbose=False
    )
    P, names, centroids = _parcel_projection(labels, src_used)

    if mode == "mean_flip":
        P = _apply_sign_flip(P, L_vertex)
    L = L_vertex @ P  # (n_channels, n_parcels)

    # Enforce the average reference explicitly. MNE already returns EEG forwards
    # under an average reference, but electrode jitter and parcel averaging can
    # leave a small numerical offset, and every downstream inverse assumes it.
    L = L - L.mean(axis=0, keepdims=True)

    adjacency = _parcel_adjacency(src_used, P)
    ch_pos = np.array([ch["loc"][:3] for ch in fwd["info"]["chs"]])

    meta = {
        "variant": cfg.variant,
        "conductivity": conductivity,
        "electrode_jitter_m": variant["electrode_jitter_m"],
        "subject": cfg.subject,
        "montage": cfg.montage,
        "parcellation": cfg.parcellation,
        "mode": mode,
        "fixed_orientation": cfg.fixed_orientation,
        "n_src_vertices": int(L_vertex.shape[1]),
        "mne_version": mne.__version__,
    }
    op = ForwardOperator(
        L=np.asarray(L, dtype=np.float64),
        ch_names=list(fwd["info"]["ch_names"]),
        parcel_names=names,
        adjacency=adjacency,
        centroids=centroids,
        ch_pos=ch_pos,
        meta=meta,
    )
    _sanity_check(op)
    return op


def _apply_sign_flip(P: sparse.csr_matrix, L_vertex: np.ndarray) -> sparse.csr_matrix:
    """Sign-align vertices within each parcel before averaging (MNE `mean_flip`).

    Flips each vertex by the sign of its loading on the parcel's dominant
    lead-field singular vector, so folding cancellation is suppressed. Provided
    for comparison against the physically honest `mean`; not the default.
    """
    P = P.tolil(copy=True)
    for k in range(P.shape[1]):
        idx = P[:, k].nonzero()[0]
        if len(idx) < 2:
            continue
        _, _, vh = np.linalg.svd(L_vertex[:, idx], full_matrices=False)
        signs = np.sign(vh[0])
        signs[signs == 0] = 1.0
        for i, sgn in zip(idx, signs):
            P[i, k] = P[i, k] * sgn
    return P.tocsr()


def _sanity_check(op: ForwardOperator) -> None:
    """Fail loudly on a lead field that cannot be physically right."""
    if not np.isfinite(op.L).all():
        raise RuntimeError("lead field contains non-finite values")
    ref_err = np.abs(op.L.sum(axis=0)).max()
    scale = np.abs(op.L).max()
    if ref_err > 1e-9 * max(scale, 1e-30):
        raise RuntimeError(f"average reference not satisfied: max column sum {ref_err:.3e}")
    col_norms = np.linalg.norm(op.L, axis=0)
    if (col_norms == 0).any():
        dead = [op.parcel_names[i] for i in np.flatnonzero(col_norms == 0)]
        raise RuntimeError(f"parcels with identically zero lead field: {dead}")
    n_iso = int((op.adjacency.sum(axis=1) == 0).sum())
    if n_iso:
        log.warning("%d parcels are isolated in the adjacency graph", n_iso)


def _cache_key(cfg: ForwardConfig, mode: str) -> str:
    payload = "|".join(
        str(x)
        for x in (
            cfg.subject, cfg.montage, cfg.channels, cfg.spacing, cfg.parcellation,
            cfg.conductivity, cfg.variant, cfg.fixed_orientation, mode,
        )
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def load_or_build(
    cfg: ForwardConfig,
    cache_dir: str | Path,
    mode: Literal["mean", "mean_flip"] = "mean",
    force: bool = False,
) -> ForwardOperator:
    """Return the cached lead field for this config, computing it if absent."""
    cache_dir = Path(cache_dir)
    path = cache_dir / f"fwd-{cfg.variant}-{cfg.parcellation}-{_cache_key(cfg, mode)}.npz"
    if path.exists() and not force:
        log.info("loading cached forward operator <- %s", path)
        return ForwardOperator.load(path)
    op = build_forward_operator(cfg, cache_dir, mode=mode)
    op.save(path)
    return op
