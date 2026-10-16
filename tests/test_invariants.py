"""Invariants that must hold for the physics and the plumbing to be trustworthy.

These encode the properties that were verified by hand while building, so that a
later refactor cannot quietly break them. Anything needing the GPU, the head
model download, or a trained checkpoint is skipped -- this suite is meant to be
fast.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse, signal

from biodiff.config import Config, ModelConfig, load_config
from biodiff.evaluation.localization import (
    detection_auc,
    effective_active_mask,
    peak_localization_error,
)
from biodiff.forward.leadfield import ForwardOperator
from biodiff.models.diffusion import Normalizer
from biodiff.models.score_net import normalized_adjacency
from biodiff.projection import _NAM_TO_UV, pink_noise, project_to_scalp
from biodiff.simulate.connectome import _homotopic_pairs, build_connectome, grow_patch


def _toy_forward(n_ch: int = 8, n_p: int = 12, seed: int = 0) -> ForwardOperator:
    """A small synthetic ForwardOperator: real structure, no head model needed."""
    rng = np.random.default_rng(seed)
    L = rng.standard_normal((n_ch, n_p))
    L = L - L.mean(axis=0, keepdims=True)  # average reference
    # A path graph, so adjacency and centroid distance agree.
    adj = sparse.lil_matrix((n_p, n_p), dtype=np.int8)
    for i in range(n_p - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    centroids = np.zeros((n_p, 3))
    centroids[:, 0] = np.arange(n_p) * 0.01  # 10 mm apart
    names = [f"reg_{i//2}-{'lh' if i % 2 == 0 else 'rh'}" for i in range(n_p)]
    return ForwardOperator(
        L=L, ch_names=[f"E{i}" for i in range(n_ch)], parcel_names=names,
        adjacency=sparse.csr_matrix(adj), centroids=centroids,
        ch_pos=rng.standard_normal((n_ch, 3)), meta={"variant": "toy"},
    )


# --------------------------------------------------------------------------- config


def test_config_roundtrip_preserves_nested_types(tmp_path):
    """`from __future__ import annotations` once made every nested config load as a dict."""
    cfg = Config()
    p = tmp_path / "c.yaml"
    cfg.save(p)
    got = Config.load(p)
    assert got.to_dict() == cfg.to_dict()
    assert isinstance(got.forward.conductivity, tuple)  # not a list
    assert got.paths.cache_dir.name == "cache"  # nested dataclass, not a dict
    assert isinstance(got.simulate.spike_B, tuple)


def test_config_rejects_unknown_keys(tmp_path):
    """A stale key must fail loudly, not silently do nothing."""
    cfg = Config()
    p = tmp_path / "c.yaml"
    cfg.save(p)
    text = p.read_text().replace("base_channels:", "channels:")
    p.write_text(text)
    with pytest.raises(ValueError, match="unknown config key"):
        Config.load(p)


def test_dotted_override_rejects_typos(tmp_path):
    cfg = Config()
    p = tmp_path / "c.yaml"
    cfg.save(p)
    assert load_config(p, **{"train.max_steps": 5}).train.max_steps == 5
    with pytest.raises(AttributeError):
        load_config(p, **{"train.max_stpes": 5})


# --------------------------------------------------------------------------- forward


def test_leadfield_average_reference():
    """EEG is only defined up to a reference; every inverse here assumes average."""
    fwd = _toy_forward()
    assert np.abs(fwd.L.sum(axis=0)).max() < 1e-9 * np.abs(fwd.L).max()


def test_average_reference_costs_one_rank():
    """rank(L) <= n_channels - 1, which is why cond(L) is meaningless and null space is not."""
    fwd = _toy_forward(n_ch=8, n_p=12)
    assert fwd.rank() == 7
    assert fwd.n_parcels - fwd.rank() == 5  # genuinely ill-posed


def test_project_shape_and_batching():
    fwd = _toy_forward()
    s = np.random.default_rng(0).standard_normal((3, fwd.n_parcels, 20))
    x = fwd.project(s)
    assert x.shape == (3, fwd.n_channels, 20)
    # batched == per-sample
    assert np.allclose(x[1], fwd.project(s[1]))


def test_project_rejects_wrong_parcel_count():
    fwd = _toy_forward()
    with pytest.raises(ValueError):
        fwd.project(np.zeros((fwd.n_parcels + 1, 5)))


def test_forward_save_load_roundtrip(tmp_path):
    fwd = _toy_forward()
    p = tmp_path / "f.npz"
    fwd.save(p)
    got = ForwardOperator.load(p)
    assert np.allclose(got.L, fwd.L)
    assert got.parcel_names == fwd.parcel_names
    assert (got.adjacency.toarray() == fwd.adjacency.toarray()).all()


# ------------------------------------------------------------------- normalization


def test_global_scale_commutes_with_leadfield():
    """The reason the normalizer is one scalar: DPS's likelihood depends on this."""
    fwd = _toy_forward()
    norm = Normalizer(scale=3.7)
    s_nAm = np.random.default_rng(0).standard_normal((fwd.n_parcels, 16)) * 5

    import torch

    s_norm = norm.forward(torch.tensor(s_nAm)).numpy()
    # L applied to physical units == L applied to normalized units, then rescaled.
    direct = project_to_scalp(fwd, s_nAm)
    via_norm = (fwd.L * _NAM_TO_UV * norm.scale) @ s_norm
    assert np.allclose(direct, via_norm)


def test_normalizer_inverts():
    import torch

    norm = Normalizer(scale=2.5)
    x = torch.randn(4, 5)
    assert torch.allclose(norm.inverse(norm.forward(x)), x, atol=1e-6)


# ----------------------------------------------------------------------- adjacency


def test_normalized_adjacency_properties():
    """GCN propagation must be symmetric with spectral radius ~1 or repeated hops blow up."""
    fwd = _toy_forward(n_p=20)
    A = normalized_adjacency(fwd.adjacency).numpy()
    assert np.allclose(A, A.T, atol=1e-6)
    assert np.abs(np.linalg.eigvalsh(A)).max() <= 1.0 + 1e-4
    assert (np.diag(A) > 0).all()  # self-loops present


def test_normalized_adjacency_symmetrizes_input():
    a = sparse.csr_matrix(np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.int8))
    A = normalized_adjacency(a).numpy()
    assert np.allclose(A, A.T, atol=1e-6)


# ----------------------------------------------------------------------- connectome


def test_grow_patch_is_contiguous_and_monotone():
    fwd = _toy_forward(n_p=12)
    assert grow_patch(fwd.adjacency, 5, 0).tolist() == [5]
    assert grow_patch(fwd.adjacency, 5, 1).tolist() == [4, 5, 6]
    assert grow_patch(fwd.adjacency, 5, 2).tolist() == [3, 4, 5, 6, 7]
    # more hops never shrinks a patch
    for h in range(4):
        a, b = grow_patch(fwd.adjacency, 5, h), grow_patch(fwd.adjacency, 5, h + 1)
        assert set(a).issubset(set(b))


def test_grow_patch_stops_at_graph_boundary():
    fwd = _toy_forward(n_p=12)
    assert grow_patch(fwd.adjacency, 0, 1).tolist() == [0, 1]


def test_homotopic_pairs_match_across_hemispheres():
    names = ["a_1-lh", "a_1-rh", "b_2-lh", "b_2-rh", "c_3-lh"]
    pairs = _homotopic_pairs(names)
    assert sorted(pairs) == [(0, 1), (2, 3)]  # c_3 has no mirror -> unpaired


def test_connectome_rows_normalized_and_delays_bounded():
    fwd = _toy_forward(n_p=12)
    cfg = Config().connectome
    conn = build_connectome(fwd.centroids, fwd.parcel_names, cfg)
    sums = conn.W.sum(axis=1)
    assert np.allclose(sums[sums > 0], 1.0)
    assert (np.diag(conn.W) == 0).all()
    assert conn.delay_steps.max() <= cfg.max_delay_ms + 1e-9


# --------------------------------------------------------------------------- noise


def test_pink_noise_has_requested_slope():
    rng = np.random.default_rng(0)
    x = pink_noise((64, 4096), exponent=1.0, rng=rng)
    f, P = signal.welch(x, fs=256.0, nperseg=1024)
    Pm = P.mean(axis=0)  # average over realizations; freq is the LAST axis
    b = (f >= 4) & (f <= 60)
    slope = np.polyfit(np.log10(f[b]), np.log10(Pm[b]), 1)[0]
    assert -1.4 < slope < -0.6  # ~ -1 for 1/f


def test_pink_noise_has_no_dc():
    """A DC offset is not something an AC-coupled amplifier records."""
    x = pink_noise((16, 512), exponent=1.0, rng=np.random.default_rng(0))
    assert np.abs(x.mean(axis=-1)).max() < 1e-8


def test_pink_noise_unit_variance():
    x = pink_noise((32, 1024), exponent=1.5, rng=np.random.default_rng(1))
    assert np.allclose(x.std(axis=-1), 1.0, atol=1e-6)


# ---------------------------------------------------------------------- localization


def test_oracle_scores_perfectly_and_chance_is_half():
    """If the oracle does not score ~0mm/AUC~1, the metric is measuring the wrong thing."""
    fwd = _toy_forward(n_p=12)
    rng = np.random.default_rng(0)
    n = 24
    mask = np.zeros((n, fwd.n_parcels), dtype=bool)
    s = rng.standard_normal((n, fwd.n_parcels, 32)) * 0.1
    for i in range(n):
        j = rng.integers(fwd.n_parcels)
        mask[i, j] = True
        s[i, j] *= 50  # a genuinely dominant source

    assert peak_localization_error(s, mask, fwd).max() == 0.0
    assert detection_auc(s, mask).mean() > 0.99

    fake = rng.standard_normal((n, fwd.n_parcels, 8))
    assert 0.35 < detection_auc(fake, mask).mean() < 0.65


def test_peak_error_uses_nearest_true_source():
    """With several patches, finding one must not be punished for missing another."""
    fwd = _toy_forward(n_p=12)
    mask = np.zeros((1, 12), dtype=bool)
    mask[0, [2, 9]] = True
    s = np.zeros((1, 12, 4))
    s[0, 9] = 1.0  # peak on the second source
    assert peak_localization_error(s, mask, fwd)[0] == 0.0


def test_effective_mask_drops_quiescent_patches():
    """13.5% of designed-active parcels never ignite; scoring on them is impossible."""
    mask = np.zeros((1, 12), dtype=bool)
    mask[0, [3, 7]] = True
    s = np.random.default_rng(0).standard_normal((1, 12, 64))
    s[0, 3] *= 100  # ignites
    s[0, 7] *= 1e-4  # quiescent -> below background
    eff = effective_active_mask(s, mask)
    assert eff[0, 3] and not eff[0, 7]
    assert not eff[0, 0]  # never adds parcels outside the designed mask


def test_effective_mask_is_subset_of_designed():
    rng = np.random.default_rng(2)
    mask = rng.random((8, 12)) < 0.3
    s = rng.standard_normal((8, 12, 32))
    eff = effective_active_mask(s, mask)
    assert (eff & ~mask).sum() == 0


# ------------------------------------------------------------------------- realism


def test_focality_separates_focal_from_diffuse():
    """The metric that caught a diffuse prior passing every scalp-space check."""
    from biodiff.evaluation.realism import focality

    rng = np.random.default_rng(0)
    diffuse = rng.standard_normal((4, 100, 64))
    focal = rng.standard_normal((4, 100, 64)) * 0.1
    focal[:, 7] *= 100  # one dominant parcel

    f_foc, f_dif = focality(focal), focality(diffuse)
    assert f_foc["max_over_median_power"] > 100 * f_dif["max_over_median_power"]
    assert f_foc["parcels_holding_half_power"] == 1
    assert f_dif["parcels_holding_half_power"] > 20


def test_mmd_is_zero_for_identical_distributions_and_grows_with_shift():
    """Standardizing each sample separately made MMD blind to exactly what it measures."""
    from biodiff.evaluation.realism import mmd_rbf

    rng = np.random.default_rng(0)
    a = rng.standard_normal((256, 12))
    assert abs(mmd_rbf(a, rng.standard_normal((256, 12)))) < 0.02
    shifts = [mmd_rbf(a, rng.standard_normal((256, 12)) + d) for d in (0.25, 0.5, 1.0)]
    assert shifts[0] < shifts[1] < shifts[2]
    # a pure scale difference must be detected too
    assert mmd_rbf(a, rng.standard_normal((256, 12)) * 3.0) > 0.1


# --------------------------------------------------------------------------- model


def test_model_config_defaults_are_the_measured_safe_ones():
    """These were set from measurement; a silent change means a silent OOM or 20x slowdown."""
    m = ModelConfig()
    assert m.grad_checkpoint is True  # without it: ~42 GB, instant OOM
    assert m.graph_hops == 1
    assert Config().train.batch_size == 8  # batch 16 -> 13.8 GB -> shared-memory thrash


# ------------------------------------------------------------ broadband background


def _dc_removed(rng, shape, scale=2.0):
    y = rng.standard_normal(shape) * scale
    return y - y.mean(axis=-1, keepdims=True)


def test_broadband_fraction_zero_is_identity_and_leaves_rng_untouched():
    """fraction 0 must reproduce the Phase 1 corpus bit-for-bit: no change, no rng draw."""
    from biodiff.simulate.dataset import add_broadband_background

    rng = np.random.default_rng(0)
    y = _dc_removed(rng, (3, 16, 128)).astype(np.float32)
    mask = np.zeros((3, 16), dtype=bool)
    mask[:, 2] = True
    state = rng.bit_generator.state
    out = add_broadband_background(y, mask, 0.0, 1.0, rng)
    assert out is y  # same object, not a copy with the same values
    assert rng.bit_generator.state == state  # the next spec draw is unchanged
    assert np.array_equal(out, y)
    with pytest.raises(ValueError):
        add_broadband_background(y, mask, 1.0, 1.0, rng)


def test_broadband_component_rms_is_alpha_times_background_rms():
    """The injected component carries exactly `frac` of the resulting background power."""
    from biodiff.simulate.dataset import add_broadband_background

    rng = np.random.default_rng(1)
    n_win, n_p, n_t = 4, 40, 512
    y = _dc_removed(rng, (n_win, n_p, n_t))
    mask = np.zeros((n_win, n_p), dtype=bool)
    mask[:, [3, 4, 5]] = True
    y[mask] *= 30.0  # a patch far above background, as in the simulator
    frac = 0.5
    out = add_broadband_background(y, mask, frac, 1.0, np.random.default_rng(2))
    comp = out - y
    rms_y = np.sqrt((y**2).mean(-1))
    r_bg = np.array([np.median(rms_y[i][~mask[i]]) for i in range(n_win)])
    alpha = np.sqrt(frac / (1 - frac))
    rms_c = np.sqrt((comp**2).mean(-1))  # (n_win, n_p)
    # per-parcel RMS of the component equals alpha * r_bg on background parcels ...
    assert np.allclose(rms_c[~mask], np.repeat(alpha * r_bg, (~mask).sum(1)), rtol=0.05)
    # ... and on the patch too: the floor is added everywhere, so the patch still wins.
    assert np.allclose(rms_c[mask], np.repeat(alpha * r_bg, mask.sum(1)), rtol=0.05)
    assert (rms_c[mask] < 0.1 * np.sqrt((out[mask] ** 2).mean(-1))).all()
    # power bookkeeping: broadband share of background power == frac (cross term averages out)
    share = (comp[~mask] ** 2).mean() / (out[~mask] ** 2).mean()
    assert abs(share - frac) < 0.05 * frac


def test_broadband_keeps_dc_zero_and_parcel_means_zero():
    """Pink noise has no DC bin and the sources are DC-removed, so the sum must be too."""
    from biodiff.simulate.dataset import add_broadband_background

    rng = np.random.default_rng(3)
    y = _dc_removed(rng, (2, 24, 256))
    mask = np.zeros((2, 24), dtype=bool)
    mask[:, 0] = True
    out = add_broadband_background(y, mask, 0.5, 1.5, rng)
    rms = np.sqrt((out**2).mean(-1))
    assert (np.abs(out.mean(-1)) < 1e-9 * rms).all()
    dc = np.abs(np.fft.rfft(out, axis=-1)[..., 0])
    assert (dc < 1e-9 * rms * out.shape[-1]).all()


def test_simulate_dataset_broadband_end_to_end(tmp_path):
    """Tiny CPU corpora: fraction 0 is seed-reproducible, fraction 0.5 differs from it by
    exactly the calibrated component (same specs, same NMM part), and the attrs record it."""
    import h5py

    from biodiff.simulate.dataset import build_network, simulate_dataset

    cfg = Config()
    cfg.simulate.device = "cpu"
    cfg.simulate.window_sec, cfg.simulate.warmup_sec = 0.4, 0.2
    cfg.simulate.sim_batch, cfg.simulate.n_active_max = 2, 2  # 2 batches: pairing must survive
    fwd = _toy_forward(n_p=12)
    net, _ = build_network(cfg, fwd)

    def run(frac, name):
        cfg.simulate.background_1f_fraction = frac
        p = simulate_dataset(cfg, fwd, tmp_path / f"{name}.h5", 4, seed=7, net=net)
        with h5py.File(p, "r") as f:
            return f["s"][:], f["active_mask"][:].astype(bool), dict(f.attrs)

    s0, m0, a0 = run(0.0, "f0")
    s0b, _, _ = run(0.0, "f0b")
    s5, m5, a5 = run(0.5, "f5")
    assert np.array_equal(s0, s0b)  # bit-for-bit reproducible
    # Same window specs in EVERY batch: the floor draws from its own seed-derived
    # stream, so a broadband corpus is the fraction-0 corpus window-for-window.
    assert np.array_equal(m0, m5)
    assert a0["background_1f_fraction"] == 0.0 and a5["background_1f_fraction"] == 0.5
    assert a5["background_1f_exponent"] == 1.0
    comp = s5.astype(np.float64) - s0.astype(np.float64)
    rms0 = np.sqrt((s0.astype(np.float64) ** 2).mean(-1))
    r_bg = np.array([np.median(rms0[i][~m0[i]]) for i in range(len(s0))])
    alpha = np.sqrt(0.5 / 0.5)
    rms_c = np.sqrt((comp**2).mean(-1))
    assert np.allclose(rms_c, (alpha * r_bg)[:, None], rtol=0.05)
    assert (np.abs(s5.mean(-1)) < 1e-4 * np.sqrt((s5**2).mean(-1))).all()


def test_phase4_config_keeps_phase1_corpus_untouched():
    """Phase 4 writes its corpus under its own data dir; phase1.yaml stays at fraction 0."""
    from biodiff.config import REPO_ROOT

    p1 = load_config(REPO_ROOT / "configs" / "phase1.yaml")
    p4 = load_config(REPO_ROOT / "configs" / "phase4_broadband.yaml")
    assert p1.simulate.background_1f_fraction == 0.0
    assert Config().simulate.background_1f_fraction == 0.0
    assert p4.simulate.background_1f_fraction > 0.0
    assert p4.paths.data_dir != p1.paths.data_dir
    assert p4.paths.data_dir.name == "broadband"
    assert p4.paths.cache_dir == p1.paths.cache_dir  # lead-field cache is shared
    assert p4.train.max_steps == 6000
    assert p4.run_dir.name == "phase4_broadband"


# ------------------------------------------------------------- background shaping


def _shaping_fixture(seed=0, n_win=3, n_p=16, n_t=128):
    rng = np.random.default_rng(seed)
    y = _dc_removed(rng, (n_win, n_p, n_t)).astype(np.float32)
    mask = np.zeros((n_win, n_p), dtype=bool)
    mask[:, [2, 5]] = True
    return y, mask


def test_shape_background_identity_is_noop_and_leaves_rng_untouched():
    """gain 1 / jitter 0 must reproduce the Phase 1 corpus bit-for-bit: same object, no draw."""
    from biodiff.simulate.dataset import shape_background

    y, mask = _shaping_fixture()
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    out = shape_background(y, mask, 1.0, 0, rng)
    assert out is y
    assert rng.bit_generator.state == state
    with pytest.raises(ValueError):
        shape_background(y, mask, -0.5, 0, rng)
    with pytest.raises(ValueError):
        shape_background(y, mask, 1.0, -1, rng)


def test_shape_background_gain_halves_background_rms_and_keeps_active_bits():
    from biodiff.simulate.dataset import shape_background

    y, mask = _shaping_fixture()
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    out = shape_background(y, mask, 0.5, 0, rng)
    assert out is not y and out.dtype == y.dtype
    assert rng.bit_generator.state == state  # gain alone draws nothing
    rms_in = np.sqrt((y.astype(np.float64) ** 2).mean(-1))
    rms_out = np.sqrt((out.astype(np.float64) ** 2).mean(-1))
    assert np.allclose(rms_out[~mask], 0.5 * rms_in[~mask], rtol=1e-6)
    assert np.array_equal(out[~mask], y[~mask] * np.float32(0.5))  # x0.5 is exact in float32
    assert np.array_equal(out[mask], y[mask])  # active parcels bit-identical
    assert np.array_equal(y, _shaping_fixture()[0])  # input untouched


def test_shape_background_jitter_keeps_every_spectrum_and_moves_only_background():
    """A circular shift is a permutation of the samples: the sorted values are bit-identical
    and the full-window periodogram |rfft|^2 is preserved (to FFT rounding); only the
    non-active time series change, and the active parcels do not move at all."""
    from biodiff.simulate.dataset import shape_background

    y, mask = _shaping_fixture(n_t=128)
    rng = np.random.default_rng(1)
    state = rng.bit_generator.state
    out = shape_background(y, mask, 1.0, 40, rng)
    assert rng.bit_generator.state != state  # jitter consumes its stream
    assert np.array_equal(out[mask], y[mask])
    assert np.array_equal(np.sort(out, axis=-1), np.sort(y, axis=-1))  # exact permutation per parcel
    p_in = np.abs(np.fft.rfft(y.astype(np.float64), axis=-1)) ** 2
    p_out = np.abs(np.fft.rfft(out.astype(np.float64), axis=-1)) ** 2
    assert np.allclose(p_out, p_in, rtol=1e-9, atol=1e-9 * p_in.max())
    changed = np.any(out != y, axis=-1)  # (n_win, n_p)
    assert not changed[mask].any()
    assert changed[~mask].mean() > 0.9  # shift 0 is one draw in 41, so nearly every row moves
    # the roll is np.roll's convention, with a per-parcel shift in [0, jitter]
    rng2 = np.random.default_rng(1)
    shifts = rng2.integers(0, 41, size=mask.shape)
    for i, p in zip(*np.nonzero(~mask)):
        assert np.array_equal(out[i, p], np.roll(y[i, p], shifts[i, p]))
    # parcel means stay zero: a permutation does not create DC
    assert (np.abs(out.mean(-1)) < 1e-5 * np.sqrt((out**2).mean(-1))).all()


def test_shape_background_gain_and_jitter_compose():
    """Gain and jitter compose: gain 0.5 + jitter gives halved, permuted background rows."""
    from biodiff.simulate.dataset import shape_background

    y, mask = _shaping_fixture(seed=2)
    out = shape_background(y, mask, 0.5, 30, np.random.default_rng(3))
    assert np.array_equal(out[mask], y[mask])
    assert np.array_equal(np.sort(out[~mask], axis=-1), np.sort(y[~mask] * np.float32(0.5), axis=-1))


def test_configs_load_with_background_shaping_defaults():
    """Both shipped configs predate the knobs and must load with the no-op defaults."""
    from biodiff.config import REPO_ROOT

    for name in ("phase1.yaml", "phase4_broadband.yaml"):
        c = load_config(REPO_ROOT / "configs" / name)
        assert c.simulate.background_gain == 1.0
        assert c.simulate.background_phase_jitter_ms == 0.0
    d = Config().simulate
    assert d.background_gain == 1.0 and d.background_phase_jitter_ms == 0.0


def test_simulate_dataset_background_shaping_end_to_end(tmp_path):
    """Tiny CPU corpora: gain 0.5 is the fraction-0 corpus with the non-active parcels
    exactly halved and the active ones bit-identical; jitter keeps every parcel's sample
    multiset; and the floor is scaled against the SHAPED background (order of operations),
    with everything recorded in the attrs."""
    import h5py

    from biodiff.simulate.dataset import build_network, simulate_dataset

    cfg = Config()
    cfg.simulate.device = "cpu"
    cfg.simulate.window_sec, cfg.simulate.warmup_sec = 0.4, 0.2
    cfg.simulate.sim_batch, cfg.simulate.n_active_max = 2, 2
    fwd = _toy_forward(n_p=12)
    net, _ = build_network(cfg, fwd)

    def run(name, frac=0.0, gain=1.0, jitter_ms=0.0):
        cfg.simulate.background_1f_fraction = frac
        cfg.simulate.background_gain = gain
        cfg.simulate.background_phase_jitter_ms = jitter_ms
        p = simulate_dataset(cfg, fwd, tmp_path / f"{name}.h5", 4, seed=7, net=net)
        with h5py.File(p, "r") as f:
            return f["s"][:], f["active_mask"][:].astype(bool), dict(f.attrs)

    s0, m0, a0 = run("base")
    sg, mg, ag = run("gain", gain=0.5)
    sj, mj, aj = run("jit", jitter_ms=40.0)  # 10 samples at 250 Hz
    sgf, mgf, agf = run("gainfloor", frac=0.5, gain=0.5)
    assert a0["background_gain"] == 1.0 and a0["background_phase_jitter_ms"] == 0.0
    assert ag["background_gain"] == 0.5 and aj["background_phase_jitter_ms"] == 40.0
    assert aj["background_phase_jitter_samples"] == 10
    assert np.array_equal(m0, mg) and np.array_equal(m0, mj) and np.array_equal(m0, mgf)  # paired specs
    # gain: non-active exactly halved, active bit-identical
    assert np.array_equal(sg[m0], s0[m0])
    assert np.array_equal(sg[~m0], s0[~m0] * np.float32(0.5))
    # jitter: active bit-identical, every parcel's samples a permutation of the base
    assert np.array_equal(sj[m0], s0[m0])
    assert np.array_equal(np.sort(sj, axis=-1), np.sort(s0, axis=-1))
    assert np.any(sj[~m0] != s0[~m0])
    # order: the floor is scaled to the gained background, i.e. alpha * 0.5 * r_bg(base)
    comp = sgf.astype(np.float64) - sg.astype(np.float64)
    rms_g = np.sqrt((sg.astype(np.float64) ** 2).mean(-1))
    r_bg = np.array([np.median(rms_g[i][~m0[i]]) for i in range(len(sg))])
    alpha = np.sqrt(0.5 / 0.5)
    rms_c = np.sqrt((comp**2).mean(-1))
    assert np.allclose(rms_c, (alpha * r_bg)[:, None], rtol=0.05)
    rms_0 = np.sqrt((s0.astype(np.float64) ** 2).mean(-1))
    r_bg0 = np.array([np.median(rms_0[i][~m0[i]]) for i in range(len(s0))])
    assert np.allclose(r_bg, 0.5 * r_bg0, rtol=1e-5)


# ------------------------------------------------------- background rate constants


def _single_column_net(dt_ms=0.5):
    """One isolated Jansen-Rit column (zero coupling, no delay), on CPU."""
    from biodiff.simulate.jansen_rit import JansenRitNetwork

    return JansenRitNetwork(np.zeros((1, 1)), np.zeros((1, 1), dtype=int), dt_ms=dt_ms, device="cpu")


def _dominant_hz(y: np.ndarray, fs: float, band=(4.0, 20.0)) -> float:
    """Peak of the mean |rfft|^2 over rows of `y` (rows, n_t), within `band`."""
    y = y - y.mean(axis=-1, keepdims=True)
    f = np.fft.rfftfreq(y.shape[-1], 1.0 / fs)
    P = (np.abs(np.fft.rfft(y, axis=-1)) ** 2).mean(axis=0)
    m = (f >= band[0]) & (f <= band[1])
    return float(f[m][np.argmax(P[m])])


def test_rate_constant_defaults_take_scalar_path_and_tensor_path_matches(tmp_path):
    """Default ranges: `simulate` is called WITHOUT a_rate/b_rate, the corpus is seed-reproducible
    and the attrs say so. Forcing the tensor path with constant tensors equal to the global
    constants reproduces the scalar path (to the bit in practice; 1e-5 is the contract)."""
    import h5py
    import torch

    from biodiff.simulate.dataset import build_network, rate_ranges_are_global, simulate_dataset
    from biodiff.simulate.jansen_rit import JRParams

    cfg = Config()
    cfg.simulate.device = "cpu"
    cfg.simulate.window_sec, cfg.simulate.warmup_sec = 0.4, 0.2
    cfg.simulate.sim_batch, cfg.simulate.n_active_max = 2, 2
    assert cfg.simulate.background_a_rate == (100.0, 100.0)
    assert cfg.simulate.background_b_rate == (50.0, 50.0)
    assert rate_ranges_are_global(cfg)
    fwd = _toy_forward(n_p=12)
    net, _ = build_network(cfg, fwd)

    seen: list[dict] = []
    orig = net.simulate

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return orig(*args, **kwargs)

    net.simulate = spy  # type: ignore[method-assign]

    def run(name):
        p = simulate_dataset(cfg, fwd, tmp_path / f"{name}.h5", 4, seed=7, net=net)
        with h5py.File(p, "r") as f:
            return f["s"][:], dict(f.attrs)

    s0, a0 = run("d0")
    s1, _ = run("d1")
    assert np.array_equal(s0, s1)
    assert seen and all("a_rate" not in kw and "b_rate" not in kw for kw in seen)  # scalar path
    assert not bool(a0["rate_constants_per_parcel"])
    assert np.array_equal(a0["background_a_rate"], [100.0, 100.0])
    assert np.array_equal(a0["background_b_rate"], [50.0, 50.0])

    # Forced tensor path on the same network: constant tensors at the global constants.
    rng = np.random.default_rng(0)
    batch, n = 3, fwd.n_parcels
    A = torch.tensor(rng.uniform(3.0, 5.7, (batch, n)), dtype=torch.float32)
    B = torch.tensor(rng.uniform(20.0, 52.0, (batch, n)), dtype=torch.float32)
    K = torch.tensor(rng.uniform(2.0, 10.0, (batch, 1)), dtype=torch.float32)
    p_lo, p_hi = torch.full((batch, n), 120.0), torch.full((batch, n), 320.0)

    def sim(**kw):
        g = torch.Generator(device="cpu")
        g.manual_seed(11)
        return orig(1200, A, B, K, p_lo, p_hi, generator=g, record_from=400, **kw)

    y_scalar = sim()
    p = JRParams()
    y_tensor = sim(a_rate=torch.full((batch, n), p.a), b_rate=torch.full((batch, n), p.b))
    assert torch.allclose(y_scalar, y_tensor, atol=1e-5, rtol=0.0)
    assert (y_scalar - y_tensor).abs().max() <= 1e-5 * y_scalar.abs().max()
    with pytest.raises(ValueError):
        sim(a_rate=torch.full((batch, n + 1), p.a))  # wrong shape
    with pytest.raises(ValueError):
        sim(b_rate=torch.zeros((batch, n)))  # non-positive rate


def test_scaling_rate_constants_lowers_isolated_column_alpha_frequency():
    """a, b x 0.8 on a single uncoupled column is a time stretch by 1/0.8 -- PROVIDED the gains
    come along (A, B x 0.8): the PSP integral is A/a, so scaling the rates alone leaves the
    column at effective gains A/s, B/s. With co-scaled gains the dominant frequency drops by
    ~0.8 (measured 11.0 -> ~9 Hz); at FIXED gains the same scale (A/s = 4.06, B/s = 27.5)
    flips the classic alpha point into the ~5 Hz spike-wave regime, which is why
    `scripts/29_calibrate_regime.py` sweeps the rate scale together with `background_A`."""
    import torch
    from scipy.stats import skew

    net = _single_column_net()
    fs_int = 2000.0
    batch = 8
    K = torch.zeros((batch, 1))
    p_lo, p_hi = torch.full((batch, 1), 120.0), torch.full((batch, 1), 320.0)

    def run(scale=None, gain_scale=1.0):
        g = torch.Generator(device="cpu")
        g.manual_seed(3)
        A, B = torch.full((batch, 1), 3.25 * gain_scale), torch.full((batch, 1), 22.0 * gain_scale)
        kw = {}
        if scale is not None:
            kw = {"a_rate": torch.full((batch, 1), 100.0 * scale),
                  "b_rate": torch.full((batch, 1), 50.0 * scale)}
        y = net.simulate(8000, A, B, K, p_lo, p_hi, generator=g, record_from=2000, **kw)  # 3 s kept
        return y[:, 0, :].numpy().astype(np.float64)

    y_ref = run()
    f_ref = _dominant_hz(y_ref, fs_int)
    assert 8.0 <= f_ref <= 13.0  # the classic alpha operating point
    # time stretch: rates AND gains x 0.8 -> frequency x ~0.8, still a symmetric alpha rhythm
    y_slow = run(0.8, gain_scale=0.8)
    f_slow = _dominant_hz(y_slow, fs_int)
    assert 0.7 <= f_slow / f_ref <= 0.95
    assert np.median(np.abs(skew(y_slow, axis=-1))) < 0.3
    # rates alone at fixed gains: the column leaves the alpha regime (slow, asymmetric spikes)
    y_fixed = run(0.8)
    assert _dominant_hz(y_fixed, fs_int, band=(2.0, 20.0)) < 0.7 * f_ref
    assert np.median(np.abs(skew(y_fixed, axis=-1))) > 0.3


def test_background_rate_ranges_leave_specs_and_active_parcels_untouched(tmp_path):
    """Changing only background_a_rate/b_rate keeps every window spec (A, B, p, K, patches)
    paired with the default corpus (the rates draw from their own stream), gives active
    parcels the global constants, and -- with the coupling switched off so nothing feeds
    back -- leaves the ACTIVE rows bit-identical while the background rows move. With
    coupling on, the changed background firing reaches the patches through the connectome,
    so only the specs are invariant then, not the active waveforms."""
    import h5py

    from biodiff.simulate.dataset import _sample_window, build_network, simulate_dataset
    from biodiff.simulate.jansen_rit import JRParams

    fwd = _toy_forward(n_p=12)

    def make_cfg(a_rate=(100.0, 100.0), b_rate=(50.0, 50.0), coupling=0.0):
        cfg = Config()
        cfg.simulate.device = "cpu"
        cfg.simulate.window_sec, cfg.simulate.warmup_sec = 0.4, 0.2
        cfg.simulate.sim_batch, cfg.simulate.n_active_max = 2, 2
        cfg.simulate.global_coupling_min = cfg.simulate.global_coupling_max = coupling
        cfg.simulate.background_a_rate, cfg.simulate.background_b_rate = a_rate, b_rate
        return cfg

    # window specs: the Phase 1 stream is untouched, rates land where they should
    for a_r, b_r in (((80.0, 80.0), (40.0, 40.0)), ((70.0, 90.0), (35.0, 45.0))):
        sp0 = _sample_window(make_cfg(), fwd.adjacency, 12, np.random.default_rng(5))
        sp1 = _sample_window(make_cfg(a_r, b_r), fwd.adjacency, 12, np.random.default_rng(5),
                             rng_rate=np.random.default_rng(99))
        for attr in ("A", "B", "p_lo", "p_hi", "active_mask", "seed_idx", "seed_regime"):
            assert np.array_equal(getattr(sp0, attr), getattr(sp1, attr)), attr
        assert sp0.K == sp1.K
        act = sp1.active_mask
        assert act.any() and not act.all()
        p = JRParams()
        assert (sp1.a_rate[act] == p.a).all() and (sp1.b_rate[act] == p.b).all()
        assert (sp1.a_rate[~act] >= a_r[0]).all() and (sp1.a_rate[~act] <= a_r[1]).all()
        assert (sp1.b_rate[~act] >= b_r[0]).all() and (sp1.b_rate[~act] <= b_r[1]).all()
        assert (sp0.a_rate == p.a).all() and (sp0.b_rate == p.b).all()
    # a degenerate range draws nothing: the stream is where the default leaves it
    r_a, r_b = np.random.default_rng(5), np.random.default_rng(5)
    _sample_window(make_cfg(), fwd.adjacency, 12, r_a)
    _sample_window(make_cfg((80.0, 80.0), (40.0, 40.0)), fwd.adjacency, 12, r_b)
    assert r_a.bit_generator.state == r_b.bit_generator.state

    def run(cfg, name):
        net, _ = build_network(cfg, fwd)
        p = simulate_dataset(cfg, fwd, tmp_path / f"{name}.h5", 4, seed=7, net=net)
        with h5py.File(p, "r") as f:
            return (f["s"][:], f["active_mask"][:].astype(bool), f["seed_idx"][:],
                    f["seed_regime"][:], f["K"][:], dict(f.attrs))

    s0, m0, si0, sr0, k0, at0 = run(make_cfg(), "base")
    s1, m1, si1, sr1, k1, at1 = run(make_cfg((80.0, 80.0), (40.0, 40.0)), "slow")
    s2, m2, si2, sr2, k2, at2 = run(make_cfg((70.0, 90.0), (35.0, 45.0)), "spread")
    for m, si, sr, k in ((m1, si1, sr1, k1), (m2, si2, sr2, k2)):
        assert np.array_equal(m0, m) and np.array_equal(si0, si) and np.array_equal(sr0, sr)
        assert np.array_equal(k0, k)
    assert not bool(at0["rate_constants_per_parcel"])
    assert bool(at1["rate_constants_per_parcel"]) and bool(at2["rate_constants_per_parcel"])
    assert np.array_equal(at1["background_a_rate"], [80.0, 80.0])
    assert np.array_equal(at2["background_b_rate"], [35.0, 45.0])
    # K = 0: active rows bit-identical, background rows changed
    for s in (s1, s2):
        assert np.array_equal(s[m0], s0[m0])
        assert np.any(s[~m0] != s0[~m0], axis=-1).all()
    # the slower background oscillates slower (dominant frequency of the background rows)
    fs = Config().simulate.fs
    f0 = _dominant_hz(s0[~m0].astype(np.float64), fs, band=(2.0, 30.0))
    f1 = _dominant_hz(s1[~m0].astype(np.float64), fs, band=(2.0, 30.0))
    assert f1 < f0
    with pytest.raises(ValueError):
        run(make_cfg((90.0, 80.0), (40.0, 40.0)), "bad")  # lo > hi


def test_decimate_passes_a_standing_offset_without_an_edge_transient():
    """Jansen-Rit output rides on a mV-scale offset that is removed only after the anti-alias
    decimation. With zero padding the FIR saw an offset-sized step at each window edge and every
    window started with a coherent transient of about -0.44 x offset (Phase 6 corpus, 2026-10-15).
    Edge replication must pass a constant through unchanged and leave a sine's edges within the
    filter's own ripple."""
    import torch
    from biodiff.simulate.dataset import _decimate

    factor, n_t = 8, 4000
    t = np.arange(n_t) / 2000.0
    sine = np.sin(2 * np.pi * 10.0 * t)
    offset = 9.0  # mV, the JR operating point
    x = torch.tensor(np.stack([np.full(n_t, offset), sine + offset])[None], dtype=torch.float64)
    y = _decimate(x, factor).numpy()[0]
    const, mixed = y[0], y[1]
    assert np.allclose(const, offset, atol=1e-6 * offset)  # a constant stays a constant, edges included
    steady = sine[::factor]
    err = mixed - offset - steady
    assert np.abs(err[:4]).max() < 0.05  # no offset-sized spike in the first samples (was ~4 with zero pad)
    assert np.abs(err[-4:]).max() < 0.05
