"""Invariants for the location-conditioning diagnostic.

Separate from `test_invariants.py` because these guard a different claim: not
that the physics is right, but that the *experiment* is capable of returning a
meaningful answer. A conditioning channel that is silently ignored, a bump that
leaks across the midline, or a decision table that cannot distinguish its own
rows would all produce a confident and wrong verdict.

Same rule as the main suite: no GPU, no head model, no checkpoint.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy import sparse

from biodiff.condition_eval import decide_outcome
from biodiff.conditioning import (
    LocationConditioner,
    bump_kernel,
    effective_active_mask_torch,
    geodesic_distance_mm,
)
from biodiff.config import ConditionConfig, Config, ModelConfig
from biodiff.evaluation.localization import effective_active_mask, location_accuracy
from biodiff.forward.leadfield import ForwardOperator
from biodiff.models.diffusion import EDMDenoiser, guided_denoise
from biodiff.models.score_net import STBlock, ScoreNet


def _toy_forward(n_ch: int = 8, n_p: int = 12, seed: int = 0) -> ForwardOperator:
    """A small synthetic ForwardOperator: real structure, no head model needed."""
    rng = np.random.default_rng(seed)
    L = rng.standard_normal((n_ch, n_p))
    L = L - L.mean(axis=0, keepdims=True)
    adj = sparse.lil_matrix((n_p, n_p), dtype=np.int8)
    for i in range(n_p - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    centroids = np.zeros((n_p, 3))
    centroids[:, 0] = np.arange(n_p) * 0.01  # 10 mm apart
    names = [f"reg_{i // 2}-{'lh' if i % 2 == 0 else 'rh'}" for i in range(n_p)]
    return ForwardOperator(
        L=L, ch_names=[f"E{i}" for i in range(n_ch)], parcel_names=names,
        adjacency=sparse.csr_matrix(adj), centroids=centroids,
        ch_pos=rng.standard_normal((n_ch, 3)), meta={"variant": "toy"},
    )


def _toy_net(cond_kind: str) -> tuple[ScoreNet, ForwardOperator]:
    fwd = _toy_forward()
    # base_channels=8, not smaller: the decoder concatenates skip connections,
    # and every resulting channel count has to stay divisible by the GroupNorm
    # group count of 8.
    mcfg = ModelConfig(
        base_channels=8, ch_mult=(1, 2), blocks_per_level=1, grad_checkpoint=False
    )
    ccfg = ConditionConfig(kind=cond_kind, embed_dim=4)
    return ScoreNet(mcfg, fwd.adjacency, ccfg), fwd


def _conditioner(fwd: ForwardOperator) -> LocationConditioner:
    return LocationConditioner(fwd.adjacency, fwd.centroids, sigma_geo_mm=12.0)


def _wake_up(net: ScoreNet, seed: int = 0, wake_cond: bool = True) -> ScoreNet:
    """Randomize every zero-initialised path so the net is not the identity.

    Fresh from `__init__` the whole network outputs exactly zero -- the graph
    convolutions, the conditioning FiLM and the output projection are all
    zero-init so that training starts from a clean residual identity. That is a
    real property (asserted separately), but it means a fresh net cannot be used
    to test whether a signal *propagates*: everything is zero for reasons that
    have nothing to do with the signal.
    """
    g = torch.Generator().manual_seed(seed)
    for mod in (net.out_conv, *(m.graph.projs[0] for m in net.modules() if isinstance(m, STBlock))):
        with torch.no_grad():
            mod.weight.normal_(0.0, 0.5, generator=g)
    if wake_cond:
        for m in net.modules():
            if isinstance(m, STBlock) and m.cond_proj is not None:
                with torch.no_grad():
                    m.cond_proj.weight.normal_(0.0, 0.5, generator=g)
    return net


# ------------------------------------------------------------------- the field


def test_geodesic_distance_follows_the_graph():
    fwd = _toy_forward()
    d = geodesic_distance_mm(fwd.adjacency, fwd.centroids)
    assert d[0, 0] == 0.0
    assert np.allclose(d, d.T)
    assert d[0, 1] == pytest.approx(10.0, rel=1e-6)
    assert d[0, 11] == pytest.approx(110.0, rel=1e-6)


def test_bump_does_not_leak_across_disconnected_components():
    """Two hemispheres are separate components; a bump must not cross.

    This is the whole reason the field uses graph distance rather than Euclidean
    distance between centroids. Parcels on opposite sides of the midline (or on
    opposite banks of a sulcus) can be a millimetre apart in space while
    belonging to different generators entirely, and a Euclidean bump would light
    up both.
    """
    n_p = 8
    adj = sparse.lil_matrix((n_p, n_p), dtype=np.int8)
    for i in (0, 1, 2):  # component A: 0-1-2-3
        adj[i, i + 1] = adj[i + 1, i] = 1
    for i in (4, 5, 6):  # component B: 4-5-6-7
        adj[i, i + 1] = adj[i + 1, i] = 1
    centroids = np.zeros((n_p, 3))
    centroids[:, 0] = [0, 0.01, 0.02, 0.03, 0.031, 0.041, 0.051, 0.061]
    k = bump_kernel(sparse.csr_matrix(adj), centroids, sigma_geo_mm=12.0)

    # Parcels 3 and 4 are 1 mm apart in space but in different components.
    assert np.linalg.norm(centroids[3] - centroids[4]) * 1000 == pytest.approx(1.0)
    assert k[3, 4] == 0.0
    assert k[3, 3] == pytest.approx(1.0)
    assert k[3, 2] > 0.5  # a true graph neighbour stays strongly coupled


def test_location_field_saturates_and_ignores_patch_size():
    """The field encodes where and how far, never how much.

    Summing over active parcels instead of taking the max would make a large
    patch produce a taller field than a small one, smuggling amplitude
    information into a channel that is meant to carry location only.
    """
    fwd = _toy_forward()
    lc = _conditioner(fwd)
    one = lc(torch.tensor([[1.0] + [0.0] * 11]))
    three = lc(torch.tensor([[1.0, 1.0, 1.0] + [0.0] * 9]))
    assert one.max().item() == pytest.approx(1.0)
    assert three.max().item() == pytest.approx(1.0)  # not 3x
    assert (three >= one - 1e-6).all()
    assert three[0, 5] > one[0, 5]  # the larger patch reaches further


def test_field_is_zero_outside_reach_and_one_at_the_seed():
    fwd = _toy_forward()
    lc = _conditioner(fwd)
    f = lc(torch.tensor([[1.0] + [0.0] * 11]))[0]
    assert f[0].item() == pytest.approx(1.0)
    assert f[11].item() < 1e-6  # 110 mm away at sigma_geo 12 mm
    assert torch.all(f[:-1] >= f[1:] - 1e-6)  # monotone along the path graph


# ------------------------------------------------------------- ignition masks


def test_effective_mask_torch_matches_numpy():
    """The conditioning path and the scoring path must agree on "active".

    They are separate implementations -- one streams numpy out of HDF5, the
    other runs on GPU tensors mid-training. If they drift, the model is
    conditioned on one set of parcels and scored against another, and the
    diagnostic silently measures nothing.
    """
    rng = np.random.default_rng(0)
    s = rng.standard_normal((6, 12, 40)) * 0.3
    mask = np.zeros((6, 12), dtype=bool)
    mask[:, 3:6] = True
    s[:, 3:5] *= 12.0  # two of the three designed parcels ignite
    ref = effective_active_mask(s, mask)
    got = effective_active_mask_torch(torch.from_numpy(s), torch.from_numpy(mask)).numpy()
    assert (ref == got).all()
    assert got[:, 5].sum() == 0  # the quiescent one is dropped


def test_effective_mask_torch_matches_numpy_on_even_background_counts():
    """Guards a median convention mismatch, not a rounding detail.

    `torch.nanmedian` returns the lower of the two middle values on an even
    count; `np.median` averages them. The background parcel count is even about
    half the time, so the conditioning path and the scoring path would compute
    different thresholds -- and the 3x ignition factor absorbs the difference on
    most data, which makes the bug worse rather than better: it would surface
    rarely and look like noise.
    """
    rng = np.random.default_rng(7)
    for _ in range(64):
        n_p = int(rng.integers(6, 40))
        n_active = int(rng.integers(1, 4))
        mask = np.zeros((3, n_p), dtype=bool)
        idx = rng.choice(n_p, size=n_active, replace=False)
        mask[:, idx] = True
        s = rng.standard_normal((3, n_p, 24)) * rng.uniform(0.2, 2.0)
        s[:, idx[: max(1, n_active - 1)]] *= rng.uniform(2.0, 15.0)
        ref = effective_active_mask(s, mask)
        got = effective_active_mask_torch(
            torch.from_numpy(s), torch.from_numpy(mask)
        ).numpy()
        assert (ref == got).all(), f"diverged at n_parcels={n_p}"


def test_effective_mask_torch_is_scale_free():
    """It runs on normalized data but must mean the same thing in physical units."""
    rng = np.random.default_rng(1)
    s = torch.from_numpy(rng.standard_normal((4, 12, 40)))
    mask = torch.zeros(4, 12, dtype=torch.bool)
    mask[:, 2:5] = True
    s[:, 2:4] *= 9.0
    assert torch.equal(
        effective_active_mask_torch(s, mask),
        effective_active_mask_torch(s * 137.0, mask),
    )


# ------------------------------------------------------------------- the model


def test_conditioning_starts_as_exact_identity():
    """At init the conditional model must be indistinguishable from the unconditional one.

    Every conditioning path is zero-initialised on purpose: the model has to
    *earn* any use of the location signal. It also means the architecture change
    cannot by itself account for a difference in the result.

    The rest of the network is woken up first, deliberately. A fresh net outputs
    exactly zero for every input, so asserting "the condition changes nothing"
    on it would pass no matter what the conditioning path did.
    """
    torch.manual_seed(0)
    net, fwd = _toy_net("location")
    _wake_up(net, wake_cond=False)
    lc = _conditioner(fwd)
    x, ls = torch.randn(2, 12, 16), torch.zeros(2)
    c_left = lc(torch.tensor([[1.0] + [0.0] * 11] * 2))
    c_right = lc(torch.tensor([[0.0] * 11 + [1.0]] * 2))
    assert net(x, ls).abs().max() > 1e-3  # the net is live...
    # ...and yet the condition changes nothing, because its paths are still zero.
    assert torch.allclose(net(x, ls, cond=c_left), net(x, ls, cond=c_right))


def test_cond_propagates_and_changes_the_output():
    torch.manual_seed(0)
    net, fwd = _toy_net("location")
    lc = _conditioner(fwd)
    x, ls = torch.randn(2, 12, 16), torch.zeros(2)
    c_left = lc(torch.tensor([[1.0] + [0.0] * 11] * 2))
    c_right = lc(torch.tensor([[0.0] * 11 + [1.0]] * 2))
    _wake_up(net)
    out_l, out_r, out_none = net(x, ls, cond=c_left), net(x, ls, cond=c_right), net(x, ls)
    assert out_l.shape == x.shape
    assert not torch.allclose(out_l, out_r, atol=1e-5)
    assert not torch.allclose(out_l, out_none, atol=1e-5)


def test_cond_valid_zeroes_the_condition_per_sample():
    """Dropout acts per sample, and a dropped sample must equal `cond=None`.

    Per-batch dropout would correlate the drop with everything else in the
    batch; and if a dropped sample were not bit-identical to the unconditional
    forward pass, the unconditional arm of the diagnostic would not be measuring
    the unconditional model.
    """
    torch.manual_seed(0)
    net, fwd = _toy_net("location")
    _wake_up(net)
    lc = _conditioner(fwd)
    x, ls = torch.randn(2, 12, 16), torch.zeros(2)
    c = lc(torch.tensor([[1.0] + [0.0] * 11] * 2))

    mixed = net(x, ls, cond=c, cond_valid=torch.tensor([1.0, 0.0]))
    assert torch.allclose(mixed[0], net(x, ls, cond=c)[0], atol=1e-5)
    assert torch.allclose(mixed[1], net(x, ls)[1], atol=1e-5)


def test_unconditional_net_rejects_a_condition():
    """A silently-ignored condition would make the diagnostic report a false C."""
    net, _ = _toy_net("none")
    x = torch.randn(1, 12, 16)
    assert net(x, torch.zeros(1)).shape == x.shape
    with pytest.raises(ValueError, match="unconditional"):
        net(x, torch.zeros(1), cond=torch.zeros(1, 12))


def test_unknown_condition_kind_is_rejected():
    fwd = _toy_forward()
    with pytest.raises(ValueError, match="unknown condition kind"):
        ScoreNet(
            ModelConfig(base_channels=8, ch_mult=(1,), blocks_per_level=1),
            fwd.adjacency,
            ConditionConfig(kind="scalp"),
        )


def test_cfg_weight_one_is_the_plain_conditional():
    """w=1 is the conditional denoiser exactly; w=0 is the unconditional one."""
    torch.manual_seed(0)
    net, fwd = _toy_net("location")
    _wake_up(net)
    den = EDMDenoiser(net, Config().diffusion)
    lc = _conditioner(fwd)
    x, sig = torch.randn(2, 12, 16), torch.full((2,), 0.5)
    c = lc(torch.tensor([[1.0] + [0.0] * 11] * 2))
    assert torch.allclose(guided_denoise(den, x, sig, c, 1.0), den(x, sig, cond=c))
    assert torch.allclose(
        guided_denoise(den, x, sig, c, 0.0), den(x, sig, cond=None), atol=1e-6
    )


# ---------------------------------------------------------------- the metrics


def test_location_accuracy_scores_a_perfect_and_a_wrong_estimate():
    fwd = _toy_forward()
    geo = geodesic_distance_mm(fwd.adjacency, fwd.centroids)
    target = np.zeros((4, 12), dtype=bool)
    target[:, 5:7] = True

    perfect = np.full((4, 12, 8), 0.01)
    perfect[:, 5:7] = 5.0
    m = location_accuracy(perfect, target, geo)
    assert m["hit_at_1"] == 1.0
    assert m["peak_geodesic_mm_median"] == 0.0
    assert m["top5_precision"] > 0.0

    wrong = np.full((4, 12, 8), 0.01)
    wrong[:, 0] = 5.0  # peak 50 mm away along the path graph
    m2 = location_accuracy(wrong, target, geo)
    assert m2["hit_at_1"] == 0.0
    assert m2["peak_geodesic_mm_median"] == pytest.approx(50.0)


def test_location_accuracy_survives_cross_hemisphere_peaks():
    """An `inf` distance must degrade the score, not destroy the summary.

    The hemispheres are disconnected components, so a peak in the wrong one is
    at geodesic distance `inf`. Fed straight to `np.percentile` that yields
    `nan` (it interpolates, and `inf - inf` is undefined), which turns the worst
    possible result into a missing number.
    """
    n_p = 8
    adj = sparse.lil_matrix((n_p, n_p), dtype=np.int8)
    for i in (0, 1, 2):
        adj[i, i + 1] = adj[i + 1, i] = 1
    for i in (4, 5, 6):
        adj[i, i + 1] = adj[i + 1, i] = 1
    centroids = np.zeros((n_p, 3))
    centroids[:, 0] = np.arange(n_p) * 0.01
    geo = geodesic_distance_mm(sparse.csr_matrix(adj), centroids)
    assert np.isinf(geo[0, 7])

    target = np.zeros((3, n_p), dtype=bool)
    target[:, 0:2] = True  # target in the first component
    est = np.full((3, n_p, 8), 0.01)
    est[:, 7] = 5.0  # peak in the other component

    m = location_accuracy(est, target, geo)
    assert m["hit_at_1"] == 0.0
    assert np.isfinite(m["peak_geodesic_mm_median"])
    assert np.isfinite(m["peak_geodesic_mm_p90"])
    assert m["unreachable_rate"] == 1.0
    # Clipped to the graph diameter, not silently dropped.
    assert m["peak_geodesic_mm_median"] == pytest.approx(m["geodesic_diameter_mm"])


def test_decide_outcome_separates_the_three_rows():
    """The decision table must return A, B and C on their defining evidence.

    The failure this guards against is a table that always returns the same row:
    it would look like a clean result and mean nothing.
    """

    def report(cond_focality: float, hit: float) -> dict:
        return {
            "real": {"focality": {"max_over_median_power": 41.0}},
            "chance": {"location": {"hit_at_1": 0.015}},
            "arms": {
                "unconditional": {"focality": {"max_over_median_power": 6.3}},
                "conditional_w1": {
                    "focality": {"max_over_median_power": cond_focality},
                    "location": {"hit_at_1": hit},
                },
            },
        }

    assert decide_outcome(report(35.0, 0.80))["outcome"] == "A"
    assert decide_outcome(report(35.0, 0.02))["outcome"] == "B"
    assert decide_outcome(report(6.5, 0.80))["outcome"] == "C"
    assert decide_outcome(report(6.5, 0.02))["outcome"] == "C"


def test_decide_outcome_ignores_the_cfg_arms():
    """CFG must not decide the verdict.

    `w > 1` extrapolates beyond the model's own conditional distribution, so
    letting a sharpened arm set the outcome would credit the model with
    focality it does not actually generate.
    """
    rep = {
        "real": {"focality": {"max_over_median_power": 41.0}},
        "chance": {"location": {"hit_at_1": 0.015}},
        "arms": {
            "unconditional": {"focality": {"max_over_median_power": 6.3}},
            "conditional_w1": {
                "focality": {"max_over_median_power": 6.4},
                "location": {"hit_at_1": 0.9},
            },
            "conditional_w4": {
                "focality": {"max_over_median_power": 39.0},
                "location": {"hit_at_1": 0.9},
            },
        },
    }
    d = decide_outcome(rep)
    assert d["arm_used"] == "conditional_w1"
    assert d["outcome"] == "C"
