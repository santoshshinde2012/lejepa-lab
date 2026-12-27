"""Regularizers, models, data and metrics."""

import torch

from poc.jepa.data import (
    DigitData,
    apply_action,
    patch_condition,
    patch_masks,
    render_world,
    sample_positions,
)
from poc.jepa.metrics import effective_rank, embedding_std, gaussianity
from poc.jepa.models import ConvEncoder, LatentPredictor, PixelDecoder, PixelPredictor
from poc.jepa.regularizers import (
    EMATargetEncoder,
    NoReg,
    SIGReg,
    VICReg,
    epps_pulley,
    random_slices,
    sigreg_statistic,
)


def test_slices_are_unit_vectors() -> None:
    a = random_slices(8, 32)
    assert a.shape == (8, 32)
    assert torch.allclose(a.norm(dim=0), torch.ones(32), atol=1e-5)


def test_epps_pulley_is_small_for_gaussian_and_large_for_constant() -> None:
    g = torch.Generator().manual_seed(0)
    gauss = torch.randn(4000, 1, generator=g)
    const = torch.zeros(4000, 1)
    assert float(epps_pulley(gauss)) < 5
    assert float(epps_pulley(const)) > 1000


def test_sigreg_separates_collapsed_from_isotropic() -> None:
    g = torch.Generator().manual_seed(1)
    iso = torch.randn(1024, 8, generator=g)
    collapsed = torch.zeros(1024, 8)
    dirs = random_slices(8, 64)
    assert float(sigreg_statistic(iso, directions=dirs)) < float(
        sigreg_statistic(collapsed, directions=dirs)
    )


def test_sigreg_is_differentiable() -> None:
    z = torch.randn(64, 8, requires_grad=True)
    SIGReg(16)(z).backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_no_reg_is_zero_and_vicreg_penalizes_collapse() -> None:
    z = torch.randn(128, 8)
    assert float(NoReg()(z)) == 0.0
    assert float(VICReg()(torch.zeros(128, 8))) > float(VICReg()(z))


def test_ema_target_moves_toward_online_and_has_no_grad() -> None:
    online = ConvEncoder(8)
    ema = EMATargetEncoder(online, momentum=0.5)
    with torch.no_grad():
        for p in online.parameters():
            p.add_(1.0)
    before = [p.clone() for p in ema.target.parameters()]
    ema.update(online)
    for b, t, o in zip(before, ema.target.parameters(), online.parameters(), strict=True):
        assert torch.allclose(t, 0.5 * b + 0.5 * o)
        assert not t.requires_grad
    out = ema(torch.rand(3, 8, 8))
    assert out.shape == (3, 8) and not out.requires_grad


def test_model_output_shapes() -> None:
    img = torch.rand(5, 8, 8)
    mask = torch.zeros(5, 8, 8)
    enc = ConvEncoder(16, use_mask=True)
    z = enc(img, mask)
    assert z.shape == (5, 16)
    assert LatentPredictor(16, 16)(z, torch.zeros(5, 16)).shape == (5, 16)
    assert LatentPredictor(16, 4)(z, torch.zeros(5, 4)).shape == (5, 16)
    assert PixelPredictor(16)(z, torch.zeros(5, 4)).shape == (5, 64)
    assert PixelDecoder(16, 8)(z).shape == (5, 64)
    assert ConvEncoder(16)(img).shape == (5, 16)


def test_patch_masks_hide_the_requested_share() -> None:
    g = torch.Generator().manual_seed(0)
    for ratio, k in ((0.25, 4), (0.5, 8), (0.625, 10), (0.75, 12), (0.875, 14)):
        m = patch_masks(32, ratio, g)
        assert m.shape == (32, 8, 8)
        assert torch.equal(patch_condition(m).sum(1), torch.full((32,), float(k)))


def test_digits_split_and_scale() -> None:
    d = DigitData()
    assert len(d.x_train) == 1400 and len(d.x_test) == 397
    assert float(d.x_train.min()) >= 0 and float(d.x_train.max()) <= 1


def test_world_object_moves_and_stays_inside() -> None:
    pos = torch.tensor([[0, 0], [4, 4], [2, 2]])
    act = torch.tensor([0, 1, 3])  # up, down, right
    nxt = apply_action(pos, act)
    assert nxt.tolist() == [[0, 0], [4, 4], [2, 3]]
    g = torch.Generator().manual_seed(0)
    clean = render_world(sample_positions(10, g), g, 0.0)
    assert clean.shape == (10, 8, 8)
    assert float(clean.max()) == 1.0


def test_effective_rank_and_gaussianity() -> None:
    g = torch.Generator().manual_seed(2)
    iso = torch.randn(2000, 8, generator=g)
    rank_iso = effective_rank(iso)
    low = iso.clone()
    low[:, 2:] = 0
    assert 7 < rank_iso <= 8
    assert effective_rank(low) < 3
    assert gaussianity(iso) < gaussianity(torch.zeros(2000, 8))
    std = embedding_std(iso)
    assert std["std_min"] <= std["std_mean"] <= std["std_max"]
