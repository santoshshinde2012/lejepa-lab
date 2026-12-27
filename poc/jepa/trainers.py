"""Training loops for digit JEPA variants and for the world-model variants."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .data import (
    DigitData,
    action_condition,
    apply_action,
    patch_condition,
    patch_masks,
    render_world,
    sample_actions,
    sample_positions,
)
from .models import ConvEncoder, LatentPredictor, PixelDecoder, PixelPredictor
from .regularizers import EMATargetEncoder, NoReg, SIGReg, VICReg


@dataclass
class JepaConfig:
    steps: int = 600
    batch: int = 256
    lr: float = 1e-3
    dim: int = 32
    mask_ratio: float = 0.5
    lam: float = 0.05
    n_slices: int = 64
    ema_momentum: float = 0.996
    seed: int = 0


@dataclass
class DigitJepa:
    encoder: ConvEncoder
    predictor: LatentPredictor


class DigitJepaTrainer:
    """Trains a masked-patch JEPA on digits with one of four anti-collapse choices.

    kind: "naive" (no EMA, no regularizer), "ema" (I-JEPA stop-gradient + EMA target),
    "vicreg" (prediction + VICReg), "lejepa" ((1 - lam) * prediction + lam * SIGReg).
    """

    def __init__(self, data: DigitData, device: str, config: JepaConfig | None = None) -> None:
        self.data = data
        self.device = device
        self.cfg = config or JepaConfig()

    def fit(self, kind: str) -> DigitJepa:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        gen = torch.Generator().manual_seed(cfg.seed)
        enc = ConvEncoder(cfg.dim, use_mask=True).to(self.device)
        pred = LatentPredictor(cfg.dim, 16).to(self.device)
        opt = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=cfg.lr)
        ema = EMATargetEncoder(enc, cfg.ema_momentum) if kind == "ema" else None
        reg: nn.Module = {"vicreg": VICReg(), "lejepa": SIGReg(cfg.n_slices)}.get(kind, NoReg())
        x_train = self.data.x_train
        for _ in range(cfg.steps):
            b = torch.randint(0, len(x_train), (cfg.batch,), generator=gen)
            img = x_train[b]
            mask = patch_masks(len(b), cfg.mask_ratio, gen)
            cond = patch_condition(mask)
            img, mask, cond = img.to(self.device), mask.to(self.device), cond.to(self.device)
            z_ctx = enc(img, mask)
            z_tgt = ema(img) if ema is not None else enc(img)
            pred_loss = F.mse_loss(pred(z_ctx, cond), z_tgt)
            if kind == "lejepa":
                loss = (1 - cfg.lam) * pred_loss + cfg.lam * (reg(z_ctx) + reg(z_tgt)) / 2
            elif kind == "vicreg":
                loss = pred_loss + reg(z_ctx) + reg(z_tgt)
            else:
                loss = pred_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema is not None:
                ema.update(enc)
        return DigitJepa(enc.eval(), pred.eval())


@dataclass
class WorldConfig:
    steps: int = 500
    batch: int = 256
    lr: float = 1e-3
    dim: int = 32
    lam: float = 0.02
    n_slices: int = 64
    bottleneck: int = 8
    seed: int = 0


@dataclass
class WorldModel:
    kind: str
    encoder: ConvEncoder
    head: nn.Module


class WorldModelTrainer:
    """Trains one of three models on the moving-object world.

    "lejepa": latent world model, predicts the next-frame embedding from z_t and a_t, plus SIGReg.
    "pixel": pixel world model, predicts the next frame pixels from z_t and a_t.
    "ae": pixel-reconstruction autoencoder with a narrow decoder bottleneck.
    """

    def __init__(self, level: float, device: str, config: WorldConfig | None = None) -> None:
        self.level = level
        self.device = device
        self.cfg = config or WorldConfig()

    def fit(self, kind: str) -> WorldModel:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        gen = torch.Generator().manual_seed(cfg.seed)
        enc = ConvEncoder(cfg.dim).to(self.device)
        head: nn.Module
        if kind == "ae":
            head = PixelDecoder(cfg.dim, cfg.bottleneck)
        elif kind == "lejepa":
            head = LatentPredictor(cfg.dim, 4)
        else:
            head = PixelPredictor(cfg.dim, 4)
        head = head.to(self.device)
        opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=cfg.lr)
        sig = SIGReg(cfg.n_slices)
        for _ in range(cfg.steps):
            pos = sample_positions(cfg.batch, gen)
            act = sample_actions(cfg.batch, gen)
            x1 = render_world(pos, gen, self.level).to(self.device)
            x2 = render_world(apply_action(pos, act), gen, self.level).to(self.device)
            a = action_condition(act).to(self.device)
            z1 = enc(x1)
            if kind == "ae":
                loss = F.mse_loss(head(z1), x1.flatten(1)) + F.mse_loss(
                    head(enc(x2)), x2.flatten(1)
                )
            elif kind == "lejepa":
                z2 = enc(x2)
                loss = F.mse_loss(head(z1, a), z2) + cfg.lam * (sig(z1) + sig(z2)) / 2
            else:
                loss = F.mse_loss(head(z1, a), x2.flatten(1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        return WorldModel(kind, enc.eval(), head.eval())
