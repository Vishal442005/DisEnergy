"""Lightweight deep-learning baselines (4 GB VRAM / FP16 AMP safe)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from disenergy.hybrid import ConvBlock, LightweightUNet


class AttentionGate(nn.Module):
    """Additive attention gate for Attention U-Net."""

    def __init__(self, g_ch: int, x_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(g_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.wx = nn.Sequential(nn.Conv2d(x_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1, bias=True), nn.Sigmoid())

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True))
        return x * alpha


class AttentionUNet(nn.Module):
    """Lightweight Attention U-Net baseline."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1, base_ch: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.bottleneck = ConvBlock(base_ch * 4, base_ch * 8)

        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.att3 = AttentionGate(base_ch * 4, base_ch * 4, base_ch * 2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.att2 = AttentionGate(base_ch * 2, base_ch * 2, base_ch)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.att1 = AttentionGate(base_ch, base_ch, max(8, base_ch // 2))
        self.dec1 = ConvBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        g3 = self.up3(b)
        d3 = self.dec3(torch.cat([g3, self.att3(g3, e3)], dim=1))
        g2 = self.up2(d3)
        d2 = self.dec2(torch.cat([g2, self.att2(g2, e2)], dim=1))
        g1 = self.up1(d2)
        d1 = self.dec1(torch.cat([g1, self.att1(g1, e1)], dim=1))
        return self.head(d1)


class UNetPlusPlus(nn.Module):
    """3-level nested UNet++ baseline safe for 4 GB VRAM."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1, base_ch: int = 24) -> None:
        super().__init__()
        nb = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8]
        self.x0_0 = ConvBlock(in_channels, nb[0])
        self.x1_0 = ConvBlock(nb[0], nb[1])
        self.x2_0 = ConvBlock(nb[1], nb[2])
        self.x3_0 = ConvBlock(nb[2], nb[3])

        self.x0_1 = ConvBlock(nb[0] + nb[1], nb[0])
        self.x1_1 = ConvBlock(nb[1] + nb[2], nb[1])
        self.x2_1 = ConvBlock(nb[2] + nb[3], nb[2])

        self.x0_2 = ConvBlock(nb[0] * 2 + nb[1], nb[0])
        self.x1_2 = ConvBlock(nb[1] * 2 + nb[2], nb[1])

        self.x0_3 = ConvBlock(nb[0] * 3 + nb[1], nb[0])
        self.head = nn.Conv2d(nb[0], num_classes, 1)

    @staticmethod
    def _up(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(t, size=ref.shape[2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0_0 = self.x0_0(x)
        x1_0 = self.x1_0(F.max_pool2d(x0_0, 2))
        x0_1 = self.x0_1(torch.cat([x0_0, self._up(x1_0, x0_0)], dim=1))

        x2_0 = self.x2_0(F.max_pool2d(x1_0, 2))
        x1_1 = self.x1_1(torch.cat([x1_0, self._up(x2_0, x1_0)], dim=1))
        x0_2 = self.x0_2(torch.cat([x0_0, x0_1, self._up(x1_1, x0_0)], dim=1))

        x3_0 = self.x3_0(F.max_pool2d(x2_0, 2))
        x2_1 = self.x2_1(torch.cat([x2_0, self._up(x3_0, x2_0)], dim=1))
        x1_2 = self.x1_2(torch.cat([x1_0, x1_1, self._up(x2_1, x1_0)], dim=1))
        x0_3 = self.x0_3(torch.cat([x0_0, x0_1, x0_2, self._up(x1_2, x0_0)], dim=1))
        return self.head(x0_3)


class PatchAttentionBlock(nn.Module):
    """Lightweight factorized self-attention block for SegFormer-style encoder."""

    def __init__(self, dim: int, num_heads: int = 4, sr_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio) if sr_ratio > 1 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q = self.norm1(x.flatten(2).transpose(1, 2))
        kv_spatial = self.sr(x)
        kv = self.norm1(kv_spatial.flatten(2).transpose(1, 2))
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        tokens = x.flatten(2).transpose(1, 2) + attn_out
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class LightweightSegFormer(nn.Module):
    """SegFormer-B0-style hierarchical transformer segmentation baseline."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1, dims: tuple[int, int, int] = (32, 64, 128)) -> None:
        super().__init__()
        d1, d2, d3 = dims
        self.stem1 = nn.Sequential(nn.Conv2d(in_channels, d1, 7, stride=4, padding=3), nn.BatchNorm2d(d1), nn.GELU())
        self.blk1 = PatchAttentionBlock(d1, num_heads=2, sr_ratio=4)

        self.stem2 = nn.Sequential(nn.Conv2d(d1, d2, 3, stride=2, padding=1), nn.BatchNorm2d(d2), nn.GELU())
        self.blk2 = PatchAttentionBlock(d2, num_heads=4, sr_ratio=2)

        self.stem3 = nn.Sequential(nn.Conv2d(d2, d3, 3, stride=2, padding=1), nn.BatchNorm2d(d3), nn.GELU())
        self.blk3 = PatchAttentionBlock(d3, num_heads=4, sr_ratio=1)

        self.proj = nn.ModuleList([nn.Conv2d(d, d1, 1) for d in dims])
        self.fuse = nn.Sequential(nn.Conv2d(d1 * 3, d1, 1), nn.BatchNorm2d(d1), nn.GELU(), nn.Conv2d(d1, num_classes, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.blk1(self.stem1(x))
        f2 = self.blk2(self.stem2(f1))
        f3 = self.blk3(self.stem3(f2))

        target_sz = f1.shape[2:]
        p1 = self.proj[0](f1)
        p2 = F.interpolate(self.proj[1](f2), size=target_sz, mode="bilinear", align_corners=False)
        p3 = F.interpolate(self.proj[2](f3), size=target_sz, mode="bilinear", align_corners=False)
        out = self.fuse(torch.cat([p1, p2, p3], dim=1))
        return F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)


class PretrainedUNetPlusPlus(nn.Module):
    """UNet++ with optional ImageNet-pretrained ResNet-18 encoder (falls back cleanly if offline)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1, pretrained: bool = True) -> None:
        super().__init__()
        self.stem_adapt = nn.Conv2d(in_channels, 3, kernel_size=1) if in_channels != 3 else nn.Identity()
        encoder = None
        if pretrained:
            from urllib.error import URLError

            try:
                from torchvision.models import ResNet18_Weights, resnet18

                encoder = resnet18(weights=ResNet18_Weights.DEFAULT)
            except (OSError, RuntimeError, ValueError, URLError):
                encoder = None
        if encoder is None:
            from torchvision.models import resnet18

            encoder = resnet18(weights=None)

        self.conv1 = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)  # /2, 64
        self.pool = encoder.maxpool  # /4
        self.layer1 = encoder.layer1  # /4, 64
        self.layer2 = encoder.layer2  # /8, 128
        self.layer3 = encoder.layer3  # /16, 256

        # Nested dense skip decoder nodes over (64, 64, 128, 256) features
        self.x0_1 = ConvBlock(64 + 64, 48)
        self.x1_1 = ConvBlock(64 + 128, 64)
        self.x2_1 = ConvBlock(128 + 256, 96)
        self.x0_2 = ConvBlock(64 + 48 + 64, 48)
        self.x1_2 = ConvBlock(64 + 64 + 96, 64)
        self.x0_3 = ConvBlock(64 + 48 * 2 + 64, 48)
        self.head = nn.Sequential(ConvBlock(48, 32), nn.Conv2d(32, num_classes, kernel_size=1))

    @staticmethod
    def _up(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(t, size=ref.shape[2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.stem_adapt(x)
        x0_0 = self.conv1(x_in)
        x1_0 = self.layer1(self.pool(x0_0))
        x0_1 = self.x0_1(torch.cat([x0_0, self._up(x1_0, x0_0)], dim=1))

        x2_0 = self.layer2(x1_0)
        x1_1 = self.x1_1(torch.cat([x1_0, self._up(x2_0, x1_0)], dim=1))
        x0_2 = self.x0_2(torch.cat([x0_0, x0_1, self._up(x1_1, x0_0)], dim=1))

        x3_0 = self.layer3(x2_0)
        x2_1 = self.x2_1(torch.cat([x2_0, self._up(x3_0, x2_0)], dim=1))
        x1_2 = self.x1_2(torch.cat([x1_0, x1_1, self._up(x2_1, x1_0)], dim=1))
        x0_3 = self.x0_3(torch.cat([x0_0, x0_1, x0_2, self._up(x1_2, x0_0)], dim=1))
        return F.interpolate(self.head(x0_3), size=x.shape[2:], mode="bilinear", align_corners=False)


def build_dl_segmentation_model(name: str, in_channels: int = 3, num_classes: int = 1) -> nn.Module:
    """Factory for 4 GB VRAM-safe segmentation baselines."""
    key = name.lower()
    if key == "unet":
        return LightweightUNet(in_channels=in_channels, num_classes=num_classes, base_ch=32)
    if key in ("attention_unet", "attn_unet"):
        return AttentionUNet(in_channels=in_channels, num_classes=num_classes, base_ch=32)
    if key in ("unet++", "unetpp"):
        return UNetPlusPlus(in_channels=in_channels, num_classes=num_classes, base_ch=24)
    if key in ("unet++_pretrained", "unetpp_pretrained"):
        return PretrainedUNetPlusPlus(in_channels=in_channels, num_classes=num_classes, pretrained=True)
    if key in ("segformer", "segformer_b0"):
        return LightweightSegFormer(in_channels=in_channels, num_classes=num_classes)
    raise ValueError(f"Unknown DL baseline '{name}'.")


def dice_bce_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Balanced Dice + BCE loss for binary segmentation."""
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * inter + smooth) / (denom + smooth)).mean()
    return 0.4 * bce + 0.6 * dice


def _augment_batch(bx: torch.Tensor, by: torch.Tensor, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply label-preserving geometric flips/rotations and mild intensity jitter."""
    if rng.random() < 0.5:
        bx = torch.flip(bx, dims=(-1,))
        by = torch.flip(by, dims=(-1,))
    if rng.random() < 0.5:
        bx = torch.flip(bx, dims=(-2,))
        by = torch.flip(by, dims=(-2,))
    k = int(rng.integers(0, 4))
    if k > 0:
        bx = torch.rot90(bx, k=k, dims=(-2, -1))
        by = torch.rot90(by, k=k, dims=(-2, -1))
    if rng.random() < 0.5:
        gain = float(rng.uniform(0.9, 1.1))
        bias = float(rng.uniform(-0.05, 0.05))
        bx = (bx * gain + bias).clamp(0.0, 1.0)
    return bx, by


def train_segmentation_baseline(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 25,
    batch_size: int = 4,
    lr: float = 1e-3,
    grad_accum: int = 2,
    device: str = "auto",
    seed: int = 42,
    augment: bool = True,
    min_epoch_samples: int = 16,
) -> nn.Module:
    """Train a regularized, cosine-scheduled segmentation model with augmentation & best-loss checkpoint."""
    torch.manual_seed(seed)
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    use_amp = dev.type == "cuda"
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_x = torch.from_numpy(np.asarray(x_train, dtype=np.float32))
    if ds_x.ndim == 4 and ds_x.shape[-1] <= 8:
        ds_x = ds_x.permute(0, 3, 1, 2)
    ds_y = torch.from_numpy(np.asarray(y_train, dtype=np.float32))
    if ds_y.ndim == 3:
        ds_y = ds_y.unsqueeze(1)

    n = ds_x.shape[0]
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        # Prevent gradient starvation on tiny 5%-10% splits by repeating indices to at least min_epoch_samples
        repeats = max(1, int(np.ceil(min_epoch_samples / max(1, n))))
        perm = np.concatenate([rng.permutation(n) for _ in range(repeats)])
        opt.zero_grad()
        epoch_loss = 0.0
        n_steps = 0
        for step, start in enumerate(range(0, len(perm), batch_size)):
            idx = perm[start : start + batch_size]
            bx = ds_x[idx].to(dev)
            by = ds_y[idx].to(dev)
            if augment:
                bx, by = _augment_batch(bx, by, rng)
            with torch.amp.autocast("cuda", enabled=use_amp):
                raw_loss = dice_bce_loss(model(bx), by)
                loss = raw_loss / float(grad_accum)
            epoch_loss += float(raw_loss.detach().item())
            n_steps += 1
            scaler.scale(loss).backward()
            if ((step + 1) % grad_accum == 0) or (start + batch_size >= len(perm)):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
        scheduler.step()
        avg_loss = epoch_loss / max(1, n_steps)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model
