"""3D Volumetric BraTS MRI benchmark: Zero-shot DisEnergy 3D, Rician/Affine stress, and 3D Hybrid scarcity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.segmentation import morphological_chan_vese
from torch import nn

from analysis.export_latex import format_benchmark_table
from analysis.metrics import compute_segmentation_metrics
from disenergy.core import DisEnergyConfig, DisEnergyOperator
from disenergy.topology import extract_box_free_mask, extract_cubical_persistence
from disenergy.utils import resolve_device, set_seed


class ConvBlock3D(nn.Module):
    """Lightweight 3D double convolution block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Lightweight3DUNet(nn.Module):
    """Memory-safe 3D U-Net for volumetric MRI ROI segmentation."""

    def __init__(self, in_channels: int = 4, num_classes: int = 1, base_ch: int = 16) -> None:
        super().__init__()
        self.enc1 = ConvBlock3D(in_channels, base_ch)
        self.enc2 = ConvBlock3D(base_ch, base_ch * 2)
        self.enc3 = ConvBlock3D(base_ch * 2, base_ch * 4)
        self.up2 = nn.ConvTranspose3d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose3d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(base_ch * 2, base_ch)
        self.head = nn.Conv3d(base_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool3d(e1, 2))
        b = self.enc3(F.max_pool3d(e2, 2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class DisEnergyNet3D(nn.Module):
    """3D volumetric U-Net augmented with multi-scale 3D DisEnergy manifold channels."""

    def __init__(self, in_channels: int = 4, num_classes: int = 1, base_ch: int = 16) -> None:
        super().__init__()
        cfg = DisEnergyConfig(block_sizes=(2, 4, 8), radius=1, beta=2.0)
        self.operator = DisEnergyOperator(cfg)
        n_extra = len(cfg.block_sizes) + 1
        self.backbone = Lightweight3DUNet(in_channels=in_channels + n_extra, num_classes=num_classes, base_ch=base_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self.operator(x, spatial_dims=3)
            priors = [out.scale_manifolds[s] for s in self.operator.cfg.block_sizes] + [out.fused_manifold]
        return self.backbone(torch.cat([x, *priors], dim=1))


def _inject_rician_3d(vol: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_std = float(np.sqrt(np.mean(vol * vol))) + 1e-6
    sigma = sig_std / (10.0 ** (snr_db / 20.0))
    n1 = rng.normal(0.0, sigma, size=vol.shape).astype(np.float32)
    n2 = rng.normal(0.0, sigma, size=vol.shape).astype(np.float32)
    return np.clip(np.sqrt((vol + n1) ** 2 + n2**2), 0.0, 1.0).astype(np.float32)


def _baseline_3d_otsu(vol: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    flair = vol[..., 0]
    vals = flair[brain_mask]
    if len(vals) < 16 or float(vals.max() - vals.min()) < 1e-6:
        return np.zeros_like(brain_mask, dtype=bool)
    thr = threshold_otsu(vals)
    return (flair >= thr) & brain_mask


def _baseline_3d_grad(vol: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    mag = np.sqrt(sum(ndi.sobel(vol[..., c]) ** 2 for c in range(vol.shape[-1])))
    mag = mag * brain_mask
    vals = mag[brain_mask]
    if len(vals) < 16 or float(vals.max() - vals.min()) < 1e-6:
        return np.zeros_like(brain_mask, dtype=bool)
    return (mag >= threshold_otsu(vals)) & brain_mask


def _baseline_3d_chan_vese(vol: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    flair = vol[..., 0]
    if float(flair.max() - flair.min()) < 1e-6:
        return np.zeros_like(brain_mask, dtype=bool)
    cv = morphological_chan_vese(flair, num_iter=15, init_level_set="checkerboard", smoothing=1).astype(bool)
    if cv.sum() > 0.5 * flair.size:
        cv = ~cv
    return cv & brain_mask


def _train_3d_seg(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int = 20,
    lr: float = 1e-3,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> nn.Module:
    torch.manual_seed(seed)
    dev = resolve_device(str(device))
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    tx = torch.from_numpy(x_tr.transpose(0, 4, 1, 2, 3))
    ty = torch.from_numpy(y_tr[:, None].astype(np.float32))
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(tx))
        for start in range(0, len(tx), 2):
            idx = perm[start : start + 2]
            bx = tx[idx].to(dev)
            by = ty[idx].to(dev)
            if rng.random() < 0.5:
                bx = torch.flip(bx, dims=(-1,))
                by = torch.flip(by, dims=(-1,))
            opt.zero_grad()
            # 3D dice+bce over (B, 1, D, H, W)
            logits = model(bx)
            bce = F.binary_cross_entropy_with_logits(logits, by)
            probs = torch.sigmoid(logits)
            inter = (probs * by).sum(dim=(1, 2, 3, 4))
            denom = probs.sum(dim=(1, 2, 3, 4)) + by.sum(dim=(1, 2, 3, 4))
            dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
            loss = 0.4 * bce + 0.6 * dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def run_brats_3d_suite(
    split_json: Path,
    out_dir: Path,
    device: str = "auto",
    epochs: int = 20,
    seeds: tuple[int, ...] = (42, 43, 44),
    max_volumes: int | None = 15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run zero-shot 3D DisEnergy (+ Rician/Affine stress & H2 TDA) and 3D DisEnergyNet scarcity."""
    dev = resolve_device(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(split_json.read_text())
    recs = manifest["records"]
    if max_volumes is not None and len(recs) > max_volumes:
        recs = recs[:max_volumes]
    id2r = {r["sample_id"]: r for r in manifest["records"]}

    op = DisEnergyOperator(DisEnergyConfig(block_sizes=(2, 4, 8), radius=1, beta=2.0)).to(dev)
    rng = np.random.default_rng(42)

    unsup_rows = []
    tda_rows = []
    conditions = [("clean", None, 1.0, 0.0), ("rician_10dB", 10.0, 1.0, 0.0), ("affine_shift", None, 0.6, 0.15)]

    for r in recs:
        vol = np.load(r["image_path"]).astype(np.float32)  # (D, H, W, 4)
        gt = np.load(r["mask_path"]).astype(bool)
        if not np.any(gt):
            continue
        brain = vol.sum(axis=-1) > 0.02

        for cname, snr_db, a, c in conditions:
            pert = vol.copy()
            if snr_db is not None:
                pert = _inject_rician_3d(pert, snr_db, rng)
            if a != 1.0 or c != 0.0:
                pert = np.clip(a * pert + c, 0.0, 1.0)

            out3d = op(pert, spatial_dims=3)
            fused3d = out3d.fused_manifold.squeeze().cpu().numpy() * brain
            fine3d = out3d.scale_manifolds[2].squeeze().cpu().numpy() * brain
            pred_de = extract_box_free_mask(fused3d, fine_manifold=fine3d, method="watershed_filled") & brain
            unsup_rows.append({"sample_id": r["sample_id"], "condition": cname, "method": "DisEnergy_3D", **compute_segmentation_metrics(pred_de, gt)})

            if cname == "clean":
                tda = extract_cubical_persistence(fused3d)
                tda_rows.append(
                    {
                        "sample_id": r["sample_id"],
                        "h0_count": len(tda.diagrams.get(0, [])),
                        "h1_count": len(tda.diagrams.get(1, [])),
                        "h2_count": len(tda.diagrams.get(2, [])),
                    }
                )

            for bname, fn in [
                ("3D_Otsu", _baseline_3d_otsu),
                ("3D_Gradient", _baseline_3d_grad),
                ("3D_Chan_Vese", _baseline_3d_chan_vese),
            ]:
                unsup_rows.append(
                    {
                        "sample_id": r["sample_id"],
                        "condition": cname,
                        "method": bname,
                        **compute_segmentation_metrics(fn(pert, brain), gt),
                    }
                )

    df_unsup = pd.DataFrame(unsup_rows)
    df_unsup.to_csv(out_dir / "brats3d_unsupervised_stress.csv", index=False)
    pd.DataFrame(tda_rows).to_csv(out_dir / "brats3d_tda_summary.csv", index=False)

    clean_df = df_unsup[df_unsup["condition"] == "clean"]
    tex = format_benchmark_table(
        clean_df,
        metric_cols=["dsc", "iou", "hd95", "boundary_f1", "specificity"],
        caption="3D Volumetric Zero-Shot BraTS Tumor Localization (Multi-Modal FLAIR/T1ce/T2/T1).",
        label="tab:brats3d",
    )
    (out_dir / "brats3d_table.tex").write_text(tex)

    # 3D Volumetric Scarcity (UNet_3D vs DisEnergyNet_3D)
    fold0 = manifest["folds"][0]
    tr_ids = fold0["train_ids"] + fold0["val_ids"]
    te_ids = fold0["test_ids"]
    x_tr_all = np.stack([np.load(id2r[i]["image_path"]) for i in tr_ids], axis=0)
    y_tr_all = np.stack([np.load(id2r[i]["mask_path"]).astype(np.float32) for i in tr_ids], axis=0)
    x_te = np.stack([np.load(id2r[i]["image_path"]) for i in te_ids], axis=0)
    y_te = np.stack([np.load(id2r[i]["mask_path"]).astype(bool) for i in te_ids], axis=0)
    x_te_t = torch.from_numpy(x_te.transpose(0, 4, 1, 2, 3)).to(dev)

    scarcity_rows = []
    for seed in seeds:
        set_seed(seed)
        srng = np.random.default_rng(seed)
        for frac in (0.25, 0.50, 1.00):
            k = max(2, int(np.ceil(frac * len(x_tr_all))))
            idx = srng.choice(len(x_tr_all), size=k, replace=False)
            for mname, mod in [
                ("UNet_3D", Lightweight3DUNet(in_channels=4, base_ch=16)),
                ("DisEnergyNet_3D", DisEnergyNet3D(in_channels=4, base_ch=16)),
            ]:
                trained = _train_3d_seg(mod, x_tr_all[idx], y_tr_all[idx], epochs=epochs, device=dev, seed=seed)
                with torch.no_grad():
                    preds = []
                    for s in range(0, len(x_te_t), 2):
                        preds.append(torch.sigmoid(trained(x_te_t[s : s + 2])).squeeze(1).cpu().numpy())
                    probs = np.concatenate(preds, axis=0)
                for j, sid in enumerate(te_ids):
                    scarcity_rows.append(
                        {
                            "seed": seed,
                            "sample_id": sid,
                            "fraction": frac,
                            "method": mname,
                            **compute_segmentation_metrics(probs[j] >= 0.5, y_te[j]),
                        }
                    )

    df_sc = pd.DataFrame(scarcity_rows)
    df_sc.to_csv(out_dir / "brats3d_hybrid_scarcity.csv", index=False)
    return df_unsup, df_sc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3D Volumetric BraTS Benchmark.")
    parser.add_argument("--split-json", type=Path, default=Path("data/splits/brats3d.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/brats3d"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-volumes", type=int, default=15)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    df_u, df_s = run_brats_3d_suite(
        args.split_json, args.out_dir, device=args.device, epochs=args.epochs, max_volumes=args.max_volumes
    )
    print("=== 3D BraTS Zero-Shot + Rician/Affine Stress (Mean DSC) ===")
    print(df_u.groupby(["condition", "method"])["dsc"].mean().unstack("method").round(4))
    print("=== 3D BraTS Hybrid Scarcity (3-Seed Mean DSC) ===")
    print(df_s.groupby(["fraction", "method"])["dsc"].mean().unstack("method").round(4))


if __name__ == "__main__":
    main()
