"""Regime 2: Label scarcity (1%-100%) and DisEnergyNet plug-in synergy benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.make_figures import plot_curves
from analysis.metrics import compute_segmentation_metrics
from baselines.deep import build_dl_segmentation_model, train_segmentation_baseline
from disenergy.hybrid import DisEnergyNet
from disenergy.utils import resolve_device, set_seed


def run_scarcity_suite(
    split_json: Path,
    out_dir: Path,
    fractions: tuple[float, ...] = (0.05, 0.10, 0.25, 1.00),
    epochs: int = 25,
    batch_size: int = 16,
    device: str = "auto",
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    include_pretrained_unetpp: bool = True,
    max_train_samples: int | None = None,
) -> pd.DataFrame:
    """Compare regularized/augmented DL baselines and DisEnergyNet across label fractions and seeds."""
    dev = resolve_device(device)
    manifest = json.loads(split_json.read_text())
    id_to_rec = {r["sample_id"]: r for r in manifest["records"]}
    fold0 = manifest["folds"][0]

    train_ids = fold0["train_ids"] + fold0["val_ids"]
    if max_train_samples is not None and len(train_ids) > max_train_samples:
        train_ids = train_ids[:max_train_samples]
    test_ids = fold0["test_ids"]

    x_tr_all = np.stack([np.load(id_to_rec[i]["image_path"]) for i in train_ids], axis=0)
    y_tr_all = np.stack([np.load(id_to_rec[i]["mask_path"]).astype(np.float32) for i in train_ids], axis=0)
    x_te = np.stack([np.load(id_to_rec[i]["image_path"]) for i in test_ids], axis=0)
    y_te = np.stack([np.load(id_to_rec[i]["mask_path"]).astype(bool) for i in test_ids], axis=0)

    in_ch = x_tr_all.shape[-1] if x_tr_all.ndim == 4 else 1
    x_te_t = torch.from_numpy(x_te.transpose(0, 3, 1, 2) if x_te.ndim == 4 else x_te[:, None]).to(dev)

    rows = []
    model_order = ["UNet", "Attention_UNet", "UNet++"]
    if include_pretrained_unetpp:
        model_order.append("UNet++_Pretrained")
    model_order.extend(["SegFormer_B0", "DisEnergyNet"])

    for seed in seeds:
        set_seed(seed)
        rng = np.random.default_rng(seed)
        for frac in fractions:
            k = max(2, int(np.ceil(frac * len(x_tr_all))))
            idx = rng.choice(len(x_tr_all), size=k, replace=False)

            candidates: dict[str, torch.nn.Module] = {
                "UNet": build_dl_segmentation_model("unet", in_channels=in_ch),
                "Attention_UNet": build_dl_segmentation_model("attention_unet", in_channels=in_ch),
                "UNet++": build_dl_segmentation_model("unet++", in_channels=in_ch),
                "SegFormer_B0": build_dl_segmentation_model("segformer", in_channels=in_ch),
                "DisEnergyNet": DisEnergyNet(in_channels=in_ch, base_ch=32),
            }
            if include_pretrained_unetpp:
                candidates["UNet++_Pretrained"] = build_dl_segmentation_model(
                    "unet++_pretrained", in_channels=in_ch
                )

            for mname, model in candidates.items():
                eff_bs = min(batch_size if dev.type == "cuda" else min(4, batch_size), k)
                trained = train_segmentation_baseline(
                    model,
                    x_tr_all[idx],
                    y_tr_all[idx],
                    epochs=epochs,
                    batch_size=eff_bs,
                    grad_accum=1 if eff_bs >= 8 else 2,
                    device=str(dev),
                    seed=seed,
                    augment=True,
                )
                with torch.no_grad():
                    probs_list = []
                    for start in range(0, len(x_te_t), 8):
                        batch = x_te_t[start : start + 8]
                        probs_list.append(torch.sigmoid(trained(batch)).squeeze(1).cpu().numpy())
                    probs = np.concatenate(probs_list, axis=0)
                for j, sid in enumerate(test_ids):
                    pred = probs[j] >= 0.5
                    m = compute_segmentation_metrics(pred, y_te[j])
                    rows.append({"seed": seed, "sample_id": sid, "fraction": frac, "method": mname, **m})
                print(f"[seed={seed} frac={frac:.2f}] {mname} done", flush=True)

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "regime2_scarcity.csv", index=False)
    # Seed-level summary (mean +/- std across random seeds)
    seed_means = df.groupby(["fraction", "method", "seed"], as_index=False)[["dsc", "iou", "boundary_f1"]].mean()
    summary = seed_means.groupby(["fraction", "method"])[["dsc", "iou", "boundary_f1"]].agg(["mean", "std"])
    summary.to_csv(out_dir / "regime2_scarcity_seed_summary.csv")

    series = {}
    for mname in ["DisEnergyNet", *[m for m in model_order if m != "DisEnergyNet"]]:
        sub = seed_means[seed_means["method"] == mname].groupby("fraction")["dsc"]
        means = [float(sub.mean().loc[f]) for f in fractions]
        stds = [float(sub.std().fillna(0.0).loc[f]) for f in fractions]
        series[mname] = (means, stds)

    plot_curves(
        [f * 100.0 for f in fractions],
        series,
        xlabel="Labeled Training Data (%)",
        ylabel="Test Dice Similarity Coefficient (DSC)",
        title="Label-Scarcity Learning Curves (5-Seed Mean +/- Std)",
        out_path=out_dir / "fig_scarcity_curves.png",
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Regime 2 label-scarcity and DisEnergyNet suite.")
    parser.add_argument("--split-json", type=Path, default=Path("data/splits/synthetic.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/scarcity"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--fractions", type=str, default="0.05,0.10,0.25,1.00")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    fractions = tuple(float(f.strip()) for f in args.fractions.split(",") if f.strip())
    df = run_scarcity_suite(
        args.split_json,
        args.out_dir,
        fractions=fractions,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        seeds=seeds,
        include_pretrained_unetpp=not args.no_pretrained,
        max_train_samples=args.max_train_samples,
    )
    seed_means = df.groupby(["fraction", "method", "seed"], as_index=False)["dsc"].mean()
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print("=== 5-Seed Mean DSC ===")
        print(seed_means.groupby(["fraction", "method"])["dsc"].mean().unstack("method").round(4))
        print("=== 5-Seed Std DSC ===")
        print(seed_means.groupby(["fraction", "method"])["dsc"].std().unstack("method").round(4))


if __name__ == "__main__":
    main()
