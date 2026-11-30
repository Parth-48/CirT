import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import argparse
from pathlib import Path
import yaml
import torch
import numpy as np
import pandas as pd

from CIRT.models import model


def find_best_checkpoint():
    ckpts = list(Path('S2S').rglob('*.ckpt')) + list(Path('lightning_logs').rglob('*.ckpt'))
    if not ckpts:
        raise FileNotFoundError("No .ckpt file found in S2S/ or lightning_logs/")

    best_ckpt, best_val = None, float('inf')
    for p in sorted(ckpts, key=lambda x: x.stat().st_mtime):
        try:
            data = torch.load(p, map_location="cpu")
            for cb in data.get("callbacks", {}).values():
                if isinstance(cb, dict) and cb.get("best_model_score") is not None:
                    val_score = float(cb["best_model_score"])
                    if val_score < best_val:
                        best_val = val_score
                        best_ckpt = str(p)
                    break
        except Exception:
            pass

    return best_ckpt or str(max(ckpts, key=lambda p: p.stat().st_mtime))


def smooth_zonal(arr, sigma=2.0):
    if sigma <= 0:
        return arr
    radius = int(4 * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(radius, radius)], mode='wrap')
    return np.apply_along_axis(lambda m: np.convolve(m, kernel, mode='valid'), axis=-1, arr=padded)


def main(args):
    with open(args.config_filepath, 'r') as f:
        hp = yaml.safe_load(f)

    m = model.S2SBenchmarkModel(hp['model_args'], hp['data_args'])
    m.setup()

    ckpt_path = args.ckpt_path or find_best_checkpoint()
    print(f"Evaluating checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    if ckpt["state_dict"]["val_loss.weights"].shape != m.val_loss.weights.shape:
        ckpt["state_dict"]["val_loss.weights"] = m.val_loss.weights.clone()

    m.load_state_dict(ckpt["state_dict"], strict=True)
    m.eval().cuda()

    sigmas = np.concatenate([
        m.test_dataset.sigma_pressure_level_pred.squeeze(),
        m.test_dataset.sigma_single_level_merge_pred.squeeze()
    ])

    all_preds, all_targets = [], []
    with torch.no_grad():
        for _, x, y in m.test_dataloader():
            preds_raw = m(x.cuda()).cpu().numpy()
            preds_smooth = smooth_zonal(preds_raw, sigma=args.zonal_sigma)
            all_preds.append(preds_smooth)
            all_targets.append(y.numpy())

    preds_all = np.concatenate(all_preds, axis=0)     # (N, 2, 8, 29, 1440)
    targets_all = np.concatenate(all_targets, axis=0) # (N, 2, 8, 29, 1440)

    # Slice to Odisha Region: 81.0°E to 88.0°E (indices 324:353), 16.5°N to 23.5°N
    odisha_lon_slice = slice(324, 353)
    p_od = preds_all[..., odisha_lon_slice]
    y_od = targets_all[..., odisha_lon_slice]

    # Latitude weights for 23.5°N to 16.5°N
    lats_rad = np.deg2rad(np.linspace(23.5, 16.5, 29))
    lat_w = np.cos(lats_rad) / np.cos(lats_rad).mean()
    w = lat_w[None, None, :, None]

    horizons = [("Weeks 3-4", 0), ("Weeks 5-6", 1)]
    var_specs = [
        ("z500", "m^2/s^2", 1.0),
        ("z850", "m^2/s^2", 1.0),
        ("u500", "m/s",     1.0),
        ("u850", "m/s",     1.0),
        ("v500", "m/s",     1.0),
        ("v850", "m/s",     1.0),
        ("t2m",  "K",       1.0),
        ("tp24", "mm/day",  1000.0),
    ]

    rows = []
    for horizon_name, h_idx in horizons:
        y_h = y_od[:, h_idx]
        p_h = p_od[:, h_idx]

        # Latitude-weighted Physical RMSE & Normalized RMSE (relative to target std)
        mse = np.nanmean(w * (p_h - y_h) ** 2, axis=(0, 2, 3))
        target_std = np.sqrt(np.nanmean(w * (y_h ** 2), axis=(0, 2, 3)))
        norm_rmse = np.sqrt(mse) / (target_std + 1e-8)
        phys_rmse = np.sqrt(mse) * sigmas

        # Latitude-weighted Anomaly Correlation Coefficient (ACC)
        num = np.nansum(w * p_h * y_h, axis=(0, 2, 3))
        den = np.sqrt(
            np.nansum(w * (p_h ** 2), axis=(0, 2, 3)) *
            np.nansum(w * (y_h ** 2), axis=(0, 2, 3))
        )
        acc = num / (den + 1e-8)

        for v_idx, (v_name, unit, scale) in enumerate(var_specs):
            rows.append({
                "Horizon": horizon_name,
                "Variable": v_name,
                "Unit": unit,
                "CirT_Norm_RMSE": norm_rmse[v_idx],
                "CirT_Odisha_RMSE": phys_rmse[v_idx] * scale,
                "CirT_Odisha_ACC": acc[v_idx],
            })

    df = pd.DataFrame(rows)
    df.to_csv(args.csv_out, index=False, float_format="%.4f")

    print("\n=== CirT Odisha Region (81°E–88°E, 16.5°N–23.5°N) Metrics ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved to: {args.csv_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate RMSE and ACC for CirT Odisha Region.")
    parser.add_argument('--config_filepath', default='CIRT/configs/CirT.yaml')
    parser.add_argument('--ckpt_path', default=None)
    parser.add_argument('--zonal_sigma', type=float, default=2.0)
    parser.add_argument('--csv_out', default='cirt_odisha_metrics.csv')
    args = parser.parse_args()
    main(args)