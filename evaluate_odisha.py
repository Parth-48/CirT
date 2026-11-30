import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import argparse
from pathlib import Path
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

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
    """Pure-NumPy periodic zonal Gaussian smoothing along the longitude axis."""
    radius = int(4 * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(radius, radius)], mode='wrap')
    return np.apply_along_axis(lambda m: np.convolve(m, kernel, mode='valid'), axis=-1, arr=padded)


def add_odisha_geography(ax, show_left_labels=True, show_bottom_labels=True):
    """Overlay coastline, state boundaries, and non-overlapping coastal Odisha landmarks."""
    ax.set_extent([81.0, 88.0, 16.5, 23.5], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', color='black', linewidth=1.3)
    states = cfeature.NaturalEarthFeature(
        category='cultural',
        name='admin_1_states_provinces_lines',
        scale='10m',
        facecolor='none'
    )
    ax.add_feature(states, edgecolor='black', linewidth=0.8, linestyle='--')
    ax.add_feature(cfeature.BORDERS, edgecolor='black', linewidth=1.1)

    # Custom label offsets (dlon, dlat) so Bhubaneswar and Paradip never overlap
    cities = {
        "Bhubaneswar": (85.82, 20.29, -1.55, +0.22),
        "Paradip":     (86.61, 20.32, +0.12, -0.25),
        "Gopalpur":    (84.90, 19.26, -1.15, +0.15),
        "Balasore":    (86.93, 21.49, -1.15, +0.15),
    }
    for name, (lon, lat, dlon, dlat) in cities.items():
        ax.plot(lon, lat, marker='o', color='red', markersize=4, transform=ccrs.PlateCarree())
        ax.text(lon + dlon, lat + dlat, name, fontsize=7.5, fontweight='bold',
                color='black', bbox=dict(boxstyle='round,pad=0.15', fc='white', alpha=0.78, lw=0),
                transform=ccrs.PlateCarree())

    gl = ax.gridlines(draw_labels=True, linestyle=':', alpha=0.4)
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = show_left_labels
    gl.bottom_labels = show_bottom_labels


def main(args):
    with open(args.config_filepath, 'r') as f:
        hp = yaml.safe_load(f)

    m = model.S2SBenchmarkModel(hp['model_args'], hp['data_args'])
    m.setup()

    ckpt_path = args.ckpt_path or find_best_checkpoint()
    print(f"Using best checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    if ckpt["state_dict"]["val_loss.weights"].shape != m.val_loss.weights.shape:
        ckpt["state_dict"]["val_loss.weights"] = m.val_loss.weights.clone()
        torch.save(ckpt, args.clean_ckpt_out)

    m.load_state_dict(ckpt["state_dict"], strict=True)
    m.eval().cuda()

    lon_slice = slice(324, 353)   # 81.0°E to 88.0°E
    india_slice = slice(240, 441) # 60.0°E to 110.0°E

    means = np.concatenate([
        m.test_dataset.mean_pressure_level_pred.squeeze(),
        m.test_dataset.mean_single_level_merge_pred.squeeze()
    ])
    sigmas = np.concatenate([
        m.test_dataset.sigma_pressure_level_pred.squeeze(),
        m.test_dataset.sigma_single_level_merge_pred.squeeze()
    ])

    all_preds, all_targets = [], []
    with torch.no_grad():
        for _, x, y in m.test_dataloader():
            preds_smooth = smooth_zonal(m(x.cuda()).cpu().numpy(), sigma=args.zonal_sigma)
            all_preds.append(preds_smooth)
            all_targets.append(y.numpy())

    preds_all = np.concatenate(all_preds, axis=0)
    targets_all = np.concatenate(all_targets, axis=0)

    y_phys = targets_all[:, 0] * sigmas[None, :, None, None] + means[None, :, None, None]
    p_phys = preds_all[:, 0] * sigmas[None, :, None, None] + means[None, :, None, None]

    n_samples = len(y_phys)
    jja_idx = [i for i in range(n_samples) if (150 <= (i % 365) <= 240)]  # Jun-Aug Monsoon
    ond_idx = [i for i in range(n_samples) if (273 <= (i % 365) <= 333)]  # Oct-Nov Cyclone Season
    djf_idx = [i for i in range(n_samples) if ((i % 365) <= 59 or (i % 365) >= 334)]  # Dec-Feb Winter

    y_jja, p_jja = y_phys[jja_idx].mean(axis=0), p_phys[jja_idx].mean(axis=0)
    y_ond, p_ond = y_phys[ond_idx].mean(axis=0), p_phys[ond_idx].mean(axis=0)
    y_djf, p_djf = y_phys[djf_idx].mean(axis=0), p_phys[djf_idx].mean(axis=0)

    lats = np.linspace(23.5, 16.5, 29)
    lons_odisha = np.linspace(81.0, 88.0, 29)
    lons_india = np.linspace(60.0, 110.0, 201)

    # --- FIGURE 1: Clean Seasonal 850hPa Wind + Zonal Wave ---
    fig = plt.figure(figsize=(16.5, 11.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 1.15, 0.95])

    seasons = [
        ("SW Monsoon (JJA) 850hPa Wind", y_jja, p_jja, 0),
        ("Winter (DJF) 850hPa Wind", y_djf, p_djf, 1),
    ]

    for season_label, y_s, p_s, row in seasons:
        u_t, v_t = y_s[3, :, lon_slice], y_s[5, :, lon_slice]
        u_p, v_p = p_s[3, :, lon_slice], p_s[5, :, lon_slice]
        w_t, w_p = np.hypot(u_t, v_t), np.hypot(u_p, v_p)
        bias = w_p - w_t

        vmin, vmax = min(w_t.min(), w_p.min()), max(w_t.max(), w_p.max())
        levels = np.linspace(vmin, vmax, 15)
        bmax = max(np.abs(bias).max(), 0.5)

        row_specs = [
            (w_t, u_t, v_t, f"ERA5 Truth: {season_label} (m/s)", "viridis", levels),
            (w_p, u_p, v_p, f"CirT Forecast: {season_label} (m/s)", "viridis", levels),
            (bias, None, None, "Wind Speed Bias (Pred - Truth, m/s)", "RdBu_r", np.linspace(-bmax, bmax, 15)),
        ]
        for col, (field, u_v, v_v, title, cmap, lvls) in enumerate(row_specs):
            ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())
            cf = ax.contourf(lons_odisha, lats, field, levels=lvls, cmap=cmap, extend='both', transform=ccrs.PlateCarree())
            if u_v is not None:
                ax.quiver(lons_odisha[::3], lats[::3], u_v[::3, ::3], v_v[::3, ::3],
                          color='white', scale=75, transform=ccrs.PlateCarree())
            add_odisha_geography(ax, show_left_labels=(col == 0), show_bottom_labels=(row == 1))
            ax.set_title(title, fontsize=10, fontweight='bold')
            plt.colorbar(cf, ax=ax, shrink=0.82)

    ax_wave = fig.add_subplot(gs[2, :])
    z850_t_prof = y_jja[1, :, india_slice].mean(axis=0) / 9.80665
    z850_p_prof = p_jja[1, :, india_slice].mean(axis=0) / 9.80665

    ax_wave.plot(lons_india, z850_t_prof, label="ERA5 Truth (JJA Mean 850 hPa Height)", color="black", linewidth=2.2)
    ax_wave.plot(lons_india, z850_p_prof, label="CirT Forecast (Smoothed Zonal Wave)", color="tab:blue", linestyle="--", linewidth=2.2)
    ax_wave.axvspan(81.0, 88.0, color="orange", alpha=0.2, label="Odisha Coast & NW Bay of Bengal (81°E–88°E)")
    ax_wave.set_title("Monsoon Zonal Wave Reconstruction Across Indian Sector (16.5°N–23.5°N Mean)", fontweight='bold')
    ax_wave.set_xlabel("Longitude (°E)")
    ax_wave.set_ylabel("850 hPa Geopotential Height (m)")
    ax_wave.grid(True, linestyle='--', alpha=0.5)
    ax_wave.legend(loc="best")

    plt.savefig(args.plot_out, dpi=150)
    print(f"Saved clean geographic wind & wave figure to: {args.plot_out}")

    # --- FIGURE 2: Multi-Variable Synoptic Dashboard (JJA Monsoon) ---
    fig2, axes2 = plt.subplots(4, 3, figsize=(16, 17), constrained_layout=True,
                               subplot_kw={'projection': ccrs.PlateCarree()})

    var_rows = [
        ("24h Rainfall (mm/day)", y_jja[7, :, lon_slice] * 1000.0, p_jja[7, :, lon_slice] * 1000.0, "YlGnBu", None, None),
        ("2m Temperature (°C)", y_jja[6, :, lon_slice] - 273.15, p_jja[6, :, lon_slice] - 273.15, "RdYlBu_r", None, None),
        ("850hPa Height (m) & Wind", y_jja[1, :, lon_slice] / 9.80665, p_jja[1, :, lon_slice] / 9.80665, "coolwarm",
         (y_jja[3, :, lon_slice], y_jja[5, :, lon_slice]), (p_jja[3, :, lon_slice], p_jja[5, :, lon_slice])),
        ("500hPa Steering Height (m) & Wind", y_jja[0, :, lon_slice] / 9.80665, p_jja[0, :, lon_slice] / 9.80665, "plasma",
         (y_jja[2, :, lon_slice], y_jja[4, :, lon_slice]), (p_jja[2, :, lon_slice], p_jja[4, :, lon_slice])),
    ]

    for row, (label, f_true, f_pred, cmap, vec_t, vec_p) in enumerate(var_rows):
        bias = f_pred - f_true
        vmin, vmax = min(f_true.min(), f_pred.min()), max(f_true.max(), f_pred.max())
        lvls = np.linspace(vmin, vmax, 15)
        bmax = max(np.abs(bias).max(), 0.1)

        cols = [
            (f_true, vec_t, f"ERA5 Truth: {label}", cmap, lvls),
            (f_pred, vec_p, f"CirT Forecast: {label}", cmap, lvls),
            (bias, None, f"Bias: {label}", "RdBu_r", np.linspace(-bmax, bmax, 15)),
        ]
        for col, (field, vec, title, cm, lvs) in enumerate(cols):
            ax = axes2[row, col]
            cf = ax.contourf(lons_odisha, lats, field, levels=lvs, cmap=cm, extend='both', transform=ccrs.PlateCarree())
            if vec is not None:
                ax.quiver(lons_odisha[::3], lats[::3], vec[0][::3, ::3], vec[1][::3, ::3],
                          color='black', scale=85, transform=ccrs.PlateCarree())
            add_odisha_geography(ax, show_left_labels=(col == 0), show_bottom_labels=(row == 3))
            ax.set_title(title, fontsize=9.5, fontweight='bold')
            plt.colorbar(cf, ax=ax, shrink=0.8)

    plt.savefig("odisha_weather_vars.png", dpi=150)
    print("Saved 4-variable synoptic Odisha weather dashboard to: odisha_weather_vars.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize CirT Odisha maps and multi-variable weather patterns.")
    parser.add_argument('--config_filepath', default='CIRT/configs/CirT.yaml')
    parser.add_argument('--ckpt_path', default=None)
    parser.add_argument('--clean_ckpt_out', default='cirt_odisha_s2s_clean.ckpt')
    parser.add_argument('--plot_out', default='odisha_s2s_eval.png')
    parser.add_argument('--zonal_sigma', type=float, default=2.0)
    args = parser.parse_args()
    main(args)