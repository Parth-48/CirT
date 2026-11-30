import os
import re
import argparse
import logging
import warnings
from pathlib import Path
import numpy as np
import xarray as xr
from tqdm import tqdm
import config

logging.basicConfig(level=logging.INFO)
warnings.filterwarnings("ignore")

def main(args):
    if args.dataset_name == 'pressure_level_0.25':
        data_dir = Path(config.PRESSURE_LEVEL_DIR)
        PARAMS = config.ERA5_PRESSURE_LEVEL
    elif args.dataset_name == 'single_level_0.25':
        data_dir = Path(config.SINGLE_LEVEL_DIR)
        PARAMS = config.ERA5_SINGLE_LEVEL
    else:
        raise ValueError(f"Unknown dataset_name: {args.dataset_name}")

    output_dir = Path(config.CLIMATOLOGY_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Computing climatology stats for {args.dataset_name} at 0.25°...")

    output_file = output_dir / f'climatology_{args.dataset_name}.zarr'

    dataset_files = sorted(list(data_dir.glob('*.zarr')))

    if len(dataset_files) == 0:
        raise FileNotFoundError(f"No Zarr files found in directory: {data_dir}. Run step1/step2 first!")

    climatology_mean = []
    climatology_sigma = []

    for param in PARAMS:
        all_vars = []
        for dataset_file in tqdm(dataset_files, desc=f"Processing {param}"):
            ds = xr.open_dataset(dataset_file, engine='zarr')

            # Skip empty trailing Zarr files (e.g., post-2023-01-10 where time=0)
            if 'time' in ds.sizes and ds.sizes['time'] == 0:
                continue

            # Ensure a time dimension exists even if squeezed during step1 download
            if 'time' not in ds.dims:
                ds = ds.expand_dims('time')

            ds = ds[[param]]
            arr = ds.to_array().values  # Shape: (1, time, [level,] lat, lon)

            if arr.size == 0:
                continue

            # Move time axis first and flatten channel/level dimensions: (time, channels, lat, lon)
            arr = np.moveaxis(arr, 1, 0)
            arr = arr.reshape(arr.shape[0], -1, arr.shape[-2], arr.shape[-1])
            all_vars.append(arr)

        if len(all_vars) == 0:
            raise ValueError(f"No valid non-empty arrays found for parameter {param} in {data_dir}")

        # Concatenate along time axis safely
        all_vars = np.concatenate(all_vars, axis=0)  # Shape: (total_valid_days, channels, lat, lon)

        # Spatial and temporal aggregation
        climatology_mean.extend(np.nanmean(all_vars, axis=(0, 2, 3)))
        climatology_sigma.extend(np.nanstd(all_vars, axis=(0, 2, 3)))

    if args.dataset_name == 'single_level_0.25':
        param_string = PARAMS
    elif args.dataset_name == 'pressure_level_0.25':
        param_string = [f"{param}-{level}" for param in config.ERA5_PRESSURE_LEVEL for level in config.PRESSURE_LEVELS]

    climatology_mean = np.array(climatology_mean)
    climatology_sigma = np.array(climatology_sigma)

    ds_clim = xr.Dataset(
        {
            'mean': (('param',), climatology_mean),
            'sigma': (('param',), climatology_sigma),
        },
        coords={
            'param': param_string,
        }
    )

    ds_clim.to_zarr(output_file, mode='w')
    print(f"Successfully computed and saved climatology stats to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute climatology statistics for CirT dataset.")
    parser.add_argument(
        '--dataset_name',
        default='pressure_level_0.25',
        choices=['single_level_0.25', 'pressure_level_0.25'],
        help="Target dataset to process."
    )

    args = parser.parse_args()
    main(args)