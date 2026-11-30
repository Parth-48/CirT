import os
import argparse
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime
import config

def main(args):
    print("Opening WeatherBench2 ERA5 Zarr dataset from GCS...")
    ds = xr.open_zarr('gs://weatherbench2/datasets/era5_daily/1959-2023_01_10-full_37-1h-0p25deg-chunk-1-s2s.zarr')

    output_dir = config.PRESSURE_LEVEL_DIR
    os.makedirs(output_dir, exist_ok=True)

    lat_min, lat_max = min(config.AREA[0], config.AREA[2]), max(config.AREA[0], config.AREA[2])

    start_year = int(config.YEARS[0])
    end_year = int(config.YEARS[-1])
    start_date = datetime(start_year, 1, 1)
    end_date = datetime(end_year, 12, 31)

    date_range = pd.date_range(start_date, end_date)

    print(f"Extracting 0.25° pressure level data from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}...")

    for single_date in date_range:
        date_str = single_date.strftime('%Y-%m-%d')
        yy, mm, dd = single_date.strftime('%Y'), single_date.strftime('%m'), single_date.strftime('%d')
        output_daily_file = os.path.join(output_dir, f"era5_pressure_full_0.25deg_{yy}{mm}{dd}.zarr")

        if os.path.exists(output_daily_file):
            print(f"Skipping {date_str}, already exists: {output_daily_file}")
            continue

        # Use time slice for accurate datetime indexing in WeatherBench2
        daily_data = ds[config.ERA5_PRESSURE_LEVEL].sel(
            time=slice(f"{date_str}T00:00:00", f"{date_str}T23:59:59"),
            latitude=slice(lat_max, lat_min),
            level=config.PRESSURE_LEVELS
        )

        daily_data = daily_data.fillna(0)
        daily_data.to_zarr(output_daily_file, mode='w')
        print(f"Saved: {output_daily_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process and save ERA5 0.25° pressure level data.')
    args = parser.parse_args()
    main(args)