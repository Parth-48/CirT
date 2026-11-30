import re
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset
import xarray as xr
from CIRT import config


class S2SDataset(Dataset):
    """
    Dataset object to handle 0.25° regional ERA5 reanalysis for CirT.
    """

    def __init__(
        self,
        data_dir: str,
        years: List[int],
        n_step: int = 28,
        lead_time: int = 15,
        kernel_size: int = 4,
        single_vars: List[str] = [],
        pred_single_vars: List[str] = [],
        pred_pressure_vars: List[str] = [],
        is_normalized: bool = True,
    ) -> None:
        self.data_dir = [
            Path(data_dir) / 'pressure_level_0.25',
            Path(data_dir) / 'single_level_0.25',
        ]
        self.normalization_file = [
            Path(data_dir) / 'climatology_0.25' / 'climatology_pressure_level_0.25.zarr',
            Path(data_dir) / 'climatology_0.25' / 'climatology_single_level_0.25.zarr',
        ]

        self.years = [str(year) for year in years]
        self.n_step = n_step
        self.lead_time = lead_time
        self.single_vars = single_vars
        self.pred_single_vars = pred_single_vars
        self.pred_pressure_vars = pred_pressure_vars
        self.is_normalized = is_normalized

        pressure_level_files, single_level_merge_files = list(), list()
        for year in self.years:
            pattern = rf'.*{year}\d{{4}}\.zarr$'

            curr_files = [
                list(self.data_dir[0].glob(f'*{year}*.zarr')),
                list(self.data_dir[1].glob(f'*{year}*.zarr')),
            ]

            pressure_level_files.extend([f for f in curr_files[0] if re.match(pattern, str(f.name))])
            single_level_merge_files.extend([f for f in curr_files[1] if re.match(pattern, str(f.name))])

        pressure_level_files.sort()
        single_level_merge_files.sort()
        assert len(pressure_level_files) == len(single_level_merge_files), (
            f"Mismatch in file counts: {len(pressure_level_files)} pressure vs {len(single_level_merge_files)} single"
        )
        self.file_paths = [pressure_level_files, single_level_merge_files]

        # Retrieve climatology (mean and sigma) to normalize
        in_pressure_params = [f"{param}-{level}" for param in config.ERA5_PRESSURE_LIST for level in config.PRESSURE_LEVELS]
        pred_pressure_params = [f"{param}-{level}" for param in self.pred_pressure_vars for level in config.PRESSURE_LEVELS]

        clim_p = xr.open_dataset(self.normalization_file[0], engine='zarr')
        clim_s = xr.open_dataset(self.normalization_file[1], engine='zarr')

        self.mean_pressure_level = clim_p['mean'].sel(param=in_pressure_params).values[:, np.newaxis, np.newaxis]
        self.sigma_pressure_level = clim_p['sigma'].sel(param=in_pressure_params).values[:, np.newaxis, np.newaxis]

        self.mean_pressure_level_pred = clim_p['mean'].sel(param=pred_pressure_params).values[:, np.newaxis, np.newaxis]
        self.sigma_pressure_level_pred = clim_p['sigma'].sel(param=pred_pressure_params).values[:, np.newaxis, np.newaxis]

        if len(self.single_vars) > 0:
            self.mean_single_level_merge = clim_s['mean'].sel(param=self.single_vars).values[:, np.newaxis, np.newaxis]
            self.sigma_single_level_merge = clim_s['sigma'].sel(param=self.single_vars).values[:, np.newaxis, np.newaxis]
        if len(self.pred_single_vars) > 0:
            self.mean_single_level_merge_pred = clim_s['mean'].sel(param=self.pred_single_vars).values[:, np.newaxis, np.newaxis]
            self.sigma_single_level_merge_pred = clim_s['sigma'].sel(param=self.pred_single_vars).values[:, np.newaxis, np.newaxis]

    def __len__(self):
        return len(self.file_paths[0]) - self.n_step - self.lead_time

    def _load_single_level_arr(self, filepath, vars_list):
        ds = xr.open_dataset(filepath, engine='zarr')[vars_list]
        if 'time' in ds.dims:
            ds = ds.isel(time=0)
        return ds.to_array().values  # Shape: (C_single, lat, lon)

    def __getitem__(self, idx):
        pred_indices = [target_idx for target_idx in range(idx + self.lead_time, idx + self.lead_time + self.n_step)]

        pressure_level_data, single_level_merge_data = list(), list()
        pressure_level_data_pred, single_level_merge_data_pred = list(), list()

        pressure_level_data.append(
            xr.open_dataset(self.file_paths[0][idx], engine='zarr')[config.ERA5_PRESSURE_LIST].to_array().values
        )

        if len(self.single_vars) > 0:
            single_level_merge_data.append(self._load_single_level_arr(self.file_paths[1][idx], self.single_vars))

        for step_idx in pred_indices:
            pressure_level_data_pred.append(
                xr.open_dataset(self.file_paths[0][step_idx], engine='zarr')[self.pred_pressure_vars].to_array().values
            )
            if len(self.pred_single_vars) > 0:
                single_level_merge_data_pred.append(
                    self._load_single_level_arr(self.file_paths[1][step_idx], self.pred_single_vars)
                )

        # Reshape: (T, C, lat, lon)
        pressure_level_data = np.array(pressure_level_data)
        pressure_level_data = pressure_level_data.reshape(
            pressure_level_data.shape[0], -1, pressure_level_data.shape[-2], pressure_level_data.shape[-1]
        )

        pressure_level_data_pred = np.array(pressure_level_data_pred)
        pressure_level_data_pred = pressure_level_data_pred.reshape(
            pressure_level_data_pred.shape[0], -1, pressure_level_data_pred.shape[-2], pressure_level_data_pred.shape[-1]
        )

        single_level_merge_data = np.array(single_level_merge_data) if len(self.single_vars) > 0 else np.empty((0,))
        single_level_merge_data_pred = np.array(single_level_merge_data_pred) if len(self.pred_single_vars) > 0 else np.empty((0,))

        # Normalize
        if self.is_normalized:
            pressure_level_data = (pressure_level_data - self.mean_pressure_level[np.newaxis, :, :, :]) / self.sigma_pressure_level[np.newaxis, :, :, :]
            pressure_level_data_pred = (pressure_level_data_pred - self.mean_pressure_level_pred[np.newaxis, :, :, :]) / self.sigma_pressure_level_pred[np.newaxis, :, :, :]
            if len(self.single_vars) > 0:
                single_level_merge_data = (single_level_merge_data - self.mean_single_level_merge[np.newaxis, :, :, :]) / self.sigma_single_level_merge[np.newaxis, :, :, :]
            if len(self.pred_single_vars) > 0:
                single_level_merge_data_pred = (single_level_merge_data_pred - self.mean_single_level_merge_pred[np.newaxis, :, :, :]) / self.sigma_single_level_merge_pred[np.newaxis, :, :, :]

        input_data = [t for t in [torch.tensor(pressure_level_data), torch.tensor(single_level_merge_data)] if t.nelement() > 0]
        input_data = torch.cat(input_data, dim=1)

        output_data = [t for t in [torch.tensor(pressure_level_data_pred), torch.tensor(single_level_merge_data_pred)] if t.nelement() > 0]
        output_data = torch.cat(output_data, dim=1)

        # Parse timestamp safely from filename (e.g., era5_pressure_full_0.25deg_20200101.zarr)
        date_match = re.search(r'(\d{8})\.zarr$', self.file_paths[0][idx].name)
        timestamp = int(datetime.strptime(date_match.group(1), '%Y%m%d').timestamp()) if date_match else idx

        x = input_data[0].float()
        y = torch.stack(
            [torch.mean(output_data[0:14].float(), dim=0), torch.mean(output_data[14:28].float(), dim=0)],
            dim=0,
        )
        return timestamp, x, y