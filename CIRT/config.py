from pathlib import Path
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ABS_PATH = Path(__file__).resolve().parent.parent
DATA_DIR = '/home/ub/parth/CirT/data_download/training_data'

PRESSURE_LEVELS = [500, 850]
PARAMS = ['z', 'u', 'v']
ERA5_PRESSURE_LIST = ['geopotential', 'u_component_of_wind', 'v_component_of_wind']

SINGLE_LEVEL_PARAMS = [
    '2m_temperature',
    'total_precipitation_24hr',
]

YEARS = ['2019', '2020', '2021', '2022', '2023']

HEADLINE_VARS = ['z-500', 'u-850', 'v-850']
CLIMAX_VARS = ['z-500', 'z-850', 'u-500', 'u-850', 'v-500', 'v-850']

N_STEPS = 28