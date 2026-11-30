import os

# --- Target Spatial & Temporal Resolution ---
GRID = [0.25, 0.25]  # 0.25° spatial resolution (~25 km)

# Bounding box [North, West, South, East]
# Preserves 0° to 360° longitudinal ring for CirT circular attention mechanics
AREA = [23.5, 0.0, 16.5, 360.0]

# Timeframe: 5 Years (2019–2023)
YEARS = [str(year) for year in range(2019, 2024)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS = [f"{d:02d}" for d in range(1, 32)]

# 4 Readings per Day (6-hourly interval)
TIMES = ['00:00', '06:00', '12:00', '18:00']

# --- Selected 5 Core Variables & Pressure Levels ---
ERA5_SINGLE_LEVEL = [
    '2m_temperature',                # t2m
    'total_precipitation_24hr',      # tp
]

ERA5_PRESSURE_LEVEL = [
    'geopotential',                  # z500
    'u_component_of_wind',          # u850
    'v_component_of_wind',          # v850
]

PRESSURE_LEVELS = [500, 850]

# --- Output Directories ---
DATA_DIR = '/home/ub/parth/CirT/data_download/training_data'
SINGLE_LEVEL_DIR = os.path.join(DATA_DIR, 'single_level_0.25')
PRESSURE_LEVEL_DIR = os.path.join(DATA_DIR, 'pressure_level_0.25')
CLIMATOLOGY_DIR = os.path.join(DATA_DIR, 'climatology_0.25')

# Ensure directories exist
os.makedirs(SINGLE_LEVEL_DIR, exist_ok=True)
os.makedirs(PRESSURE_LEVEL_DIR, exist_ok=True)
os.makedirs(CLIMATOLOGY_DIR, exist_ok=True)