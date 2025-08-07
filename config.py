"""
Configuration file for Solar Powered Airship Flight Project
Contains adjustable parameters for airship specs, solar calculations, flight parameters, and environmental factors.
"""

import os
import json
import logging
import time
from pathlib import Path
import numpy as np
from datetime import datetime, timezone, timedelta
from airship_geometry import AirshipGeometry, AirshipParameters
import pandas as pd

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ===============================
# Utility Functions
# ===============================

def safe_create_directory(directory):
    """Safely create directories with robust error handling."""
    try:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        logging.info(f"Created directory: {path}")
    except Exception as e:
        logging.error(f"Error creating directory {directory}: {e}")

def load_config(json_file):
    """Load configuration from JSON file."""
    try:
        with open(json_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"Error loading configuration file {json_file}: {e}")
        return {}

def validate_parameters(config):
    """Validate critical parameters."""
    if config['FLIGHT_PARAMS']['min_speed'] > config['FLIGHT_PARAMS']['max_speed']:
        raise ValueError("Minimum speed cannot be greater than maximum speed.")
    if config['POWER_SYSTEM']['battery_capacity'] <= 0:
        raise ValueError("Battery capacity must be positive.")
    if config['SOLAR_SPECS']['panel_efficiency'] > 1.0 or config['SOLAR_SPECS']['panel_efficiency'] <= 0:
        raise ValueError("Solar panel efficiency must be between 0 and 1.")

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate geodesic distance between two points (km)."""
    R = 6371.0  # Earth's radius in km
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)
    a = np.sin(delta_phi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c

def solar_zenith_angle(lat, lon, timestamp):
    """Calculate solar zenith angle (degrees) for a given position and time."""
    from pvlib import solarposition
    dt = datetime.fromisoformat(timestamp)
    times = pd.DatetimeIndex([dt])
    solpos = solarposition.get_solarposition(times, lat, lon)
    return solpos['zenith'][0]  # Zenith angle in degrees

# ===============================
# Load Config from JSON
# ===============================

CONFIG_FILE = "config.json"
config = load_config(CONFIG_FILE)

# Define API_CONFIG with environment variables and fallbacks
API_CONFIG = {
    'weather_api_key': os.getenv("WEATHER_API_KEY", '86bb133ee2a26fd5c80905b511bf61ec'),
    'nrel_api_key': os.getenv("NREL_API_KEY", 'TIyDpPk80yXr6LeaWZ1BTcIlhQTbpqMZiD8LTxVk'),
    'retry_attempts': config['API_CONFIG']['retry_attempts'],
    'timeout': config['API_CONFIG']['timeout'],
    'ssl_verify': config['API_CONFIG']['ssl_verify'],
    'max_api_calls_per_minute': config['API_CONFIG']['max_api_calls_per_minute'],
    'cache_duration': config['API_CONFIG']['cache_duration']
}

# Set up API keys from environment variables if not already set
os.environ["WEATHER_API_KEY"] = os.environ.get("WEATHER_API_KEY", API_CONFIG['weather_api_key'])
os.environ["NREL_API_KEY"] = os.environ.get("NREL_API_KEY", API_CONFIG['nrel_api_key'])

# Define module-level variables
AIRSHIP_SPECS = config['AIRSHIP_SPECS']
SOLAR_SPECS = config['SOLAR_SPECS']
FLIGHT_PARAMS = config['FLIGHT_PARAMS']
PATHS = config['PATHS']
POWER_SYSTEM = config['POWER_SYSTEM']
ENVIRONMENT = {
    'pressure_sea_level': 1013.25,  # hPa
    'max_headwind': 50.0,  # km/h
    'albedo': 0.2,  # Ground reflectivity
    'solar_constant': 1361.0,  # W/m^2
    'lapse_rate': 6.5,  # °C/km
    'air_mass_coefficient': 1.5  # AM1.5
}
VISUALIZATION = {
    'power_graph_color': '#2196F3',
    'route_color': '#FF9800',
    'altitude_graph_color': '#4CAF50',
    'font_family': 'Arial',
    'title_size': 20,
    'label_size': 14,
    'map_style': 'open-street-map'
}

# Validate parameters
validate_parameters(config)

# ===============================
# Derived Airship Properties
# ===============================

def initialize_airship_geometry():
    """Initialize airship geometry with config parameters."""
    params = AirshipParameters(
        length=AIRSHIP_SPECS['length'],
        diameter=AIRSHIP_SPECS['diameter'],
        num_longitudinal_panels=SOLAR_SPECS.get('num_longitudinal_panels', 20),
        num_circumferential_panels=SOLAR_SPECS.get('num_circumferential_panels', 30)
    )
    airship_geom = AirshipGeometry(params)
    AIRSHIP_SPECS['total_surface_area'] = airship_geom.calculate_surface_area()
    AIRSHIP_SPECS['volume'] = airship_geom.calculate_volume()
    SOLAR_SPECS['reference_panel_area'] = (
        AIRSHIP_SPECS['total_surface_area'] * SOLAR_SPECS['panel_coverage_fraction']
    )
    return airship_geom

airship_geom = initialize_airship_geometry()

# ===============================
# Create Required Directories
# ===============================

DIRECTORIES_TO_CREATE = [
    Path(PATHS['base_dir']), Path(PATHS['output_dir']),
    Path(PATHS['weather_data']), Path(PATHS['irradiance_data']),
    Path(PATHS['logs']), Path(PATHS['waypoints_dir']),
    Path(PATHS['visualizations']), Path(PATHS['simulation_results']),
    Path(PATHS['cache']), Path(PATHS['power_output'])
]

for directory in DIRECTORIES_TO_CREATE:
    safe_create_directory(directory)

logging.info("Configuration successfully loaded and validated.")