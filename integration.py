"""
Integration module for solar-powered airship simulation.
Coordinates waypoint generation, weather data generation, power calculation, and visualization.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from pathlib import Path
from config import FLIGHT_PARAMS, AIRSHIP_SPECS, PATHS, haversine_distance
from power_calculation import PowerCalculator, WeatherDataFetcher
from visualization import create_visualizations

def generate_waypoints():
    """Generate waypoints using Haversine distance and linear interpolation."""
    start_time = pd.to_datetime(FLIGHT_PARAMS['start_time'])
    distance = haversine_distance(
        FLIGHT_PARAMS['start_point'][0], FLIGHT_PARAMS['start_point'][1],
        FLIGHT_PARAMS['end_point'][0], FLIGHT_PARAMS['end_point'][1]
    )
    flight_time = distance / FLIGHT_PARAMS['cruise_speed']  # hours
    num_points = int(flight_time * 3600 / FLIGHT_PARAMS['time_interval']) + 1
    timestamps = [start_time + timedelta(seconds=i * FLIGHT_PARAMS['time_interval']) for i in range(num_points)]
    lats = np.linspace(FLIGHT_PARAMS['start_point'][0], FLIGHT_PARAMS['end_point'][0], num_points)
    lons = np.linspace(FLIGHT_PARAMS['start_point'][1], FLIGHT_PARAMS['end_point'][1], num_points)
    return pd.DataFrame({
        'timestamp': timestamps,
        'latitude': lats,
        'longitude': lons,
        'altitude_m': AIRSHIP_SPECS['min_altitude']
    })

def run_simulation():
    """Run the full simulation and generate visualizations."""
    waypoints = generate_waypoints()
    logging.info(f"Generated {len(waypoints)} waypoints from {FLIGHT_PARAMS['start_point']} to {FLIGHT_PARAMS['end_point']}")
    fetcher = WeatherDataFetcher()
    weather_data = fetcher.fetch_weather_data_batch(waypoints)
    
    # Save weather_data.csv with all necessary columns
    simulation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(PATHS['simulation_results']) / simulation_id
    results_dir.mkdir(parents=True, exist_ok=True)
    weather_data_selected = weather_data[['DNI', 'DHI', 'GHI', 'solar_position', 'cloud_cover', 
                                          'latitude', 'longitude', 'timestamp', 'altitude_m', 
                                          'temp', 'wind_speed', 'pressure']].copy()
    weather_data_selected['solar_position'] = weather_data_selected['solar_position'].apply(str)
    weather_data_selected.to_csv(results_dir / 'weather_data.csv', index=False)
    logging.info(f"Saved weather_data.csv to {results_dir / 'weather_data.csv'}")
    
    calculator = PowerCalculator(weather_fetcher=fetcher)
    power_data = calculator.calculate_power(weather_data)
    calculator.save_results(simulation_id=simulation_id)
    
    energy_data = calculator.calculate_energy_balance()
    
    # Load saved data for visualization
    power_data = pd.read_csv(results_dir / 'power_calculations.csv')
    energy_data = pd.read_csv(results_dir / 'energy_balance.csv')
    weather_data = pd.read_csv(results_dir / 'weather_data.csv')
    
    # Convert timestamps
    power_data['timestamp'] = pd.to_datetime(power_data['timestamp'])
    energy_data['timestamp'] = pd.to_datetime(energy_data['timestamp'])
    weather_data['timestamp'] = pd.to_datetime(weather_data['timestamp'])
    
    create_visualizations(power_data, energy_data, weather_data)
    return simulation_id

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    simulation_id = run_simulation()
    logging.info(f"Simulation completed. Results saved in {PATHS['simulation_results']}/{simulation_id}")