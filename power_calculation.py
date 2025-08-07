"""
Power calculation module for a solar-powered airship.
Computes power generation and energy balance using accurate models.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from dataclasses import dataclass
import logging
from pathlib import Path
from solar_calculation import SolarCalculator, AtmosphericParameters
from weather_data_fetcher import WeatherDataFetcher
from airship_geometry import AirshipGeometry, AirshipParameters
from config import SOLAR_SPECS, ENVIRONMENT, POWER_SYSTEM, AIRSHIP_SPECS, PATHS, FLIGHT_PARAMS, API_CONFIG

@dataclass
class PowerSystemSpecs:
    """Specifications for power system components, sourced from config.py."""
    inverter_efficiency: float = POWER_SYSTEM['efficiency']
    battery_charge_efficiency: float = 0.9
    mppt_efficiency: float = 0.95
    battery_capacity: float = POWER_SYSTEM['battery_capacity']
    battery_min_soc: float = 0.2
    battery_max_discharge: float = 500.0  # W
    power_margin: float = 1.2
    auxiliary_power_draw: float = 50.0  # W
    base_load: float = 100.0  # W
    battery_discharge_efficiency: float = 0.95
    battery_max_soc: float = 0.9

    def __post_init__(self):
        for attr in ['inverter_efficiency', 'battery_charge_efficiency', 'mppt_efficiency', 'battery_discharge_efficiency']:
            if not 0 < getattr(self, attr) <= 1:
                raise ValueError(f"{attr} must be between 0 and 1")
        if self.battery_capacity <= 0:
            raise ValueError("Battery capacity must be positive")
        if not 0 <= self.battery_min_soc < self.battery_max_soc <= 1:
            raise ValueError("Invalid battery SoC limits")

class PowerCalculator:
    """Handles power-related calculations for the solar airship."""
    def __init__(self, weather_fetcher: Optional['WeatherDataFetcher'] = None):
        self.logger = logging.getLogger(__name__)
        self.weather_fetcher = weather_fetcher or WeatherDataFetcher()
        self.power_specs = PowerSystemSpecs()
        self.airship = AirshipGeometry(AirshipParameters(length=AIRSHIP_SPECS['length'], diameter=AIRSHIP_SPECS['diameter']))
        self.solar_calculator = SolarCalculator()
        self.results = pd.DataFrame()

    def _estimate_panel_temperature(self, ambient_temp: float, irradiance: float, wind_speed: float) -> float:
        """Estimate panel temperature using the Faiman model (Faiman, 2008)."""
        U0 = 25.0  # W/m²·K
        U1 = 6.84  # W/m²·K per m/s
        wind_speed_ms = wind_speed / 3.6  # km/h to m/s
        if irradiance <= 0:
            return ambient_temp
        delta_T = irradiance / (U0 + U1 * wind_speed_ms)
        return ambient_temp + delta_T

    def calculate_power(self, weather_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate power generation for all waypoints."""
        if weather_data.empty:
            raise ValueError("Weather data is empty")
        
        required_columns = ['timestamp', 'latitude', 'longitude', 'altitude_m', 'GHI', 'DNI', 'DHI', 'temp', 'wind_speed', 'pressure', 'solar_position']
        missing_columns = [col for col in required_columns if col not in weather_data.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        results = []
        for _, row in weather_data.iterrows():
            timestamp = pd.to_datetime(row['timestamp'])
            atmospheric_params = AtmosphericParameters(
                altitude=row['altitude_m'], temperature=row['temp'], pressure=row['pressure']
            )
            power_data = self.solar_calculator.calculate_total_power(
                row['latitude'], row['longitude'], timestamp, atmospheric_params,
                dni=row['DNI'], dhi=row['DHI'], ghi=row['GHI'], solar_position=row['solar_position']
            )
            if not power_data:
                continue
            
            dc_power = power_data['total_power']
            panel_temp = self._estimate_panel_temperature(
                row['temp'], sum(p['incident_irradiance'] for p in power_data['panel_details']) / len(power_data['panel_details']),
                row['wind_speed']
            )
            dc_power_mppt = dc_power * self.power_specs.mppt_efficiency
            ac_power = dc_power_mppt * self.power_specs.inverter_efficiency
            mppt_loss = dc_power - dc_power_mppt
            inverter_loss = dc_power_mppt - ac_power
            
            results.append({
                'timestamp': timestamp,
                'latitude': row['latitude'],
                'longitude': row['longitude'],
                'altitude_m': row['altitude_m'],
                'dc_power': dc_power,
                'ac_power': ac_power,
                'mppt_loss': mppt_loss,
                'inverter_loss': inverter_loss,
                'panel_temp': panel_temp,
                'irradiance': power_data['irradiance'],
                'solar_position': power_data['solar_position']
            })
        
        self.results = pd.DataFrame(results)
        return self.results

    def calculate_energy_balance(self) -> pd.DataFrame:
        """Calculate energy balance and battery state of charge."""
        if self.results.empty:
            raise ValueError("No power calculation results available")
        
        energy_data = []
        current_soc = self.power_specs.battery_max_soc
        total_energy_produced = 0.0
        total_energy_consumed = 0.0
        
        for i, row in self.results.iterrows():
            time_delta = FLIGHT_PARAMS['time_interval'] / 3600 if i == 0 else \
                (row['timestamp'] - self.results.iloc[i-1]['timestamp']).total_seconds() / 3600
            
            energy_produced = row['dc_power'] * time_delta
            energy_consumed = (self.power_specs.base_load + self.power_specs.auxiliary_power_draw) * time_delta
            
            total_energy_produced += energy_produced
            total_energy_consumed += energy_consumed
            
            net_energy = energy_produced - energy_consumed
            if net_energy > 0:
                energy_to_battery = net_energy * self.power_specs.battery_charge_efficiency
                soc_change = energy_to_battery / self.power_specs.battery_capacity
                current_soc = min(current_soc + soc_change, self.power_specs.battery_max_soc)
            else:
                energy_from_battery = -net_energy / self.power_specs.battery_discharge_efficiency
                soc_change = energy_from_battery / self.power_specs.battery_capacity
                current_soc = max(current_soc - soc_change, self.power_specs.battery_min_soc)
            
            energy_data.append({
                'timestamp': row['timestamp'],
                'energy_produced': energy_produced,
                'energy_consumed': energy_consumed,
                'net_energy': net_energy,
                'battery_soc': current_soc,
                'battery_energy': current_soc * self.power_specs.battery_capacity,
                'total_energy_produced': total_energy_produced,
                'total_energy_consumed': total_energy_consumed
            })
        
        return pd.DataFrame(energy_data)

    def save_results(self, output_dir: str = str(PATHS['simulation_results']), simulation_id: str = None):
        """Save calculation results to CSV files."""
        simulation_id = simulation_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path(output_dir) / simulation_id
        output_path.mkdir(parents=True, exist_ok=True)
        
        if not self.results.empty:
            results_to_save = self.results.copy()
            for col in ['irradiance', 'solar_position']:
                if col in results_to_save.columns:
                    results_to_save[col] = results_to_save[col].apply(str)
            results_to_save.to_csv(output_path / 'power_calculations.csv', index=False)
            self.logger.info(f"Saved power calculations to {output_path / 'power_calculations.csv'}")
            
            energy_balance = self.calculate_energy_balance()
            energy_balance.to_csv(output_path / 'energy_balance.csv', index=False)
            self.logger.info(f"Saved energy balance to {output_path / 'energy_balance.csv'}")
        else:
            self.logger.warning("No results available to save")
        return simulation_id