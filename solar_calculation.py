"""
Solar energy calculation module for a solar-powered airship.
Uses the isotropic diffuse model for irradiance on tilted surfaces and integrates GNVR geometry.
"""

import numpy as np
from datetime import datetime, timezone
from typing import List, Dict, Optional
from dataclasses import dataclass
import logging
from weather_data_fetcher import WeatherDataFetcher, WeatherAPIConfig
from airship_geometry import AirshipGeometry, AirshipParameters
from config import SOLAR_SPECS, AIRSHIP_SPECS, ENVIRONMENT, API_CONFIG, FLIGHT_PARAMS

@dataclass
class AtmosphericParameters:
    """Atmospheric parameters for energy calculations, sourced from weather data."""
    altitude: float  # meters
    temperature: float  # °C
    pressure: float  # hPa
    albedo: float = ENVIRONMENT['albedo']  # Ground reflectivity, default from config.py

@dataclass
class SolarPanelSpecs:
    """Solar panel specifications from config.py."""
    efficiency: float  # Base efficiency at reference temperature
    temp_coefficient: float  # Efficiency change per °C
    reference_temperature: float = 25.0  # °C, standard test condition
    dust_loss_factor: float = 0.97  # Loss due to dust accumulation
    mismatch_factor: float = 0.98  # Loss due to panel mismatch
    wiring_loss_factor: float = 0.98  # Loss in wiring and connections

class SolarCalculator:
    """Class to handle solar energy calculations with scientific models."""
    def __init__(self, panel_specs: SolarPanelSpecs = None, weather_fetcher: WeatherDataFetcher = None):
        self.panel_specs = panel_specs or SolarPanelSpecs(
            efficiency=SOLAR_SPECS['panel_efficiency'],
            temp_coefficient=SOLAR_SPECS['temp_coefficient'],
            reference_temperature=SOLAR_SPECS['reference_temperature']
        )
        self.weather_fetcher = weather_fetcher or WeatherDataFetcher(
            WeatherAPIConfig(
                openweather_api_key=API_CONFIG['weather_api_key'],
                nrel_api_key=API_CONFIG['nrel_api_key']
            )
        )
        self.airship_geometry = AirshipGeometry(AirshipParameters(
            length=AIRSHIP_SPECS['length'],
            diameter=AIRSHIP_SPECS['diameter'],
            num_longitudinal_panels=SOLAR_SPECS.get('num_longitudinal_panels', 20),
            num_circumferential_panels=SOLAR_SPECS.get('num_circumferential_panels', 30)
        ))
        self.logger = logging.getLogger(__name__)

    def calculate_air_mass(self, zenith_angle: float, altitude: float) -> float:
        """
        Calculate air mass using the Kasten-Young 1989 model with altitude correction (Kasten & Young, 1989).
        """
        zenith_rad = np.radians(min(zenith_angle, 89.9))  # Avoid singularity at 90°
        am = 1 / (np.cos(zenith_rad) + 0.50572 * (96.07995 - zenith_angle) ** -1.6364)
        pressure_ratio = np.exp(-altitude / 8000)  # Scale height ~8 km
        return am * pressure_ratio

    def calculate_incident_irradiance(self, panel: Dict, solar_position: Dict[str, float], 
                                    irradiance: Dict[str, float], atmospheric_params: AtmosphericParameters) -> float:
        """
        Calculate incident irradiance on a tilted panel using the isotropic diffuse model (Duffie & Beckman, 2013).
        """
        try:
            normal = np.array(panel['normal_vector']) / np.linalg.norm(panel['normal_vector'])
            zenith_rad = np.radians(solar_position['zenith'])
            azimuth_rad = np.radians(solar_position['azimuth'])
            solar_vector = np.array([
                np.sin(zenith_rad) * np.cos(azimuth_rad),
                np.sin(zenith_rad) * np.sin(azimuth_rad),
                np.cos(zenith_rad)
            ])

            cos_theta = np.clip(np.dot(normal, solar_vector), -1.0, 1.0)
            if cos_theta <= 0 or solar_position['elevation'] <= 0:
                return 0.0

            cos_theta_z = np.cos(zenith_rad)
            dni = max(0.0, irradiance.get('DNI', 0.0))
            dhi = max(0.0, irradiance.get('DHI', 0.0))
            ghi = max(0.0, irradiance.get('GHI', 0.0))

            beam = dni * (cos_theta / cos_theta_z) if cos_theta_z > 0.01 else 0.0
            tilt_rad = np.arccos(np.clip(normal[2], -1.0, 1.0))
            diffuse = dhi * (1 + np.cos(tilt_rad)) / 2
            reflected = ghi * atmospheric_params.albedo * (1 - np.cos(tilt_rad)) / 2

            total_irradiance = beam + diffuse + reflected
            return max(0.0, total_irradiance)

        except Exception as e:
            self.logger.error(f"Error in irradiance calculation: {e}")
            return 0.0

    def calculate_panel_output(self, incident_irradiance: float, temperature: float, panel_area: float) -> float:
        """
        Calculate power output of a panel with efficiency factors (Faiman, 2008 for temp effect).
        """
        temp_effect = 1 + self.panel_specs.temp_coefficient * (temperature - self.panel_specs.reference_temperature)
        loss_factor = self.panel_specs.dust_loss_factor * self.panel_specs.mismatch_factor * self.panel_specs.wiring_loss_factor
        power = incident_irradiance * panel_area * self.panel_specs.efficiency * temp_effect * loss_factor
        return max(0.0, power)

    def calculate_total_power(self, latitude: float, longitude: float, timestamp: datetime, 
                            atmospheric_params: AtmosphericParameters, dni: float = None, 
                            dhi: float = None, ghi: float = None, solar_position: Dict[str, float] = None) -> Dict[str, float]:
        """
        Calculate total power output for all panels on the airship using pre-fetched data if provided.
        """
        try:
            if solar_position is None or dni is None or dhi is None or ghi is None:
                weather_data = self.weather_fetcher.fetch_weather_data(latitude, longitude, timestamp, atmospheric_params.altitude)
                if not weather_data:
                    self.logger.warning("No weather data available")
                    return {}
                solar_position = solar_position or weather_data['solar_position']
                irradiance = {
                    'GHI': ghi if ghi is not None else weather_data['GHI'],
                    'DNI': dni if dni is not None else weather_data['DNI'],
                    'DHI': dhi if dhi is not None else weather_data['DHI']
                }
                atmospheric_params.temperature = weather_data['temp']
                atmospheric_params.pressure = weather_data['pressure']
            else:
                irradiance = {'GHI': ghi, 'DNI': dni, 'DHI': dhi}

            panels = self.airship_geometry.generate_panel_positions()
            total_power = 0.0
            panel_outputs = []
            panel_details = []

            for panel in panels:
                incident_irradiance = self.calculate_incident_irradiance(
                    panel, solar_position, irradiance, atmospheric_params
                )
                power_output = self.calculate_panel_output(
                    incident_irradiance, atmospheric_params.temperature, panel['area']
                )
                total_power += power_output
                panel_outputs.append(power_output)
                panel_details.append({
                    "position": panel['position'],
                    "incident_irradiance": incident_irradiance,
                    "power_output": power_output,
                    "efficiency": self.panel_specs.efficiency
                })

            return {
                "total_power": total_power,
                "average_panel_output": np.mean(panel_outputs) if panel_outputs else 0.0,
                "max_panel_output": max(panel_outputs) if panel_outputs else 0.0,
                "min_panel_output": min(panel_outputs) if panel_outputs else 0.0,
                "solar_position": solar_position,
                "irradiance": irradiance,
                "panel_details": panel_details,
                "timestamp": timestamp.isoformat()
            }

        except Exception as e:
            self.logger.error(f"Total power calculation failed: {e}")
            return {}

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    calculator = SolarCalculator()
    atmospheric_params = AtmosphericParameters(
        altitude=AIRSHIP_SPECS['min_altitude'],
        temperature=25.0,
        pressure=ENVIRONMENT['pressure_sea_level']
    )
    
    start_time = datetime.fromisoformat(FLIGHT_PARAMS['start_time'].replace('Z', '+00:00'))
    power_summary = calculator.calculate_total_power(
        FLIGHT_PARAMS['start_point'][0], FLIGHT_PARAMS['start_point'][1],
        start_time, atmospheric_params
    )
    
    if power_summary:
        print("Power Output Summary:")
        for key, value in power_summary.items():
            if isinstance(value, dict):
                print(f"\n{key}:")
                for subkey, subvalue in value.items():
                    print(f"  {subkey}: {subvalue:.2f}")
            elif key != "panel_details":
                print(f"{key}: {value:.2f}")
            else:
                print(f"\n{key}:")
                for i, detail in enumerate(value[:5]):  # Limit to first 5 for brevity
                    print(f"  Panel {i+1}:")
                    for k, v in detail.items():
                        print(f"    {k}: {v:.2f}")