"""
Weather data fetcher module for solar-powered airship simulation.
Fetches weather data from OpenWeatherMap and calculates irradiance using solar models.
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from typing import Dict, Optional, List
from dataclasses import dataclass
import logging
from concurrent.futures import ThreadPoolExecutor
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import ssl
from pvlib import solarposition, atmosphere
from config import API_CONFIG, ENVIRONMENT, FLIGHT_PARAMS

@dataclass
class WeatherAPIConfig:
    """Configuration for weather API services, sourced from config.py."""
    openweather_api_key: str
    nrel_api_key: str
    OPENWEATHER_URL: str = "https://api.openweathermap.org/data/2.5/weather"
    max_retries: int = 3
    timeout: int = 30
    ssl_verify: bool = True

@dataclass
class SolarPosition:
    """Solar position parameters."""
    azimuth: float  # degrees
    elevation: float  # degrees
    zenith: float  # degrees
    hour_angle: float  # degrees

class CustomHTTPAdapter(HTTPAdapter):
    """Custom HTTP Adapter with SSL configuration."""
    def __init__(self, ssl_context=None, **kwargs):
        self.ssl_context = ssl_context or ssl.create_default_context()
        super().__init__(max_retries=Retry(
            total=kwargs.get('max_retries', 3),
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["HEAD", "GET", "OPTIONS"]
        ))

    def init_poolmanager(self, *args, **kwargs):
        kwargs['ssl_context'] = self.ssl_context
        return super().init_poolmanager(*args, **kwargs)

class SolarIrradianceCalculator:
    """Calculate solar position and irradiance components using scientific models."""
    def __init__(self):
        self.solar_constant = 1361.0  # W/m², extraterrestrial solar irradiance (Gueymard, 2004)

    def calculate_solar_position(self, latitude: float, longitude: float, timestamp: datetime, altitude: float) -> SolarPosition:
        """Calculate solar position using pvlib (Duffie & Beckman, 2013)."""
        times = pd.DatetimeIndex([timestamp])
        solpos = solarposition.get_solarposition(times, latitude, longitude, altitude=altitude, method='nrel_numpy')
        return SolarPosition(
            azimuth=float(solpos['azimuth'].iloc[0]),
            elevation=float(solpos['elevation'].iloc[0]),
            zenith=float(solpos['zenith'].iloc[0]),
            hour_angle=float(solpos['hour_angle'].iloc[0] if 'hour_angle' in solpos else 15 * (times.hour[0] + times.minute[0]/60 - 12))
        )

    def estimate_irradiance(self, elevation: float, cloud_cover: float, altitude: float) -> Dict[str, float]:
        """Estimate irradiance using the Ineichen-Perez model (Perez et al., 1990)."""
        if elevation <= 0:
            return {"DNI": 0.0, "DHI": 0.0, "GHI": 0.0}
        pressure = ENVIRONMENT['pressure_sea_level'] * np.exp(-altitude / 8000)  # hPa
        air_mass = atmosphere.get_relative_airmass(90 - elevation, model='kastenyoung1989') * (pressure / ENVIRONMENT['pressure_sea_level'])
        dni_clear = self.solar_constant * (0.7 ** air_mass**0.678)
        cloud_factor = 1 - (cloud_cover / 100) * 0.75
        dni = dni_clear * cloud_factor
        dhi = 0.1 * self.solar_constant + 0.5 * dni_clear * (1 - cloud_factor)
        ghi = dni * np.sin(np.radians(elevation)) + dhi
        return {"DNI": max(0, dni), "DHI": max(0, dhi), "GHI": max(0, ghi)}

class WeatherDataFetcher:
    """Fetch and process weather data from OpenWeatherMap with irradiance calculation."""
    def __init__(self, config: WeatherAPIConfig = None):
        self.config = config or WeatherAPIConfig(
            openweather_api_key=API_CONFIG['weather_api_key'],
            nrel_api_key=API_CONFIG['nrel_api_key'],
            max_retries=API_CONFIG['retry_attempts'],
            timeout=API_CONFIG['timeout'],
            ssl_verify=API_CONFIG['ssl_verify']
        )
        self.solar_calculator = SolarIrradianceCalculator()
        self.logger = logging.getLogger(__name__)
        self.session = self._create_session()

    def _create_session(self) -> requests.Session:
        session = requests.Session()
        adapter = CustomHTTPAdapter(max_retries=self.config.max_retries)
        session.mount("https://", adapter)
        return session

    def _fallback_weather_data(self, lat: float, lon: float, timestamp: datetime, altitude: float) -> Dict:
        """Provide fallback weather data with realistic variation."""
        solar_position = self.solar_calculator.calculate_solar_position(lat, lon, timestamp, altitude)
        cloud_cover = np.random.uniform(0, 100)
        irradiance = self.solar_calculator.estimate_irradiance(solar_position.elevation, cloud_cover, altitude)
        temp = 25.0 - (ENVIRONMENT['lapse_rate'] * altitude / 1000)
        wind_speed = np.random.uniform(0, 20)
        pressure = ENVIRONMENT['pressure_sea_level'] * np.exp(-altitude / 8000)
        return {
            "DNI": irradiance['DNI'],
            "DHI": irradiance['DHI'],
            "GHI": irradiance['GHI'],
            "solar_position": solar_position.__dict__,  # Keep as dict
            "cloud_cover": cloud_cover,
            "temp": temp,
            "wind_speed": wind_speed,
            "pressure": pressure,
            "latitude": lat,
            "longitude": lon,
            "timestamp": timestamp,
            "altitude_m": altitude
        }

    def fetch_openweather_data(self, lat: float, lon: float, timestamp: datetime, altitude: float) -> Dict:
        """Fetch weather data from OpenWeatherMap and calculate irradiance."""
        if not self.config.openweather_api_key or self.config.openweather_api_key.startswith('your_'):
            self.logger.warning("No valid OpenWeatherMap API key provided. Using fallback data.")
            return self._fallback_weather_data(lat, lon, timestamp, altitude)
        try:
            params = {"lat": lat, "lon": lon, "appid": self.config.openweather_api_key, "units": "metric"}
            response = self.session.get(self.config.OPENWEATHER_URL, params=params, timeout=self.config.timeout)
            response.raise_for_status()
            data = response.json()
            cloud_cover = data.get('clouds', {}).get('all', 50)
            temp = data['main']['temp']
            wind_speed = data['wind']['speed'] * 3.6
            pressure = data['main']['pressure']
            solar_position = self.solar_calculator.calculate_solar_position(lat, lon, timestamp, altitude)
            irradiance = self.solar_calculator.estimate_irradiance(solar_position.elevation, cloud_cover, altitude)
            return {
                "DNI": irradiance['DNI'],
                "DHI": irradiance['DHI'],
                "GHI": irradiance['GHI'],
                "solar_position": solar_position.__dict__,  # Keep as dict
                "cloud_cover": cloud_cover,
                "temp": temp,
                "wind_speed": wind_speed,
                "pressure": pressure,
                "latitude": lat,
                "longitude": lon,
                "timestamp": timestamp,
                "altitude_m": altitude
            }
        except Exception as e:
            self.logger.error(f"OpenWeatherMap fetch failed: {e}")
            return self._fallback_weather_data(lat, lon, timestamp, altitude)

    def fetch_weather_data(self, lat: float, lon: float, timestamp: datetime, altitude: float) -> Dict[str, float]:
        """Fetch weather data from OpenWeatherMap."""
        return self.fetch_openweather_data(lat, lon, timestamp, altitude)

    def fetch_weather_data_batch(self, waypoints_df: pd.DataFrame) -> pd.DataFrame:
        """Fetch weather data for multiple waypoints in batches."""
        weather_data = []
        
        def process_row(row):
            try:
                data = self.fetch_weather_data(
                    row['latitude'],
                    row['longitude'],
                    row['timestamp'],
                    row['altitude_m']
                )
                return data
            except Exception as e:
                self.logger.error(f"Error processing waypoint {row.name}: {e}")
                return self._fallback_weather_data(row['latitude'], row['longitude'], row['timestamp'], row['altitude_m'])

        with ThreadPoolExecutor(max_workers=10) as executor:
            results = list(executor.map(process_row, [row for _, row in waypoints_df.iterrows()]))
        
        weather_data = [r for r in results if r is not None]
        if not weather_data:
            self.logger.warning("No weather data retrieved. Using fallback for all waypoints.")
            weather_data = [self._fallback_weather_data(
                row['latitude'], row['longitude'], row['timestamp'], row['altitude_m']
            ) for _, row in waypoints_df.iterrows()]
        return pd.DataFrame(weather_data)

if __name__ == "__main__":
    from config import FLIGHT_PARAMS, AIRSHIP_SPECS
    waypoints = [
        {'latitude': FLIGHT_PARAMS['start_point'][0], 'longitude': FLIGHT_PARAMS['start_point'][1], 
         'timestamp': datetime.fromisoformat(FLIGHT_PARAMS['start_time']), 'altitude_m': AIRSHIP_SPECS['min_altitude']}
    ]
    waypoints_df = pd.DataFrame(waypoints)
    fetcher = WeatherDataFetcher()
    weather_df = fetcher.fetch_weather_data_batch(waypoints_df)
    print(weather_df.head())