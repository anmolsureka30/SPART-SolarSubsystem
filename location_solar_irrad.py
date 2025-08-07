import pvlib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import logging
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

class EnhancedSolarCalculator:
    """Enhanced calculator using isotropic diffuse model for solar irradiance."""
    def __init__(self):
        self.solar_constant = 1361.0  # W/m², extraterrestrial solar irradiance
        self.albedo = 0.2  # Ground reflectivity, typical for mixed surfaces

    def calculate_air_mass(self, zenith_angle: np.ndarray, altitude: float = 0.0) -> np.ndarray:
        """Calculate air mass using the Kasten-Young 1989 model with altitude correction."""
        zenith_angle = np.clip(zenith_angle, 0, 89.9)  # Ensure valid range
        zenith_rad = np.radians(zenith_angle)
        am = 1 / (np.cos(zenith_rad) + 0.50572 * (96.07995 - zenith_angle) ** -1.6364)
        pressure_ratio = np.exp(-altitude / 8000)  # Scale height ~8 km
        return am * pressure_ratio

    def estimate_irradiance(self, latitude: float, longitude: float, times: pd.DatetimeIndex) -> pd.DataFrame:
        """Estimate GHI, DNI, and DHI using isotropic diffuse model for horizontal surface."""
        # Calculate solar position (requires UTC times)
        solpos = pvlib.solarposition.get_solarposition(
            time=times, latitude=latitude, longitude=longitude, altitude=0, method='nrel_numpy'
        )
        logger.info(f"Solar position calculated for {len(times)} timestamps")

        # Zenith angle in radians
        zenith_rad = np.radians(solpos['zenith'])
        cos_theta_z = np.cos(zenith_rad)
        logger.info(f"cos_theta_z sample: {cos_theta_z[12]}")

        # Calculate air mass
        air_mass = self.calculate_air_mass(solpos['zenith'].values)
        logger.info(f"Air mass sample: {air_mass[12]}")

        # Estimate clear-sky DNI
        dni = self.solar_constant * (0.7 ** air_mass ** 0.678)
        dni = np.where(cos_theta_z > 0, dni, 0.0)
        logger.info(f"DNI sample: {dni[12]}")

        # Estimate clear-sky DHI
        dhi = 0.15 * self.solar_constant * (1 - cos_theta_z) + 0.05 * self.solar_constant
        dhi = np.where(cos_theta_z > 0, dhi, 0.0)
        logger.info(f"DHI sample: {dhi[12]}")

        # Calculate GHI using isotropic model
        ghi = dni * cos_theta_z + dhi
        ghi = np.where(ghi > 0, ghi, 0.0)
        logger.info(f"GHI sample: {ghi[12]}")

        # Create DataFrame with UTC index
        df = pd.DataFrame({
            'ghi': ghi,
            'dni': dni,
            'dhi': dhi
        }, index=times)

        logger.info(f"DataFrame created with shape: {df.shape}")
        logger.info(f"Estimated irradiance sample at {times[12]} (UTC): {df.iloc[12].to_dict()}")
        return df

def fetch_solar_irradiance(
    latitude: float,
    longitude: float,
    date: str,
    interval: int = 30,
    output_file: str = 'solar_irradiance.csv'
) -> None:
    """
    Estimate solar irradiance data for a specific day and location, saving in local time (IST).

    Parameters:
    - latitude (float): Latitude (-90 to 90).
    - longitude (float): Longitude (-180 to 180).
    - date (str): Date in 'YYYY-MM-DD' format.
    - interval (int): Data interval in minutes (default: 30).
    - output_file (str): Path to save the CSV file.
    """
    try:
        # Validate inputs
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError(f"Invalid coordinates: ({latitude}, {longitude})")
        if interval not in [5, 15, 30, 60]:
            raise ValueError(f"Interval must be 5, 15, 30, or 60 minutes, got {interval}")

        # Parse date
        date_obj = datetime.strptime(date, '%Y-%m-%d')

        # Generate UTC timestamps for the day
        start_time_utc = datetime(date_obj.year, date_obj.month, date_obj.day, 0, 0, 0, tzinfo=timezone.utc)
        times_utc = pd.date_range(start=start_time_utc, periods=1440 // interval, freq=f'{interval}min', tz='UTC')
        logger.info(f"Generated {len(times_utc)} UTC timestamps starting at {start_time_utc}")

        # Initialize calculator
        calc = EnhancedSolarCalculator()

        # Calculate irradiance using UTC times
        logger.info(f"Calculating solar irradiance for {date} using isotropic model")
        df = calc.estimate_irradiance(latitude, longitude, times_utc)

        # Convert UTC to IST (UTC+05:30)
        times_ist = times_utc.tz_convert('Asia/Kolkata')  # IST timezone
        df.index = times_ist
        logger.info(f"Converted timestamps to IST, sample: {times_ist[12]}")

        # Verify data points
        expected_points = 1440 // interval
        if len(df) != expected_points:
            logger.warning(f"Expected {expected_points} points, got {len(df)}. Data may be incomplete.")

        # Log sample data in local time
        logger.info(f"Sample data from DataFrame (IST): {df.iloc[12:14].to_dict()}")

        # Save to CSV with local time
        df.to_csv(output_file, index=True, index_label='Timestamp')
        logger.info(f"Solar irradiance data saved to {output_file} with IST timestamps")
        logger.info(f"Columns: {list(df.columns)}")

    except Exception as e:
        logger.error(f"Failed to calculate or save data: {e}")
        raise

if __name__ == "__main__":
    # User-provided location and date
    latitude = 17.6868  # Visakhapatnam, India
    longitude = 83.2185
    date = "2025-03-11"

    try:
        fetch_solar_irradiance(
            latitude=latitude,
            longitude=longitude,
            date=date,
            output_file=f"solar_irradiance_{date}_ist.csv"
        )
    except Exception as e:
        logger.error(f"Execution failed: {e}")