import math
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, List, Dict
from dataclasses import dataclass
from config import FLIGHT_PARAMS, AIRSHIP_SPECS, ENVIRONMENT, PATHS

@dataclass
class NavigationParameters:
    cruise_speed_kmh: float
    max_speed_kmh: float
    min_speed_kmh: float
    interval_minutes: float
    min_altitude_m: float
    max_altitude_m: float
    max_wind_speed_kmh: float
    reserve_factor: float

class AirshipNavigator:
    EARTH_RADIUS_KM = 6371
    MIN_ROUTE_SEGMENTS = 50

    @staticmethod
    def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        return AirshipNavigator.EARTH_RADIUS_KM * c

    @staticmethod
    def calculate_initial_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        dlon = lon2 - lon1
        y = math.sin(dlon) * math.cos(lat2)
        x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
        initial_bearing = math.atan2(y, x)
        return (math.degrees(initial_bearing) + 360) % 360

    @staticmethod
    def destination_point(lat: float, lon: float, distance: float, bearing: float, altitude_m: float) -> Tuple[float, float]:
        R = AirshipNavigator.EARTH_RADIUS_KM + (altitude_m / 1000)
        lat, lon = map(math.radians, [lat, lon])
        bearing = math.radians(bearing)
        angular_distance = distance / R
        lat2 = math.asin(math.sin(lat) * math.cos(angular_distance) + math.cos(lat) * math.sin(angular_distance) * math.cos(bearing))
        lon2 = lon + math.atan2(math.sin(bearing) * math.sin(angular_distance) * math.cos(lat), math.cos(angular_distance) - math.sin(lat) * math.sin(lat2))
        return math.degrees(lat2), math.degrees(lon2)

def generate_waypoints(params: NavigationParameters, start_coords: Tuple[float, float],
                      end_coords: Tuple[float, float], start_time: datetime) -> List[Dict]:
    navigator = AirshipNavigator()
    distance_km = navigator.haversine_distance(*start_coords, *end_coords)
    flight_hours = distance_km / params.cruise_speed_kmh
    num_segments = max(navigator.MIN_ROUTE_SEGMENTS, int((flight_hours * 60) / params.interval_minutes))
    step_distance = distance_km / num_segments
    
    waypoints = []
    current_point = start_coords
    elapsed_distance = 0
    current_time = start_time

    for i in range(num_segments + 1):
        current_bearing = navigator.calculate_initial_bearing(*current_point, *end_coords)
        altitude = params.min_altitude_m + (params.max_altitude_m - params.min_altitude_m) * (i / num_segments)
        
        waypoint = {
            "index": i, "latitude": current_point[0], "longitude": current_point[1],
            "distance_km": round(elapsed_distance, 2), "bearing": round(current_bearing, 2),
            "altitude_m": round(altitude, 2), "planned_speed_kmh": params.cruise_speed_kmh,
            "elapsed_hours": round(elapsed_distance / params.cruise_speed_kmh, 2),
            "remaining_km": round(distance_km - elapsed_distance, 2),
            "completion_percentage": round((elapsed_distance / distance_km) * 100, 2),
            "timestamp": current_time
        }
        waypoints.append(waypoint)

        if i < num_segments:
            current_point = navigator.destination_point(*current_point, step_distance, current_bearing, altitude)
            elapsed_distance += step_distance
            current_time += timedelta(minutes=params.interval_minutes)

    return waypoints

def save_waypoints_to_csv(waypoints: List[Dict], output_file: str) -> None:
    df = pd.DataFrame(waypoints)
    df.to_csv(output_file, index=False)

if __name__ == "__main__":
    params = NavigationParameters(
        cruise_speed_kmh=FLIGHT_PARAMS['cruise_speed'], max_speed_kmh=FLIGHT_PARAMS['max_speed'],
        min_speed_kmh=FLIGHT_PARAMS['min_speed'], interval_minutes=FLIGHT_PARAMS['time_interval'],
        min_altitude_m=AIRSHIP_SPECS['min_altitude'], max_altitude_m=AIRSHIP_SPECS['max_altitude'],
        max_wind_speed_kmh=ENVIRONMENT['max_headwind'], reserve_factor=FLIGHT_PARAMS['safety_margin']
    )
    waypoints = generate_waypoints(params, FLIGHT_PARAMS['start_point'], FLIGHT_PARAMS['end_point'], FLIGHT_PARAMS['start_time'])
    save_waypoints_to_csv(waypoints, PATHS['waypoints_dir'] / "springbok_natal_route.csv")
    print(f"Generated {len(waypoints)} waypoints. Saved to springbok_natal_route.csv.")