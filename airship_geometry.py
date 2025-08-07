"""
Airship geometry module for a solar-powered airship with GNVR profile.
Computes surface points, panel positions, surface area, and volume based on the GNVR shape.
Panels are placed within ±30° from the top.
"""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass

@dataclass
class AirshipParameters:
    """
    Configuration parameters for airship geometry.
    """
    length: float  # meters
    diameter: float  # meters
    profile_type: str = "GNVR"  # Fixed to GNVR for this project
    integration_points: int = 100  # Matches area_calculation.py default
    num_longitudinal_panels: int = 20
    num_circumferential_panels: int = 30
    ld_ratio: float = 3.05  # Default L/D ratio for GNVR profile

class AirshipGeometry:
    def __init__(self, params: AirshipParameters):
        """
        Initialize airship geometry with explicit parameters.
        """
        self.params = params
        self._validate_parameters()
        self.D = self.params.diameter
        self._surface_area = None
        self._volume = None

    def _validate_parameters(self):
        """Validate airship parameters."""
        if self.params.length <= 0 or self.params.diameter <= 0:
            raise ValueError("Length and diameter must be positive.")
        if abs(self.params.length / self.params.diameter - self.params.ld_ratio) > 0.01:
            raise ValueError(f"Length-to-diameter ratio must be {self.params.ld_ratio} (GNVR profile).")
        if self.params.profile_type != "GNVR":
            raise ValueError("Profile type must be 'GNVR' for this project.")

    def get_gnvr_radius(self, x: np.ndarray) -> np.ndarray:
        """
        Compute GNVR profile radius at given x positions.
        """
        D = self.D
        y = np.zeros_like(x, dtype=float)

        # Region 1: 0 < x < 1.25D (nose)
        mask1 = (0 < x) & (x < 1.25 * D)
        y[mask1] = 0.5 * D * np.sqrt(np.clip(1 - ((x[mask1] - 1.25 * D) / (1.25 * D)) ** 2, 0, None))

        # Region 2: 1.25D <= x <= 2.875D (main body)
        mask2 = (1.25 * D <= x) & (x <= 2.875 * D)
        y[mask2] = np.sqrt(np.clip(16 * D**2 - (x[mask2] - 1.25 * D) ** 2, 0, None)) - 3.5 * D

        # Region 3: 2.875D <= x <= 3.05D (tail)
        mask3 = (2.875 * D <= x) & (x <= 3.05 * D)
        y[mask3] = np.sqrt(np.clip(0.1373 * D * (1.8 * D - (x[mask3] - 1.25 * D)), 0, None))

        return y

    def generate_surface_points(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate 3D surface points for the airship using GNVR profile."""
        x = np.linspace(0, self.params.length, self.params.integration_points)
        theta = np.linspace(0, 2 * np.pi, self.params.integration_points)
        X, Theta = np.meshgrid(x, theta)
        
        R = self.get_gnvr_radius(X)
        Y = R * np.cos(Theta)
        Z = R * np.sin(Theta)
        
        return X, Y, Z

    def generate_panel_positions(self) -> List[Dict]:
        """Generate solar panel positions on the upper surface within ±30° from top."""
        panels = []
        x = np.linspace(0, self.params.length, self.params.integration_points)
        R = self.get_gnvr_radius(x)
        
        x_positions = np.linspace(0.2 * self.params.length, 0.8 * self.params.length, 
                                 self.params.num_longitudinal_panels)
        phi_range = np.linspace(-np.pi/6, np.pi/6, self.params.num_circumferential_panels)
        
        dx = self.params.length / self.params.integration_points
        dtheta = 2 * np.pi / self.params.integration_points
        X, Theta = np.meshgrid(x, np.linspace(0, 2 * np.pi, self.params.integration_points))
        R_mesh = self.get_gnvr_radius(X)
        dA = R_mesh * dx * dtheta
        
        for x_pos in x_positions:
            idx = np.argmin(np.abs(x - x_pos))
            r = R[idx]
            for phi in phi_range:
                y = r * np.cos(phi)
                z = r * np.sin(phi)
                normal = np.array([0, np.cos(phi), np.sin(phi)])
                normal = normal / np.linalg.norm(normal)
                
                area = dA[idx, int((phi + np.pi/6) / (2 * np.pi / self.params.integration_points))]
                
                panels.append({
                    "position": (x_pos, y, z),
                    "normal_vector": normal,
                    "area": area,
                    "phi": phi,
                    "radius": r
                })
        
        return panels

    def calculate_surface_area(self) -> float:
        """Compute total surface area using numerical integration."""
        if self._surface_area is None:
            X, Y, Z = self.generate_surface_points()
            dX_dx, dX_dtheta = np.gradient(X)
            dY_dx, dY_dtheta = np.gradient(Y)
            dZ_dx, dZ_dtheta = np.gradient(Z)
            cross_product = np.cross(np.stack([dX_dx, dY_dx, dZ_dx], axis=-1),
                                   np.stack([dX_dtheta, dY_dtheta, dZ_dtheta], axis=-1))
            area_elements = np.linalg.norm(cross_product, axis=-1)
            self._surface_area = np.sum(area_elements)
        return self._surface_area

    def calculate_volume(self) -> float:
        """Compute total volume using numerical integration."""
        if self._volume is None:
            x = np.linspace(0, self.params.length, self.params.integration_points)
            r = self.get_gnvr_radius(x)
            self._volume = np.pi * np.trapz(r**2, x)
        return self._volume

if __name__ == "__main__":
    params = AirshipParameters(length=14.0, diameter=4.6)
    airship = AirshipGeometry(params)
    print(f"Surface Area: {airship.calculate_surface_area():.2f} m²")
    print(f"Volume: {airship.calculate_volume():.2f} m³")
    
    panels = airship.generate_panel_positions()
    total_panel_area = sum(panel['area'] for panel in panels)
    print(f"Number of panels: {len(panels)}")
    print(f"Total panel area: {total_panel_area:.2f} m²")