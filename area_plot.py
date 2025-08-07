import numpy as np
import matplotlib.pyplot as plt
from area_calculation import airship_surface, compute_normals, compute_sun_angles, compute_available_area

def generate_surface_area_data(diameters, threshold_angle):
    """
    Generate accurate surface area data for different airship lengths based on diameters.
    :param diameters: List of diameters to compute length (L = 3.05 * D).
    :param threshold_angle: The angle threshold for exposed surface calculation.
    :return: List of (length, exposed_surface_area) tuples.
    """
    data_points = []
    
    for D in diameters:
        L = 3.05 * D  # Calculate length of the airship
        
        # Generate airship surface mesh
        X, Y, Z = airship_surface(D)

        # Compute normal vectors at surface points
        normals = compute_normals(X, Y, Z)

        # Compute sunlight angles with respect to normals
        angles = compute_sun_angles(normals)

        # Compute the exposed surface area based on threshold angle
        exposed_area = compute_available_area(X, Y, Z, normals, angles, np.radians(threshold_angle))
        
        data_points.append((L, exposed_area))
    
    return data_points

def plot_surface_area_vs_length(data_points, threshold_angle):
    """
    Plot the relationship between airship length and exposed surface area.
    :param data_points: List of (length, exposed_surface_area) tuples.
    :param threshold_angle: The angle threshold for plot title.
    """
    lengths, surface_areas = zip(*data_points)
    
    plt.figure(figsize=(10, 6))
    plt.plot(lengths, surface_areas, marker='o', linestyle='-', color='b', label='Exposed Surface Area')
    plt.xlabel('Airship Length (m)')
    plt.ylabel('Exposed Surface Area (m²)')
    plt.title(f'Exposed Surface Area vs Airship Length (Threshold Angle: {threshold_angle}°)')
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    diameters = np.linspace(10, 50, 10)  # Example range of diameters from 10m to 50m
    threshold_angle = 30  # Example threshold angle in degrees
    
    data_points = generate_surface_area_data(diameters, threshold_angle)
    plot_surface_area_vs_length(data_points, threshold_angle)
