import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Define GNVR profile function
def gnvr_y(x, D):
    """
    Computes the y-coordinates for the GNVR profile of the airship.
    """
    y = np.zeros_like(x)

    # First region (0 < x < 1.25 * D)
    mask1 = (0 < x) & (x < 1.25 * D)
    y[mask1] = 0.5 * D * np.sqrt(np.clip(1 - ((x[mask1] - 1.25 * D) / (1.25 * D)) ** 2, 0, None))

    # Second region (1.25 * D <= x <= 2.875 * D)
    mask2 = (1.25 * D <= x) & (x <= 2.875 * D)
    y[mask2] = np.sqrt(np.clip(16 * D**2 - (x[mask2] - 1.25 * D) ** 2, 0, None)) - 3.5 * D

    # Third region (2.875 * D <= x <= 3.05 * D)
    mask3 = (2.875 * D <= x) & (x <= 3.05 * D)
    y[mask3] = np.sqrt(np.clip(0.1373 * D * (1.8 * D - (x[mask3] - 1.25 * D)), 0, None))

    return y

# Generate the 3D airship surface
def airship_surface(D, num_points=100):
    """
    Generates 3D coordinates of the airship surface using revolution of GNVR profile.
    """
    x = np.linspace(0, 3.05 * D, num_points)
    theta = np.linspace(0, 2 * np.pi, num_points)
    X, Theta = np.meshgrid(x, theta)
    
    Y = gnvr_y(X, D)
    Z = Y * np.sin(Theta)  # Circular revolution
    Y = Y * np.cos(Theta)
    
    return X, Y, Z

# Compute normal vectors using cross-product method
def compute_normals(X, Y, Z):
    """
    Computes surface normal vectors using cross products of tangent vectors.
    """
    dX_x, dX_y = np.gradient(X)
    dY_x, dY_y = np.gradient(Y)
    dZ_x, dZ_y = np.gradient(Z)

    # Compute cross product of tangent vectors
    N_x = dY_x * dZ_y - dZ_x * dY_y
    N_y = dZ_x * dX_y - dX_x * dZ_y
    N_z = dX_x * dY_y - dY_x * dX_y
    
    # Compute magnitude and avoid division by zero
    norm = np.sqrt(N_x**2 + N_y**2 + N_z**2)
    norm[norm < 1e-8] = 1e-8  # Prevent division by zero

    # Normalize the normal vectors
    N_x /= norm
    N_y /= norm
    N_z /= norm

    return np.stack((N_x, N_y, N_z), axis=-1)

# Compute incident angles with the sun
def compute_sun_angles(normals):
    """
    Computes the angles between normal vectors and sunlight (assuming sun at zenith).
    """
    sun_vector = np.array([0, 0, 1])  # Sunlight direction (directly downward)
    dot_product = np.einsum('ijk,k->ij', normals, sun_vector)  # Dot product
    dot_product = np.clip(dot_product, -1, 1)  # Ensure values stay within valid range
    angles = np.arccos(dot_product) * 180 / np.pi  # Convert to degrees
    return angles

# Compute available solar-exposed area
def compute_available_area(X, Y, Z, normals, angles, angle_threshold):
    """
    Computes the surface area where the normal angle with the sun is below the threshold.
    """
    dX_x, dX_y = np.gradient(X)
    dY_x, dY_y = np.gradient(Y)
    dZ_x, dZ_y = np.gradient(Z)

    # Compute surface patch area using cross product magnitude
    dA_x = dY_x * dZ_y - dZ_x * dY_y
    dA_y = dZ_x * dX_y - dX_x * dZ_y
    dA_z = dX_x * dY_y - dY_x * dX_y
    dA = np.sqrt(dA_x**2 + dA_y**2 + dA_z**2)

    # Sum up the areas where the sunlight condition is met
    valid_area = np.sum(dA[angles < angle_threshold])
    
    return valid_area

# Visualization
def plot_airship(X, Y, Z, normals, angles, angle_threshold):
    """
    Plots the airship 3D model and highlights the areas that receive direct sunlight efficiently.
    """
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Plot airship surface
    ax.plot_surface(X, Y, Z, facecolors=plt.cm.viridis(angles / angles.max()), alpha=0.7)

    # Plot normal vectors (subsampled)
    step = max(1, len(X) // 20)
    ax.quiver(X[::step, ::step], Y[::step, ::step], Z[::step, ::step],
              normals[::step, ::step, 0], normals[::step, ::step, 1], normals[::step, ::step, 2], 
              length=0.05 * np.max(X), color='r')

    # Highlight the useful area
    mask = angles < angle_threshold
    ax.scatter(X[mask], Y[mask], Z[mask], color='yellow', s=5, label="Effective Solar Area")

    # Labels
    ax.set_xlabel("X-axis (Length)")
    ax.set_ylabel("Y-axis (Width)")
    ax.set_zlabel("Z-axis (Height)")
    ax.set_title("GNVR Airship Profile & Sunlight Interaction")
    ax.legend()
    plt.show()

# Main function to run the simulation
def run_simulation(D, angle_threshold):
    X, Y, Z = airship_surface(D)
    normals = compute_normals(X, Y, Z)
    angles = compute_sun_angles(normals)
    available_area = compute_available_area(X, Y, Z, normals, angles, angle_threshold)
    
    print(f"Total useful solar area where angle < {angle_threshold}°: {available_area:.4f} square units")
    
    # Visualization
    plot_airship(X, Y, Z, normals, angles, angle_threshold)

# Run the simulation with user-defined D and angle threshold
if __name__ == "__main__":
    D = float(input("Enter the airship diameter (D): "))
    angle_threshold = 30
    run_simulation(D, angle_threshold)