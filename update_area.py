import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy import integrate
import plotly.graph_objects as go

# GNVR profile function (unchanged)
def gnvr_y(x, D):
    """
    Computes the y-coordinates for the GNVR profile of the airship.
    """
    y = np.zeros_like(x)
    mask1 = (0 < x) & (x < 1.25 * D)
    y[mask1] = 0.5 * D * np.sqrt(np.clip(1 - ((x[mask1] - 1.25 * D) / (1.25 * D)) ** 2, 0, None))
    mask2 = (1.25 * D <= x) & (x <= 2.875 * D)
    y[mask2] = np.sqrt(np.clip(16 * D**2 - (x[mask2] - 1.25 * D) ** 2, 0, None)) - 3.5 * D
    mask3 = (2.875 * D <= x) & (x <= 3.05 * D)
    y[mask3] = np.sqrt(np.clip(0.1373 * D * (1.8 * D - (x[mask3] - 1.25 * D)), 0, None))
    return y

# Generate airship surface (unchanged)
def airship_surface(D, num_points=200):
    """
    Generates 3D coordinates of the airship surface using revolution of GNVR profile.
    """
    x = np.linspace(0, 3.05 * D, num_points)
    theta = np.linspace(0, 2 * np.pi, num_points)
    X, Theta = np.meshgrid(x, theta)
    Y = gnvr_y(X, D)
    Z = Y * np.sin(Theta)
    Y = Y * np.cos(Theta)
    return X, Y, Z

# Compute normal vectors (unchanged)
def compute_normals(X, Y, Z):
    """
    Computes surface normal vectors using cross products of tangent vectors.
    """
    dX_x, dX_y = np.gradient(X)
    dY_x, dY_y = np.gradient(Y)
    dZ_x, dZ_y = np.gradient(Z)
    N_x = dY_x * dZ_y - dZ_x * dY_y
    N_y = dZ_x * dX_y - dX_x * dZ_y
    N_z = dX_x * dY_y - dY_x * dX_y
    norm = np.sqrt(N_x**2 + N_y**2 + N_z**2)
    norm[norm < 1e-8] = 1e-8
    N_x /= norm
    N_y /= norm
    N_z /= norm
    return np.stack((N_x, N_y, N_z), axis=-1)

# Updated function: Arrange solar panels with user-specified angles
def arrange_solar_panels(D, cell_length, cell_breadth, n_cells, m_lines, angles_deg, spacing, mid_cell_distance):
    """
    Arrange n solar cells axially and m lines circumferentially at user-specified angles on the GNVR airship.
    Ensures the middle of each cell line is at the specified angle and checks for overlap.
    
    Parameters:
    - D: Airship diameter (m)
    - cell_length: Length of one solar cell (along x-axis, m)
    - cell_breadth: Breadth of one solar cell (along circumference, m)
    - n_cells: Number of cells along the axial direction
    - m_lines: Number of circumferential lines
    - angles_deg: List of angles in degrees (must match m_lines in length)
    - spacing: Spacing between consecutive cells (m)
    - mid_cell_distance: Distance of middle cell of top line from front (m)
    
    Returns:
    - panel_positions: List of (x, y, z) coordinates for panel centers
    - panel_normals: List of normal vectors for each panel
    - total_area: Total area covered by panels (m²)
    """
    total_length = 3.05 * D  # Airship length
    cell_area = cell_length * cell_breadth
    total_panel_length = n_cells * cell_length + (n_cells - 1) * spacing
    
    # Validate axial placement
    if total_panel_length > total_length:
        raise ValueError(f"Total panel length ({total_panel_length:.2f}m) exceeds airship length ({total_length:.2f}m)")
    if mid_cell_distance < total_panel_length / 2 or mid_cell_distance > total_length - total_panel_length / 2:
        raise ValueError(f"Mid-cell distance ({mid_cell_distance:.2f}m) places panels outside airship bounds")
    
    # Validate angle input
    if len(angles_deg) != m_lines:
        raise ValueError(f"Number of angles ({len(angles_deg)}) must match m_lines ({m_lines})")

    # Axial positions (centered around mid_cell_distance)
    mid_idx = (n_cells - 1) / 2
    x_starts = mid_cell_distance - mid_idx * (cell_length + spacing)
    x_positions = [x_starts + i * (cell_length + spacing) for i in range(n_cells)]

    # Convert angles to radians
    angles_rad = np.array(angles_deg) * np.pi / 180
    
    # Generate surface for accurate positioning
    x_fine = np.linspace(0, total_length, 1000)
    r_fine = gnvr_y(x_fine, D)
    
    # Check for overlap
    panel_positions = []
    panel_normals = []
    X, Y, Z = airship_surface(D)
    normals = compute_normals(X, Y, Z)
    
    for i, theta in enumerate(angles_rad):
        # Calculate angular width of panel at average x-position
        avg_x_idx = np.argmin(np.abs(x_fine - (x_starts + total_panel_length / 2)))
        r_avg = r_fine[avg_x_idx]
        angular_width = 2 * np.arctan(cell_breadth / (2 * r_avg))  # Angular extent of panel
        
        # Check overlap with previous angle
        if i > 0:
            angle_diff = abs(theta - angles_rad[i-1])
            min_required_diff = angular_width + 0.01  # Small buffer
            if angle_diff < min_required_diff:
                raise ValueError(f"Overlap detected between angles {angles_deg[i-1]}° and {angles_deg[i]}°: "
                                 f"Required separation {np.degrees(min_required_diff):.2f}°, actual {np.degrees(angle_diff):.2f}°")

        for x_pos in x_positions:
            # Find closest x index on fine grid
            x_idx = np.argmin(np.abs(x_fine - x_pos))
            r = r_fine[x_idx]
            y = r * np.cos(theta)
            z = r * np.sin(theta)
            
            # Interpolate normal vector
            x_grid_idx = int(x_pos / total_length * (X.shape[1] - 1))
            theta_grid_idx = int((theta + np.pi) / (2 * np.pi) * (X.shape[0] - 1))
            normal = normals[theta_grid_idx, x_grid_idx]
            
            panel_positions.append((x_pos, y, z))
            panel_normals.append(normal)

    total_area = cell_area * n_cells * m_lines
    return panel_positions, panel_normals, total_area

# Compute total surface area
def compute_total_surface_area(D):
    """
    Computes total airship surface area using numerical integration.
    """
    x = np.linspace(0, 3.05 * D, 1000)
    r = gnvr_y(x, D)
    integrand = 2 * np.pi * r * np.sqrt(1 + np.gradient(r, x)**2)
    total_area = integrate.trapz(integrand, x)
    return total_area

# Visualization with Plotly
def visualize_panels(D, panel_positions, panel_normals, cell_length, cell_breadth, total_area, angles_deg):
    """
    Visualizes the airship and solar panels using Plotly for high accuracy.
    """
    X, Y, Z = airship_surface(D)
    fig = go.Figure(data=[go.Surface(x=X, y=Y, z=Z, opacity=0.7, colorscale='Greys')])
    
    for (x, y, z), normal in zip(panel_positions, panel_normals):
        dx = cell_length / 2
        dy = cell_breadth / 2 * normal[1]
        dz = cell_breadth / 2 * normal[2]
        corners_x = [x - dx, x + dx, x + dx, x - dx]
        corners_y = [y - dy, y - dy, y + dy, y + dy]
        corners_z = [z - dz, z - dz, z + dz, z + dz]
        
        fig.add_trace(go.Mesh3d(
            x=corners_x, y=corners_y, z=corners_z,
            i=[0, 0], j=[1, 2], k=[2, 3],
            color='yellow', opacity=0.9
        ))
    
    fig.update_layout(
        title=f"GNVR Airship with Solar Panels (Total Area: {total_area:.2f} m², Angles: {', '.join(map(str, angles_deg))})",
        scene=dict(
            xaxis_title="X (Length, m)",
            yaxis_title="Y (Width, m)",
            zaxis_title="Z (Height, m)"
        ),
        width=800, height=800
    )
    fig.show()

# Updated main simulation function
def run_simulation(D, cell_length, cell_breadth, n_cells, m_lines, angles_deg, spacing, mid_cell_distance):
    """
    Runs the simulation with user-specified number of lines and angles.
    """
    total_surface_area = compute_total_surface_area(D)
    print(f"Total Airship Surface Area: {total_surface_area:.2f} m²")
    
    panel_positions, panel_normals, total_panel_area = arrange_solar_panels(
        D, cell_length, cell_breadth, n_cells, m_lines, angles_deg, spacing, mid_cell_distance
    )
    print(f"Total Solar Panel Area: {total_panel_area:.2f} m²")
    print(f"Number of Panels: {n_cells * m_lines}")
    print(f"Coverage Fraction: {total_panel_area / total_surface_area:.3f}")
    print(f"Angles Used: {', '.join(map(str, angles_deg))}")
    
    visualize_panels(D, panel_positions, panel_normals, cell_length, cell_breadth, total_panel_area, angles_deg)

if __name__ == "__main__":
    # User inputs
    D = float(input("Enter the airship diameter (D, m): "))
    cell_length = float(input("Enter solar cell length (m): "))
    cell_breadth = float(input("Enter solar cell breadth (m): "))
    n_cells = int(input("Enter number of cells axially (n): "))
    m_lines = int(input("Enter number of circumferential lines (m): "))
    angles_input = input(f"Enter {m_lines} angles in degrees (comma-separated, e.g., -15,-10,0,10,15): ")
    angles_deg = [float(a.strip()) for a in angles_input.split(',')]
    spacing = float(input("Enter spacing between consecutive cells (m): "))
    mid_cell_distance = float(input("Enter distance of middle cell from front (m): "))
    
    run_simulation(D, cell_length, cell_breadth, n_cells, m_lines, angles_deg, spacing, mid_cell_distance)