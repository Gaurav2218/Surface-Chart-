"""
3D Surface Chart Generator
Creates a high-quality 3D surface chart from Excel data for PowerPoint presentations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import griddata
import warnings

def read_and_parse_data(file_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read Excel file and parse ND,D ratios, Return, and Calmar values.
    
    Args:
        file_path: Path to Excel file
        
    Returns:
        Tuple of (x_coords, y_coords, z_coords) for surface plotting
    """
    # Read Excel file
    df = pd.read_excel(file_path)
    
    # Extract data from the relevant columns
    # ND,D column contains ratios like "0.1,0.9" - we'll use the first value as X
    nd_d_values = df['ND,D'].dropna()
    return_values = df['Return'].dropna()
    calmar_values = df['Calmar'].dropna()
    
    # Parse ND,D ratios to extract ND values (first number before comma)
    x_coords = []
    for ratio_str in nd_d_values:
        if isinstance(ratio_str, str) and ',' in ratio_str:
            nd_value = float(ratio_str.split(',')[0])
            x_coords.append(nd_value)
        else:
            # Handle edge cases
            x_coords.append(0.0)
    
    # Convert to numpy arrays
    x_coords = np.array(x_coords)
    y_coords = return_values.values
    z_coords = calmar_values.values
    
    print(f"Data points: {len(x_coords)}")
    print(f"X range: {x_coords.min():.2f} to {x_coords.max():.2f}")
    print(f"Y range: {y_coords.min():.2f} to {y_coords.max():.2f}")
    print(f"Z range: {z_coords.min():.2f} to {z_coords.max():.2f}")
    
    return x_coords, y_coords, z_coords

def interpolate_surface(x_coords: np.ndarray, y_coords: np.ndarray, z_coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Interpolate sparse data points into a dense 3D surface grid.
    Uses a simpler approach for sparse data.
    
    Args:
        x_coords: X coordinates (ND values)
        y_coords: Y coordinates (Return values)
        z_coords: Z coordinates (Calmar values)
        
    Returns:
        Tuple of (X_grid, Y_grid, Z_grid) for surface plotting
    """
    # Create a regular grid covering the data range
    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()
    
    # Add small padding to avoid edge issues
    x_padding = (x_max - x_min) * 0.1
    y_padding = (y_max - y_min) * 0.1
    
    x_min -= x_padding
    x_max += x_padding
    y_min -= y_padding
    y_max += y_padding
    
    # Create grid
    grid_size = 30  # Smaller grid for better performance
    x_grid = np.linspace(x_min, x_max, grid_size)
    y_grid = np.linspace(y_min, y_max, grid_size)
    X_grid, Y_grid = np.meshgrid(x_grid, y_grid)
    
    # Use nearest neighbor interpolation for sparse data
    points = np.column_stack((x_coords, y_coords))
    Z_grid = griddata(points, z_coords, (X_grid, Y_grid), method='nearest', fill_value=np.nan)
    
    # Apply simple smoothing to make the surface more continuous
    from scipy.ndimage import gaussian_filter
    Z_grid = gaussian_filter(Z_grid, sigma=1.0)
    
    return X_grid, Y_grid, Z_grid

def create_surface_chart(X_grid: np.ndarray, Y_grid: np.ndarray, Z_grid: np.ndarray, 
                        x_coords: np.ndarray, y_coords: np.ndarray, z_coords: np.ndarray) -> None:
    """
    Create and save a high-quality 3D surface chart.
    
    Args:
        X_grid, Y_grid, Z_grid: Grid data for surface
        x_coords, y_coords, z_coords: Original data points
    """
    # Set up the figure optimized for PowerPoint slides (smaller size, higher DPI)
    fig = plt.figure(figsize=(10, 7.5), dpi=600)
    ax = fig.add_subplot(111, projection='3d')
    
    # Create surface plot with grey colormap and enhanced quality for scaling
    surface = ax.plot_surface(X_grid, Y_grid, Z_grid, 
                             cmap='Greys', 
                             alpha=0.9,
                             linewidth=0.2,
                             antialiased=True,
                             shade=True,
                             rasterized=False)
    
    # Add original data points as scatter plot
    ax.scatter(x_coords, y_coords, z_coords, 
              color='red', s=50, alpha=0.9, edgecolors='black', linewidth=1)
    
    # Customize the plot with fonts optimized for PowerPoint scaling
    ax.set_xlabel('ND/D', fontsize=12, fontweight='bold')
    ax.set_ylabel('Return', fontsize=12, fontweight='bold')
    ax.set_zlabel('Calmar', fontsize=12, fontweight='bold')
    
    # Set title with smaller font and reduced padding
    ax.set_title('ND/D vs Return vs Calmar', 
                fontsize=14, fontweight='bold', pad=10)
    
    # Improve viewing angle to see surface slope more clearly
    ax.view_init(elev=20, azim=60)
    
    # Add colorbar with tighter spacing
    cbar = fig.colorbar(surface, ax=ax, shrink=0.5, aspect=20, pad=0.1)
    cbar.set_label('Calmar', fontsize=12, fontweight='bold', labelpad=10)
    
    # Set axis limits with some padding
    ax.set_xlim(X_grid.min(), X_grid.max())
    ax.set_ylim(Y_grid.min(), Y_grid.max())
    ax.set_zlim(Z_grid.min(), Z_grid.max())
    
    # Improve grid appearance
    ax.grid(True, alpha=0.3)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    
    # Set pane colors
    ax.xaxis.pane.set_edgecolor('gray')
    ax.yaxis.pane.set_edgecolor('gray')
    ax.zaxis.pane.set_edgecolor('gray')
    ax.xaxis.pane.set_alpha(0.1)
    ax.yaxis.pane.set_alpha(0.1)
    ax.zaxis.pane.set_alpha(0.1)
    
    # Adjust layout with more space for colorbar and save with PowerPoint-optimized quality
    plt.tight_layout()
    plt.subplots_adjust(right=0.75)  # Make more room for colorbar
    plt.savefig('surface_chart.png', dpi=600, bbox_inches='tight', 
                facecolor='white', edgecolor='none', pad_inches=0.3)
    
    print("Surface chart saved as 'surface_chart.png'")
    print("Image resolution: 600 DPI (PowerPoint-optimized size and quality)")

def main():
    """Main function to generate the 3D surface chart."""
    try:
        # Suppress warnings for cleaner output
        warnings.filterwarnings('ignore')
        
        print("Reading Excel data...")
        x_coords, y_coords, z_coords = read_and_parse_data('chart.xlsx')
        
        print("Interpolating surface...")
        X_grid, Y_grid, Z_grid = interpolate_surface(x_coords, y_coords, z_coords)
        
        print("Creating 3D surface chart...")
        create_surface_chart(X_grid, Y_grid, Z_grid, x_coords, y_coords, z_coords)
        
        print("SUCCESS: 3D Surface chart generated successfully!")
        print("Output file: surface_chart.png")
        
    except Exception as e:
        print(f"ERROR: Error generating chart: {e}")
        raise

if __name__ == "__main__":
    main()
