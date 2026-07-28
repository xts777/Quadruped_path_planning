import matplotlib.pyplot as plt
import numpy as np
from terrain import TerrainMap

def plot_terrain_with_paths(terrain: TerrainMap, paths_dict: dict[str, list[tuple[float, float]]]):
    """
    Draw 3D data and multi paths
    
    Args:
        terrain: instance of TerrainMap
        paths_dict: dict {'algorithm name': path_list} 
                    example: {'A*': [(0,0), (1,1), ...], 'CMA-ES': [...]}
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    x = np.arange(terrain.width)
    y = np.arange(terrain.height)
    X, Y = np.meshgrid(x, y)
    
    Z = terrain.data.T

    surf = ax.plot_surface(X, Y, Z, cmap='terrain', alpha=0.6, linewidth=0, antialiased=False)
    fig.colorbar(surf, shrink=0.5, aspect=5, label='Height (m)')

    colors = ['red', 'blue', 'magenta', 'orange', 'cyan', 'green', 'purple', 'brown', 'olive', 'teal']
    
    for idx, (path_name, path) in enumerate(paths_dict.items()):
        if not path:
            continue
        
        path_x = [p[0] for p in path]
        path_y = [p[1] for p in path]
        
        path_z = [terrain.get_height_continuous(p[0], p[1]) + 0.2 for p in path]
        
        color = colors[idx % len(colors)]
        
        ax.plot(path_x, path_y, path_z, label=path_name, color=color, linewidth=2.5, marker='.', markersize=3)
        
        if idx == 0:
            ax.scatter(path_x[0], path_y[0], path_z[0], color='black', s=80, marker='s', label='Start', zorder=5)
            ax.scatter(path_x[-1], path_y[-1], path_z[-1], color='gold', s=150, marker='*', label='Goal', zorder=5)

    ax.set_title("Quadruped Robot Path Planning Comparison")
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis (Height)')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2, fontsize='small')

    ax.set_box_aspect((1, 1, 0.1))
    plt.tight_layout()

    plt.show()