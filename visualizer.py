import matplotlib.pyplot as plt
import numpy as np
from terrain import TerrainMap

def plot_terrain_with_paths(
    terrain: TerrainMap,
    paths_dict: dict[str, list[tuple[float, float]]],
    save_path: str | None = None,
):
    """
    Draw 3D data and multi paths
    
    Args:
        terrain: instance of TerrainMap
        paths_dict: dict {'algorithm name': path_list} 
        save_path: optional filepath to save the figure
    """
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_subplot(111, projection='3d')

    x = np.arange(terrain.width)
    y = np.arange(terrain.height)
    X, Y = np.meshgrid(x, y)
    
    Z = terrain.data.T

    # Render terrain surface
    surf = ax.plot_surface(X, Y, Z, cmap='terrain', alpha=0.55, linewidth=0, antialiased=False)
    cbar = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=6, pad=0.08)
    cbar.set_label('Height (m)')

    # Distinct color palette and line styles for high contrast & visibility
    colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#a65628', '#f781bf', '#00d2d3', '#54a0ff']
    linestyles = ['-', '--', '-.', ':']

    start_drawn = False

    for idx, (path_name, path) in enumerate(paths_dict.items()):
        if not path:
            continue
        
        path_x = [p[0] for p in path]
        path_y = [p[1] for p in path]
        
        # Slightly offset Z height per path so overlapping lines remain fully visible
        z_offset = 0.25 + (idx * 0.08)
        path_z = [terrain.get_height_continuous(p[0], p[1]) + z_offset for p in path]
        
        color = colors[idx % len(colors)]
        ls = linestyles[idx % len(linestyles)]
        
        ax.plot(
            path_x, path_y, path_z,
            label=path_name,
            color=color,
            linestyle=ls,
            linewidth=2.8,
            marker='o',
            markersize=3.5,
            alpha=0.9,
        )
        
        if not start_drawn:
            ax.scatter(path_x[0], path_y[0], path_z[0], color='black', s=100, marker='s', label='Start', zorder=10)
            ax.scatter(path_x[-1], path_y[-1], path_z[-1], color='gold', s=180, marker='*', label='Goal', zorder=10, edgecolors='black')
            start_drawn = True

    ax.set_title("Quadruped Robot Path Planning Comparison", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis (Height)')
    ax.set_box_aspect((1, 1, 0.2))

    ax.view_init(elev=60, azim=-55)

    # Place legend neatly at the bottom across multiple columns
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        fontsize='small',
        frameon=True,
        facecolor='white',
        edgecolor='gray',
    )

    plt.tight_layout(rect=[0, 0.10, 1, 0.96])

    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"3D path visualization saved to: {save_path}")

    plt.show()