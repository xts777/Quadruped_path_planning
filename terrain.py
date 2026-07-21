import math
import numpy as np
# pyrefly: ignore [missing-import]
import noise

class TerrainMap:
    """
    A class to represent and generate a 2.5D height map using Perlin noise.
    Supports both discrete (grid-based) and continuous (interpolated) height queries.
    """
    def __init__(self, width: int, height: int, noise_scale: float, max_height: float = 10.0):
        """
        Initializes the TerrainMap.

        Args:
            width (int): The number of grid cells along the x-axis.
            height (int): The number of grid cells along the y-axis.
            noise_scale (float): The scale of the Perlin noise. Larger values create smoother terrain.
            max_height (float): A multiplier to scale the noise output to a desired physical height range.
        """
        self.width = width
        self.height = height
        self.noise_scale = noise_scale
        self.max_height = max_height

        self.data = self._generate_terrain()

    def _generate_terrain(self) -> np.ndarray:
        """
        Generates the height map using 2D Perlin noise.
        """
        terrain_map = np.zeros((self.width, self.height))
        for x in range(self.width):
            for y in range(self.height):
                # The noise library typically returns values roughly between -1.0 and 1.0.
                # We scale it by max_height to give it physical meaning (e.g., meters).
                # Adding an offset (e.g., base=0) or adjusting octaves can add more detail.
                raw_noise = noise.pnoise2(
                    x / self.noise_scale, 
                    y / self.noise_scale, 
                    octaves=4,        # Adds details (roughness)
                    persistence=0.5,  # Amplitude multiplier for each octave
                    lacunarity=2.0    # Frequency multiplier for each octave
                )
                terrain_map[x, y] = raw_noise * self.max_height
                
        return terrain_map
    
    def get_height_discrete(self, x: int, y: int) -> float:
        """
        Returns the exact height at a specific integer grid coordinate.
        Returns infinity (or a large penalty) if the coordinate is out of bounds,
        treating the edge of the map as an impassable wall.
        """
        if 0 <= x < self.width and 0 <= y < self.height:
            # We return float because even in a discrete grid, the height value is continuous.
            return float(self.data[x, y])
        else:
            return float('inf') # Out of bounds
    
    def get_height_continuous(self, x: float, y: float) -> float:
        """
        Returns the interpolated height at any continuous coordinate (x, y) 
        using Bilinear Interpolation.
        """
        # Check if the point is strictly within the map bounds.
        if not (0 <= x < self.width - 1 and 0 <= y < self.height - 1):
             return float('inf')

        # Identify the 4 surrounding grid points
        x1 = math.floor(x)
        x2 = x1 + 1
        y1 = math.floor(y)
        y2 = y1 + 1

        # Get the heights at the 4 grid corners
        #   (x1, y2) ---- (x2, y2)
        #      |             |
        #   (x1, y1) ---- (x2, y1)
        q11 = self.data[x1, y1]
        q21 = self.data[x2, y1]
        q12 = self.data[x1, y2]
        q22 = self.data[x2, y2]

        # Calculate fractional distances (weights)
        wx = x - x1
        wy = y - y1

        # Interpolate along the X-axis first
        r1 = (1.0 - wx) * q11 + wx * q21
        r2 = (1.0 - wx) * q12 + wx * q22

        # Interpolate along the Y-axis using the results from X-interpolation
        final_height = (1.0 - wy) * r1 + wy * r2

        return float(final_height)

if __name__ == "__main__":
    terrain_map = TerrainMap(100, 100, 20)
    print(terrain_map.get_height_discrete(50, 50))
    print(terrain_map.get_height_continuous(50.5, 50.5))

    import matplotlib.pyplot as plt
    plt.imshow(terrain_map.data, cmap='gray', origin='lower')
    plt.colorbar(label='Height')
    plt.title('Terrain Map')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.show()