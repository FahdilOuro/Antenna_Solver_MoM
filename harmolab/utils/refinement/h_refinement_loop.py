from harmolab.src.scattering_algorithm.scattering_algorithm import scattering_algorithm
from harmolab.src.radiation_algorithm.radiation_algorithm import radiation_algorithm
from harmolab.utils.refinement.error_estimator   import compute_error_estimation
from harmolab.utils.mesh.gmsh_function import extract_ModelMsh_to_mat, extract_msh_to_mat
from harmolab.utils.refinement.h_refinement_func import *


def _surface_current_density(out):
    """|J| per triangle from either solver: radiation_algorithm returns a
    RadiationResult, scattering_algorithm a tuple whose 4th item is |J|."""
    if hasattr(out, "surface_current_density"):
        return out.surface_current_density
    return out[3]


def run_refinement_cycle(solver_function, config, grid_points, r_vicinity, path, **solver_kwargs):
    """
    Executes the iterative mesh refinement loop with a flexible solver function.

    Args:
        solver_function: The physics solver to use (scattering_algorithm or radiation_algorithm).
        config: SimpleNamespace containing max_iterations, threshold_percentage, etc.
        grid_points: The static background grid coordinates.
        r_vicinity: The radius used for KDTree spatial lookups.
        path: SimpleNamespace containing file paths (msh, geo, mat).
        **solver_kwargs: All keyword arguments needed by the solver function.
                        For scattering: frequency, wave_incident_direction, polarization
                        For radiation: frequency, ports, voltages (harmolab.utils.ports), etc.
    """
    show_image = True

    # Initialize the mesh size array based on the number of grid points
    sizes = np.ones(len(grid_points)) * config.initial_mesh_size

    # Pre-compute KDTree outside the loop as grid_points are static
    # This significantly improves performance at each iteration
    # Map mesh errors to the background grid
    grid_tree = KDTree(grid_points)

    # Initial solver run to get the first surface current density
    surface_current_density = _surface_current_density(
        solver_function(path, show=show_image, **solver_kwargs))

    for i in range(config.max_iterations):
        print(f"\n>>> Starting Iteration {i + 1}/{config.max_iterations}")

        # 1. Element Selection
        centroids = get_mesh_centroids(path.msh)

        # Estimate errors based on surface current density
        # errors = simple_estimation(surface_current_density)

        errors = compute_error_estimation(path.mat, surface_current_density)

        # 3. Calculate the threshold using the percentile function
        # To get the TOP 20%, we need to find the 80th percentile (100 - 20)
        # This is much faster than sorting the array manually
        threshold = np.percentile(errors, (1 - config.threshold_percentage) * 100)

        # Identify elements exceeding the error threshold
        high_error_indices = np.where(errors > threshold)[0]
        candidates = centroids[high_error_indices]

        affected_nested = grid_tree.query_ball_point(candidates, r_vicinity)

        # Flatten the list and get unique indices of grid points to refine
        g_selected_idx = np.unique([idx for sublist in affected_nested for idx in sublist]).astype(int)
        if g_selected_idx.size == 0:
            print("Warning: No points selected for refinement. Stopping early.")
            break

        # 3. Update Sizes (In-place modification of the sizes array)
        for idx in g_selected_idx:
            # Each point tracks its own refinement history
            sizes[idx] *= config.refinement_factor_gamma

        # 4. Generate Refined Mesh
        gmsh.initialize()
        gmsh.model.add(f"Iteration_{i+1}")
        setup_performance_config()

        # Apply the refinement logic
        define_mesh_by_grid_refined(path.geo, grid_points, sizes, config.initial_mesh_size)

        # Save and export the model
        gmsh.write(path.msh) # change remsh by msh
        extract_ModelMsh_to_mat(path.mat)
        gmsh.finalize()

        """# 5. Show image on last iteration
        if i == config.max_iterations - 1:
            show_image = True"""

        # 6. Run Physics Solver on the new mesh
        surface_current_density = _surface_current_density(
            solver_function(path, show=show_image, **solver_kwargs))

        # 7. Logging Statistics
        old_sizes = sizes.copy()
        sizes_changed = np.sum(sizes != old_sizes)
        print(f"Points refined in this step: {len(g_selected_idx)}")
        print(f"Total modified points in grid: {sizes_changed}")
        print(f"Size range: [{sizes.min():.6f}, {sizes.max():.6f}]")

    print("\n>>> Refinement process completed.")

def run_scattering_refinement(config, grid_points, r_vicinity, path,
                               frequency, wave_incident_direction, polarization):
    """
    Wrapper for scattering-based refinement.
    """
    return run_refinement_cycle(
        solver_function=scattering_algorithm,
        config=config,
        grid_points=grid_points,
        r_vicinity=r_vicinity,
        path=path,
        frequency=frequency,
        wave_incident_direction=wave_incident_direction,
        polarization=polarization
    )


# Example 2: Using radiation algorithm
def run_radiation_refinement(config, grid_points, r_vicinity, path, frequency, ports, voltages,
                              load_lumped_elements=False, LoadPoint=None,
                              LoadValue=None, LoadDir=None):
    """
    Wrapper for radiation-based refinement.

    ports, voltages : as for radiation_algorithm (port specifications from
    harmolab.utils.ports and one complex voltage per port). The ports are placed
    again on every refined mesh.
    """
    return run_refinement_cycle(
        solver_function=radiation_algorithm,
        config=config,
        grid_points=grid_points,
        r_vicinity=r_vicinity,
        path=path,
        frequency=frequency,
        ports=ports,
        voltages=voltages,
        load_lumped_elements=load_lumped_elements,
        LoadPoint=LoadPoint,
        LoadValue=LoadValue,
        LoadDir=LoadDir
    )
