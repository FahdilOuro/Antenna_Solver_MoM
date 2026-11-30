from dataclasses import dataclass

from harmolab.rwg.rwg1 import *
from harmolab.rwg.rwg2 import *
from harmolab.rwg.rwg3 import *
from harmolab.rwg.rwg4 import *
from harmolab.rwg.rwg5 import *

from harmolab.utils.mesh.gmsh_function import *
from harmolab.utils.impedance.lossy_electric_conductor import calculate_normal_surface_impedance
from harmolab.utils.ports import PortResult, check_ports_and_voltages, resolve_ports


@dataclass
class RadiationResult:
    """
    What radiation_algorithm computes.

    frequency               : float (Hz)
    z_matrix                : complex (N, N), the impedance matrix (without the lossy term)
    voltage                 : complex (N,), the excitation vector V
    current                 : complex (N,), the RWG coefficients I
    surface_current_density : (M,) |J| per triangle (A/m)
    ports                   : list of PortResult (name, voltage, current, impedance,
                              power, reactive_power), in the order of the ports given
    """
    frequency: float
    z_matrix: np.ndarray
    voltage: np.ndarray
    current: np.ndarray
    surface_current_density: np.ndarray
    ports: list

    def port(self, name) -> PortResult:
        """The result of the port called `name`."""
        for result in self.ports:
            if result.name == name:
                return result
        raise KeyError(f"No port named {name!r}; ports: {[r.name for r in self.ports]}")


def radiation_algorithm(path, frequency, ports, voltages, show=True, save_image=False,
                        show_current_arrows=True, lossy_conductor=False, conductivity_conductor=None,
                        load_lumped_elements=False, LoadPoint=None, LoadValue=None, LoadDir=None,
                        use_gpu=None):
    """
    Radiation (transmitting) mode: mesh path.msh, assemble Z, feed the ports, solve.

        from harmolab.utils.ports import EnhancedGap
        ports = [EnhancedGap("feed", feed_point=(0, 0, 0), axis="x", gap_width=1e-3)]
        result = radiation_algorithm(path, 2.4e9, ports, voltages=[1.0])
        result.ports[0].impedance, result.port("feed").power

    Parameters:
        path : SimpleNamespace from setup_save_file_paths().
        frequency : float (Hz).
        ports : list of port specifications, harmolab.utils.ports: EnhancedGap
                (Ding et al. 2013), DeltaGapCut (delta gap on a cut of mesh edges),
                DeltaGapEdge (one edge). Unique names. They are placed on the mesh
                before Z is assembled, so a port that finds no edge fails at once.
        voltages : one complex voltage per port (V), amplitude * np.exp(1j * phase),
                   phase in radians, in the order of `ports`.
        show, save_image, show_current_arrows : surface-current plot (Plotly).
        lossy_conductor, conductivity_conductor : surface impedance of a non-PEC conductor.
        load_lumped_elements, LoadPoint, LoadValue, LoadDir : lumped loads (rwg3).
        use_gpu : bool or None, Z assembly backend (None = auto).

    Returns:
        RadiationResult
    """
    if (not load_lumped_elements and (LoadPoint is not None or LoadValue is not None or LoadDir is not None)) or \
        (load_lumped_elements and (LoadPoint is None or LoadValue is None or LoadDir is None)):
         raise ValueError("Incoherent parameters: If 'load_lumped_elements' is False, " \
         "'LoadPoint', 'LoadValue', and 'LoadDir' must all be None. If 'load_lumped_elements' is True, all three must be provided (not None).")
    if lossy_conductor and conductivity_conductor is None:
        raise ValueError("You should give a value for the conductivity. Should not be None")

    # Cheap checks of the ports and voltages, before any mesh work
    ports, voltages = check_ports_and_voltages(ports, voltages)

    extract_msh_to_mat(path.msh, path.mat)

    # Load the mesh file
    p, t = load_mesh_file(path.mat)

    # Define points and triangles from the mesh
    points = Points(p)
    triangles = Triangles(t)

    # Compute geometric properties (areas, centers)
    triangles.calculate_triangles_area_and_center(points)

    # Define edges and compute their lengths
    edges = triangles.get_edges()

    filter_complexes_jonctions(points, triangles, edges)  # Filter complex junctions to simplify the mesh structure

    print(f"Number of points: {points.total_of_points}")
    print(f"Number of triangles: {triangles.total_of_triangles}")
    print(f"Number of edges: {edges.total_number_of_edges}")

    edges.compute_edges_length(points)

    # Save processed mesh data
    DataManager_rwg1.save_data(path, points, triangles, edges)

    # Calculation of RHO vectors for edges
    vecteurs_rho = Vecteurs_Rho()
    vecteurs_rho.calculate_vecteurs_rho(points, triangles, edges)

    # Save RHO vectors data
    DataManager_rwg2.save_data(path, vecteurs_rho)

    # Place the ports on the mesh now, before the (expensive) Z assembly:
    # a port with no edge, a bad direction or two overlapping ports fail here.
    placed_ports = resolve_ports(ports, points, triangles, edges, vecteurs_rho)

    # Calculation of electromagnetic constants and impedance matrix Z
    if load_lumped_elements:
        omega, mu, epsilon, light_speed_c, eta, matrice_z, _ = calculate_z_matrice_lumped_elements(
            points, triangles, edges, frequency, LoadPoint, LoadValue, LoadDir, use_gpu=use_gpu)
    else:
        omega, mu, epsilon, light_speed_c, eta, matrice_z = calculate_z_matrice(
            points, triangles, edges, frequency, use_gpu=use_gpu)

    # Save impedance data
    DataManager_rwg3.save_data(path, frequency, omega, mu, epsilon, light_speed_c, eta, matrice_z)

    if lossy_conductor:
        impedance_zs = calculate_normal_surface_impedance(frequency, conductivity_conductor)
        print(f"Conductor (Non-magnetic, mu_r=1): {impedance_zs:.4f} Ohms")
    else:
        impedance_zs = None

    frequency, voltage, current, port_results = calculate_current_radiation(
        path, placed_ports, voltages, lossy_conductor, impedance_zs)

    # Per-port data as arrays, for the saved file (efield2 reads impedances and feed_powers)
    gap_currents = np.array([r.current for r in port_results])
    gap_voltages = np.array([r.voltage for r in port_results])
    impedances   = np.array([r.impedance for r in port_results])
    feed_powers  = np.array([r.power for r in port_results])

    DataManager_rwg4.save_data_for_radiation(path, frequency, omega, mu, epsilon, light_speed_c, eta,
                                             voltage, current, gap_currents, gap_voltages, impedances, feed_powers)

    # Compute surface currents from the total current
    surface_current_density, surface_current_vector = calculate_current_density(current, triangles, edges, vecteurs_rho)

    # Visualization of surface currents
    if show:
        arrows = surface_current_vector if show_current_arrows else None
        feed_locations = np.array([s.location for s in ports])
        fig = visualize_surface_current(points, triangles, surface_current_density, feed_locations, path.name, current_vector=arrows)
        fig.show()

        if save_image:
            # Output folder path
            output_dir_fig_image = "data/fig_image/"

            # Create the folder if it does not exist
            if not os.path.exists(output_dir_fig_image):
                os.makedirs(output_dir_fig_image)

            # Name of the PDF file to save
            antennas_name = path.name + ' antenna surface current in radiation mode'
            pdf_path = os.path.join(output_dir_fig_image, antennas_name.replace(" ", "_") + ".pdf")

            # Set transparent background and remove white margins
            fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=0, r=0, t=0, b=0)
            )

            # Save the figure
            fig.write_image(pdf_path, format="pdf")
            print(f"\nImage saved in PDF format: {pdf_path}\n")

    return RadiationResult(frequency=frequency, z_matrix=matrice_z, voltage=voltage, current=current,
                           surface_current_density=surface_current_density, ports=port_results)
