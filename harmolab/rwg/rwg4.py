import os

import numpy as np
from scipy.io import savemat

from harmolab.rwg.rwg2 import DataManager_rwg2
from harmolab.rwg.rwg3 import DataManager_rwg3
from harmolab.utils.ports import (
    check_ports_and_voltages, excitation_vector, port_results, resolve_ports,
)
from harmolab.utils.impedance.impmet import rwg_gram_matrix
from harmolab.utils.mesh.mesh_io import MeshDataError, load_matfile_or_raise, verify_mesh_fingerprint


# Definition of the incident field
# Example: wave_incident_direction = [0, 0, -1] means the incident field comes from the "-z" direction
# Example: polarization = [1, 0, 0] means the incident field is polarized in the "x" direction

def calculate_current_scattering(filename_mesh_2, filename_impedance, wave_incident_direction, polarization):
    """
        Computes the current and voltage vector resulting from the scattering of an incident wave on a structure.

        This function uses meshed data and calculated impedance data to solve the method of moments (MoM) equations,
        modeling the electromagnetic response of a structure.

        Parameters:
            * filename_mesh_2 : str, path to the file containing the meshed data (_mesh2 file).
            * filename_impedance : str, path to the file containing the impedance data (_impedance file).
            * wave_incident_direction : n-d-array (3,), direction of propagation of the incident wave (unit vector).
            * polarization : n-d-array (3,), vector describing the polarization of the incident electric field
              (e.g., 'x' or 'y' direction).

        Returns:
            * frequency : float, frequency used in the electromagnetic calculation (Hz).
            * omega : float, associated angular frequency (rad/s).
            * mu : float, magnetic permeability of free space (H/m).
            * epsilon : float, permittivity of free space (F/m).
            * light_speed_c : float, speed of light in vacuum (m/s).
            * eta : float, characteristic impedance of free space (Ω).
            * voltage : n-d-array, voltage vector resulting from the MoM equations (Z * I = V).
            * current : n-d-array, current vector solving the MoM equations.

        Behavior:
            1. Loads the meshed data and impedance data from the specified files.
            2. Computes the wave vector `kv` from the incident wave direction and the wave number 'k'.
            3. Initializes a 'voltage' vector (MoM RHS) from edge contributions and scalar products related to associated triangles.
            4. Solves the linear system of MoM equations to obtain the 'current' vector.
            5. Displays computation time for solving the linear system.

        Notes:
            * The method relies on the accuracy of the provided meshed and impedance data.
            * The incident wave direction ('wave_incident_direction') and polarization must be properly
              normalized to ensure consistent results.
    """
    # Guard against combining a mesh2 file and an impedance file that were
    # generated from different meshes (e.g. the mesh was re-generated but the
    # impedance matrix wasn't recomputed).
    verify_mesh_fingerprint(filename_mesh_2, filename_impedance)

    # Load meshed data (points, triangles, edges, rho vectors)
    _, triangles, edges, vecteurs_rho = DataManager_rwg2.load_data(filename_mesh_2)
    # Load impedance data (frequency, EM parameters, Z matrix)
    frequency, omega, mu, epsilon, light_speed_c, eta, matrice_z = DataManager_rwg3.load_data(filename_impedance)

    # Compute physical constants
    k = omega / light_speed_c               # Wave number
    kv = k * wave_incident_direction        # Incident wave vector

    # Initialize voltage vector (MoM RHS)
    voltage = np.zeros(edges.total_number_of_edges, dtype=complex)
    
    # === Prepare triangle centers associated with edges ===
    centers_plus = triangles.triangles_center[:, triangles.triangles_plus]    # (3, N_edges)
    centers_minus = triangles.triangles_center[:, triangles.triangles_minus]  # (3, N_edges)

    # === Compute scalar products kv . r_plus and kv . r_minus ===
    scalar_product_plus = np.einsum('i,ij->j', kv, centers_plus)   # (N_edges,)
    scalar_product_minus = np.einsum('i,ij->j', kv, centers_minus) # (N_edges,)

    # === Compute complex wave factors (em_plus and em_minus) ===
    # Broadcasting : (3, 1) * (1, N_edges) -> (3, N_edges)
    em_plus = polarization[:, None] * np.exp(-1j * scalar_product_plus)[None, :]
    em_minus = polarization[:, None] * np.exp(-1j * scalar_product_minus)[None, :]

    # === Scalar products with rho vectors ===
    # em_plus and vecteur_rho_plus are both (3, N_edges)
    scalar_plus = np.einsum('ij,ij->j', em_plus, vecteurs_rho.vecteur_rho_plus)   # (N_edges,)
    scalar_minus = np.einsum('ij,ij->j', em_minus, vecteurs_rho.vecteur_rho_minus) # (N_edges,)

    # === Assemble the final "voltage" vector ===
    voltage = edges.edges_length * 0.5 * (scalar_plus + scalar_minus)  # (N_edges,)

    # Solve the linear system (Z * I = V) to obtain the current vector
    current = np.linalg.solve(matrice_z, voltage)

    return frequency, omega, mu, epsilon, light_speed_c, eta, voltage, current

def calculate_current_radiation(path, ports, voltages, lossy_conductor=False, impedance_zs=None,
                                verbose=True):
    """
    Solve Z I = V for the given ports and voltages; per-port Z_in, current and power.

    Parameters:
        path : object with path.mat_mesh2 and path.mat_impedance (setup_save_file_paths).
        ports : list of port specifications (EnhancedGap, DeltaGapCut, DeltaGapEdge,
                harmolab.utils.ports), placed here on the saved mesh; or ports already
                placed on that same mesh (resolve_ports), as radiation_algorithm passes.
        voltages : one complex voltage per port (V), amplitude * np.exp(1j * phase),
                   phase in radians, in the order of `ports`.
        lossy_conductor : bool, add the surface-impedance term impedance_zs * Gram.
        impedance_zs : complex, surface impedance (Ohm) when lossy_conductor is True.
        verbose : bool, print the total input power and P, Q, Z_in of every port.

    Returns:
        frequency : float (Hz)
        voltage : complex (N,), the excitation vector V = B v
        current : complex (N,), the solution I
        port_results : list of PortResult (name, voltage, current, impedance,
                       power, reactive_power), in the order of `ports`
    """
    # Guard against combining a mesh2 file and an impedance file that were
    # generated from different meshes (e.g. the mesh was re-generated but the
    # impedance matrix wasn't recomputed).
    verify_mesh_fingerprint(path.mat_mesh2, path.mat_impedance)

    # Load meshed and impedance data
    points, triangles, edges, vecteurs_rho = DataManager_rwg2.load_data(path.mat_mesh2)
    frequency, _, _, _, _, _, matrice_z = DataManager_rwg3.load_data(path.mat_impedance)

    # 1. Place the ports on the mesh (unless already done) and build V = B v
    ports = list(ports)
    if ports and all(hasattr(p, "resolve") for p in ports):
        _, voltages = check_ports_and_voltages(ports, voltages)
        ports = resolve_ports(ports, points, triangles, edges, vecteurs_rho)
    voltage = excitation_vector(ports, edges, voltages)

    if lossy_conductor:
        Gram_rwg = rwg_gram_matrix(edges, triangles, points)
        Z_material = impedance_zs * Gram_rwg
        Z_lossy = matrice_z + Z_material
        current = np.linalg.solve(Z_lossy, voltage)
    else:
        current = np.linalg.solve(matrice_z, voltage)

    results = port_results(ports, edges, current, voltages)
    if verbose:
        print_port_results(voltage, current, results)

    return frequency, voltage, current, results


def print_port_results(voltage, current, results):
    """Total input power 0.5 Re(V.I*) and P, Q, Z_in of every port."""
    # P_in = 0.5 Re(V·I*) — the only formula consistent with the MoM energy identity
    P_in_total = 0.5 * np.real(np.dot(voltage, np.conj(current)))
    print(f"Total input power P_in = 0.5*Re(V·I*) = {P_in_total:.6e} W")
    for r in results:
        print(f"Port '{r.name}': P_in = {r.power:.4e} W  |  Q_in = {r.reactive_power:.4e} VAR"
              f"  |  Z_in = {r.impedance:.4f} Ohm")


class DataManager_rwg4:
    """
        A class to manage saving and loading data related to electromagnetic wave problems,
        such as scattering or radiation, using MATLAB files.

        Methods:
            * save_data_for_scattering : Save data related to wave scattering.
            * save_data_for_radiation : Save data related to radiation.
            * load_data : Load data from a MATLAB file.
    """
    @staticmethod
    def save_data_for_scattering(filename_mesh2, save_folder_name, frequency,
                                 omega, mu, epsilon, light_speed_c, eta,
                                 wave_incident_direction, polarization, voltage, current):
        """
            Saves data related to electromagnetic wave scattering into a MATLAB file.

            Parameters:
                * filename_mesh2 (str) : Name of the mesh file used for simulation.
                * save_folder_name (str) : Directory where data will be saved.
                * frequency (float) : Wave frequency.
                * omega (float) : Angular frequency.
                * mu (float) : Magnetic permeability of the medium.
                * epsilon (float) : Electric permittivity of the medium.
                * light_speed_c (float) : Speed of light in the medium.
                * eta (float) : Impedance of the medium.
                * wave_incident_direction (np.n-d-array) : Direction of the incident wave.
                * polarization (np.n-d-array) : Polarization of the incident wave.
                * voltage (np.n-d-array) : Simulated voltages.
                * current (np.n-d-array) : Simulated currents.

            Returns:
            save_file_name (str) : Name of the generated save file.
        """
        # Construct file name
        base_name = os.path.splitext(os.path.basename(filename_mesh2))[0]
        base_name = base_name.replace('_mesh2', '')  # Remove '_mesh2' part
        save_file_name = base_name + '_current.mat'  # Add '_current' suffix
        full_save_path = os.path.join(save_folder_name, save_file_name)

        # Check and create directory if needed
        if not os.path.exists(save_folder_name):
            os.makedirs(save_folder_name)

        # Save data including wave incident direction and polarization
        data = {
            'frequency': frequency,
            'omega': omega,
            'mu': mu,
            'epsilon': epsilon,
            'light_speed_c': light_speed_c,
            'eta': eta,
            'wave_incident_direction': wave_incident_direction,
            'polarization': polarization,
            'voltage': voltage,
            'current': current
        }

        # Save the data
        savemat(full_save_path, data)

        return save_file_name

    @staticmethod
    def save_data_for_radiation(path, frequency, omega, mu, epsilon, light_speed_c, eta,
                                voltage, current, gap_currents, gap_voltages, impedances, feed_powers):
        """
        Saves electromagnetic radiation data for one or multiple ports into a MATLAB file.

        Parameters:
            path : object, contains path.mat_current attribute.
            frequency, omega, mu, epsilon, light_speed_c, eta : float, physical constants and frequency.
            voltage : np.ndarray, global excitation vector (Z-matrix RHS).
            current : np.ndarray, global solved current vector.
            gap_currents : np.ndarray, array of complex currents for each port.
            gap_voltages : np.ndarray, array of complex voltages for each port.
            impedances : np.ndarray, array of complex input impedances for each port.
            feed_powers : np.ndarray, array of active power values for each port.

        Returns:
            None
        """
        data = {
            'frequency': frequency,
            'omega': omega,
            'mu': mu,
            'epsilon': epsilon,
            'light_speed_c': light_speed_c,
            'eta': eta,
            'voltage': voltage,
            'current': current,
            'gap_currents': gap_currents,
            'gap_voltages': gap_voltages,
            'impedances': impedances,
            'feed_powers': feed_powers
        }

        savemat(path.mat_current, data)

    @staticmethod
    def load_data(filename, radiation=False, scattering=False):
        """
        Loads data from a MATLAB file, handling either radiation or scattering results.

        Parameters:
            filename (str) : Full path to the file to load.
            radiation (bool) : If True, expects and returns antenna feed port data.
            scattering (bool) : If True, expects and returns incident wave data.

        Returns:
            tuple : Extracted data in the order defined by the saving process.

        Raises:
            ValueError: if neither `radiation` nor `scattering` is set.
            MeshDataError: if the file is missing or its contents are
                malformed (missing/invalid keys). Chained from the original
                exception.
        """
        if not scattering and not radiation:
            raise ValueError("You must specify either 'radiation=True' or 'scattering=True'.")

        data = load_matfile_or_raise(filename)

        try:
            # 1. Common global parameters extraction
            frequency = data['frequency'].squeeze()
            omega = data['omega'].squeeze()
            mu = data['mu'].squeeze()
            epsilon = data['epsilon'].squeeze()
            light_speed_c = data['light_speed_c'].squeeze()
            eta = data['eta'].squeeze()
            voltage = data['voltage'].squeeze()
            current = data['current'].squeeze()

            # 2. Scattering-specific logic
            if scattering:
                if 'wave_incident_direction' not in data or 'polarization' not in data:
                    raise KeyError("Missing scattering keys in file.")
                wave_incident_direction = data['wave_incident_direction'].squeeze()
                polarization = data['polarization'].squeeze()
                return (frequency, omega, mu, epsilon, light_speed_c, eta,
                        wave_incident_direction, polarization, voltage, current)

            # 3. Radiation-specific logic (Updated for multi-port support)
            required_keys = ['gap_currents', 'gap_voltages', 'impedances', 'feed_powers']
            if not all(k in data for k in required_keys):
                raise KeyError("Missing radiation port keys in file.")
            gap_currents = data['gap_currents'].squeeze()
            gap_voltages = data['gap_voltages'].squeeze()
            impedances = data['impedances'].squeeze()
            feed_powers = data['feed_powers'].squeeze()

            # Return in the exact order as specified in the calculation return
            return (frequency, omega, mu, epsilon, light_speed_c, eta,
                    voltage, current, gap_currents, gap_voltages, impedances, feed_powers)

        except KeyError as e:
            raise MeshDataError(
                f"'{filename}' is missing expected key {e}. It may have been "
                f"generated by an older/incompatible version of the pipeline, "
                f"or with the wrong radiation/scattering flag."
            ) from e
        except ValueError as e:
            raise MeshDataError(f"'{filename}' contains malformed data: {e}") from e