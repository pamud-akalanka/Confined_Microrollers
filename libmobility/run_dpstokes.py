import numpy as np
from functools import partial
import sys
from numba import njit, prange
from libMobility import DPStokes
import utils


def main():
    # physical units
    # unit system is : (Length scale- um, Force- pN, Energy scale- aJ, Time scale- s, Mass - mg)

    a = 1.02  # particle radius, um
    D = 2.0 * a  # particle diameter, um
    eta = 0.9544e-3  # at 22 degree c elsius   #1.0e-3 #Pa.s at 20 degree celsius
    period_offset = 16 * a  # To make the periodic grid larger than the BOX
    Lx = 1020 + period_offset
    Ly = 1020 + period_offset
    Lz = -1  # negative numbers imply no periodicity
    kbT = 0.00407291
    L = np.array([Lx, Ly, Lz])

    # force parameters
    debye_length = 0.02 * a  # debeye length (um)
    rep_strength = 2 * 4.0 * kbT  # repulsion strength (aJ)
    g = 0.0303  # gravitational force mg, pN
    Np = 109980
    fix_index = 100000  # first index for rigid particles
    k_spring = 5.0

    v = 0  # trapezoidal variable initialize
    n_cutoff = 5  # number of debye lengths to include in the cutoff
    r_cut = 2 * a + n_cutoff * debye_length

    delta = 0.5  # in units of blob radius

    dt = 0.0005
    H = 10 * a
    freq = 9

    T_final = 0.005
    N_steps = int(np.round(T_final / dt))

    force_calc = partial(
        calc_force_numba,
        a=a,
        N=Np,
        repulsion_strength=rep_strength,
        debye_length=debye_length,
        meg=g,
        H=H,
        k_spring=k_spring,
    )

    force_steric = partial(
        blob_blob_sterics,
        L=L,
        a=a,
        repulsion_strength=rep_strength,
        debye_length=debye_length,
    )

    filename = "./input_positions.txt"
    output_path = "./Results_Grid_1000um_H10a.txt"

    r_vecs = np.array(read_input_positions(filename), dtype=float)
    r_vecs = r_vecs[:, :3]

    # choose only immobile blobs to calculate the spring force
    r0 = 1.0 * r_vecs[fix_index::, :]

    solver = DPStokes("periodic", "periodic", "two_walls")
    solver.setParameters(Lx=Lx, Ly=Ly, zmin=0, zmax=H)
    solver.initialize(viscosity=eta, hydrodynamicRadius=a, includeAngular=True)

    Omega = np.zeros(r_vecs.shape)
    Omega[:, 1] = -freq * 2.0 * np.pi  # direction of y_hat, omega is an array here

    Torques = np.zeros(r_vecs.shape)
    for index in range(Np):  # Do not add an external torque to the fixed particles
        if index < fix_index:
            Torques[index, 1] = Omega[index, 1] * 8 * np.pi * eta * (a**3)
        else:
            Torques[index, 1] = 0

    offsets, neighbor_list = utils.build_neighbor_list(r_vecs, L, r_cut + delta * a)

    vel_p = 0 * r_vecs
    x0 = r_vecs.copy()

    n_save = 100
    solver.setPositions(r_vecs)
    forces = force_calc(r_vecs, r0, fix_index)
    forces = forces.reshape((Np, 3))
    forces_dueto_sterics = force_steric(r_vecs, neighbor_list, offsets, fix_index)
    forces += forces_dueto_sterics
    vel_p, _ = solver.Mdot(forces, Torques)

    for i in range(N_steps):

        forces = force_calc(r_vecs, r0, fix_index)
        forces = forces.reshape((Np, 3))

        forces_dueto_sterics = force_steric(r_vecs, neighbor_list, offsets, fix_index)
        forces += forces_dueto_sterics

        solver.setPositions(r_vecs)
        linear, angular = solver.Mdot(forces, Torques)
        velocities = linear

        for k in range(Np):
            for j in range(3):
                v = 1.5 * velocities[k, j] - 0.5 * vel_p[k, j]  # trapezoidal
                if np.any(abs(dt * v) > 1 * a):
                    print(
                        "Particle has a large jump ! Reduce timstep. Jump size:",
                        np.max(abs(dt * v)),
                        "Particle:",
                        k,
                        "Axis:",
                        j,
                    )
                    print("Exiting the simulation")
                    sys.exit(0)
                r_vecs[k, j] += dt * v  # deterministic

                if L[j] > 0:  # if periodic in that dimension
                    while r_vecs[k, j] > L[j]:
                        if k > fix_index:
                            print("A wall particle jumped !")
                        r_vecs[k, j] -= L[j]
                    while r_vecs[k, j] < 0:
                        if k > fix_index:
                            print("A wall particle jumped !")
                        r_vecs[k, j] += L[j]

        vel_p = velocities
        max_delta_pos = np.max(np.linalg.norm(r_vecs - x0, axis=1))
        if max_delta_pos > delta * a:
            print("rebuilding neighbor list")
            offsets, neighbor_list = utils.build_neighbor_list(
                r_vecs, L, r_cut + delta * a
            )
            x0 = r_vecs.copy()

        if i % n_save == 0:
            if i == 0:
                status = "w"
            else:
                status = "a"

            with open(output_path, status) as fID:

                fID.write(str(Np) + "\n")
                for k in range(Np):
                    fID.write(
                        "%s %s %s %s %s %s %s\n"
                        % (r_vecs[k, 0], r_vecs[k, 1], r_vecs[k, 2], 0.0, 0.0, 0.0, 0.0)
                    )


@njit(parallel=True, fastmath=True)
def calc_force_numba(
    r_vectors,
    r0,
    fix_index,
    a,
    N,
    repulsion_strength,
    debye_length,
    meg,
    H,
    k_spring,
):
    """
    This function computes the force between two blobs
    with vector between blob centers r, as well as the bouyant force -meg*z_hat,
    and the force between blobs and the wall where h is the height of the blobs

    In this example the force is derived from the potential

    U(r) = U0 + U0 * (2*a-r)/b   if r<2*a
    U(r) = U0 * exp(-(r-2*a)/b)  if r>=2*a,

    U(h) = U0 + U0 * (a-h)/b   if h<a or h>9a
    U(h) = U0 * exp(-(h-a)/b)  if h>=a or h<=9a
    where U0 is the potential strength, b is the debye length, and a is the blob radius
    The force is given by the negative gradient of the potential, and is given by
    F(r) = -dU/dr

    with
    eps = potential strength
    r_norm = distance between blobs
    b = Debye length
    a = blob_radius
    """
    force = np.zeros((N, 3))
    for i in prange(N):
        force[i, 2] -= meg  # minus is downwards
        h = r_vectors[i, 2]
        # wall interaction bottom, force upwards
        if h < a:  # PARTICLE - WALL INTERACTION, one wall at z=0 and one at z=10*a
            force[i, 2] += 1 * (repulsion_strength / debye_length)
        elif h > (H - a):  # top wall , force downwards
            force[i, 2] += -1 * (repulsion_strength / debye_length)
        else:  # particles are in between the walls
            force[i, 2] += (
                1
                * (repulsion_strength / debye_length)
                * np.exp(-1 * (h - a) / debye_length)
            )  # from bottom wall decay repulsion,  h is always >= a
            force[i, 2] += (
                -1
                * (repulsion_strength / debye_length)
                * np.exp(-1 * ((H - a) - h) / debye_length)
            )  # from top wall decay repulsion, h is always <= 9*a

        if i >= fix_index:
            force[i, :] += -k_spring * (r_vectors[i, :] - r0[i - fix_index, :])

    return force.flatten()


@njit(parallel=True, fastmath=True)
def blob_blob_sterics(
    r_vectors,
    list_of_neighbors,
    offsets,
    n_exclude,
    L,
    a,
    repulsion_strength,
    debye_length,
):

    N = r_vectors.size // 3
    force = np.zeros((N, 3))

    for i in prange(N):
        for kk in range(offsets[i + 1] - offsets[i]):
            j = list_of_neighbors[offsets[i] + kk]
            if i == j:
                continue
            # if i < n_exclude and j < n_exclude:  # skip rigid-rigid interactions
            #    continue

            dr = np.zeros(3)
            for k in range(3):
                dr[k] = r_vectors[j, k] - r_vectors[i, k]
                if L[k] > 0:
                    dr[k] -= (
                        int(dr[k] / L[k] + 0.5 * (int(dr[k] > 0) - int(dr[k] < 0)))
                        * L[k]
                    )

            # Compute force
            r_norm = np.sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2])

            for k in range(3):
                offset = 2.0 * a
                if r_norm > (offset):
                    force[i, k] += (
                        -(
                            (repulsion_strength / debye_length)
                            * np.exp(-(r_norm - (offset)) / debye_length)
                            / np.maximum(r_norm, 1.0e-12)
                        )
                        * dr[k]
                    )
                else:
                    force[i, k] += (
                        -(
                            (repulsion_strength / debye_length)
                            / np.maximum(r_norm, 1.0e-12)
                        )
                        * dr[k]
                    )

    return force


def read_input_positions(filename):

    with open(filename, "r") as file:
        lines = file.readlines()

    positions = []

    for line in lines:
        entries = line.strip().split()

        if len(entries) == 7:
            positions.append(entries)

    return positions


if __name__ == "__main__":
    main()
