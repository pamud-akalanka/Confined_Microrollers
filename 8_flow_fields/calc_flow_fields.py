import numpy as np
import pyamg

from libMobility import DPStokes
from Rigid import RigidBody

from scipy.sparse.linalg import LinearOperator
from scipy.stats import rv_histogram
import os

from plotting import make_figure, pick_start_points

"""
parameters in main():
- walls: if True, periodic in y and walls at x = +/- L/2. if False, periodic in both x and y.
- save_data: saves velocity field data to dat/ for use in plotting. Mainly used for H=40 since that is computationally expensive to run and we want to be able to plot it without re-running the simulation.
- sample_heights: if True, samples particle heights from the height distribution from simulation data. Currently only implemented for H=40 since that is the only case where it is used in the paper.
"""


def run():
    for H in [6.0, 10.0]:
        for L in [20.0]:  # note: this is x length, y length is hard-coded below
            for walls in [True, False]:
                main(H=H, L=L, walls=walls)

    main(H=40.0, L=80.0, walls=True, save_data=True, sample_heights=True)


def main(
    H,
    L,
    walls,
    single_particle=False,
    save_data=False,
    sample_heights=False,
):

    seed = np.random.randint(0, 100000)

    if H == 40.0:
        save_data = True

    rigid_a = 1.0
    eta = 1e-3
    freq = 9.0
    gap_p = 5.0  # spacing between particles
    height_p = 0.5  # units of a

    if sample_heights and H != 40.0:
        raise ValueError(
            "height sampling only implemented for H=40.0 since that is the only case where it is used in the paper. If you want to use it for other heights, you will need to pick a distribution to sample from."
        )

    if single_particle:
        N_bodies = 1
    else:
        N_bodies = (L - 2.0 * gap_p) // gap_p + 1
        N_bodies = int(N_bodies)

    print("Running H =", H, "L =", L, "walls =", walls, "N_bodies =", N_bodies)

    geom = "two_walls"

    save_dir = "./img/"
    if os.path.exists(save_dir) is False:
        os.makedirs(save_dir)
    fname = save_dir + f"flow_field_H_{H//rigid_a}_L_{int(L)}_walls_{walls}.svg"

    x0 = L / 2
    if N_bodies == 1:
        x_pos = [0.0]
    else:
        x_pos = np.arange(-x0 + gap_p, x0 - gap_p + 1e-8, gap_p)
    Q = np.tile([[1, 0, 0, 0]], N_bodies).reshape(N_bodies, 4)

    if sample_heights:
        # note: we use H16 since a full simulation at H=40 is computationally difficult and the distributions between H=10 and H=16 are nearly identical.
        hist_dat = np.loadtxt("./dat/H16_steady_histogram.txt")
        bin_centers = hist_dat[:, 0]
        density = hist_dat[:, 1]
        dx = bin_centers[1] - bin_centers[0]
        bin_edges = np.concatenate(
            (
                bin_centers - dx / 2,
                [bin_centers[-1] + dx / 2],
            )
        )
        dist = rv_histogram((density, bin_edges))
        heights = dist.rvs(size=N_bodies, random_state=seed)
    else:
        heights = (1 + height_p) * np.ones(N_bodies)
    X_rigid = np.array([[x, 0, h * rigid_a] for x, h in zip(x_pos, heights)])
    print("Particle heights (units of a):", heights)

    struct_dir = "structures/"
    shell_file = "shell_N_642.csv"
    cfg_params, cfg = load_cfg(struct_dir + shell_file)
    blob_a, blobs_per_body, rigid_rh = (
        cfg_params["sep"],
        cfg_params["N"],
        cfg_params["Rh"],
    )
    cfg *= rigid_a
    rigid_rh *= rigid_a
    rigid = RigidBody(cfg, X_rigid, Q, blob_a, eta, 0, wall_PC=True)
    r_vecs = rigid.get_blob_positions()

    Ly = 5.0

    solver = DPStokes("periodic", "periodic", geom)
    solver.setParameters(Lx=L, Ly=Ly, zmin=0, zmax=H, allowChangingBoxSize=False)
    solver.initialize(viscosity=eta, hydrodynamicRadius=blob_a, includeAngular=True)
    print("solver initialized")

    if walls:
        wall_blobs = build_walls(L, Ly, H, blob_a)
        # wall_plot(wall_blobs, r_vecs, H, L, Ly) # uncomment to see configuration
        lam_forces = get_velocity_walls(
            solver, rigid, r_vecs, N_bodies, rigid_a, blob_a, eta, wall_blobs, freq
        )
        r_vecs = np.vstack((r_vecs, wall_blobs))
    else:
        lam_forces = get_velocity_periodic(
            solver=solver,
            rigid=rigid,
            r_vecs=r_vecs,
            N_bodies=N_bodies,
            rigid_a=rigid_a,
            eta=eta,
            blobs_per_body=blobs_per_body,
            freq=freq,
        )

    if H > 20.0:
        nx = 200
        nz = 80
    else:
        nx = 120
        nz = 40
    x_bound = L / 2
    max_h = H
    x = np.linspace(-x_bound, x_bound, nx)
    z = np.linspace(0, max_h, nz)
    X, Z = np.meshgrid(x, z)
    Y = np.zeros_like(X)
    flow_blobs = np.vstack((X.flatten(), Y.flatten(), Z.flatten())).T

    all_blobs = np.vstack((r_vecs, flow_blobs))
    solver.setPositions(all_blobs)
    forces = np.zeros((all_blobs.shape[0], 3))
    forces[: r_vecs.shape[0], :] = lam_forces
    v = solver.Mdot(forces=forces)[0].reshape(-1, 3)

    v = v[r_vecs.shape[0] :, :]

    # note: these start points only work for H=6,10,40 (i.e. used in the paper) because they are based on the flow field for those heights. For other heights, these may need to be adjusted.
    # to use auto-generated streamlines, comment out pick_start_points and uncomment the lines below.
    start_pts, stream_length = pick_start_points(x_bound, H, walls)
    # start_pts = []
    # stream_length = []
    if save_data:
        data_dir = "./dat/"
        if os.path.exists(data_dir) is False:
            os.makedirs(data_dir)
        np.savetxt("./dat/X.txt", X)
        np.savetxt("./dat/Z.txt", Z)
        np.savetxt("./dat/v.txt", v)

    make_figure(
        X,
        Z,
        v,
        rigid_a,
        H,
        x_bound,
        X_rigid,
        start_pts,
        stream_length,
        fname=fname,
    )


def get_velocity_periodic(
    solver, rigid, r_vecs, blobs_per_body, N_bodies, rigid_a, eta, freq
):

    total_rigid = blobs_per_body * N_bodies
    solver.setPositions(r_vecs)

    def apply_A(x):
        out = np.zeros_like(x)
        size = 3 * total_rigid
        lam = x[:size]
        U = x[size : size + 6 * N_bodies]

        mf = solver.Mdot(forces=lam)[0].flatten()
        kt_U = rigid.K_dot(U).flatten()
        out[0:size] = mf - kt_U

        out[size:] = -rigid.KT_dot(lam).flatten()

        return out

    def apply_PC(x):
        out = rigid.apply_PC(x)
        return out

    torque = (2 * np.pi * freq) * 8 * np.pi * eta * rigid_a**3
    RHS = np.zeros(3 * total_rigid + 6 * N_bodies, dtype="float32")
    RHS[3 * total_rigid :] = np.tile([0, 0, 0, 0, -torque, 0], N_bodies)
    N_size = 3 * total_rigid + 6 * N_bodies

    RHS_norm = np.linalg.norm(RHS)
    A = LinearOperator((N_size, N_size), matvec=apply_A, dtype="float32")  # type: ignore
    PC = LinearOperator((N_size, N_size), matvec=apply_PC, dtype="float32")  # type: ignore
    tol = 1e-4
    res_list = []
    soln, _ = pyamg.krylov.gmres(
        A,
        (RHS / RHS_norm),
        x0=None,
        tol=tol,
        M=PC,
        maxiter=300,
        restrt=None,
        residuals=res_list,
    )
    print("iter count:", len(res_list))
    soln *= RHS_norm

    lam_forces = soln[: 3 * total_rigid].reshape((total_rigid, 3))
    return lam_forces


def get_velocity_walls(
    solver, rigid, r_vecs, N_bodies, rigid_a, blob_a, eta, wall_blobs, freq
):

    N_r = r_vecs.shape[0]
    N_w = wall_blobs.shape[0]
    N = N_r + N_w

    r_vecs = np.vstack((r_vecs, wall_blobs))
    solver.setPositions(r_vecs)

    def apply_A(x):
        out = np.zeros_like(x)
        lam = x[0 : 3 * N]
        lam_r = lam[0 : 3 * N_r]
        U_r = x[3 * N : 3 * N + 6 * N_bodies]

        mf = solver.Mdot(forces=lam)[0].flatten()
        k_U = rigid.K_dot(U_r).flatten()
        out[0 : 3 * N_r] = mf[0 : 3 * N_r] - k_U
        out[3 * N_r : 3 * N] = mf[3 * N_r : 3 * N]

        kt_lam_r = rigid.KT_dot(lam_r).flatten()
        out[3 * N : 3 * N + 6 * N_bodies] = -kt_lam_r

        return out

    def apply_PC(x):
        out = np.zeros_like(x)
        x_no_walls = np.concatenate((x[0 : 3 * N_r], x[3 * N : 3 * N + 6 * N_bodies]))
        temp = rigid.apply_PC(x_no_walls)
        out[0 : 3 * N_r] = temp[0 : 3 * N_r]
        out[3 * N_r : 3 * N] = (6 * np.pi * eta * blob_a) * x[3 * N_r : 3 * N]
        out[3 * N : 3 * N + 6 * N_bodies] = temp[3 * N_r : 3 * N_r + 6 * N_bodies]
        return out

    N_size = 3 * N + 6 * N_bodies
    RHS = np.zeros(N_size, dtype="float32")
    torque = (2 * np.pi * freq) * 8 * np.pi * eta * rigid_a**3
    RHS[3 * N : 3 * N + 6 * N_bodies] = -np.tile([0, 0, 0, 0, torque, 0], N_bodies)

    RHS_norm = np.linalg.norm(RHS)
    A = LinearOperator((N_size, N_size), matvec=apply_A, dtype="float32")  # type: ignore
    PC = LinearOperator((N_size, N_size), matvec=apply_PC, dtype="float32")  # type: ignore
    tol = 1e-4
    res_list = []
    soln, _ = pyamg.krylov.gmres(
        A,
        (RHS / RHS_norm),
        x0=None,
        tol=tol,
        maxiter=300,
        restrt=None,
        residuals=res_list,
        M=PC,
    )
    print("iter count:", len(res_list))
    soln *= RHS_norm
    lam_forces = soln[0 : 3 * N].reshape((N, 3))

    return lam_forces


def build_walls(Lx, Ly, H, blob_a):
    """
    Build walls out of blobs. Sides in y are periodic, sides in x are walls at x = +/- Lx/2.
    Only builds one wall at x=-Lx/2 so the wall at x=Lx/2 is handled through periodicity.
    """

    ny = int(np.ceil(Ly / (2.0 * blob_a)))
    nz = int(np.ceil(H / (2.0 * blob_a)))
    y = np.linspace(-Ly / 2, Ly / 2, ny)
    z = np.linspace(0, H, nz)

    Y, Z = np.meshgrid(y, z)
    X = np.zeros_like(Y) - Lx / 2
    side_wall = np.vstack((X.flatten(), Y.flatten(), Z.flatten())).T

    wall_blobs = side_wall

    return wall_blobs


def load_cfg(file_name):
    with open(file_name, "r") as f:
        _ = f.readline()
        params = f.readline().strip().split(",")
        sep = float(params[0].split(" ")[1])
        N = int(params[1])
        rg = float(params[2])
        rh = int(params[3])
        cfg = np.loadtxt(f, delimiter=" ")
        params = {"sep": sep, "N": N, "Rg": rg, "Rh": rh}
    return params, cfg


if __name__ == "__main__":
    run()
