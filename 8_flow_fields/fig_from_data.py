import numpy as np
from plotting import make_figure, pick_start_points


def main():
    dir = "./dat/"
    X = np.loadtxt(dir + "X.txt")
    Z = np.loadtxt(dir + "Z.txt")
    v = np.loadtxt(dir + "v.txt")

    rigid_a = 1.0
    H = 40.0
    x0 = 40.0
    L = x0 * 2
    walls = True
    crop = True

    save_dir = "./img/"
    if crop:
        fname = save_dir + f"flow_field_H_{H//rigid_a}_L_{int(L)}_inset.svg"
    else:
        fname = save_dir + f"flow_field_H_{H//rigid_a}_L_{int(L)}_walls_{walls}.svg"

    gap_p = 5.0
    gap_height = 0.5
    N_bodies = (L - 2.0 * gap_p) // gap_p + 1
    N_bodies = int(N_bodies)
    x_pos = np.arange(-x0 + gap_p, x0 - gap_p + 1e-8, gap_p)
    X_rigid = np.array([[x, 0, (1 + gap_height) * rigid_a] for x in x_pos])

    start_pts, stream_length = pick_start_points(x0, H, walls)

    make_figure(
        X,
        Z,
        v,
        rigid_a,
        H,
        x0,
        X_rigid,
        start_pts,
        stream_length,
        fname=fname,
        cropped=crop,
    )


if __name__ == "__main__":
    main()
