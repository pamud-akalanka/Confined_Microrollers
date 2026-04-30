import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns

plt.rcParams.update(
    {
        "text.usetex": True,
        "mathtext.fontset": "cm",
        "font.family": "cmu serif",
        "font.size": 16,
    }
)
plt.rc("text.latex", preamble=r"\usepackage{amsmath}")


def wall_plot(wall_blobs, r_vecs):

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        wall_blobs[:, 0],
        wall_blobs[:, 1],
        wall_blobs[:, 2],
        s=8,
        c="C0",
        label="wall 0",
        alpha=0.8,
    )

    # show rigid body blob positions
    ax.scatter(
        r_vecs[:, 0], r_vecs[:, 1], r_vecs[:, 2], s=40, c="k", label="rigid blobs"
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Wall blobs (3D) and rigid body")
    ax.legend()

    ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()


def make_figure(
    X,
    Z,
    v,
    rigid_a,
    H,
    x_bound,
    X_rigid,
    start_points,
    stream_lengths,
    fname=None,
    cropped=False,
    arrowscale=10,
):
    nx = X.shape[1]
    nz = X.shape[0]

    fig, ax = plt.subplots(figsize=(12, 4))

    velocity_magnitude = np.linalg.norm(v, axis=1).reshape((nz, nx))
    vx_2d = v[:, 0].reshape((nz, nx))
    vz_2d = v[:, 2].reshape((nz, nx))

    cmap = sns.color_palette("plasma", as_cmap=True)
    im = ax.imshow(
        velocity_magnitude,
        extent=(-x_bound, x_bound, 0, np.max(Z)),
        origin="lower",
        aspect="auto",
        cmap=cmap,
        alpha=0.6,
        interpolation="bilinear",
    )

    # cax = fig.colorbar(
    #     im, ax=ax, label="$\\vert \\mathbf{v} \\vert$ ($\\mu \\text{m/s}$)"
    # )
    im.set_clim(0, 30)

    if len(start_points) == 0:
        # use default streamlines if none are specified
        sp = ax.streamplot(
            X,
            Z,
            vx_2d,
            vz_2d,
            color="black",
            linewidth=1.0,
            arrowsize=0.1,  # hide arrows
            integration_direction="both",
            broken_streamlines=False,
        )
    for i, pair in enumerate(start_points):
        line_len = stream_lengths[i]
        sp = ax.streamplot(
            X,
            Z,
            vx_2d,
            vz_2d,
            color="black",
            start_points=[pair],
            maxlength=line_len,
            linewidth=1.0,
            arrowsize=0.1,  # hide arrows
            integration_direction="both",
            broken_streamlines=False,
        )
        if cropped:
            streamQuiver(ax, sp, color="black", spacing=4, arrow_scale=arrowscale)
        else:
            streamQuiver(ax, sp, color="black", n=6, arrow_scale=arrowscale)

    for x_rigid in X_rigid:
        circle = patches.Circle(
            (x_rigid[0], x_rigid[2]), 0.95 * rigid_a, color="k", fill=True, lw=5
        )
        ax.add_artist(circle)

    ax.set_xlim(-x_bound, x_bound)
    ax.set_ylim(0, np.max(Z))
    if cropped and H == 40.0:
        ax.set_xlim(-10, 10)
        ax.set_ylim(0, 10)
    if cropped and H == 16.0:
        print("CROPPED ACTIVE")
        ax.set_xlim(-4, 4)
        ax.set_ylim(0, 8)

    if H <= 10.0 or (cropped and H > 20.0):
        xticks = [-10.0, -5.0, 0.0, 5.0, 10.0]
        ax.set_xticks(xticks)

    ax.set_xlabel("x")
    ax.set_ylabel("z")

    ax.set_aspect("equal")
    fig.tight_layout()
    if fname:
        fig.savefig(fname, bbox_inches="tight", dpi=300)
    else:
        plt.show()


def pick_start_points(x0, H, walls):

    H40 = True if H == 40.0 else False
    H6 = True if H == 6.0 else False
    H10 = True if H == 10.0 else False

    if not walls:
        x_start = -x0
        ny = int(H - 2)
        y_start = np.linspace(1.0, H - 0.5, ny)
        start_pts = np.array(
            [[x, y] for x in x_start * np.ones_like(y_start) for y in y_start]
        )
        stream_lengths = [10.0] * start_pts.shape[0]

    if walls:
        if H6:
            edge_pts = [[-x0 + 1, 0.5], [-x0 + 1, 0.8 * H]]
            edge_lens = [8.0, 5.0]
        elif H10:
            edge_pts = [[-x0 + 1, 0.8 * H]]
            edge_lens = [4.21]
        elif H40:
            edge_pts = [[-x0 + 1, 0.75 * H]]
            edge_lens = [5.0]
        else:
            print("No edge points defined for H =", H)
            edge_pts = []
            edge_lens = []

        if H6:
            vortex_pts = [
                [-0.76 * x0, H / 2],
                [-0.25 * x0, H / 2],
                [0.25 * x0, H / 2],
                [0.76 * x0, H / 2],
                [0.5 * x0, 0.85 * H],
            ]
            vortex_lens = [2.5, 0.69, 0.69, 2.5, 2.25]

            ls = 0.5
            roller_pts = [[-6.0 - ls, 1.5], [-1.0 - ls, 1.5], [4.0 - ls, 1.5]]
            r = 1.12
            roller_lens = [r, r + 0.02, r + 0.015]
            vortex_pts += roller_pts
            vortex_lens += roller_lens
        elif H10:
            vortex_pts = [
                [-0.85 * x0, H / 2],
                [-0.60 * x0, H / 2],
                [-0.35 * x0, H / 2],
            ]
            vortex_lens = [3.16, 1.84, 1.2]
        elif H40:
            vortex_pts = [
                [-0.80 * x0, H / 2],
                [-0.60 * x0, H / 2],
                [-0.35 * x0, H / 2],
                [-0.25 * x0, 15.0],
            ]
            vortex_lens = [2.85, 2.12, 1.5, 0.7]
        else:
            print("No vortex points defined for H =", H)
            vortex_pts = []
            vortex_lens = []

        start_pts = np.array(edge_pts + vortex_pts)
        stream_lengths = np.array(edge_lens + vortex_lens)

        start_pts = np.array(edge_pts + vortex_pts)
        stream_lengths = np.array(edge_lens + vortex_lens)

    return start_pts, stream_lengths


def streamQuiver(ax, sp, *args, spacing=None, n=5, arrow_scale=10, **kwargs):
    """Plot arrows from streamplot data
    The number of arrows per streamline is controlled either by `spacing` or by `n`.
    See `lines_to_arrows`.
    """

    def curve_coord(line):
        """return curvilinear coordinate"""
        x = line[:, 0]
        y = line[:, 1]
        s = np.zeros(x.shape)
        s[1:] = np.sqrt((x[1:] - x[0:-1]) ** 2 + (y[1:] - y[0:-1]) ** 2)
        s = np.cumsum(s)
        return s

    def curve_extract(line, spacing, offset=None):
        """Extract points at equidistant space along a curve"""
        x = line[:, 0]
        y = line[:, 1]
        if offset is None:
            offset = spacing / 2
        # Computing curvilinear length
        curvilinear_lengths = curve_coord(line)
        offset = np.mod(
            offset, curvilinear_lengths[-1]
        )  # making sure we always get one point
        # New (equidistant) curvilinear coordinate
        sExtract = np.arange(offset, curvilinear_lengths[-1], spacing)
        # Interpolating based on new curvilinear coordinate
        xx = np.interp(sExtract, curvilinear_lengths, x)
        yy = np.interp(sExtract, curvilinear_lengths, y)
        return np.array([xx, yy]).T

    def seg_to_lines(seg):
        """Convert a list of segments to a list of lines"""

        def extract_continuous(i):
            x = []
            y = []
            # Special case, we have only 1 segment remaining:
            if i == len(seg) - 1:
                x.append(seg[i][0, 0])
                y.append(seg[i][0, 1])
                x.append(seg[i][1, 0])
                y.append(seg[i][1, 1])
                return i, x, y
            # Looping on continuous segment
            while i < len(seg) - 1:
                # Adding our start point
                x.append(seg[i][0, 0])
                y.append(seg[i][0, 1])
                # Checking whether next segment continues our line
                Continuous = all(seg[i][1, :] == seg[i + 1][0, :])
                if not Continuous:
                    # We add our end point then
                    x.append(seg[i][1, 0])
                    y.append(seg[i][1, 1])
                    break
                elif i == len(seg) - 2:
                    # we add the last segment
                    x.append(seg[i + 1][0, 0])
                    y.append(seg[i + 1][0, 1])
                    x.append(seg[i + 1][1, 0])
                    y.append(seg[i + 1][1, 1])
                i = i + 1
            return i, x, y

        lines = []
        i = 0
        while i < len(seg):
            iEnd, x, y = extract_continuous(i)
            lines.append(np.array([x, y]).T)
            i = iEnd + 1
        return lines

    def lines_to_arrows(lines, n=5, spacing=None, normalize=True):
        """Extract "streamlines" arrows from a set of lines
        Either: `n` arrows per line
            or an arrow every `spacing` distance
        If `normalize` is true, the arrows have a unit length
        """
        if spacing is None:
            # if n is provided we estimate the spacing based on each curve lenght)
            spacing = [curve_coord(l)[-1] / n for l in lines]
        try:
            len(spacing)
        except:
            spacing = [spacing] * len(lines)

        lines_s = [
            curve_extract(line, spacing=sp, offset=sp / 2)
            for line, sp in zip(lines, spacing)
        ]
        lines_e = [
            curve_extract(line, spacing=sp, offset=sp / 2 + 0.01 * sp)
            for line, sp in zip(lines, spacing)
        ]

        if np.shape(lines_s)[1] > np.shape(lines_e)[1]:
            e_len = np.shape(lines_e)[1]
            lines_s = [lines_s[0][0:e_len]]

        arrow_x = [l[i, 0] for l in lines_s for i in range(len(l))]
        arrow_y = [l[i, 1] for l in lines_s for i in range(len(l))]
        arrow_dx = [
            le[i, 0] - ls[i, 0]
            for ls, le in zip(lines_s, lines_e)
            for i in range(len(ls))
        ]
        arrow_dy = [
            le[i, 1] - ls[i, 1]
            for ls, le in zip(lines_s, lines_e)
            for i in range(len(ls))
        ]

        if normalize:
            dn = [np.sqrt(ddx**2 + ddy**2) for ddx, ddy in zip(arrow_dx, arrow_dy)]
            arrow_dx = [ddx / ddn for ddx, ddn in zip(arrow_dx, dn)]
            arrow_dy = [ddy / ddn for ddy, ddn in zip(arrow_dy, dn)]
        return arrow_x, arrow_y, arrow_dx, arrow_dy

    # --- Main body of func
    # Extracting lines
    seg = sp.lines.get_segments()  # list of (2, 2) numpy arrays
    if np.ndim(seg) == 3 and np.shape(seg)[0] == 1:
        pts = seg[0]  # (N, 2)
        seg = np.array(list(zip(pts[:-1], pts[1:])))  # (N-1, 2, 2)

    lines = seg_to_lines(seg)  # list of (N,2) numpy arrays
    # Convert lines to arrows
    ar_x, ar_y, ar_dx, ar_dy = lines_to_arrows(
        lines, spacing=spacing, n=n, normalize=True
    )
    # Plot arrows
    for x, y, dx, dy in zip(ar_x, ar_y, ar_dx, ar_dy):
        scale = 0.3  # 0.3–0.6 works well
        arrow = patches.FancyArrowPatch(
            (x - dx * scale / 2, y - dy * scale / 2),
            (x + dx * scale / 2, y + dy * scale / 2),
            arrowstyle="-|>",
            color="black",
            lw=1.5,
            mutation_scale=arrow_scale,
        )
        ax.add_patch(arrow)
    # qv = ax.quiver(ar_x, ar_y, ar_dx, ar_dy, *args, angles="xy", **kwargs)
    # return qv
