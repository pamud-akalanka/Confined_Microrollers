import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import os

self_path = os.path.dirname(os.path.abspath(__file__)) + "/"
data_dir = self_path + "data/"

u = np.loadtxt(data_dir + "exp_u.csv", delimiter=",") * 1e6
v = np.loadtxt(data_dir + "exp_v.csv", delimiter=",") * 1e6
x = np.loadtxt(data_dir + "exp_x.csv", delimiter=",") * 1e6
y = np.loadtxt(data_dir + "exp_y.csv", delimiter=",") * 1e6

# note: transpose converts from matlab-oriented data
u = u[1:-1, 1:-1].T
v = v[1:-1, 1:-1].T
x = x[1:-1, 1:-1]
y = y[1:-1, 1:-1]

velocity_magnitude = np.sqrt(u**2 + v**2)
velocity_magnitude /= velocity_magnitude.max()

fig, ax = plt.subplots()
im = ax.imshow(
    velocity_magnitude,
    extent=[x.min(), x.max(), y.min(), y.max()],
    origin="lower",
    aspect="equal",
    cmap="magma",
    interpolation="bilinear",
)

cbar = plt.colorbar(im, ax=ax)
cbar.ax.tick_params(labelsize=16)

ax.set_xlabel("X μm")
ax.set_ylabel("Y μm")

skip = 2
ax.quiver(
    x[::skip, ::skip],
    y[::skip, ::skip],
    v[::skip, ::skip],
    u[::skip, ::skip],
    color="white",
    # scale=,
)

plt.show()

u = np.loadtxt(data_dir + "sims_u.csv", delimiter=",") * 1e6
v = np.loadtxt(data_dir + "sims_v.csv", delimiter=",") * 1e6
x = np.loadtxt(data_dir + "sims_x.csv", delimiter=",") * 1e6
y = np.loadtxt(data_dir + "sims_y.csv", delimiter=",") * 1e6

# note: transpose converts from matlab data
u = u[1:-1, 1:-1]
v = v[1:-1, 1:-1]
x = x[1:-1, 1:-1]
y = y[1:-1, 1:-1]

# u = np.flipud(u)
# v = np.flipud(v)

velocity_magnitude = np.sqrt(u**2 + v**2)
velocity_magnitude /= velocity_magnitude.max()

fig, ax = plt.subplots()
im = ax.imshow(
    velocity_magnitude,
    extent=[x.min(), x.max(), y.min(), y.max()],
    origin="lower",
    aspect="equal",
    cmap="magma",
    interpolation="bilinear",
)

plt.colorbar(im, ax=ax)

skip = 2
ax.quiver(
    x[::skip, ::skip],
    y[::skip, ::skip],
    u[::skip, ::skip],
    v[::skip, ::skip],
    color="white",
    scale=None,
)

ax.set_xlabel("X μm")
ax.set_ylabel("Y μm")

plt.show()
