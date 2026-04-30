# This script reads a text file containing particle positions and the number of particles.
# It stores the positions in a list and the number of particles in a separate variable.
# Then the script plots the positions over time using matplotlib.
import matplotlib.pyplot as plt
import numpy as np
import time
import os
import sys

self_path = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.append(self_path + "../../")
import utils


def main():

    filename = "./Plotting_LastTimeStep.txt"

    a = 1.02  # radius of the particles
    Lx = 1020 + 16 * a  # length of the box in x direction
    Ly = 1020 + 16 * a  # length of the box in y direction
    n_save = 100  # number of steps to save
    dt = 0.0005  # time step in seconds
    dt = n_save * dt  # time step in seconds

    Np, positions = utils.read_clones_file(filename)
    Np = int(float(Np))
    positions = np.array(positions, dtype=float)
    N_steps = len(positions) / Np

    plt.figure(figsize=(16, 9), dpi=300)
    max_z = 10.0 * a
    n_plots = 1  # Number of plots to generate
    norm = plt.Normalize(
        vmin=a, vmax=max_z
    )  # Normalize the z values for the color map within the range [a, 6*a]
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])  # This is needed for the color bar

    # Set to True if you want to plot only a section of the positions
    only_section = True
    periodic = False

    for i in range(
        int(np.round(N_steps)) - 1, int(np.round(N_steps)), 1
    ):  # Remember to change range back to 0      int(np.round(N_steps))
        t0 = time.time()

        # Generate scatter plot every n steps
        if i % n_plots == 0:

            plt.clf()
            x = positions[i * Np : ((i + 1) * (Np)), 0]
            y = positions[i * Np : ((i + 1) * (Np)), 1]
            z = positions[i * Np : ((i + 1) * (Np)), 2]

            Low_z = np.min(z)

            if Low_z < 0:
                print("Lowest z value is negative", Low_z)
            for k in range(len(x)):  # loop over particles in all timesteps
                if periodic:
                    if Lx > 0:  # if periodic in that dimension
                        while x[k] > Lx:
                            x[k] -= Lx
                        while x[k] < 0:
                            x[k] += Lx
                    if Ly > 0:  # if periodic in that dimension
                        while y[k] > Ly:
                            y[k] -= Ly
                        while y[k] < 0:
                            y[k] += Ly

            if only_section:
                # Filter positions to only include those within a certain y range
                xcoord_min = 300
                xcoord_max = 650
                ycoord_min = 300
                ycoord_max = 650

                mask = (
                    (y >= ycoord_min)
                    & (y <= ycoord_max)
                    & (x >= xcoord_min)
                    & (x <= xcoord_max)
                )
                x = x[mask]
                y = y[mask]
                z = z[mask]

            ct = 0
            for xi, yi, zi in zip(x, y, z):

                circle = plt.Circle((xi, yi), radius=a, color="black", ec="black")
                plt.gca().add_patch(circle)
                if ct == 0:  # only do this for the first particle
                    circle = plt.Circle(
                        (xi, yi), radius=a, color="black", ec="black", alpha=0.1
                    )
                    plt.gca().add_patch(circle)
                    ct += 1

            cbar = plt.colorbar(sm, ax=plt.gca(), label="Height (um)")
            if only_section:
                plt.xlim([xcoord_min - 10, xcoord_max + 10])
                plt.ylim([ycoord_min - 10, ycoord_max + 10])
            else:
                plt.xlim([0 - 10, Lx + 10])
                plt.ylim([0 - 10, Ly + 10])
            plt.gca().set_aspect("equal", adjustable="box")
            plt.xlabel("X position")
            plt.ylabel("Y position")
            plt.title(f"Plot of particle positions at time = {i*dt} s")
            plt.savefig(f"./Verify_plot_{(i):04d}.png", format="png")


if __name__ == "__main__":
    main()
