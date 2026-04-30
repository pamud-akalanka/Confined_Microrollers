import sys
import numpy as np
import os

self_path = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.append(self_path + "../../")
import utils


def main():
    filename = "./Results_1mm_Grid_part2.txt"

    n_save = 100  # number of steps to save
    dt = 0.0005  # time step in seconds
    dt = n_save * dt  # time step in seconds

    Number_of_particles, positions = utils.read_clones_file(filename)

    if Number_of_particles is not None:
        Number_of_particles = int(float(Number_of_particles))

    positions = np.array(positions, dtype=float)
    N_steps = len(positions) / Number_of_particles

    # Set to True if you want to plot only a section of the positions
    only_section = False

    for i in range(int(N_steps) - 1, int(N_steps), 1):

        x = positions[i * Number_of_particles : ((i + 1) * (Number_of_particles)), 0]
        y = positions[i * Number_of_particles : ((i + 1) * (Number_of_particles)), 1]
        z = positions[i * Number_of_particles : ((i + 1) * (Number_of_particles)), 2]

        if only_section:
            # Filter positions to only include those within a certain y range
            xcoord_min = 250
            xcoord_max = 750
            ycoord_min = 250
            ycoord_max = 750
            mask = (
                (y >= ycoord_min)
                & (y <= ycoord_max)
                & (x >= xcoord_min)
                & (x <= xcoord_max)
            )
            x = x[mask]
            y = y[mask]
            z = z[mask]
            x = x - xcoord_min
            y = y - ycoord_min

        if i == 0:
            status = "w"
        else:
            status = "a"

        with open("./Plotting_LastTimeStep.txt", status) as fID:

            fID.write(f"{len(x)}\n")
            for j in range(len(x)):
                fID.write(f"{x[j]} {y[j]} {z[j]} {1.01} {0.01} {0.01} {0.01}\n")


if __name__ == "__main__":
    main()
