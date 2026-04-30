import numpy as np


def read_clones_file(name_file):
    comment_symbols = ["#"]
    with open(name_file, "r") as f:
        locations = []
        orientations = []
        i = 0
        for line in f:

            if comment_symbols[0] in line:
                line, _ = line.split(comment_symbols[0], 1)

            data = line.strip().split()
            if line != "":
                if len(data) == 1:
                    number_of_bodies = int(float(data[0]))

                else:
                    location = [float(data[0]), float(data[1]), float(data[2])]
                    locations.append(location)
                i += 1

        locations = np.array(locations)
        # orientations = np.array(orientations)
        return number_of_bodies, locations
