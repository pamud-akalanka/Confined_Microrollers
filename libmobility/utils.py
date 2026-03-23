from scipy import spatial
import numpy as np
from numba import njit, prange
import json


def build_neighbor_list(r_vectors, L, r_cut):
    r_vectors = periodize_r_vecs(r_vectors, L, np.shape(r_vectors)[0])

    r_tree = spatial.KDTree(
        r_vectors, boxsize=L, balanced_tree=False, compact_nodes=False
    )

    pairs = r_tree.query_ball_point(r_vectors, r_cut, return_sorted=False, workers=1)

    offsets = np.cumsum([0] + [len(p) for p in pairs], dtype=int)
    list_of_neighbors = np.fromiter(
        (item for sublist in pairs for item in sublist), dtype=int
    )
    return offsets, list_of_neighbors


@njit(parallel=True, fastmath=True)
def periodize_r_vecs(r_vecs_np, L, Nb):
    r_vecs = np.copy(r_vecs_np)
    for k in prange(Nb):
        for i in range(3):
            if L[i] > 0:
                while r_vecs[k, i] < 0:
                    r_vecs[k, i] += L[i]
                while r_vecs[k, i] > L[i]:
                    r_vecs[k, i] -= L[i]
    return r_vecs


# only ever append to filename but as csv of flattened xyz
# note that if the file already exists it'll just start adding on to the end
def save_pos(pos, current_time, filename):
    with open(filename, "a") as f:
        row = [current_time] + pos.flatten().tolist()
        f.write(",".join(map(str, row)) + "\n")


def save_params_json(params):
    with open("params.json", "w") as f:
        json.dump(params, f, indent=4)
    print("Saved parameters to params.json")


def log(message, filename="log.txt"):
    with open(filename, "a") as f:
        f.write(message + "\n")
