import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rc("figure", figsize=(10, 5))
mpl.rc("image", cmap="gray")

import seaborn as sns
import os

self_dir = os.path.dirname(os.path.abspath(__file__)) + "/"
data_dir = self_dir + "Data/"


plt.rcParams.update({"font.size": 20})


distribution10um = np.loadtxt(data_dir + "10um_signed_velocities.txt")
distribution100um = np.loadtxt(data_dir + "100um_signed_velocities.txt")
distribution40um = np.loadtxt(data_dir + "40um_signed_velocities.txt")

counts1, bins1, _ = plt.hist(distribution10um, bins=50, alpha=0.8, label="Data 1")
counts2, bins2, _ = plt.hist(distribution100um, bins=50, alpha=0.8, label="Data 2")
counts3, bins3, _ = plt.hist(distribution40um, bins=50, alpha=0.8, label="Data 3")
plt.clf()

counts1_normalized = counts1 / counts1.max()
counts2_normalized = counts2 / counts2.max()
counts3_normalized = counts3 / counts3.max()


fig, ax = plt.subplots(3, 1, figsize=(7, 10))

histogram_specs = [
    (bins2, counts2_normalized, "H: 100 um X W: 1 mm channel", "#e57563"),
    (bins3, counts3_normalized, "H: 40 um X W: 0.4 mm channel", "#9b3d7c"),
    (bins1, counts1_normalized, "H: 10 um X W: 0.1 mm channel", "#341069"),
]

for axis, (bins, counts, label, color) in zip(ax, histogram_specs):
    sns.histplot(
        x=bins[:-1],
        bins=len(bins) - 1,
        weights=counts,
        alpha=0.7,
        kde=True,
        kde_kws={"bw_adjust": 0.4},
        line_kws={"linewidth": 4},
        label=label,
        color=color,
        edgecolor=None,
        ax=axis,
        linewidth=3,
    )

ax[2].set_xlabel(r"$V_x$ ($\mu m s^{-1}$)")
ax[2].set_ylabel(" ")
ax[1].set_ylabel("Normalized Frequency")
ax[0].set_ylabel(" ")

ax[0].set_xlim([-20, 65])
ax[1].set_xlim([-20, 65])
ax[2].set_xlim([-20, 65])

plt.savefig(self_dir + "normalized_velocity_signed_distribution.svg", dpi=300)
