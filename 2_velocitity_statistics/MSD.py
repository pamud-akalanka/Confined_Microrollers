import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import os

self_dir = os.path.dirname(os.path.abspath(__file__)) + "/"
data_dir = self_dir + "Data/"

mpl.rc("figure", figsize=(10, 5))
mpl.rc("image", cmap="gray")
plt.rcParams.update({"font.size": 20})

data_100 = pd.read_csv(data_dir + "EMSD_100um_try1_msd.csv")
lag_time1 = data_100["lagt"]
msd1 = data_100["msd"]


data_10 = pd.read_csv(data_dir + "EMSD_10um_try1_msd.csv")
lag_time10 = data_10["lagt"]
msd10 = data_10["msd"]


# plot msd vs lagtime
plt.loglog(lag_time1, msd1, "o", label=r"H=100 L=1000 ", color="#e57563", linewidth=3)
plt.loglog(
    lag_time10[:-300],
    msd10[:-300],
    "o",
    label=r"H=10   L=100 ",
    color="#341069",
    linewidth=3,
)

# plot reference line of gradient one
plt.loglog(lag_time10[30:], 150 * lag_time10[30:], "k-", linewidth=3)

# plot reference line of gradient two, offset y -axis
plt.loglog(lag_time10[:10], 10000 * lag_time10[:10] ** 2, "k-", linewidth=3)

plt.xlabel("Lag time (s)")
plt.ylabel(r"MSD ($\mu m^2$)")
plt.legend()

plt.savefig("EMSD_compare.png", dpi=300)
