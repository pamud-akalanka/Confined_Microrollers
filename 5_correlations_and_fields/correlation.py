import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy import signal
import os

self_path = os.path.dirname(os.path.abspath(__file__)) + "/"

plt.rcParams.update({"font.size": 19})


def main():
    a = 1.02
    data_dir = self_path + "data/"

    # TODO why do these figures exist? they don't seem to be used in the paper.
    # experimental data
    velocity_v_exp = np.loadtxt(data_dir + "exp_u.csv", delimiter=",") * 1e6
    velocity_u_exp = np.loadtxt(data_dir + "exp_v.csv", delimiter=",") * 1e6
    x_exp = np.loadtxt(data_dir + "exp_x.csv", delimiter=",") * 1e6
    y_exp = np.loadtxt(data_dir + "exp_y.csv", delimiter=",") * 1e6

    # simulation data
    velocity_u_sims = np.loadtxt(data_dir + "sims_u.csv", delimiter=",") * 1e6
    velocity_v_sims = np.loadtxt(data_dir + "sims_v.csv", delimiter=",") * 1e6
    x_sims = np.loadtxt(data_dir + "sims_x.csv", delimiter=",") * 1e6
    y_sims = np.loadtxt(data_dir + "sims_y.csv", delimiter=",") * 1e6

    # calculate fluctuations about mean
    velocity_v_exp = velocity_v_exp - np.mean(velocity_v_exp)
    velocity_u_exp = velocity_u_exp - np.mean(velocity_u_exp)
    velocity_u_sims = velocity_u_sims - np.mean(velocity_u_sims)
    velocity_v_sims = velocity_v_sims - np.mean(velocity_v_sims)

    norm_fac_sims = np.mean((velocity_v_sims**2 + velocity_u_sims**2))
    norm_fac_exp = np.mean((velocity_v_exp**2 + velocity_u_exp**2))

    plt.figure(figsize=(10, 7))
    plt.imshow(
        (velocity_v_exp),
        cmap="plasma",
        aspect="auto",
        extent=[x_exp.min(), x_exp.max(), y_exp.max(), y_exp.min()],
    )
    plt.colorbar(label="Velocity (μm/s)")
    plt.xlabel("X Position (μm)")
    plt.ylabel("Y Position (μm)")
    plt.title("Velocity Delta_V Experiment")
    plt.tight_layout()
    plt.clim(0, 4)
    # plt.show()

    plt.figure(figsize=(10, 7))
    plt.imshow(
        (velocity_v_sims),
        cmap="plasma",
        aspect="auto",
        extent=[x_sims.min(), x_sims.max(), y_sims.max(), y_sims.min()],
    )
    plt.colorbar(label="Velocity (μm/s)")
    plt.xlabel("X Position (μm)")
    plt.ylabel("Y Position (μm)")
    plt.title("Velocity Delta_V Simulation")
    plt.tight_layout()
    plt.clim(0, 4)
    # plt.show()

    D = 2 * a  # particle diameter
    radial_avg_exp_v, x_axis_exp_v, max_radius_exp_v = compute_correlation_CofR(
        velocity_v_exp, x_exp, y_exp, D, show_plot=False
    )
    radial_avg_exp_u, x_axis_exp_u, max_radius_exp_u = compute_correlation_CofR(
        velocity_u_exp, x_exp, y_exp, D, show_plot=False
    )

    radial_avg_sims_v, x_axis_sims_v, max_radius_sims_v = compute_correlation_CofR(
        velocity_v_sims, x_sims, y_sims, D, show_plot=False
    )
    radial_avg_sims_u, x_axis_sims_u, max_radius_sims_u = compute_correlation_CofR(
        velocity_u_sims, x_sims, y_sims, D, show_plot=False
    )

    Sims_CofR = (radial_avg_sims_v + radial_avg_sims_u) / norm_fac_sims
    Exp_CofR = (radial_avg_exp_v + radial_avg_exp_u) / norm_fac_exp

    popt_sims, pcov_sims = curve_fit(
        exponential_decay, x_axis_sims_u / a, Sims_CofR, p0=(1, 10, 0)
    )
    popt_exp, pcov_exp = curve_fit(
        exponential_decay, x_axis_exp_u / a, Exp_CofR, p0=(1, 10, 0)
    )

    plt.figure(figsize=(10, 7))
    plt.plot(
        x_axis_exp_u / a,
        Exp_CofR,
        color="#341069",
        linewidth=2,
        linestyle="--",
        marker="o",
        markeredgecolor="k",
        markeredgewidth=1,
        markersize=8,
        label="Experiment",
    )
    x_fit_exp = np.linspace(0, x_axis_exp_u.max() / a, 500)
    y_fit_exp = exponential_decay(x_fit_exp, *popt_exp)
    plt.plot(
        x_fit_exp,
        y_fit_exp,
        color="#341069",
        linewidth=3,
        linestyle="-",
        label=r"Fit, $l_v$ ={:.1f}a".format(popt_exp[1]),
    )

    plt.plot(
        x_axis_sims_u / a,
        Sims_CofR,
        color="#ba3878",
        linewidth=2,
        linestyle="--",
        marker="s",
        markeredgecolor="k",
        markeredgewidth=1,
        markersize=8,
        label="Simulation",
    )
    x_fit_sims = np.linspace(0, x_axis_sims_u.max() / a, 500)
    y_fit_sims = exponential_decay(x_fit_sims, *popt_sims)
    plt.plot(
        x_fit_sims,
        y_fit_sims,
        color="#ba3878",
        linewidth=3,
        linestyle="-",
        label=r"Fit, $l_v$ ={:.1f}a".format(popt_sims[1]),
    )
    plt.xlabel(r"r/a")
    plt.ylabel(r"$C_{space}$(r)")
    plt.xlim([0, 220])
    plt.legend()
    plt.tight_layout()
    plt.show()


def exponential_decay(x, A, xi, C):
    return A * np.exp(-x / xi) + C


def radial_average(image):
    """
    Compute the radial average of a 2D image.
    Input: image - 2D numpy array
    Output: radial_avg - 1D numpy array of radial averages
            max_radius - maximum radius considered
    IMPORTANT - The bin size is 1 image pixel. Does not give freedom to change bin size.
    """

    center = np.array(image.shape) // 2  # determine the center of image
    print(image.shape)
    y, x = np.indices(image.shape)  # create a grid of x,y corrdinate of the image
    r = np.sqrt(
        (x - center[0]) ** 2 + (y - center[1]) ** 2
    )  # This gives an array of same shape as image, with each pixel's distance from the center
    r = r.astype(int)

    max_radius = np.max(r)  # Maximum radius from the center
    tbin = np.bincount(
        r.ravel(), image.ravel()
    )  # Count the sum of pixel values for each radius 'bin'
    nr = np.bincount(
        r.ravel()
    )  # How many pixels are there in each radius 'bin'? i.e. circumference of each circle radius r -> 2*pi*r

    radial_avg = tbin / nr
    # x_axis = np.arange(len(radial_avg))

    return radial_avg, max_radius


def compute_correlation_CofR(velocity_v, x, y, D, show_plot=True, save_plot=False):
    """
    Compute the radially averaged 2D autocorrelation of a 2D velocity field.
    Input: velocity_v - 2D numpy array of velocity values
    Output: correlation_output - Radially average of 2D autocorrelation array
    """

    correlation_output = signal.correlate2d(
        velocity_v, velocity_v, mode="full", boundary="fill"
    )
    correlation_output = correlation_output / np.size(velocity_v)  # Normalize

    # display correlation as image
    # plt.figure(figsize=(10, 7))
    # plt.imshow(correlation_output, cmap='plasma', aspect='auto')
    # plt.colorbar(label='Autocorrelation Amplitude')
    # plt.xlabel('Lag X')
    # plt.ylabel('Lag Y')
    # plt.title('2D Autocorrelation of Velocity Map')
    # plt.tight_layout()
    # plt.show()
    # print(velocity_v.shape)
    # print(x.shape)

    # perform radial average
    radial_avg, max_radius = radial_average(correlation_output)

    max_radius_real = np.sqrt((x.max() - x.min()) ** 2 + (y.max() - y.min()) ** 2)
    print("max_radius_real:", max_radius_real)
    x_axis = np.arange(
        0, max_radius_real, max_radius_real / (len(radial_avg))
    )  # bin size
    print("radial avg length ", len(radial_avg))
    print("bin size ", max_radius_real / len(radial_avg))

    if show_plot:
        plt.figure(figsize=(10, 7))
        plt.plot(
            x_axis / D,
            radial_avg / np.max(radial_avg),
            color="blue",
            linewidth=2,
            linestyle="--",
            marker="o",
            markeredgecolor="k",
            markeredgewidth=1,
            markersize=8,
        )
        plt.xlabel("r/D (μm)")
        plt.ylabel("Radial Average Amplitude")
        plt.title("Radial Average of 2D Autocorrelation")
        plt.grid()
        plt.tight_layout()
        plt.xlim([0, 150])
        plt.show()

    return radial_avg, x_axis, max_radius


if __name__ == "__main__":
    main()
