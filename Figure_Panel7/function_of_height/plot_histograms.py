import matplotlib.pyplot as plt
import numpy as np
import time
import sys


#load and plot histograms
if __name__ == "__main__":

    # Load the saved histogram data
    bin_left, counts = np.loadtxt("H16_all.txt", unpack=True)
    bin_left2, counts2 = np.loadtxt("H16_initial.txt", unpack=True)
    bin_left3, counts3 = np.loadtxt("H16_steady.txt", unpack=True)

    # Compute bin width (uniform bins assumed)
    bin_width = bin_left[1] - bin_left[0]
    bin_width2 = bin_left2[1] - bin_left2[0]
    bin_width3 = bin_left3[1] - bin_left3[0]


    # Reconstruct full bin edges
    bins = np.append(bin_left, bin_left[-1] + bin_width)
    bins2 = np.append(bin_left2, bin_left2[-1] + bin_width2)
    bins3 = np.append(bin_left3, bin_left3[-1] + bin_width3)

    # Plot using bar() to recreate the histogram
    # create a 3 row 1 column subplots
    # create a common x axis
    xlim = 7

    plt.figure(figsize=(5, 5))
    plt.subplot(3, 1, 1)
    plt.title('Histogram of Z Positions (H=16)')
    plt.bar(bin_left, counts, width=bin_width, align='edge',
        color='blue', edgecolor='black', label= 'Overall')
    plt.legend()
    plt.xlim([0, xlim])
    plt.subplot(3, 1, 2)
    plt.bar(bin_left2, counts2, width=bin_width2, align='edge',
            color='red', edgecolor='black', label='Initial')
    plt.legend()
    plt.xlim([0, xlim])
    plt.subplot(3, 1, 3)
    plt.bar(bin_left3, counts3, width=bin_width3, align='edge',
            color='green', edgecolor='black', label='Steady')
    plt.xlim([0, xlim])
    plt.xlabel('Height (z)')
    plt.ylabel('Density')
    plt.legend()
    plt.savefig('H16_histograms.png', dpi=300)

    plt.show()
