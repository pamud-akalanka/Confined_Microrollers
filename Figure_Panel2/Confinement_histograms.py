from __future__ import division, unicode_literals, print_function  # for compatibility with Python 2 and 3

import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rc('figure',  figsize=(10, 5))
mpl.rc('image', cmap='gray')

import numpy as np
#import pandas as pd
#from pandas import DataFrame, Series  # for convenience

#import pims
#import trackpy as tp
import seaborn as sns


#set font family and font type
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica']
plt.rcParams.update({'font.size': 20})


with open('./10um_velocities.txt', 'r') as file:
    Distribution10um= [float(line.strip()) for line in file]


with open('./100um_velocities.txt', 'r') as file:
    Distribution100um= [float(line.strip()) for line in file]


with open('./40um_velocities.txt', 'r') as file:
    Distribution40um=[float(line.strip()) for line in file]



    # Plot histograms and get the counts
counts1, bins1, _ = plt.hist(Distribution10um, bins=50, alpha=0.8, label='Data 1')
counts2, bins2, _ = plt.hist(Distribution100um, bins=50, alpha=0.8, label='Data 2')
counts3, bins3, _ = plt.hist(Distribution40um, bins=50, alpha=0.8, label='Data 3')
#counts4, bins4, _ = plt.hist(Simulation100um, bins=50, alpha=0.8, label='Simulation')

# Clear the plot to re-plot normalized histograms
plt.clf()

# Normalize by the maximum frequency of each distribution
counts1_normalized = counts1 / counts1.max()
counts2_normalized = counts2 / counts2.max()
counts3_normalized = counts3 / counts3.max()
#counts4_normalized = counts4 / counts4.max()

# Plot normalized histograms
fig, ax = plt.subplots(3,1,figsize=(7, 10))

sns.histplot(x=bins2[:-1], bins=bins2, weights=counts2_normalized, alpha=0.7, kde=True, kde_kws={'bw_adjust': 0.4}, line_kws={'linewidth': 4},label='H: 100 um X W: 1 mm channel', color = '#e57563',edgecolor=None, ax= ax[0],linewidth = 3)
sns.histplot(x=bins3[:-1], bins=bins3, weights=counts3_normalized, alpha=0.7,kde=True,kde_kws={'bw_adjust': 0.4}, line_kws={'linewidth': 4}, label='H: 40 um X W: 0.4 mm channel',color='#9b3d7c',edgecolor=None,  ax= ax[1],linewidth = 3)
sns.histplot(x=bins1[:-1], bins=bins1, weights=counts1_normalized, alpha=0.7,kde=True,kde_kws={ 'bw_adjust': 0.4}, line_kws={'linewidth': 4}, label='H: 10 um X W: 0.1 mm channel',color='#341069' ,edgecolor=None, ax= ax[2],linewidth = 3)
#plt.hist(bins4[:-1], bins4, weights=counts4_normalized, alpha=0.5,histtype='step', label='H: 100 um Simulation',facecolor='red' ,edgecolor='red',linewidth=1,linestyle='--')
#plt.plot(bins2[:-1], counts2_normalized, color='red', linewidth=1, marker='.', linestyle='--')

# Calculate midpoints of bins4
#midpoints4 = (bins4[:-1] + bins4[1:]) / 2

# Plot the counts4 distribution by connecting the midpoints
#plt.plot(midpoints4, counts4_normalized, color='black', linewidth=1, marker='None', linestyle='-', label='Simulation (Connected Midpoints)')


#plt.grid()
# Add labels and legend
ax[2].set_xlabel(r'$V_x$ ($\mu m s^{-1}$)')
ax[2].set_ylabel(' ')
ax[1].set_ylabel('Normalized Frequency')
ax[0].set_ylabel(' ')

ax[0].set_xlim([-2,65])
ax[1].set_xlim([-2,65])
ax[2].set_xlim([-2,65])
#plt.legend(loc='upper right')

plt.savefig('./normalized_velocity_signed_distribution.pdf', dpi=300)
