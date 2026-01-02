import matplotlib.pyplot as plt
import numpy as np
import time
import sys
from scipy.optimize import curve_fit


qnew = np.loadtxt('./qnew_exp.txt')
radial_psd = np.loadtxt('./raw_signal_exp.txt')
spectral_t1 = np.loadtxt('./initial_condition_signal_exp.txt')

#
# plot all signals in one plot
plt.figure(figsize=(10, 7))
#plt.plot(qnew,np.divide(radial_psd,spectral_t1), marker='o', linestyle=None, color='b', label='Corrected Signal')
plt.plot(qnew, radial_psd-spectral_t1, marker='s', linestyle=None, color='g', label='Background Subtracted Signal')
#plt.plot(qnew,radial_psd, marker='o', linestyle=None, color='g', label='Raw Signal')
plt.xlabel("Wave Number")
plt.ylabel(" PSD (a.u.)")
plt.xlim([0, 0.2])
plt.ylim([1e-6, 0.040])
plt.title('Radial Average of PSD ')
plt.legend()
plt.savefig(f'./raw.png', dpi=300)