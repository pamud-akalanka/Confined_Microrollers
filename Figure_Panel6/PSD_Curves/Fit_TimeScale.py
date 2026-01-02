import numpy as np
import matplotlib.pyplot as plt
import pims
from PIL import Image, ImageFilter
from skimage.filters import window
from skimage.transform import warp_polar
import sys
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy import interpolate

def func(x, a, b):
    return a * ( 1 - np.exp(-b * x))


def gauss(x,a,b,c):
    return a * np.exp(-1*((x-b)**2) / (2*(c**2))) #gaussian fit


def interp1d(x, y):
    x_new = np.linspace(np.min(x), np.max(x), num=1000)
    yinterp = interpolate.interp1d(x, y, kind='linear')

    """Interpolate y values at new_x based on x and y."""
    return  x_new, yinterp(x_new)

#set font family and font type
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica']
plt.rcParams.update({'font.size': 19})
line_width = 4

radial_baseline = np.loadtxt('radial_psd_baseline.txt')


peak_sims = np.loadtxt('./radial_psd_10a.txt')
peak_sims_500 = np.loadtxt('./radial_psd_6a.txt')
peak_sims_500_16a = np.loadtxt('./radial_psd_16a.txt')
peak_sims_periodic = np.loadtxt('./radial_psd_periodic.txt')
peak_sims_8a = np.loadtxt('./radial_psd_8a.txt')

peak_sims = peak_sims / radial_baseline
peak_sims_500 = peak_sims_500 / radial_baseline
peak_sims_500_16a = peak_sims_500_16a / radial_baseline
peak_sims_periodic = peak_sims_periodic / radial_baseline
peak_sims_8a = peak_sims_8a / radial_baseline
#peak_exp = np.loadtxt('./1mm_10a/rdnew_normed_exp.txt')

q_sims= np.loadtxt('./qnew_sim_10a.txt')
q_sims_500 = np.loadtxt('./qnew_sim_6a.txt')
q_sims_500_16a = np.loadtxt('./qnew_sim_16a.txt')
#q_exp = np.loadtxt('./1mm_10a/qnew_exp.txt')
q_sims_periodic = np.loadtxt('./qnew_sim_periodic.txt')
q_sims_8a = np.loadtxt('./qnew_sim_8a.txt')


qnew_10a, rdnew_10a = interp1d(q_sims[0:], peak_sims[0:])
qnew_6a, rdnew_6a = interp1d( q_sims_500[0:], peak_sims_500[0:])
qnew_16a, rdnew_16a = interp1d( q_sims_500_16a[0:], peak_sims_500_16a[0:])
qnew_periodic, rdnew_periodic = interp1d( q_sims_periodic[0:], peak_sims_periodic[0:])
qnew_8a, rdnew_8a = interp1d( q_sims_8a[0:], peak_sims_8a[0:])



min = 10
max=150
#popt_gauss_10a, pcov_gauss_10a = curve_fit(gauss, qnew_10a[min:max], rdnew_10a[min:max])
#popt_gauss_6a, pcov_gauss_6a = curve_fit(gauss, qnew_6a[min:max], rdnew_6a[min:max])
#popt_gauss_16a, pcov_gauss_16a = curve_fit(gauss, qnew_16a[min:max], rdnew_16a[min:max])
#popt_gauss_periodic, pcov_gauss_periodic = curve_fit(gauss, qnew_periodic[min:max], rdnew_periodic[min:max])




_alpha = 0.8
print(peak_sims.shape)
print(peak_sims_500_16a.shape)

plt.figure(figsize=(12, 6))
#plt.plot( q_sims,peak_sims, marker=None, linestyle='-', color='b', label='Simulation 1mm Grid H=10a', alpha= _alpha)

#plt.plot(q_exp, peak_exp, 'r-',
 #        label='Experiment H=10a', alpha= _alpha)
markersize=10

plt.plot(q_sims_500, peak_sims_500,  marker='o',linestyle='-', color="#615492", label=r'$h^* = 6$',markersize=markersize, markeredgecolor='k', markeredgewidth=1, linewidth= line_width)
#plt.plot(qnew_6a, rdnew_6a, linestyle='-', color='#615492',
#         label='_None' ,linewidth=line_width, alpha= _alpha)

plt.plot(q_sims_8a, peak_sims_8a, marker='o', linestyle='-', color="#f4655c", label=r'$h^* = 8$',markersize=markersize, markeredgecolor='k', markeredgewidth=1, linewidth= line_width)
#plt.plot(qnew_8a, rdnew_8a, linestyle='-', color='#f4655c',
#         label='_None' ,linewidth=line_width, alpha= _alpha)


plt.plot(q_sims, peak_sims, marker='o',  color='#ba3878', ls='-', label=r'$h^* = 10$',markersize=markersize, markeredgecolor='k', markeredgewidth=1, linewidth= line_width)
#plt.plot(qnew_10a, rdnew_10a, linestyle='-', color='#ba3878',
#         label='_None' ,linewidth=line_width, alpha= _alpha)
#plt.plot(qnew_10a[min:max], gauss(qnew_10a[min:max], *popt_gauss_10a), color='#4b9cb9',linestyle='-',linewidth=3)

plt.plot(q_sims_500_16a, peak_sims_500_16a, marker='o', ls ='-', color="#c1ae23", label=r'$h^* = 16$',markersize=markersize, markeredgecolor='k', markeredgewidth=1, linewidth= line_width)
#plt.plot(qnew_16a, rdnew_16a, linestyle='-', color='#f5e98b',
#         label='_None' ,linewidth=line_width, alpha= _alpha)

plt.plot(q_sims_periodic[0:], peak_sims_periodic[0:], marker='None', linestyle='--', color="#ba3878", label=r'$h^* = 10$ (Periodic)', linewidth= line_width) #markersize=7, markeredgecolor='k', markeredgewidth=1,
#plt.plot(qnew_periodic, rdnew_periodic, linestyle='--', color='k',
#         label='_None' ,linewidth=line_width, alpha= _alpha)

#plt.plot(q_sims_periodic, peak_sims_periodic, 'm-',
#         label='Simulation 500um Grid H=10a Periodic', alpha= _alpha)

plt.xlabel(r'Wave number $ \mu m^{-1} $')
plt.ylabel(r'Normalized Power Spectral Density ')
#plt.ylim([0.98, 1.14])
plt.xlim([-0.005, 0.15])
plt.legend()
#plt.title('Spectral Integral vs Time')
plt.savefig(f'./compare_peaks_.png', dpi=300)

""" print(' Peak value in experiment:', np.argmax(peak_exp), ' at q = ', q_exp[np.argmax(peak_exp)])

peaks, _ = find_peaks(peak_sims, height=1.08)

print('Peak value in simulation:', peaks[1], ' at q = ', q_sims[peaks[1]])

peaks2, _ = find_peaks(peak_sims_500, height=1.08)

print(' Peak value in simulation 500um grid:', peaks2[1], ' at q = ', q_sims_500[peaks2[1]])

peaks3, _ = find_peaks(peak_sims_500_6a, height=1.05)

print(' Peak value in simulation 500um grid at 6a:', peaks3[1], ' at q = ', q_sims_500_6a[peaks3[1]]) """
