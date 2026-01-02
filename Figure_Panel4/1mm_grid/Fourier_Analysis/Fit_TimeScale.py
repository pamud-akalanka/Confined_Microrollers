import numpy as np
import matplotlib.pyplot as plt
import pims
from PIL import Image, ImageFilter
from skimage.filters import window
from skimage.transform import warp_polar
import sys
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from matplotlib.ticker import MultipleLocator

def func(x, a, b):
    return a * ( 1 - np.exp(-b * x))

def gauss(x,a,b,c):
    return a * np.exp(-1*((x-b)**2) / (2*(c**2))) #gaussian fit


#set font family and font type
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica']
plt.rcParams.update({'font.size': 19})



#Load files
time = np.loadtxt('time_exp.txt')
integral = np.loadtxt('spectral_integral_exp.txt')


time_sim = np.loadtxt('time_sim_10a_500.txt')
integral_sim = np.loadtxt('spectral_integral_sim_10a_500.txt')

#Normalize values and shift the axis
integral_sim = integral_sim / np.max(integral_sim)
time_sim = time_sim - time_sim[0]  # Normalize time axis for simulation
integral_sim = integral_sim - integral_sim[0]  # Normalize integral axis for simulation


skip = True
skipno = 44
skipend = 90

if skip:
    time = time[skipno:skipend] - time[skipno]  # Skip the first 40 frames
    integral = integral[skipno:skipend] - integral[skipno]  # Skip the first 40 frames

#print(len(time))
#max = np.max(integral)
#Normalize integral axis
#integral = integral / max
# plotting parameters 

line_width = 3

# Fit the spectral integral vs time values
time = time
popt, pcov = curve_fit(func, time, integral)

popt_sim, pcov_sim = curve_fit(func, time_sim, integral_sim) #fit the simulation data

#normalize axis by amplitude 'plateu' value

integral = integral/popt[0] #normalize exp
integral_sim = integral_sim/popt_sim[0]

fig, ax = plt.subplots(1, 1, figsize=(8, 7))
ax.plot( time,integral/np.max(integral),marker='o' ,linestyle='none',color='#341069', label='Experiment',markeredgecolor='k', markeredgewidth=1)

ax.plot(time[:], func(time[:], 1,popt[1])/np.max(func(time[:], 1,popt[1])), linestyle='-', color='#341069',
         label=r'fit exp: $\tau$=%5.1f s' % (1/tuple(popt)[1]),linewidth=line_width)

ax.plot( time_sim,integral_sim,marker='s', linestyle='none',color='#ba3878', label='Simulation',markeredgecolor='k', markeredgewidth=1)

ax.plot(time_sim[:], func(time_sim[:], 1,popt_sim[1]), linestyle='-', color='#ba3878',
         label=r'fit sim: $\tau$=%5.1f s   ' % (1/tuple(popt_sim)[1]),linewidth=line_width)

ax.text(23, 0.5, r"$ y = A_0(1- e^\frac{t}{\tau})$", fontsize=18, horizontalalignment='right', verticalalignment='top')


print(f'Fit parameters: a = {popt[0]}, b = {popt[1]}')
#plt.xlabel(r'$ \dfrac{a}{\langle v_x \rangle} $ ')
ax.set_xlabel('Time (s)')
#ax[0].set_xlabel('Time (s)')
ax.set_ylabel('Spectral Integral Value (a.u.)')
#plt.ylim([0 , 0.05])
ax.legend()
ax.legend(loc= 'lower right')
ax.set_ylabel('Spectral Integral Value (a.u.)')
#plt.title('Spectral Integral vs Time')
plt.savefig(f'./spectral_integral_vs_frame_exp_500a.png', dpi=300)

sys.exit(0)

## Now plot the radial average distribution/ radial average of first frame
plt.rcParams.update({'font.size': 15})
#sys.exit(0)
peak_sims = np.loadtxt('rdnew_normed_sim.txt')
peak_exp = np.loadtxt('rdnew_normed_exp.txt')
q_sims= np.loadtxt('qnew_sim.txt')
q_exp = np.loadtxt('qnew_exp.txt')

#select region for fit
rangemin = 3
rangemax = 15
fit_q_exp = q_exp[rangemin:rangemax]
fit_peak_exp = peak_exp[rangemin:rangemax]#/np.max(peak_exp)

rangemin_sims = 2
rangemax_sims = 20
fit_q_sims = q_sims[rangemin_sims:rangemax_sims]
fit_peak_sims = peak_sims[rangemin_sims:rangemax_sims]#/np.max(peak_sims)

#fit gaussian to peak region in both sims and experiment
popt_gauss_exp, pcov_gauss_exp = curve_fit(gauss, fit_q_exp, fit_peak_exp)
popt_gauss_sims, pcov_gauss_sims = curve_fit(gauss, fit_q_sims, fit_peak_sims)

plt.figure(figsize=(10, 7))
plt.plot( q_sims,peak_sims, linestyle='-',linewidth=line_width, color='#ba3878', marker='s', markeredgecolor='k', markeredgewidth=1,label='Simulation')

plt.plot(q_exp, peak_exp, color='#341069', linestyle='-',
         label='Experiment',linewidth=line_width, marker='o', markeredgecolor='k', markeredgewidth=1)

plt.plot(q_exp[2:17], gauss(q_exp[2:17], *popt_gauss_exp), color="#5c7fc6",linestyle='--',linewidth=3,alpha = 1)
plt.plot(q_sims[2:22], gauss(q_sims[2:22], *popt_gauss_sims), color='#5c7fc6',linestyle='--',linewidth=3, alpha = 1)

plt.xlabel(r'Wave number  $\mu m^{-1}$')
plt.ylabel('Absolute Fourier Amplitude Ratio')
# Set x-axis major ticks every 0.5 units
ax.xaxis.set_major_locator(MultipleLocator(0.5))
# Set y-axis major ticks every 0.2 units
ax.yaxis.set_major_locator(MultipleLocator(0.2))
plt.legend(loc='lower left')
plt.ylim([1.00, 1.175])
plt.xlim([0, 0.2])
#plt.title('Spectral Integral vs Time')
plt.savefig(f'./peaks.png', dpi=300)

#print(' Peak value in experiment:', np.argmax(peak_exp), ' at q = ', q_exp[np.argmax(peak_exp)])

#peaks, _ = find_peaks(peak_sims, height=1.15)

#print('Peak value in simulation:', peaks[0], ' at q = ', q_sims[peaks[0]])

print('Mean of peak in Gaussian fit Experiments = ',popt_gauss_exp[1], 'Standard deviation = ', popt_gauss_exp[2])
print('Mean of peak in Gaussian fit Simulations = ',popt_gauss_sims[1], 'Standard deviation = ', popt_gauss_sims[2])