import numpy as np
import matplotlib.pyplot as plt
import pims
from PIL import Image, ImageFilter
from skimage.filters import window
from skimage.transform import warp_polar
import sys
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

def func(x, a, b):
    return a * ( 1 - np.exp(-b * x))

def gauss(x,a,b,c):
    return a * np.exp(-1*((x-b)**2) / (2*(c**2))) #gaussian fit


#set font family and font type
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica']
plt.rcParams.update({'font.size': 15})



#Load files
time = np.loadtxt('time.txt')
integral = np.loadtxt('spectral_integral_exp.txt')

#Normalize integral axis
integral = integral / np.max(integral)

time_sim = np.loadtxt('time_sim.txt')
integral_sim = np.loadtxt('spectral_integral_sim.txt')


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

# plotting parameters 

line_width = 2.5

# Fit the spectral integral vs time values
time = time
popt, pcov = curve_fit(func, time, integral)

popt_sim, pcov_sim = curve_fit(func, time_sim, integral_sim) #fit the simulation data

#normalize axis by amplitude 'plateu' value

integral = integral/popt[0] #normalize exp
integral_sim = integral_sim/popt_sim[0]

fig, ax = plt.subplots(1, 1, figsize=(12, 5))
ax.plot( time,integral,marker='o' ,linestyle='none',color='#341069', label='Experiment')

ax.plot(time[:], func(time[:], 1,popt[1]), linestyle='-', color='#341069',
         label=r'fit exp: $\tau$=%5.3f' % (1/tuple(popt)[1]),linewidth=line_width)

ax.plot( time_sim,integral_sim,marker='s', linestyle='none',color='#ba3878', label='Simulation')

ax.plot(time_sim[:], func(time_sim[:], 1,popt_sim[1]), linestyle='-', color='#ba3878',
         label=r'fit sim: $\tau$=%5.3f   ' % (1/tuple(popt_sim)[1]),linewidth=line_width)

ax.text(23, 0.4, r"$ y = A_0(1- e^\frac{t}{\tau})$", fontsize=16, horizontalalignment='right')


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
plt.savefig(f'./spectral_integral_vs_frame.png', dpi=300)



## Now plot the radial average distribution/ radial average of first frame

#sys.exit(0)
peak_sims = np.loadtxt('rdnew_normed_sim.txt')
peak_exp = np.loadtxt('rdnew_normed_exp.txt')
q_sims= np.loadtxt('qnew_sim.txt')
q_exp = np.loadtxt('qnew_exp.txt')

#select region for fit
rangemin = 30
rangemax = 120
fit_q_exp = q_exp[rangemin:rangemax]
fit_peak_exp = peak_exp[rangemin:rangemax]

rangemin_sims = 40
rangemax_sims = 250
fit_q_sims = q_sims[rangemin_sims:rangemax_sims]
fit_peak_sims = peak_sims[rangemin_sims:rangemax_sims]

#fit gaussian to peak region in both sims and experiment
popt_gauss_exp, pcov_gauss_exp = curve_fit(gauss, fit_q_exp, fit_peak_exp)
popt_gauss_sims, pcov_gauss_sims = curve_fit(gauss, fit_q_sims, fit_peak_sims)

plt.figure(figsize=(8, 5))
plt.plot( q_sims,peak_sims, marker=None, linestyle='-', color='#ba3878', label='Simulation',linewidth=line_width)

plt.plot(q_exp, peak_exp, color='#341069', linestyle='-',
         label='Experiment',linewidth=line_width, alpha = 0.8)

plt.plot(fit_q_exp, gauss(fit_q_exp, *popt_gauss_exp), color='k',linestyle='--',linewidth=3)
plt.plot(fit_q_sims, gauss(fit_q_sims, *popt_gauss_sims), color='k',linestyle='--',linewidth=3)

plt.xlabel(r'Wave number  $\mu m^{-1}$')
plt.ylabel('Normalized Spectral Amplitude ')
plt.legend()
#plt.title('Spectral Integral vs Time')
plt.savefig(f'./peaks.png', dpi=300)

print(' Peak value in experiment:', np.argmax(peak_exp), ' at q = ', q_exp[np.argmax(peak_exp)])

peaks, _ = find_peaks(peak_sims, height=1.15)

print('Peak value in simulation:', peaks[0], ' at q = ', q_sims[peaks[0]])

print('Mean of peak in Gaussian fit Experiments = ',popt_gauss_exp[1], 'Standard deviation = ', popt_gauss_exp[2])
print('Mean of peak in Gaussian fit Simulations = ',popt_gauss_sims[1], 'Standard deviation = ', popt_gauss_sims[2])