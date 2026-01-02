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

#time = np.loadtxt('./1mm_10a/time.txt')
#integral = np.loadtxt('./1mm_10a/spectral_integral_exp.txt')

#Normalize integral axis
#integral = integral / np.max(integral)

time_10a = np.loadtxt('./time_sim_10a.txt')
integral_10a = np.loadtxt('./spectral_integral_sim_10a.txt')
    
time_6a = np.loadtxt('./time_sim_6a.txt')
integral_6a = np.loadtxt('./spectral_integral_sim_6a.txt')

time_16a = np.loadtxt('./time_sim_16a.txt')
integral_16a = np.loadtxt('./spectral_integral_sim_16a.txt')

time_periodic = np.loadtxt('./time_sim_periodic.txt')
integral_periodic = np.loadtxt('./spectral_integral_sim_periodic.txt')

time_8a = np.loadtxt('./time_sim_8a.txt')
integral_8a = np.loadtxt('./spectral_integral_sim_8a.txt')



integral_10a = integral_10a / np.max(integral_10a)
integral_6a = integral_6a / np.max(integral_6a)
integral_16a = integral_16a / np.max(integral_16a)
integral_periodic = integral_periodic / np.max(integral_periodic)
integral_8a = integral_8a / np.max(integral_8a)

time_10a = time_10a - time_10a[0]  # Normalize time axis for simulation
integral_10a = integral_10a - integral_10a[0]  # Normalize integral axis for simulation
integral_6a = integral_6a - integral_6a[0]
integral_16a = integral_16a - integral_16a[0]
integral_periodic = integral_periodic - integral_periodic[0]
integral_8a = integral_8a - integral_8a[0]

skip = True
skipno = 43
_alpha = 0.8
#if skip:
 #   time = time[skipno:] - time[skipno]  # Skip the first 40 frames
 #   integral = integral[skipno:] - integral[skipno]  # Skip the first 40 frames
    

#time = time*5 
#popt, pcov = curve_fit(func, time, integral)

popt_sim, pcov_sim = curve_fit(func, time_10a, integral_10a) #fit the simulation data

popt_6a, pcov_6a = curve_fit(func, time_6a, integral_6a) 

popt_16a, pcov_16a = curve_fit(func, time_16a, integral_16a)

popt_periodic, pcov_periodic = curve_fit(func, time_periodic, integral_periodic) 

popt_8a, pcov_8a = curve_fit(func, time_8a, integral_8a)



fig, ax = plt.subplots(1, 1, figsize=(10, 8))
ax.plot( time_6a,integral_6a/popt_6a[0], marker='o' ,linestyle='none',color='#615492', label=r'$h^* = 6$', markeredgecolor='k', markeredgewidth=1,markersize=8)
ax.plot(time_6a[:], func(time_6a[:], *popt_6a)/popt_6a[0], linestyle='-', color='#615492',
         label=r'fit exp: $\tau$=%5.1f' % (1/tuple(popt_6a)[1]),linewidth=line_width, alpha= _alpha)

ax.plot( time_8a,integral_8a/popt_8a[0], marker='o' ,linestyle='none',color="#f4655c", label=r'$h^* = 8$', markeredgecolor='k', markeredgewidth=1,markersize=8)
ax.plot(time_8a[:], func(time_8a[:], *popt_8a)/popt_8a[0], linestyle='-', color='#f4655c',
         label=r'fit exp: $\tau$=%5.1f' % (1/tuple(popt_8a)[1]),linewidth=line_width, alpha= _alpha)

ax.plot( time_10a,integral_10a/popt_sim[0], marker='o' ,linestyle='none',color='#ba3878', label=r'$h^* = 10$', markeredgecolor='k', markeredgewidth=1,markersize=8)
ax.plot(time_10a[:], func(time_10a[:], *popt_sim)/popt_sim[0], linestyle='-', color='#ba3878',
         label=r'fit exp: $\tau$=%5.1f' % (1/tuple(popt_sim)[1]),linewidth=line_width, alpha= _alpha)

ax.plot( time_16a,integral_16a/popt_16a[0], marker='o' ,linestyle='none',color="#f5e98b", label=r'$h^* = 16$', markeredgecolor='k', markeredgewidth=1,markersize=8)
ax.plot(time_16a[:], func(time_16a[:], *popt_16a)/popt_16a[0], linestyle='-', color='#f5e98b',
         label=r'fit exp: $\tau$=%5.1f' % (1/tuple(popt_16a)[1]),linewidth=line_width, alpha= _alpha)



#ax.plot( time_periodic,integral_periodic/np.mean(integral_periodic), marker='o' ,linestyle='none',color="#242627", label=r'500 $\mu m$ Grid H = 10a Periodic', markeredgecolor='k', markeredgewidth=1)
#ax.plot(time_periodic[:], func(time_periodic[:], *popt_periodic)/np.mean(integral_periodic), linestyle='-', color='#242627',
#         label=r'fit exp: $\tau$=%5.1f' % (1/tuple(popt_periodic)[1]),linewidth=line_width, alpha= _alpha)


ax.set_xlabel('Time (s)')
ax.set_ylabel('Spectral Integral Value (a.u.)')
ax.legend(loc= 'lower right', fontsize=15)
plt.ylim([0,1.2])
plt.xlim([0, 15])
plt.savefig(f'./spectral_integral_vs_frame_NONLOG.png', dpi=300)

