import matplotlib.pyplot as plt
import numpy as np
import time
import sys
from scipy.optimize import curve_fit

#set font family and font type
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica']
plt.rcParams.update({'font.size': 19})

def linear(x, a, b):
    return a*x + b

def get_alpha_from_slope(N_tilda, std_N):
    '''
    Given the slope in log-log space, return the alpha value.
    Input:
    slope = float, slope in log-log space.
    Output:
    alpha = float, alpha value.
    '''
    popt, pcov = curve_fit(linear, np.log(N_tilda), np.log(std_N))
    slope = popt[0]
    intercept = popt[1]
    err = np.sqrt(np.diag(pcov))[0] 
    return slope, intercept, err

Ntilda_steady = np.loadtxt('Ntilda_steady_state.txt')
#Ntilda_random = np.loadtxt('Ntilda_random_state.txt')




#random_state_stdN = np.loadtxt('stdN_random_state.txt')
steady_state_stdN = np.loadtxt('stdN_steady_state.txt')

#slope_random, int_random = get_alpha_from_slope(Ntilda_random, random_state_stdN)
#slope_steady, int_steady = get_alpha_from_slope(Ntilda_steady, steady_state_stdN)
#print('Random state slope:', slope_random)
#print('Clustering state slope:', slope_steady)

N_steps = 345 #MAke sure this is correct and matches the data file
dm = int(N_steps/10)
plt.figure( figsize=(15, 8), layout='constrained')

# use magma colormap to plot different time steps
cmap = plt.get_cmap('magma')

# use cmap to get colors
colors = [cmap(i) for i in np.linspace(0, 1, int(N_steps/dm) + 2)]

for f in range(0, int(N_steps)-1, dm):
    stdN_t = np.loadtxt('./time_steps/stdN_t_' + str(f) + '.txt')
    Ntilda_t = np.loadtxt('./time_steps/Ntilda_t_' + str(f) + '.txt')
    print('Time step', f)

    #plot this curve as well
    plt.loglog(Ntilda_t, stdN_t, marker='o', linestyle='-', lw = 5, color=colors[f//dm], mec='k', label='t='+str(np.round(f*0.05,1))+' s')



#plt.loglog(Ntilda_steady, steady_state_stdN, marker='o', linestyle='-', lw = 5, color=colors[-1], mec='k', label='t='+str(345*0.05)+' s')
#plot the fit in log log space

plt.loglog(np.arange(3,100,0.5), ((np.arange(3,100,0.5))**0.5)*0.4, linestyle='dotted', color='k', lw = 4, label='slope 1/2')
#plt.loglog(np.arange(3,1000,0.5), ((np.arange(3,1000,0.5))**1)*0.8, linestyle='--', color='grey', lw = 4, label='slope 1')
plt.xlabel(r'$\bar{N}$')
plt.ylabel(r'$\sigma_N$')
plt.ylim([0.5, 100])
plt.legend(bbox_to_anchor=(1.05, 1),
                         loc='upper left', borderaxespad=0.)
plt.savefig('stdN_vs_Ntilda_time_1mmGrid.png')
plt.show()


plt.rcParams.update({'font.size': 24})
plt.figure( figsize=(8, 5), layout='constrained')

for f in range(0, int(N_steps)-1, dm):
    stdN_t = np.loadtxt('./time_steps/stdN_t_' + str(f) + '.txt')
    Ntilda_t = np.loadtxt('./time_steps/Ntilda_t_' + str(f) + '.txt')
    print('Time step', f)

    slope_t, int_t , errt = get_alpha_from_slope(Ntilda_t, stdN_t
                                                 )
    plt.plot( np.round(f*0.05,1), slope_t, marker='o', linestyle='None', lw = 5, color='k', ms=15, mec='k')

plt.xlabel(r'$time (s) $')
plt.ylabel(r'$\alpha$')
plt.ylim([0.0, 0.8])
plt.xlim([0, 20])
plt.savefig('alpha_vs_time.png')
plt.show()

#get gradient of both lines in loglog space
