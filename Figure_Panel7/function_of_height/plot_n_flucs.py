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

#Ntilda_steady = np.loadtxt('Ntilda_steady_state.txt')
#Ntilda_random = np.loadtxt('Ntilda_random_state.txt')

#random_state_stdN = np.loadtxt('stdN_random_state.txt')
#steady_state_stdN = np.loadtxt('stdN_steady_state.txt')

#slope_random, int_random = get_alpha_from_slope(Ntilda_random, random_state_stdN)
#slope_steady, int_steady = get_alpha_from_slope(Ntilda_steady, steady_state_stdN)
#print('Random state slope:', slope_random)
#print('Clustering state slope:', slope_steady)


plt.figure( figsize=(15, 8), layout='constrained')

# use magma colormap to plot different time steps
cmap = plt.get_cmap('magma')




stdN_h_10 = np.loadtxt('./h_star/stdN_h_10.txt')
Ntilda_h_10 = np.loadtxt('./h_star/Ntilda_h_10.txt')

stdN_h_6 = np.loadtxt('./h_star/stdN_h_6.txt')
Ntilda_h_6 = np.loadtxt('./h_star/Ntilda_h_6.txt')

stdN_h_8 = np.loadtxt('./h_star/stdN_h_8.txt')
Ntilda_h_8 = np.loadtxt('./h_star/Ntilda_h_8.txt')

stdN_h_16 = np.loadtxt('./h_star/stdN_h_16.txt')
Ntilda_h_16 = np.loadtxt('./h_star/Ntilda_h_16.txt')

stdN_h_p = np.loadtxt('./h_star/stdN_h_p.txt')
Ntilda_h_p = np.loadtxt('./h_star/Ntilda_h_p.txt')


#plot this curve as well
plt.loglog(Ntilda_h_6, stdN_h_6, marker='o', linestyle='-', lw = 5, color="#615492", mec='k', label='h* = 6')
plt.loglog(Ntilda_h_8, stdN_h_8, marker='o', linestyle='-', lw = 5, color='#f4655c', mec='k', label='h* = 8')
plt.loglog(Ntilda_h_10, stdN_h_10, marker='o', linestyle='-', lw = 5, color='#ba3878', mec='k', label='h* = 10')
plt.loglog(Ntilda_h_16, stdN_h_16, marker='o', linestyle='-', lw = 5, color='#c1ae23', mec='k', label='h* = 16')
plt.loglog(Ntilda_h_p, stdN_h_p, marker='o', linestyle='--', lw = 5, color='#ba3878', mec='k', label='h* = 10 (periodic)')


slope_h6, int_h6 , err6 = get_alpha_from_slope(Ntilda_h_6, stdN_h_6)
slope_h8, int_h8 , err8 = get_alpha_from_slope(Ntilda_h_8, stdN_h_8)
slope_h10, int_h10 , err10 = get_alpha_from_slope(Ntilda_h_10, stdN_h_10)
slope_h16, int_h16 , err16 = get_alpha_from_slope(Ntilda_h_16, stdN_h_16)
slope_hp, int_hp , errp = get_alpha_from_slope(Ntilda_h_p, stdN_h_p)
print('h==6 slope:', slope_h6)
print('h==8 slope:', slope_h8)
print('h==10 slope:', slope_h10)
print('h==16 slope:', slope_h16)
print('h==10 (periodic) slope:', slope_hp)

#plot the fit in log log space


plt.loglog(np.arange(3,100,0.5), ((np.arange(3,100,0.5))**0.5)*0.3, linestyle='dotted', color='k', lw = 4, label='slope 1/2')
#plt.loglog(np.arange(3,100,0.5), ((np.arange(3,100,0.5))**1)*0.8, linestyle='--', color='grey', lw = 4, label='slope 1')
plt.xlabel(r'$ \bar{N} $')
plt.ylabel(r'$\sigma_N$')
plt.ylim([0.5, 100])
plt.legend(bbox_to_anchor=(1.05, 1),
                         loc='upper left', borderaxespad=0.)
plt.savefig('stdN_vs_Ntilda_h_star.png')
plt.show()


plt.rcParams.update({'font.size': 24})
plt.figure( figsize=(8, 5), layout='constrained')
plt.plot([6, 8, 10, 16], [slope_h6, slope_h8, slope_h10, slope_h16],  marker='o', linestyle='None', lw = 5, color='k', ms=15, mec='k', label='fixed')
plt.errorbar([10], [slope_hp], yerr=[errp], marker='d', linestyle='None', lw = 5, color='None', ms=15, mec='k', label='periodic')
plt.xlabel(r'$h^*$')
plt.ylabel(r'$\alpha$')
plt.legend(['fixed', 'periodic'])
plt.legend(bbox_to_anchor=(1.05, 1),loc='upper left', borderaxespad=0.) 
plt.ylim([0, 0.8])
plt.xlim([0, 20])
plt.savefig('alpha_vs_h_star.png')
plt.show()


#get gradient of both lines in loglog space
