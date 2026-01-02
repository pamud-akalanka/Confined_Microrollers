import numpy as np
import matplotlib.pyplot as plt
import pims
from PIL import Image, ImageFilter
from skimage.filters import window
from skimage.transform import warp_polar
import sys
from matplotlib.ticker import MultipleLocator

#set font family and font type
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica']
plt.rcParams.update({'font.size': 50})


def save_2Ddiff(figure, filename,title,qx,qy,min,max):
    fig, ax = plt.subplots(1, 1, figsize=(18,13 ))

    #ax.set_title(title) 
    im1 = ax.imshow(
    (figure ),
    cmap='magma', aspect='equal',
     extent=[qx.min(), qx.max(), qy.min(), qy.max()],
     vmin=min , vmax=max, interpolation='none' ) #np.max(magnitude_spectrum_lowf) 12.5 np.max(figure)
    im_ratio = figure.shape[0]/figure.shape[1]
    # Add a single colorbar for both plots
    ax.set_xlabel(r"$q_x$ $ \mu m^{-1} $",fontsize= 35)
    ax.set_ylabel(r"$q_y$ $ \mu m^{-1} $",fontsize= 35)
    # Set x-axis major ticks every 0.5 units
    ax.xaxis.set_major_locator(MultipleLocator(0.08))
# Set y-axis major ticks every 0.2 units
    ax.yaxis.set_major_locator(MultipleLocator(0.08))
    fig.colorbar(im1, ax=ax, orientation='vertical', fraction=0.047*im_ratio, pad=0.04)#
   # plt.show()
    
    plt.savefig(filename, dpi=300)




qnew_sim = np.loadtxt('./qnew_sim_1mm.txt')
qnew_exp = np.loadtxt('./qnew_exp.txt')


fourier_sim = np.loadtxt('./mean_2D_fft_sims.txt')
fourier_exp = np.loadtxt('./mean_2D_fft_exp.txt')


fourier_exp = np.rot90(fourier_exp, k=1, axes=(0,1)) #rotate 90 degrees to match the orientation

sim_shape = 2082
pixel_resolution_sims = 0.24015
pixel_resolution_exp = 0.293
radius = 100
center = np.array([sim_shape, sim_shape])//2
qx = np.fft.fftfreq(sim_shape, pixel_resolution_sims) #Generate the relevant frequencies
qx = np.fft.fftshift(qx)
qy = np.fft.fftfreq(sim_shape, pixel_resolution_sims)
qy = np.fft.fftshift(qy)


qx = qx[center[0] - radius : center[0] + radius]
qy = qy[center[1] - radius : center[1] + radius]

#invert log
fourier_sim = np.abs(np.log(fourier_sim + 1e-10))  # add a small constant to avoid log(0)
fourier_sim = (1 - fourier_sim/np.max(fourier_sim))
fourier_sim = fourier_sim/np.max(fourier_sim)


save_2Ddiff(fourier_sim, 'fourier_sim.png', 'Simulation',qx,qy,np.min(fourier_sim),np.max(fourier_sim))
print('min sim',np.min(fourier_sim))



exp_shape = 1200
pixel_resolution_sims = 0.24015
pixel_resolution_exp = 0.293
radius = 100 # this is the lngth of the 2d fft array
center = np.array([exp_shape, exp_shape])//2
qx_exp = np.fft.fftfreq(exp_shape, pixel_resolution_exp) #Generate the relevant frequencies
qx_exp = np.fft.fftshift(qx_exp)
qy_exp = np.fft.fftfreq(exp_shape, pixel_resolution_exp)
qy_exp = np.fft.fftshift(qy_exp)


qx_exp = qx_exp[center[0] - radius : center[0] + radius]
qy_exp = qy_exp[center[1] - radius : center[1] + radius]

print('qx exp max', qx_exp.max())
cutoff = int((100/qx_exp.max())*0.17)  
center_of_fourier = np.array(fourier_exp.shape)//2
fourier_exp = fourier_exp[center_of_fourier[0] - cutoff : center_of_fourier[0] + cutoff, center_of_fourier[0] - cutoff : center_of_fourier[0] + cutoff] 

center = (qx_exp.shape[0])//2
qx_exp = qx_exp[center - cutoff : center + cutoff]
qy_exp = qy_exp[center - cutoff : center + cutoff]

#invert log
fourier_exp = np.abs(np.log(fourier_exp + 1e-10))  # add a small constant to avoid log(0)
fourier_exp = (1 - fourier_exp/np.max(fourier_exp))
fourier_exp = fourier_exp/np.max(fourier_exp)

save_2Ddiff(fourier_exp, 'fourier_exp.png', 'Experiment',qx_exp,qy_exp,np.min(fourier_exp),0.8)
#print('min exp',np.min(fourier_exp))