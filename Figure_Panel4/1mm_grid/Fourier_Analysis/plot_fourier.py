import numpy as np
import matplotlib.pyplot as plt
import pims
from PIL import Image, ImageFilter
from skimage.filters import window
from skimage.transform import warp_polar
import sys

#set font family and font type
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica']
plt.rcParams.update({'font.size': 20})


def save_2Ddiff(figure, filename,title,qx,qy,min,max):
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    ax.set_title(title) 
    im1 = ax.imshow(
    (figure),
    cmap='magma', aspect='equal',
     extent=[qx.min(), qx.max(), qy.min(), qy.max()],
     vmin=min , vmax=max, interpolation='none' ) #np.max(magnitude_spectrum_lowf) 12.5 np.max(figure)
    im_ratio = figure.shape[0]/figure.shape[1]
    # Add a single colorbar for both plots
    ax.set_xlabel(r"$q_x$ $ \mu m^{-1} $")
    ax.set_ylabel(r"$q_y$ $ \mu m^{-1} $")
    fig.colorbar(im1, ax=ax, orientation='vertical', fraction=0.047*im_ratio, pad=0.04)#
   # plt.show()
    
    plt.savefig(filename, dpi=300)




qnew_sim = np.loadtxt('./Saved_Files/qnew_sim.txt')
qnew_exp = np.loadtxt('./Saved_Files/qnew_exp.txt')


fourier_sim = np.loadtxt('./Saved_Files/mean_2D_fft_sims.txt')
fourier_exp = np.loadtxt('./Saved_Files/mean_2D_fft_exp.txt')



sim_shape = 2000
pixel_resolution_sims = 0.25
pixel_resolution_exp = 0.29
radius = 100
center = np.array([sim_shape, sim_shape])//2
qx = np.fft.fftfreq(sim_shape, pixel_resolution_sims) #Generate the relevant frequencies
qx = np.fft.fftshift(qx)
qy = np.fft.fftfreq(sim_shape, pixel_resolution_sims)
qy = np.fft.fftshift(qy)


qx = qx[center[0] - radius : center[0] + radius]
qy = qy[center[1] - radius : center[1] + radius]


save_2Ddiff(fourier_sim, 'fourier_sim.png', 'Simulation',qx,qy,7,10)



exp_shape = 1200
pixel_resolution_sims = 0.25
pixel_resolution_exp = 0.29
radius = 70
center = np.array([exp_shape, exp_shape])//2
qx_exp = np.fft.fftfreq(exp_shape, pixel_resolution_exp) #Generate the relevant frequencies
qx_exp = np.fft.fftshift(qx_exp)
qy_exp = np.fft.fftfreq(exp_shape, pixel_resolution_exp)
qy_exp = np.fft.fftshift(qy_exp)


qx_exp = qx_exp[center[0] - radius : center[0] + radius]
qy_exp = qy_exp[center[1] - radius : center[1] + radius]


save_2Ddiff(fourier_exp, 'fourier_exp.png', 'Experiment',qx_exp,qy_exp,5,9)