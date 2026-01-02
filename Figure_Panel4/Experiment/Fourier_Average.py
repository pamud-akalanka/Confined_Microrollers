import numpy as np
import matplotlib.pyplot as plt
import pims
from PIL import Image, ImageFilter
from skimage.filters import window
from skimage.transform import warp_polar
import sys
import warnings

@pims.pipeline
def conv_grey(frame):
    one_channel = frame[:,:,0]
    return one_channel

def bkg_max(frames):
    x = np.array(frames)
    return np.max(frames,axis=0)

def radial_average(image,pixel_resolution,r_cutoff=100):
    
    center = np.array(image.shape) // 2 # determine the center of image
    y, x = np.indices(image.shape) #create a grid of x,y corrdinate of the image
    r = np.sqrt((x - center[0])**2 + (y - center[1])**2) # This gives an array of same shape as image, with each pixel's distance from the center
    r = r.astype(int) 

    max_radius = np.max(r) # Maximum radius from the center
    tbin = np.bincount(r.ravel(), image.ravel()) # Count the sum of pixel values for each radius 'bin'
    nr = np.bincount(r.ravel()) # How many pixels are there in each radius 'bin'? i.e. circumference of each circle radius r -> 2*pi*r

    radial_avg = tbin / nr
    radial_avg= radial_avg[:r_cutoff] 

    return radial_avg, max_radius


def save_2Ddiff(figure, filename,title, radial_dist, q):
    fig, ax = plt.subplots(2, 1, figsize=(7, 12))
    plt.subplots_adjust(wspace=0.5)  # Adjust space between subplots

    ax[1].set_title(title) 
    im1 = ax[1].imshow(
    (figure),
    cmap='magma', aspect='equal',
     extent=[qx.min(), qx.max(), qy.min(), qy.max()],
     vmin=np.min(magnitude_spectrum_lowf) , vmax=np.max(magnitude_spectrum_lowf) ) #np.max(magnitude_spectrum_lowf) 12.5
    im_ratio = figure.shape[0]/figure.shape[1]
    # Add a single colorbar for both plots
    ax[1].set_xlabel("$q_x$ $ um^{-1} $")
    ax[1].set_ylabel("$q_y$ $ um^{-1} $")
    fig.colorbar(im1, ax=ax[1], orientation='vertical', fraction=0.047*im_ratio, pad=0.04)#

    im2 = ax[0].plot(q, radial_dist, marker=None, linestyle='-', color='b')
    #ax[1].set_title(f'Radial Average of PSD') 
    ax[0].plot(q,radial_dist, marker=None, linestyle='-', color='b')
    #ax[1].set_ylim([12, 15])  # Set y-axis limits for better visibility
    ax[0].set_xlabel("$ q_r $ $ um^{-1} $")
    ax[0].set_ylabel("Amplitude (a.u.)")

    
    plt.savefig(filename, dpi=300)
    plt.close()
    

def save1Dfig(radial_array,q, filename,title):
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.set_title(title) 
    plt.plot(q,radial_array, marker=None, linestyle='-', color='b')
    plt.ylim([10, 14])  # Set y-axis limits for better visibility
    ax.set_xlabel("q")
    ax.set_ylabel(" Radially Averaged Amplitude (a.u.)")
    plt.savefig(filename, dpi=300)
    

def interp1d(x, y):
    x_new = np.linspace(np.min(x), np.max(x), num=1000)
    yinterp = np.interp(x_new, x, y)
    """Interpolate y values at new_x based on x and y."""
    return  x_new, yinterp

def compute_trapz(radial_dist, q):

    return np.trapz(radial_dist, q)  

def Compute_Save_RadialDistribution(magnitude_spectrum,qx, pixel_resolution,plotno, r_cutoff, save): #magnitude spectrum can be fft or psd

    radial_avg,max_radius = radial_average(magnitude_spectrum,pixel_resolution, r_cutoff)
    center = qx.shape[0] // 2
    qnew, rdnew = qx[center:], radial_avg  # No interpolation
    trapz_value = compute_trapz(rdnew, qnew)  # Compute the trapezoidal integral of the radial average
    
    if save:
        save_2Ddiff(magnitude_spectrum_lowf, f'./FFT_Plots/{i}_fft.png', f'FFT {i}',rdnew,qnew) #save each FFT plot

    return trapz_value, rdnew, qnew  # Return the trapezoidal integral value







#################################################    
warnings.filterwarnings("ignore", category=FutureWarning, module='pims')
#change tiff stack here ------>

frame_set1 = (pims.open('./Experiment_ThresholdedPlots/*.tif'))            #Experiment


# Define parameters
a = 1.02 # Radius of particle in both experiment and simulation
pixel_resolution =  0.293 #0.152  # 0.25 um/pixel for simulation, 0.29 um/px for experiment
rho0 = np.array(frame_set1[0])

rho0_m = np.mean(rho0)

#for computing the average PSD of the steady state pattern
highNo = 200
LowNo = 120

time_between_frames_exp = 0.5 #s


cutoff_frequency = 0.0084  # Set the cutoff frequency for the high-pass filter um^-1
window_size_um = frame_set1[0].shape[0] * pixel_resolution 

islog = False  # Set to True for logarithmic scaling of the magnitude spectrum
ismasked = False
do_dispersion = False # Set to True to compute and plot the dispersion relation

fftBox = [] #empty list
trap_z = [] #empty list to store the trapz values

# These are the frame numbers to calculate the average of the initial condition
t1 = 0 # in frames #
t2 = 44 # in frames # should be around 30 not 100 ?



spectral_t1 = np.zeros(100)  # Initialize with zeros 
q_spectral = []

bkg_fac = bkg_max(frame_set1)
print('Background factor:', bkg_fac.shape)

for i in range(0,highNo,1):

    print(f"Processing frame {i+1}/{len(frame_set1)}")
    print('Dimensional time:', (i)*time_between_frames_exp)

    frame_raw = (frame_set1[i])
    #frame_raw = frame_raw/bkg_fac
    mean = np.mean(frame_raw) #fluctuations of density around mean of the first frame
    frame = (frame_raw - mean)  # Remove DC component

    #Try a hannowing window 
    windowedFrame = frame * window('hann', frame.shape)

    # Compute the 2D FFT
    grid1 = windowedFrame

    fft = np.fft.fft2(grid1)

    # Shift the zero-frequency component to the center of the spectrum
    fft_shifted = np.fft.fftshift(fft)

    if ismasked:
        #High pass filter with very low cutoff frequency
        # Create a mask with the same shape as fft_shifted
        mask = np.ones_like(fft_shifted, dtype=np.float64)

        # Define the center and radius
        center = np.array(mask.shape) // 2

        radius = np.round(cutoff_frequency*window_size_um)  # Set the radius of pixels to be masked

        # Create a circular mask
        for x in range(mask.shape[0]):
            for y in range(mask.shape[1]):
                if np.sqrt((x - center[0])**2 + (y - center[1])**2) <= radius:
                    mask[x, y] = 0

        # Apply the mask to fft_shifted    
        fft_shifted *= mask

    fftBox.append(((fft_shifted)/np.size(fft_shifted)).astype(np.complex64))  #FFT components

    # Compute the magnitude spectrum
    magnitude_spectrum = np.abs(fft_shifted) / np.size(frame_raw)  # Take the absolute value of magnitude and normalize by length of sample

    psd = magnitude_spectrum**2  # Power spectrum


    shape = magnitude_spectrum.shape
  
    radius = 100 # only take lower frequencies #should be equal to r_cutoff
    center =  np.array(shape) // 2

    magnitude_spectrum_lowf = magnitude_spectrum[center[0] - radius : center[0] + radius, center[1] - radius : center[1] + radius]
    psd_lowf = psd[center[0] - radius : center[0] + radius, center[1] - radius : center[1] + radius]    

    qx = np.fft.fftfreq(np.shape(frame_set1[0])[0], pixel_resolution) #Generate the relevant frequencies
    qx = np.fft.fftshift(qx)
    qy = np.fft.fftfreq(np.shape(frame_set1[0])[1], pixel_resolution)
    qy = np.fft.fftshift(qy)



    qx = qx[center[0] - radius : center[0] + radius] # this is a two sided spectrum; positive and negative frequencies
    qy = qy[center[1] - radius : center[1] + radius]



    if i ==0:
        meanFFT = np.zeros_like(magnitude_spectrum_lowf) #Define the size of the FFT's in the first iteration
        psd_meanFFT = np.zeros_like(psd_lowf)

    if i>=LowNo and i <= highNo: # compute the mean of the steady state pattern signal
        meanFFT += (magnitude_spectrum_lowf / (highNo - LowNo +1 )) #average of the FFT components
        psd_meanFFT += (psd_lowf / (highNo - LowNo + 1 )) #average of the PSD components

    # compute the spectral integral using the absolute value of the FFT
    #spectral_integral, _ , _ = Compute_Save_RadialDistribution(magnitude_spectrum_lowf,qx, pixel_resolution, i, radius, False) 
    radial_FFT, _ = radial_average(magnitude_spectrum_lowf,pixel_resolution, r_cutoff=radius)
    center = qx.shape[0] // 2
    spectral_integral = compute_trapz(np.log(radial_FFT), qx[center:])  # Compute the trapezoidal integral of the logarithm of radial average



    # compute the PSD
    psd_spectral_integral, psd_new, psd_qnew = Compute_Save_RadialDistribution(psd_lowf,qx, pixel_resolution, i, radius, True) #save radial average of each PSD plot
    #psd_new, radius_max = radial_average(psd_lowf,pixel_resolution, r_cutoff=radius)


    if (i) >= t1 and (i) <= t2:
        if (t2-t1) > 0:
            spectral_t1 += psd_new/(t2-t1 + 1) # compute the average radial PSD distribution for the initial condition (t1 to t2 in frames)
            q_spectral = psd_qnew

  
    

    trap_z.append(spectral_integral) #compute the trapz of the radial average

# exit for loop





dimensional_time = np.arange(0,len(trap_z))*time_between_frames_exp
plt.figure(figsize=(10, 5))
plt.plot( dimensional_time,trap_z, marker=None, linestyle='-', color='b')
plt.xlabel('Time (s)')
plt.ylabel('Spectral Integral Value (a.u.)')
plt.title('Spectral Integral vs Frame Number')
plt.savefig(f'./spectral_integral_vs_frame.png', dpi=300)
np.savetxt(f'./spectral_integral_exp.txt', np.array(trap_z), fmt='%.6f') 
np.savetxt(f'./time_exp.txt', dimensional_time, fmt='%.6f')



# save radial average
print('Calculating radial average of the mean diffraction pattern due to symmetry...')
radial_psd,max_radius = radial_average(psd_meanFFT,pixel_resolution, r_cutoff=radius)
print(f'Maximum radius from the center for the radial distribution: {max_radius}')
center = qx.shape[0] // 2
qnew = qx[center:]  # No interpolation


#save 2d mean diffraction pattern
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
plt.plot(qnew,np.divide(radial_psd,spectral_t1), marker='o', linestyle=None, color='b', label='t>t1')
ax.set_xlabel("q")
ax.set_ylabel(" PSD ratio (a.u.)")
ax.legend(fontsize=7, loc='upper right')
plt.savefig(f'./radial_average_PSD_mean_exp.png', dpi=300)

np.savetxt(f'./radial_psd_mean_exp.txt', np.array(radial_psd/spectral_t1), fmt='%.6f')
np.savetxt(f'./qnew_exp.txt', qnew, fmt='%.6f')
np.savetxt(f'./mean_2d_fft_exp.txt', meanFFT, fmt='%.6f')


# plot all signals in one plot
plt.figure(figsize=(10, 7))
#plt.plot(qnew,np.divide(radial_psd,spectral_t1), marker='o', linestyle=None, color='b', label='Corrected Signal')
plt.plot(qnew, spectral_t1, marker='s', linestyle=None, color='r', label='Initial Condition Signal')
plt.plot(qnew,radial_psd, marker='o', linestyle=None, color='g', label='Raw Signal')
plt.xlabel("Wave Number")
plt.ylabel(" PSD (a.u.)")
plt.xlim([0, 0.06])
plt.title('Radial Average of PSD (Comparing Raw, Initial Condition and Corrected Signals)')
plt.legend()
plt.savefig(f'./compare_all_signals_exp.png', dpi=300)
np.savetxt(f'./initial_condition_signal_exp.txt', spectral_t1, fmt='%.6f')
np.savetxt(f'./raw_signal_exp.txt', radial_psd, fmt='%.6f')