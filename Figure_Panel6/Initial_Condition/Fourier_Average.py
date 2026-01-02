import numpy as np
import matplotlib.pyplot as plt
import pims
from PIL import Image, ImageFilter
from skimage.filters import window
from skimage.transform import warp_polar
import sys
import warnings
#pims.plugins.configure_imageio()

@pims.pipeline
def conv_grey(frame):
    one_channel = frame[:,:,0]
    return one_channel

def bkg_max(frames):
    x = np.array(frames)
    return np.max(frames,axis=0)

def radial_average(image,pixel_resolution,r_cutoff=100):
    
    center = np.array(image.shape) // 2 # determine the center of image
    print(image.shape)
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
    #ax = axes.ravel()
    ax[1].set_title(title) 
    im1 = ax[1].imshow(
    (figure),
    cmap='magma', aspect='equal',
     extent=[qx.min(), qx.max(), qy.min(), qy.max()],
     vmin=7, vmax=np.max(magnitude_spectrum_lowf)) #np.max(magnitude_spectrum_lowf) 12.5
    im_ratio = figure.shape[0]/figure.shape[1]
    # Add a single colorbar for both plots
    ax[1].set_xlabel("$q_x$ $ um^{-1} $")
    ax[1].set_ylabel("$q_y$ $ um^{-1} $")
    fig.colorbar(im1, ax=ax[1], orientation='vertical', fraction=0.047*im_ratio, pad=0.06)

    im2 = ax[0].plot(q, radial_dist, marker='o', linestyle=None, color='b')
    #ax[1].set_title(f'Radial Average of PSD') 
    ax[0].plot(q,radial_dist, marker='o', linestyle=None, color='b')
    #ax[1].set_ylim([12, 15])  # Set y-axis limits for better visibility
    ax[0].set_xlabel("$ q_r $ $ um^{-1} $")
    ax[0].set_ylabel("Amplitude (a.u.)")
    
    plt.savefig(filename, dpi=300)
    

def save1Dfig(radial_array,q, filename,title):
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.set_title(title) 
    plt.plot(q,radial_array, marker='o', linestyle=None, color='b')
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

def Compute_Save_RadialDistribution(magnitude_spectrum,qx, pixel_resolution, filepath,plotno, r_cutoff):

    radial_avg,max_radius = radial_average(magnitude_spectrum,pixel_resolution, r_cutoff)
    #print(f'Maximum radius from the center for the radial distribution: {max_radius}')
    center = qx.shape[0] // 2

    qnew, rdnew = qx[center:], radial_avg  # No interpolation
    #qnew, rdnew = interp1d(qx[center:], radial_avg) #interpolate the radial average
    #save1Dfig(rdnew,qnew, filepath, f'Radial Average of plot {plotno}') #save radial average of mean diffraction pattern
    
    trapz_value = compute_trapz(rdnew, qnew)  # Compute the trapezoidal integral of the radial average
    save_2Ddiff(magnitude_spectrum_lowf, f'./FFT_Plots/{i}_fft.png', f'FFT {i}',rdnew,qnew) #save each FFT plot

    return trapz_value, rdnew, qnew  # Return the trapezoidal integral value







#################################################    

#change tiff stack here ------>
#ignore warnings
warnings.filterwarnings("ignore", category=FutureWarning, module='pims')
frame_set1 = (pims.open('./Image_Analysis/*.tif')) 


a = 1.02 # Radius of particle in both experiment and simulation
pixel_resolution =  0.1681  #0.152  # 0.25 um/pixel for simulation, 0.29 um/px for experiment


rho0 = np.array(frame_set1[0])
rho0_m = np.mean(rho0)

 #for average
highNo = 10                #300  #sims - 117#len(frame_set1) 
LowNo = 0                  #120#sims - 20
#avgNo = 55
time_between_frames_exp = 0.5 #s
time_between_frames_sim = 0.25 #s


cutoff_frequency = 0.0084  # Set the cutoff frequency for the high-pass filter um^-1
window_size_um = 350

islog = True  # Set to True for logarithmic scaling of the magnitude spectrum
ismasked = False
do_dispersion = False # Set to True to compute and plot the dispersion relation

fftBox = [] #empty list
trap_z = [] #empty list to store the trapz values



t1 = 0 # in frames #
t2 = 0 # t_scale #5
#t3 =  80 # t_scale #20


spectral_t1 = np.zeros(1000)  # Initialize with zeros 
q_spectral = []

bkg_fac = bkg_max(frame_set1)
print('Background factor:', bkg_fac.shape)
print('image shape:', frame_set1[0].shape)


for i in range(0,highNo,1):#len(frame_set1),1):

    print(f"Processing frame {i+1}/{len(frame_set1)}")
    print('Dimensional time:', (i)*time_between_frames_sim)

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
    if ismasked:
        fft_shifted *= mask

    fftBox.append(((fft_shifted)/np.size(fft_shifted)).astype(np.complex64))  #FFT components

    # Compute the magnitude spectrum
   # magnitude_spectrum = (fft_shifted)*np.conj(fft_shifted)  # Power spectrum instead of amplitude spectrum
    magnitude_spectrum = np.abs(fft_shifted)/ np.size(frame_raw)  # Take the absolute value to
    psd = (magnitude_spectrum)**2  # Power Spectral Density

    shape = magnitude_spectrum.shape
  
    radius = 100 # only take lower frequencies #should be equal to r_cutoff
    center =  np.array(shape) // 2
    magnitude_spectrum_lowf = magnitude_spectrum[center[0] - radius : center[0] + radius, center[1] - radius : center[1] + radius]
    psd_lowf = psd[center[0] - radius : center[0] + radius, center[1] - radius : center[1] + radius]

    qx = np.fft.fftfreq(np.shape(frame_set1[0])[1], pixel_resolution) #Generate the relevant frequencies
    qx = np.fft.fftshift(qx)
    qy = np.fft.fftfreq(np.shape(frame_set1[0])[0], pixel_resolution)
    qy = np.fft.fftshift(qy)


    qx = qx[center[0] - radius : center[0] + radius]
    qy = qy[center[1] - radius : center[1] + radius]

    #fftBox.append((magnitude_spectrum_lowf/np.size(magnitude_spectrum_lowf)).astype(np.float64))  #abs of FFT components

    if i ==0:
        meanFFT = np.zeros_like(magnitude_spectrum_lowf)
        meanpsd = np.zeros_like(psd_lowf)

    if i>=LowNo and i <= highNo:
        meanFFT += (magnitude_spectrum_lowf / (highNo - LowNo  )) #average of the FFT components in time
        meanpsd += (psd_lowf / (highNo - LowNo )) #average of the PSD components in time
 
    spectral_integral, rdnew, qnew = Compute_Save_RadialDistribution(magnitude_spectrum_lowf,qx, pixel_resolution, f'./Radial_Average/{i}_radial_average.png', i, radius) #save radial average of each FFT plot

    if (i) >= t1 and (i) <= t2:
        if (t2-t1) > 0:
            spectral_t1 += rdnew/(t2-t1)
            q_spectral = qnew
 
  
    

    trap_z.append(spectral_integral) #compute the trapz of the radial average

# exit for loop





dimensional_time = np.arange(0,len(trap_z))*time_between_frames_sim
plt.figure(figsize=(10, 5))
plt.plot( dimensional_time,trap_z, marker='o', linestyle=None, color='b')
plt.xlabel('Time (s)')
plt.ylabel('Spectral Integral Value (a.u.)')
plt.title('Spectral Integral vs Frame Number')
plt.savefig(f'./spectral_integral_vs_frame.png', dpi=300)
np.savetxt(f'./spectral_integral_sim.txt', np.array(trap_z), fmt='%.6f')
np.savetxt(f'./time_sim.txt', dimensional_time, fmt='%.6f')



# save radial average in time and space
print('Calculating radial average of the mean diffraction pattern due to symmetry...')
radial_average_mean,max_radius = radial_average(meanFFT,pixel_resolution, r_cutoff=radius)
radial_psd, max_radius = radial_average(meanpsd,pixel_resolution, r_cutoff=radius) # just get psd to compare

print(f'Maximum radius from the center for the radial distribution: {max_radius}')
center = qx.shape[0] // 2
#qnew, rdnew = interp1d(qx[center:], radial_average) #interpolate the radial average
qnew, rdnew = qx[center:], radial_average_mean  # No interpolation
#save1Dfig(rdnew,qnew, f'/Volumes/LAB_AKALANKA/July_25/07_07/radial_average_mean.png', f'Radial Average of Mean FFT') #save radial average of mean diffraction pattern
#save 2d mean diffraction pattern

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
plt.plot(qnew,rdnew, marker='o', linestyle=None, color='b', label='t>t1')
#plt.plot(qnew,np.divide(spectral_t1,spectral_t1), marker=None, linestyle='-', color='g', label='t<0')
#plt.ylim([10, 14])  # Set y-axis limits for better visibility
ax.set_xlabel("q")
ax.set_ylabel(" Radially Averaged Amplitude (a.u.)")
ax.legend(fontsize=7, loc='upper right')
plt.savefig(f'./radial_average_mean.png', dpi=300)
np.savetxt(f'./rdnew_baseline.txt', rdnew, fmt='%.6f')
np.savetxt(f'./qnew_baseline.txt', qnew, fmt='%.6f')
np.savetxt(f'./radial_psd_baseline.txt', radial_psd, fmt='%.6f')


save_2Ddiff(meanFFT, f'./meanFFT.png', f'Mean FFT',rdnew,qnew) #save mean diffraction pattern
np.savetxt(f'./mean_2d_fft_sims.txt', meanFFT, fmt='%.6f')
