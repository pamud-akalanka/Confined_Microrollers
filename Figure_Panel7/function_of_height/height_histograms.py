# This script reads a text file containing particle positions and the number of particles.
# It stores the positions in a list and the number of particles in a separate variable.

import matplotlib.pyplot as plt
import numpy as np
import time
import sys


def read_clones_file(name_file):
  '''
  It reads a file with the initial locations and orientation
  of the rigid bodies.
  Input:
  name_file = string.
  Output:
  locations = locations of rigid bodies, numpy array shape (Nbodies, 3).
  orientations = orientations of rigid bodies, numpy array of Quaternions,
                 shape (Nbodies).
  '''
  comment_symbols = ['#']   
  with open(name_file, 'r') as f:
    locations = []
    orientations = []
    i = 0
    for line in f:

      if (i) == 10193200: #21100160
        print('Reached line 10193200, stopping read to avoid memory issues')
        break
      
      if (i)%1000000 == 0:
        print('Checking entry number', i)

      # Strip comments
      if comment_symbols[0] in line:
        line, comment = line.split(comment_symbols[0], 1)

      # Ignore blank lines
      data = line.strip().split()
      if line != '':
        if len(data) == 1:
          number_of_bodies = int(float(data[0]))
          #print('Number of bodies:', number_of_bodies)

        else:
          #data = line.split()
          location = [float(data[0]), float(data[1]), float(data[2])]
          #orientation = [float(data[3]), float(data[4]), float(data[5]), float(data[6])]
          #norm_orientation = np.linalg.norm(orientation)
          #q = Quaternion(orientation / norm_orientation)
          locations.append(location)
          #orientations.append(q)
        i += 1
        

    # Creat and return numpy arrays
    locations = np.array(locations)
    #orientations = np.array(orientations)
    return number_of_bodies, locations




if __name__ == "__main__":

    filename = './Results_500um_10a.txt' #/home/pab9166/projects_shortcut/Output/05_07_25/ThinChannelsMDotResults3.txt'
    h_star = '16' 

    #define other variables here

    
    Number_of_particles, positions = read_clones_file(filename)


    # Convert Number_of_particles to an integer (if applicable)
    if Number_of_particles is not None:
        Number_of_particles =  int(float(Number_of_particles))

    # Output the results
    #print("Positions:", positions)
    print("Number of particles:", Number_of_particles)


    # All the positions are stored in the list 'positions'
    # Convert positions to a numpy array for easier manipulation
    positions = np.array(positions, dtype=float)
    N_steps = (len(positions)/Number_of_particles)

    print("Number of time steps:", N_steps)
    print('Shape of positions:', positions.shape)
    
    #sys.exit(0)
    
    ##############################################################################
    dm = int(N_steps/10)
    
 
    only_section = True  # Set to True if you want to plot only a section of the positions
    end_time = 17
    start_time= 5
    dt = 0.0005*100
    cap = (end_time/dt)
    start =(start_time/dt)


    x = positions[int(start)*Number_of_particles: (int((cap+1))*(Number_of_particles)) , 0]
    y = positions[int(start)*Number_of_particles: (int((cap+1))*(Number_of_particles)) , 1]
    z = positions[int(start)*Number_of_particles: (int((cap+1))*(Number_of_particles)) , 2]

    #if np.any(z[z > 6*a]):
    #  print('Warning: Some particles have z greater than 6a')
    #  sys.exit(0)


    if only_section:
        # Filter positions to only include those within a certain y range
        xcoord_min = 50
        xcoord_max = 400
        ycoord_min = 50
        ycoord_max = 400
        print('Filtering positions to only include those within the Y range:', ycoord_min, ycoord_max)
        print('Filtering positions to only include those within the X range:', xcoord_min, xcoord_max)
        mask = (y >= ycoord_min) & (y <= ycoord_max) & (x >= xcoord_min) & (x <= xcoord_max)
        x = x[mask]
        y = y[mask]
        z = z[mask]

        # VERY Important: Shift coordinates to start from zero 
        x = x - xcoord_min
        y = y - ycoord_min


    print('Shape of positions after filtering:', x.shape)
    #draw histogram of z positions
    plt.figure(figsize=(10, 6))
    counts, bins, _ = plt.hist(z, bins=50, color='blue', edgecolor='black', density=True)
    plt.xlabel('Height (z)')
    plt.ylabel('Frequency')
    plt.title('Histogram of Z Positions')
    plt.grid(True)
    #save text file with the histogram data
    np.savetxt('H10_steady.txt', np.column_stack((bins[:-1], counts)))
    np.savetxt('H10_steady_data.csv', z, delimiter=',')

    plt.savefig('height_histogram.png', dpi=300)

            
            
    
    
        



