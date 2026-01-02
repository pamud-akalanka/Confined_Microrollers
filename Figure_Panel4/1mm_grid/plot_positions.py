# This script reads a text file containing particle positions and the number of particles.
# It stores the positions in a list and the number of particles in a separate variable.
# Then the script plots the positions over time using matplotlib.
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

    filename = './Plotting_LastTimeStep.txt'#/home/pab9166/projects_shortcut/Output/05_07_25/ThinChannelsMDotResults3.txt'

    #define other variables here

    a = 1.02  # radius of the particles
    Lx = 1020 + 16*a #506.94 #1020+ 16*a #255 + 16*a  # 1020  length of the box in x direction
    Ly = 1020 + 16*a#506.94#1020 + 16*a #255 + 16*a  # 1020 length of the box in y direction
    Lz = -1  # length of the box in z direction, -1 means no periodicity
    L = [Lx, Ly, Lz]  # list of box dimensions
    n_save = 100 # number of steps to save
    dt = 0.0005  # time step in seconds
    dt = n_save * dt  # time step in seconds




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

    # start plotting
    plt.figure(figsize=(16, 9), dpi=300)
    max_z = 10.0*a
    n_plots = 1  # Number of plots to generate
    norm = plt.Normalize(vmin=a, vmax=max_z)  # Normalize the z values for the color map within the range [a, 6*a]
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
    sm.set_array([])  # This is needed for the color bar

    only_section = True  # Set to True if you want to plot only a section of the positions
    periodic = False

    for i in range(int(np.round(N_steps))-1,int(np.round(N_steps)),1): #Remember to change range back to 0      int(np.round(N_steps))
        t0 = time.time()



        # Generate scatter plot every n steps
        if i%n_plots == 0:

            plt.clf()  # Clear the figure
            x = positions[i*Number_of_particles: ((i+1)*(Number_of_particles)) , 0]
            y = positions[i*Number_of_particles: ((i+1)*(Number_of_particles)) , 1]
            z = positions[i*Number_of_particles: ((i+1)*(Number_of_particles)) , 2]
                
            mean_y = np.mean(y)
            Low_z = np.min(z)

            if Low_z < 0:
                print('Lowest z value is negative', Low_z) #caution check

            for k in range(len(x)): #loop over particles in all timesteps
              if periodic:
                if Lx>0: #if periodic in that dimension
                  while x[k] > Lx:
                    x[k] -=  Lx
                  while x[k] < 0:
                    x[k] +=  Lx
                if Ly>0: #if periodic in that dimension
                  while y[k] > Ly:
                    y[k] -=  Ly
                  while y[k] < 0:
                    y[k] +=  Ly
            

            if only_section:
                # Filter positions to only include those within a certain y range
                xcoord_min = 300
                xcoord_max = 650
                ycoord_min = 300
                ycoord_max = 650
                print('Filtering positions to only include those within the Y range:', ycoord_min, ycoord_max)
                print('Filtering positions to only include those within the X range:', xcoord_min, xcoord_max)
                mask = (y >= ycoord_min) & (y <= ycoord_max) & (x >= xcoord_min) & (x <= xcoord_max)
                x = x[mask]
                y = y[mask]
                z = z[mask]
                

            # Plot circles at each x, y position
            ct=0
            for xi, yi, zi in zip(x, y, z):
                color = plt.cm.viridis(norm(zi)) if (a) <= zi <= max_z else plt.cm.viridis(norm(a if zi < a else max_z))
                circle = plt.Circle((xi, yi), radius=a, color='black', ec='black')
                #plt.gca().add_patch(circle)
                plt.gca().add_patch(circle)
                if ct ==0:
                   circle = plt.Circle((xi, yi), radius=a, color='black', ec='black', alpha=0.1) # only do this for the first particle
                   plt.gca().add_patch(circle)
                   ct += 1
                
            # Add colorbar with fixed caxis
            cbar = plt.colorbar(sm, ax=plt.gca(), label='Height (um)')
            if only_section:
              plt.xlim([xcoord_min-10, xcoord_max+10])
              plt.ylim([ycoord_min-10, ycoord_max+10])
            else:
              plt.xlim([0-10, Lx+10])
              plt.ylim([0-10, Ly+10])
            plt.gca().set_aspect('equal', adjustable='box')
            plt.xlabel('X position')
            plt.ylabel('Y position')
            plt.title(f'Plot of particle positions at time = {i*dt} s')
            plt.savefig(f'./Verify_plot_{(i):04d}.png', format='png')

            print('saving figure number', i)
            print('Saving figure took', time.time()-t0)

            
            
    
    
        



