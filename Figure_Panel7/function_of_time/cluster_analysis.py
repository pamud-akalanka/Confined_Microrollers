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
  


def plot_save_frame(N_steps, Number_of_particles, positions, dt, Lx, Ly, Lz, a, n_plots, periodic):
    
    '''
    This function plots and saves frames of particle positions over time.
    Inputs:
    N_steps = total number of time steps.
    Number_of_particles = number of particles.
    positions = numpy array of particle positions.      
    dt = time step in seconds.
    Lx, Ly, Lz = box dimensions in x, y, z directions.
    a = radius of the particles.
    n_plots = number of plots to generate.
    periodic = boolean indicating if periodic boundary conditions are applied.

    '''
      
    plt.figure(figsize=(16, 9), dpi=300)
    for i in range(0,int(np.round(N_steps)),1): #Remember to change range back to 0      int(np.round(N_steps))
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

          # Plot circles at each x, y position
          ct=0
          for xi, yi, zi in zip(x, y, z):
              color = plt.cm.viridis(norm(zi)) if (a) <= zi <= max_z else plt.cm.viridis(norm(a if zi < a else max_z))
              circle = plt.Circle((xi, yi), radius=a, color='k', ec = 'None')
              #plt.gca().add_patch(circle)
              plt.gca().add_patch(circle)
              if ct ==0:
                circle = plt.Circle((xi, yi), radius=a, color='k',ec = 'k') # only do this for the first particle
                plt.gca().add_patch(circle)
                ct += 1
              
          # Add colorbar with fixed caxis
          cbar = plt.colorbar(sm, ax=plt.gca(), label='Height (um)')

          plt.xlim([0-10, Lx+10])
          plt.ylim([0-10, Ly+10])
          plt.gca().set_aspect('equal', adjustable='box')
          plt.xlabel('X position')
          plt.ylabel('Y position')
          plt.title(f'Plot of particle positions at time = {i*dt} s')
          plt.savefig(f'./plot_{(2):04d}.png', format='png')

          print('saving figure number', i)
          print('Saving figure took', time.time()-t0)



if __name__ == "__main__":

    #filename = './hard_sphere.txt'

    #define other variables here

    a = 1.02  # radius of the particles
    Lx = 500  # length of the box in x direction
    Ly = 500   # #length of the box in y direction
    Lz = -1  # length of the box in z direction, -1 means no periodicity
    L = [Lx, Ly, Lz]  # list of box dimensions
    n_save = 100 # number of steps to save
    dt = 0.0005  # time step in seconds
    dt = n_save * dt  # time step in seconds


    N_steps = 345 #MAke sure this is correct and matches the data file
    dm = int(N_steps/10)

    # use np.hist to get bins in x and y direction to segment the frame into smaller sections of M subgrids
    MT = np.arange(10, 155, 5 )


    for f in range(0, int(N_steps)-1, dm):

      filename = './time_steps/t_'+ str(f) +'.txt'

      Number_of_particles, positions = read_clones_file(filename)

      # Convert Number_of_particles to an integer (if applicable)
      if Number_of_particles is not None:
          Number_of_particles =  int((Number_of_particles))

      # Output the results
      #print("Positions:", positions)
      print("Number of particles:", Number_of_particles)


      # All the positions are stored in the list 'positions'
      # Convert positions to a numpy array for easier manipulation
      positions = np.array(positions, dtype=float)
      N_steps = (len(positions)/Number_of_particles)

      print("Number of time steps:", N_steps)
      print('Shape of positions:', positions.shape)
      
      ##############################################################################

      # start plotting
      std_N_array = []  # Array to store std_N values for different L/M sizes
      N_tilda_array = []  # Array to store N_tilda values for different L/M sizes
      #norm = plt.Normalize(vmin=a, vmax=max_z)  # Normalize the z values for the color map within the range [a, 6*a]
      #sm = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
      #sm.set_array([])  # This is needed for the color bar
      periodic = False


      print('MT values:', MT  )


      for loop in range(len(MT)):

        M= MT[loop]  # Number of subgrids in each direction (total subgrids = M*M), we'll loop through this
        counts2d , xedges, yedges,_ = plt.hist2d(positions[:,0], positions[:,1], bins=M, range=[[0, Lx], [0, Ly]])
        print('xedges:', xedges)
        print('yedges:', yedges)
        Lx_sub = xedges[1] - xedges[0]
        Ly_sub = yedges[1] - yedges[0]
        print('Lx_sub:', Lx_sub)
        print('Ly_sub:', Ly_sub)
        check_M = int(Lx / Lx_sub)  # Number of subgrids in x direction
        print('Total number of subgrids', check_M*check_M)
        print('counts 2d', counts2d.shape )

        #calculate N0 for this frame
        N0 = Number_of_particles 
        #average number of particles per subgrid N~
        N_tilda  = N0 / (M*M)
        print('Average number of particles per subgrid N_tilda:', N_tilda)

        #calculate particle number fluctuations using N_i (stored in counts 2D array) and avg per frame N_tilda
        fluctuation_sum = 0
        for i in range(M):
            for j in range(M):
                N_i = counts2d[i,j]
                fluctuation_sum += ((N_i - N_tilda)**2) / (M*M) 

        std_N = np.sqrt(fluctuation_sum)
        print('Standard deviation of particle number fluctuations std_N:', std_N)

        #store this in array so that we can loop through L/M sizes now

        std_N_array.append(std_N)
        N_tilda_array.append(N_tilda)


      #Plot std_N vs N_tilda in logspace
      #plt.figure(figsize=(8, 8))
      #plt.loglog(N_tilda_array, std_N_array, marker='o', linestyle='-', lw = 8)
      #plt.xlabel('N_tilda')
      #plt.ylabel('std_N')
      #plt.show()
      np.savetxt('./time_steps/stdN_t_' + str(f) + '.txt', std_N_array
                  )
      np.savetxt('./time_steps/Ntilda_t_' + str(f) + '.txt', N_tilda_array
                  )
      std_N_array = []  # Reset for next frame
      N_tilda_array = []  # Reset for next frame








      

    

            
            
    
    
        



