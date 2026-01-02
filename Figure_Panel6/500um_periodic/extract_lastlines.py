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

    filename = './Results_500um_10a_Grid.txt'

    #define other variables here

    a = 1.02  # radius of the particles
    Lx = 1020+ 16*a #255 + 16*a  # 1020  length of the box in x direction
    Ly = 1020 + 16*a #255 + 16*a  # 1020 length of the box in y direction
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
    

    
    ##############################################################################

 
    only_section = False  # Set to True if you want to plot only a section of the positions

    for i in range(int(N_steps)-1 ,int(N_steps) , 1): #int(N_steps)-1   

        x = positions[i*Number_of_particles: ((i+1)*(Number_of_particles)) , 0]
        y = positions[i*Number_of_particles: ((i+1)*(Number_of_particles)) , 1]
        z = positions[i*Number_of_particles: ((i+1)*(Number_of_particles)) , 2]

        #if np.any(z[z > 6*a]):
        #  print('Warning: Some particles have z greater than 6a')
        #  sys.exit(0)


        if only_section:
            # Filter positions to only include those within a certain y range
            xcoord_min = 250
            xcoord_max = 750
            ycoord_min = 250
            ycoord_max = 750
            print('Filtering positions to only include those within the Y range:', ycoord_min, ycoord_max)
            print('Filtering positions to only include those within the X range:', xcoord_min, xcoord_max)
            mask = (y >= ycoord_min) & (y <= ycoord_max) & (x >= xcoord_min) & (x <= xcoord_max)
            x = x[mask]
            y = y[mask]
            z = z[mask]
            x = x - xcoord_min
            y = y - ycoord_min

        # # Combine x, y, z into rows and write to a text file
        # output_filename = f"pcf_input_test2.txt"
        # with open(output_filename, 'w') as f:
        #     #f.write(f"{Number_of_particles}\n")
        #     for j in range(len(x)):
        #       f.write(f"{x[j]} {y[j]} {z[j]} {1.01} {0.01} {0.01} {0.01}\n")

          
        # Open a new file in write mode
        if i == 0:
           status = 'w'
        else:
           status = 'a'
        
        with open("./Plotting_LastTimeStep.txt", status) as fID:
          
          fID.write(f"{len(x)}\n")  # Writing the number of particles
          for j in range(len(x)):
            fID.write(f"{x[j]} {y[j]} {z[j]} {1.01} {0.01} {0.01} {0.01}\n") # Writing the positions and orientations of the particles


            


            
            
    
    
        



