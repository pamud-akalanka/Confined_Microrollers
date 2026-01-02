import argparse
import numpy as np
import scipy
#import scipy.spatial as spatial
#import scipy.sparse.linalg as spla
#import subprocess
from functools import partial
import sys
import time
import copy
#import scipy.sparse as sp
from numba import njit, prange
#import matplotlib
#import matplotlib.pyplot as plt
#import matplotlib.animation as animation
#from libMobility import SelfMobility
from libMobility import DPStokes
import utils



@njit(parallel=True, fastmath=True)
def calc_force_numba(r_vectors, r0, fix_index, L, a,N, repulsion_strength, debye_length, meg, H):
  '''
  This function computes the force between two blobs
  with vector between blob centers r, as well as the bouyant force -meg*z_hat, 
  and the force between blobs and the wall where h is the height of the blobs

  In this example the force is derived from the potential

  U(r) = U0 + U0 * (2*a-r)/b   if r<2*a
  U(r) = U0 * exp(-(r-2*a)/b)  if r>=2*a,

  U(h) = U0 + U0 * (a-h)/b   if h<a or h>9a 
  U(h) = U0 * exp(-(h-a)/b)  if h>=a or h<=9a
  where U0 is the potential strength, b is the debye length, and a is the blob radius
  The force is given by the negative gradient of the potential, and is given by
  F(r) = -dU/dr

  with
  eps = potential strength
  r_norm = distance between blobs
  b = Debye length
  a = blob_radius
  '''
  #N = r_vectors.size // 3
  #r_vectors = r_vectors.reshape((N, 3))
  force = np.zeros((N, 3))
  # loop over all particles
  
  for i in prange(N):
    #print('In the the particle loop')
    force[i,2] -= meg # minus is downwards
    h = r_vectors[i,2]
    if h < a : # wall interaction bottom, force upwards        # PARTICLE - WALL INTERACTION, one wall at z=0 and one at z=10*a
      force[i,2] += 1*(repulsion_strength / debye_length) 
    elif h >(H-a) : #top wall , force downwards
      force[i,2] += -1*(repulsion_strength / debye_length)  
      #pass  
    else:  # particles are in between the walls
      force[i,2] += 1*(repulsion_strength / debye_length) * np.exp(-1*(h-a)/debye_length) #from bottom wall decay repulsion,  h is always >= a
      force[i,2] += -1*(repulsion_strength / debye_length) * np.exp(-1*((H-a)-h)/debye_length) #from top wall decay repulsion, h is always <= 9*a
      #pass

    '''" 
    # loop over all other particles
    for j in range(N):
      if (i == j) or ((j< fix_index) and (i < fix_index)):  #skip the force on itself, fixed-fixed and active-active particle interactions, only compute active-fixed interactions
        continue

      # caalculate periodic displacement vector between r_i and r_j           # PPARTICLE-PARTICLE INTERACTIONS - CURRENTLY DISABLED
      dr = np.zeros(3)
      for k in range(3):
        dr[k] = r_vectors[j,k] - r_vectors[i,k]
        if L[k] > 0:
          dr[k] -= int(dr[k] / L[k] + 0.5 * (int(dr[k]>0) - int(dr[k]<0))) * L[k]

      # Compute force
      r_norm = np.sqrt(dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2])
      #####################
      for k in range(3):
        offset = 2*a
        if r_norm > (offset):
          force[i,k] += -((repulsion_strength / debye_length) * np.exp(-(r_norm-(offset)) / debye_length) / np.maximum(r_norm, 1.0e-12)) * dr[k]
        else:
          force[i,k] += -((repulsion_strength / debye_length) / np.maximum(r_norm, 1.0e-12)) * dr[k]
    '''
    # force on the fixed particles
    kspring = 5 #doubled it should be 5 ideally

    if i >= fix_index:
      force[i,:] += -kspring * (r_vectors[i,:]- r0[i - fix_index,:]) #fix in place
        

  return force.flatten()


@njit(parallel=True, fastmath=True)
def blob_blob_sterics(
    r_vectors,
    list_of_neighbors,
    offsets,
    n_exclude,
    L,
    a,
    repulsion_strength,
    debye_length

):
    """
    The force is derived from the potential

    U(r) = U0 + U0 * (2*a-r)/b   if z<2*a
    U(r) = U0 * exp(-(r-2*a)/b)  iz z>=2*a

    with
    eps = potential strength
    r_norm = distance between blobs
    b = Debye length
    a = blob_radius
    """

    N = r_vectors.size // 3
    #r_vectors = r_vectors.reshape((N, 3))
    force = np.zeros((N, 3))

    for i in prange(N):
        for kk in range(offsets[i + 1] - offsets[i]):
            j = list_of_neighbors[offsets[i] + kk]
            if i == j:
                continue
            #if i < n_exclude and j < n_exclude:  # skip rigid-rigid interactions
            #    continue

            dr = np.zeros(3)
            for k in range(3):
                dr[k] = r_vectors[j, k] - r_vectors[i, k]
                if L[k] > 0:
                    dr[k] -= (
                        int(dr[k] / L[k] + 0.5 * (int(dr[k] > 0) - int(dr[k] < 0)))
                        * L[k]
                    )

            # Compute force
            r_norm = np.sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2])

            for k in range(3):
                offset = 2.0 * a
                if r_norm > (offset):
                    force[i, k] += (
                        -(
                            (repulsion_strength / debye_length)
                            * np.exp(-(r_norm - (offset)) / debye_length)
                            / np.maximum(r_norm, 1.0e-12)
                        )
                        * dr[k]
                    )
                else:
                    force[i, k] += (
                        -(
                            (repulsion_strength / debye_length)
                            / np.maximum(r_norm, 1.0e-12)
                        )
                        * dr[k]
                    )

    return force



def read_input_positions(filename):
  """
  Read the input positions from a file.
  The file should contain the number of particles followed by their positions.
  """
  with open(filename, 'r') as file:
    # Read all lines from the file
    lines = file.readlines()

  # Initialize variables
  positions = []
  Number_of_particles = None

  # Process each line
  for line in lines:
      # Split the line into entries based on whitespace
      entries = line.strip().split()
      
      # Check the number of entries in the row
      if len(entries) == 7:
          # Append rows with 7 entries to the positions array
          positions.append(entries)
      elif len(entries) == 1:
          # Store the row with only one entry in Number_of_particles
          Number_of_particles = entries[0]

  # Convert Number_of_particles to an integer (if applicable)
  #if Number_of_particles is not None:
      #Number_of_particles = int(Number_of_particles)

  return positions


if __name__ == "__main__":
    #physical units
    # unit system is : (Length scale- um, Force- pN, Energy scale- aJ, Time scale- s, Mass - mg)
    
    a = 1.02 # particle radius, um
    D = 2.0*a # particle diameter, um
    eta = 0.9544e-3 # at 22 degree c elsius   #1.0e-3 #Pa.s at 20 degree celsius
    period_offset = 16*a # To make the periodic grid larger than the BOX
    Lx =  1020 + period_offset #510 + period_offset  # periodic length x direction (um)                                 # Warning: Remember to change the domain size to suit your current simulation
    Ly = 1020 + period_offset#510 + period_offset  # periodic length y direction : negative numbers imply no periodicity
    Lz = -1 #  periodic length z direction : negative numbers imply no periodicity
    kbT = 0.00407291 # (aJ ; atto-> e-18) where kb*T uses T = 22 C: this is our unit of energy
    L = np.array([Lx, Ly, Lz]) #L vector
    # make initial positions of particles 
    # format: [x_1, y_1, z_1, x_2, y_2, z_2, ...]
    print('Periodicity X:',Lx)
    print('Periodicity Y:',Ly)

    # force parameters
    debye_length = 0.02*a # debeye length (um)
    rep_strength = 2*4.0*kbT # repulsion strength (aJ)
    g =   0.0303 # pN #1*kbT/a # gravitational force (pN) = \Delta \rho * Volume * (9.81 m/s/s) 
    Np = 109980
    fix_index = 100000 #int(Np)  #first index for rigid body ('0' is the first particle)
    v = 0 # trapezoidal variable initialize
    n_cutoff = 5  # number of debye lengths to include in the cutoff
    r_cut = (
        2 * a + n_cutoff * debye_length
    )  # TODO check value of sterics at cutoff distance

    eps = 0.0  # changing eps from 0.0 might help performance but miss some interactions in neighbor list
    delta = 0.5  # in units of blob radius

    # pick time step based on the fastest dimensionless timescale (or playing around)
    dt = 0.0005 #0.0005 before 
    H = 10*a #always prescribe in multiple of a

    # set the desired frequency for the rollers to spin at
    freq = 9 # Hz

    T_final = 0.005 #120.0 # Final time (s)
    N_steps = int(np.round(T_final/dt)) # number of steps

    # create a forcing function from paramters
    force_calc  = partial(calc_force_numba
                               ,L=L
                               ,a=a
                               ,N = Np
                               ,repulsion_strength=rep_strength
                               ,debye_length = debye_length
                               ,meg=g
                               ,H=H) 
    
    force_steric = partial(blob_blob_sterics
                               ,L=L
                               ,a=a
                               ,repulsion_strength=rep_strength
                               ,debye_length = debye_length
                                )

 


    
    #initial conditions for the particles
    #z_h = a + kbT/g
   

    # HAVE TO WRITE A FUNCTION TO READ THE POSITION DATA FROM THE FILE ...
    # Particle positions are set randomly in the box, without checking for overlap
    #x = np.random.rand(Np, 1)*(Lx - 2*a) + a
    #y = np.random.rand(Np, 1)*(Ly - 2*a) + a         
    #z = 1*a + 0*x

    #r_vecs= np.column_stack((x,y,z))
    
    #INPUT FILE NAME
    filename = './input_positions.txt'#'/home/pab9166/projects_shortcut/Input/16_07_25/LargeGridPart3.txt' #'/home/pab9166/projects_shortcut/Input/12_06_2025/part2_1mm_box_.txt'
    output_path = "./Results_Grid_1000um_H10a.txt"
    timing_data_path = "./Timing_data_1000um_10a.txt"


    r_vecs = np.array(read_input_positions(filename), dtype=float)
    r_vecs = r_vecs[:,:3]  # Extract only the first three columns (x, y, z)

    
    r0 = 1.0*r_vecs[fix_index::,:] #choose only immobile blobs ; this is to calculate the spring force

    print('Finished setting up the initial positions of the particles')

    # Call libmobitlity and use the DPstokes solver

    solver = DPStokes("periodic", "periodic", "two_walls")
    solver.setParameters(Lx = Lx, Ly = Ly, zmin =0, zmax = H) # SelfMobility only exposes an example parameter
    solver.initialize(
        viscosity= eta,
        hydrodynamicRadius= a,
        includeAngular=True,
    )
    
    print('Finished setting up the solver')

  


    Omega = np.zeros(r_vecs.shape)
    Omega[:,1] = -freq*2.0*np.pi # direction of y_hat, omega is an array here
    
    Torques = np.zeros(r_vecs.shape)
    for index in range(Np): # Do not add an external torque to the fixed particles
      if index < fix_index:  
        Torques[index,1] = (Omega[index,1] * 8* np.pi * eta * (a**3)) 
      else:
        Torques[index,1] = 0

    
    #Torques  = Omega * 8* np.pi * eta * (a**3) # torque on the particles

    print('Finished setting up the forces and torques')


    #Build neighbour list

    offsets, neighbor_list = utils.build_neighbor_list(
        r_vecs, L, r_cut + delta * a, eps
    )
    



    vel_p = 0*r_vecs
    x0 = r_vecs.copy()
    #plt.figure(figsize=(12, 8))
    #max_z = 10.0*a
    #norm = plt.Normalize(vmin=a, vmax=max_z)  # Normalize the z values for the color map within the range [a, 6*a]
    #sm = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
    #sm.set_array([])  # This is needed for the color bar

       
    #start time loop ---------------
    n_save = 100
    solver.setPositions(r_vecs)
    forces = force_calc(r_vecs, r0, fix_index)
    forces = forces.reshape((Np,3))
    forces_dueto_sterics = force_steric(r_vecs,neighbor_list,offsets,fix_index)
    forces += forces_dueto_sterics
    vel_p, _ = solver.Mdot(forces, Torques)


    print('Starting the time loop')
    

    for i in range(N_steps):
      print(i)

      t0 = time.time()
      #run the libmobility calculation to compute velocities and angular velocities

      #update forces on the particles 
      t0_forces = time.time()
      forces = force_calc(r_vecs, r0, fix_index)
      forces = forces.reshape((Np,3))

      forces_dueto_sterics = force_steric(r_vecs,neighbor_list,offsets,fix_index)
      forces += forces_dueto_sterics

      dt1_forces = time.time() - t0_forces
      print(("Walltime for force calculation step : %s" % dt1_forces)) #check the time taken for force calculation
      
      solver.setPositions(r_vecs)
      linear, angular = solver.Mdot(forces, Torques)#solver.Mdot(forces, Torques) #solver.hydrodynamicVelocities(forces, Torques)  hydro - stochastic, Mdot - deterministic
      velocities = linear

      #print('Line 251')
      Do_debug = False # Hide these debug lines

      if(Do_debug):
        print('Maximum value in position vector (active)', np.max(r_vecs[:fix_index,:]))
        print('Minimum value in position vector (active)', np.min(r_vecs[:fix_index,:]))
        print('Max value of z_height (active)', np.max(r_vecs[:fix_index,2]), 'Particle:', np.where( r_vecs[:fix_index,2] == np.max(r_vecs[:fix_index,2]) )[0])
        print('Min value of z_height (active)', np.min(r_vecs[:fix_index,2]), 'Particle:', np.where( r_vecs[:fix_index,2] == np.min(r_vecs[:fix_index,2]) )[0])
        if Np>fix_index:
          print('Max value of z_height (fixed)', np.max(r_vecs[fix_index:-1,2]))
          print('Min value of z_height (fixed)', np.min(r_vecs[fix_index:-1,2]))
        # Count the number of elements in r_vecs greater than Lx
        num_elements_greater_than_Lx = np.sum(r_vecs[:fix_index,:] > Lx)
        num_elements_greater_than_topwall = np.sum(r_vecs[:fix_index,2] > 10*a)
        #print(f"Number of elements in active blobs greater than Lx/Ly {num_elements_greater_than_Lx}")
        print(f"Number of elements in active blobs greater than Top wall: {num_elements_greater_than_topwall}")
        print(f"Number of elements in active blobs less than Bottom wall: {np.sum(r_vecs[:fix_index,2]<0)}")
      
      #if stochastic:
      #   r_vecs = BDF.Euler_Maruyama(vel_torq_calc,r_vecs,dt,kbT) #only run if stochastic == true

      #Integrate 
      for k in range(Np): #loop over particles
          for j in range(3): #loop over axis
              v =  (1.5*velocities[k,j] - 0.5*vel_p[k,j]) #trapezoidal
              if np.any( abs(dt*v) > 1*a ): #check if displacment is greater than a radial distance
                 print('Particle has a large jump ! Reduce timstep. Jump size:', np.max(abs(dt*v)), 'Particle:', k, 'Axis:', j)
                 print('Exiting the simulation')
                 sys.exit(0)
              r_vecs[k,j] += dt * v #gives the updated position coordinates  #deterministic
            
              if L[j]>0: #if periodic in that dimension
                  while r_vecs[k,j] > L[j]:
                    if (k > fix_index):
                       print('A wall particle jumped !')
                    r_vecs[k,j] -=  L[j]
                  while r_vecs[k,j] < 0:
                    if (k > fix_index):
                       print('A wall particle jumped !')
                    r_vecs[k,j] +=  L[j]

      #print('Line 268')
      #print(r_vecs.shape)
      #print(Np)
      vel_p = velocities
      max_delta_pos = np.max(np.linalg.norm(r_vecs - x0, axis=1))
      if max_delta_pos > delta * a:
        print("rebuilding neighbor list")
        offsets, neighbor_list = utils.build_neighbor_list(
          r_vecs, L, r_cut + delta * a, eps
        )
        x0 = r_vecs.copy()


      dt1 = time.time() - t0
      #save data for this time step
      print(("Walltime for time step : %s" % dt1))
      

      # WRITE THE WALL TIMES TO A SEPERATE FILE
      if i == 0:
         time_stat = 'w'
      else:
         time_stat = 'a'
      with open(timing_data_path, time_stat) as timing_file:
         timing_file.write('%s %s\n' % (i, dt1))

      
           
      if i%n_save == 0:
        # Open a new file in write mode
        if i == 0:
           status = 'w'
        else:
           status = 'a'

        with open(output_path, status) as fID:

          fID.write(str(Np) + "\n")  # Writing the number of particles
          for k in range(Np):
            fID.write('%s %s %s %s %s %s %s\n' % (r_vecs[k,0],r_vecs[k,1],r_vecs[k,2],0.0,0.0,0.0,0.0))  # Writing the positions and orientations of the particles
 

        print("Positions have been written to positions.txt")
        






      
        
        
    
    
        















