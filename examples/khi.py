import numpy as np

import boxset.user

boxset.user.use_numba = True
boxset.user.use_mpi = True

if boxset.user.use_numba is True:
    from numba import jit_module

def user_source_func(U, coords, time, config_claw):
    return np.zeros_like(U)

def _set_boundary_x(state, x, y, n_ghost, config_claw):
    # Periodic boundary conditions
    state[:,0:n_ghost,:] = state[:,len(x)-2*n_ghost:len(x)-n_ghost,:]
    state[:,len(x)-n_ghost:len(x),:] = state[:,n_ghost:2*n_ghost,:]

    return state

def _set_boundary_y(state, x, y, n_ghost, config_claw):
    # Top boundary: outflow
    state[:,:,len(y)-n_ghost:len(y)] =  state[:,:,len(y)-n_ghost-1:len(y)-2*n_ghost-1:-1]

    # Bottom boundary: outflow
    state[:,:,0:n_ghost] = state[:,:,2*n_ghost-1:n_ghost-1:-1]

    return state

def set_boundary(state, coords, dim, n_ghost, config_claw):
    if dim == 0:
        return _set_boundary_x(state, coords[0], coords[1], n_ghost, config_claw)
    return _set_boundary_y(state, coords[0], coords[1], n_ghost, config_claw)

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")

def initial_conditions(coords, config):
    n_eq = 3

    U = np.zeros((n_eq, len(coords[0]), len(coords[1])))
    U[0,:,:] = 1.0
    U[1,:,:] = 1.0
    U[2,:,:] = 0.0

    y0 = 0.5*(1.0 + 0.05*(np.sin(0.5*np.pi*coords[0]) +
                          np.sin(4.0*np.pi*coords[0])))
    for i in range(0, len(coords[0])):
        for j in range(0, len(coords[-1])):
            y = coords[-1][j]
            if y < y0[i]:
                U[1,i,j] = -1.0

    return U

if boxset.user.use_mpi is True:
    from boxset.output.parallel import *
else:
    from boxset.output.basic import *
from boxset.coords import create_coordinates

def visualise(ini_file, save_index):
    import matplotlib.pyplot as plt
    import configparser


    config = configparser.ConfigParser()
    config.read(ini_file)

    n_ghost = np.int32(config['Grid']['n_ghost'])

    coords, pos, global_dims, periodic_flags = create_coordinates(config)
    x = coords[0]
    y = coords[1]

    state = initial_conditions(coords, config)

    t, U = restore_from_dump(state, save_index, config['Output']['direc'], pos, global_dims, n_ghost)
    cf = plt.contourf(x[n_ghost:-n_ghost], y[n_ghost:-n_ghost], np.transpose(U[1,n_ghost:-n_ghost,n_ghost:-n_ghost]),
                     levels=100, cmap='terrain')

    plt.xlabel('x')
    plt.ylabel('y')
    plt.colorbar()

    plt.show()

# Parameter file should be last argument
import sys
ini_file = sys.argv[-1]

# Set compile-time options
boxset.user.conservation_law = 'isothermal_euler_2d'
boxset.user.reconstruction_scheme = 'cweno_3rd'
boxset.user.timestepper = 'rk3'

# Apply user-supplied functions
boxset.user.initial_conditions = initial_conditions
boxset.user.boundary_conditions = set_boundary
boxset.user.user_source_func = user_source_func

# Run simulation
import boxset.simulation
boxset.simulation.simulation(ini_file, restore_index=-1)

import profiling.tracing
profiling.tracing.run('boxset.simulation.simulation(ini_file, restore_index=-1)', 'khi_numba.prof')

visualise(ini_file, 5)
