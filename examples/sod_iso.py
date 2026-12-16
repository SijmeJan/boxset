import numpy as np
from numba import jit_module
from mpi4py import MPI

def user_source_func(U, coords, time, config_claw):
    return np.zeros_like(U)

def _set_boundary_x(state, x, n_ghost, config_claw):
    state[0,0:n_ghost] = 1.0
    state[1,0:n_ghost] = 0.0

    state[0,len(x)-n_ghost:len(x)] = 0.125
    state[1,len(x)-n_ghost:len(x)] = 0.0

    return state

def set_boundary(state, coords, dim, n_ghost, config_claw):
    return _set_boundary_x(state, coords[0], n_ghost, config_claw)

jit_module(nopython=True, error_model="numpy")

def initial_conditions(coords, config):
    n_eq = 2
    x = coords[0]

    U = np.zeros((n_eq, len(x)))

    U[0,:] = 1.0
    U[1,:] = 0.0

    for i in range(0, len(x)):
        if x[i] > 0.5:
            U[0,i] = 0.125

    return U

from boxset.output.parallel import *
from boxset.coords import create_coordinates

def visualise(ini_file, save_index):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import configparser


    config = configparser.ConfigParser()
    config.read(ini_file)

    n_ghost = np.int32(config['Grid']['n_ghost'])

    coords, pos, global_dims, periodic_flags = create_coordinates(config)
    x = coords[0]

    state = initial_conditions(coords, config)

    t, U = restore_from_dump(state, save_index,
                config['Output']['direc'], pos, global_dims, n_ghost)

    plt.plot(x, U[0,:])
    plt.xlabel('x')

    plt.show()

# Parameter file should be last argument
import sys
ini_file = sys.argv[-1]

# Set compile-time options
import boxset.user
boxset.user.conservation_law = 'isothermal_euler_1d'
boxset.user.reconstruction_scheme = 'weno_ao_73'
boxset.user.timestepper = 'rk3'

# Apply user-supplied functions
boxset.user.initial_conditions = initial_conditions
boxset.user.boundary_conditions = set_boundary
boxset.user.user_source_func = user_source_func

# Run simulation
import boxset.simulation
boxset.simulation.simulation(ini_file, restore_index=-1)

visualise(ini_file, 1)
