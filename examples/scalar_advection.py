import numpy as np

import boxset.user

if boxset.user.use_numba is True:
    from numba import jit_module

def user_source_func(U, coords, time, config_claw):
    return np.zeros_like(U)

def _set_boundary_x(state, x, n_ghost, config_claw):
    # Periodic boundary conditions
    state[0,0:n_ghost] = state[0,len(x)-2*n_ghost:len(x)-n_ghost]
    state[0,len(x)-n_ghost:len(x)] = state[0,n_ghost:2*n_ghost]
    return state

def set_boundary(state, coords, dim, n_ghost, config_claw):
    return _set_boundary_x(state, coords[0], n_ghost, config_claw)

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")

def initial_conditions(coords, config):
    n_eq = 1
    x = coords[0]

    U = np.zeros((n_eq, len(coords[0])))
    U[0,:] = np.exp(-np.log(2)*(x+0.7)**2/0.0009)*(x > -0.8)*(x < -0.6) +\
        1.0*(x > -0.4)*(x < -0.2) +\
        (1 - np.abs(10*(x - 0.1)))*(x > 0.0)*(x < 0.2) +\
        np.sqrt(np.abs(1 - 100*(x - 0.5)**2))*(x > 0.4)*(x < 0.6)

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

    state = 0*initial_conditions(coords, config)

    t, U = restore_from_dump(state, save_index, config['Output']['direc'], pos, global_dims, n_ghost)

    plt.plot(x[n_ghost:-n_ghost], U[0,n_ghost:-n_ghost])

    plt.xlabel('x')

    t, U0 = restore_from_dump(state.copy(), 0, config['Output']['direc'], pos, global_dims, n_ghost)

    plt.plot(x[n_ghost:-n_ghost], U0[0,n_ghost:-n_ghost])
    plt.show()


# Parameter file should be last argument
import sys
ini_file = sys.argv[-1]

# Set compile-time options
boxset.user.conservation_law = 'scalar_advection'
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
