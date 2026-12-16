import boxset.user

import numpy as np
if boxset.user.use_numba is True:
    from numba import jit_module

from boxset.utils.kolmogorov_noise import add_kolmogorov_noise
from boxset.mpi.domain_decomposition import get_grid_dimensions

def user_source_func(U, coords, time, config_claw):
    ret = np.zeros_like(U)
    beta = config_claw['beta']
    gamma = config_claw['gamma']
    g0 = gamma*beta**2/(gamma-1)

    for i in range(0, len(coords[-1])):
        # Constant vertical acceleration a la Marcus+15
        ret[3, ..., i] = -g0*U[0, ..., i]
        ret[4, ..., i] = -U[3, ..., i]*g0

    return ret

def _set_boundary_x(state, x, n_ghost, config_claw):
    # Periodic boundary conditions
    state[:,0:n_ghost,:,:] = state[:,len(x)-2*n_ghost:len(x)-n_ghost,:,:]
    state[:,len(x)-n_ghost:len(x),:,:] = state[:,n_ghost:2*n_ghost,:,:]

    return state

def _set_boundary_y(state, x, n_ghost, config_claw):
    # Periodic boundary conditions
    state[:,:,0:n_ghost,:] = state[:,:,len(x)-2*n_ghost:len(x)-n_ghost,:]
    state[:,:,len(x)-n_ghost:len(x),:] = state[:,:,n_ghost:2*n_ghost,:]

    return state

def _set_boundary_z(state, x, n_ghost, config_claw):
    beta = config_claw['beta']
    gamma = config_claw['gamma']

    # Nonreflecting
    state[0,:,:,0:n_ghost] = np.exp(-x[0:n_ghost])
    state[1,:,:,0:n_ghost] = 0.0
    state[2,:,:,0:n_ghost] = 0.0
    state[3,:,:,0:n_ghost] = 0.0
    state[4,:,:,0:n_ghost] = \
      state[0,:,:,0:n_ghost]*gamma*beta**2/(gamma-1)**2

    state[0,:,:,len(x)-n_ghost:len(x)] = \
      np.exp(-x[len(x)-n_ghost:len(x)])
    state[1,:,:,len(x)-n_ghost:len(x)] = 0.0
    state[2,:,:,len(x)-n_ghost:len(x)] = 0.0
    state[3,:,:,len(x)-n_ghost:len(x)] = 0.0
    state[4,:,:,len(x)-n_ghost:len(x)] = \
      state[0,:,:,len(x)-n_ghost:len(x)]*gamma*beta**2/(gamma-1)**2

    return state

def set_boundary(state, coords, dim, n_ghost, config_claw):
    if dim == 0:
        return _set_boundary_x(state, coords[0], n_ghost, config_claw)
    if dim == 1:
        return _set_boundary_y(state, coords[1], n_ghost, config_claw)
    return _set_boundary_z(state, coords[-1], n_ghost, config_claw)

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")

def initial_conditions(coords, config):
    n_eq = 5
    noise_amp = 0.00006

    beta = np.float64(config['Claw']['beta'])
    gamma = np.float64(config['Claw']['gamma'])

    rng = np.random.default_rng(seed=1)

    U = np.zeros((n_eq, len(coords[0]), len(coords[1]), len(coords[2])))
    z = coords[-1]
    for i in range(0, len(z)):
        U[0,:,:,i] = np.exp(-z[i])

    #U = add_kolmogorov_noise(U, coords, noise_amp,
    #                         get_grid_dimensions(config), rng)
    U[4,...] = 0.5*(U[1,...]**2 + U[2,...]**2 + U[3,...]**2)/U[0,...] +\
      U[0,...]*gamma*beta**2/(gamma-1)**2

    return U

# Set compile-time options
boxset.user.conservation_law = 'adi_sbox'
boxset.user.reconstruction_scheme = 'cweno_3rd'
boxset.user.timestepper = 'rk3'

# Remap for 3D shearing box
boxset.user.remap = True

# Apply user-supplied functions
boxset.user.initial_conditions = initial_conditions
boxset.user.boundary_conditions = set_boundary
boxset.user.user_source_func = user_source_func

# Parameter file should be last argument
import sys
ini_file = sys.argv[-1]

# Run simulation
import boxset.simulation
boxset.simulation.simulation(ini_file, restore_index=-1)

import profiling.tracing
profiling.tracing.run('boxset.simulation.simulation(ini_file, restore_index=-1)', 'temp_numba.prof')
