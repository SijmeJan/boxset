'''Dusty shearing box in the terminal velocity approximation'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module


def _primitive_variables(conserved_variables):
    '''Calculate primitive variables from conservative variables'''
    prim = np.zeros_like(conserved_variables)
    prim[0] = conserved_variables[0]
    prim[1] = conserved_variables[1]/prim[0]
    prim[2] = conserved_variables[2]/prim[0]
    prim[3] = conserved_variables[3]/prim[0]
    prim[4] = conserved_variables[4]

    return prim


def _flux_from_state_x(state_vector):
    '''Calculate flux from state (first direction)'''
    prim = _primitive_variables(state_vector)

    flx = np.zeros_like(state_vector)
    flx[0] = state_vector[1]
    flx[1] = state_vector[1]*prim[1] + prim[4]
    flx[2] = state_vector[1]*prim[2]
    flx[3] = state_vector[1]*prim[3]
    flx[4] = state_vector[4]*prim[1]

    return flx


def _flux_from_state_y(state_vector, t, config_claw):
    '''Calculate flux from state (second direction)'''
    prim = _primitive_variables(state_vector)
    shear_param = config_claw['shear_param']

    flx = np.zeros_like(state_vector)
    flx[0] = state_vector[2]
    flx[1] = state_vector[2]*prim[1]
    flx[2] = state_vector[2]*prim[2] + prim[4]
    flx[3] = state_vector[2]*prim[3]
    flx[4] = state_vector[4]*prim[2]

    return flx + shear_param*(t % (2/shear_param))*_flux_from_state_x(state_vector)


def _flux_from_state_z(state_vector):
    '''Calculate flux from state (third direction)'''
    prim = _primitive_variables(state_vector)

    flx = np.zeros_like(state_vector)
    flx[0] = state_vector[3]
    flx[1] = state_vector[3]*prim[1]
    flx[2] = state_vector[3]*prim[2]
    flx[3] = state_vector[3]*prim[3] + prim[4]
    flx[4] = state_vector[4]*prim[3]

    return flx


def _multiply_with_left_eigenvectors_x(primitive_variables, state_vector):
    '''Multiply state with left eigenvectors (first direction)'''
    return state_vector


def _multiply_with_left_eigenvectors_y(primitive_variables, state_vector, time):
    '''Multiply state with left eigenvectors (second direction)'''
    return state_vector

def _multiply_with_left_eigenvectors_z(primitive_variables, state_vector):
    '''Multiply state with left eigenvectors (third direction)'''
    return state_vector

def _multiply_with_right_eigenvectors_x(primitive_variables, state_vector):
    '''Multiply state with right eigenvectors (first direction)'''
    return state_vector

def _multiply_with_right_eigenvectors_y(primitive_variables, state_vector, time):
    '''Multiply state with right eigenvectors (second direction)'''
    return state_vector

def _multiply_with_right_eigenvectors_z(primitive_variables, state_vector):
    '''Multiply state with right eigenvectors (third direction)'''
    return state_vector

def _max_wave_speed_x(state_vector):
    '''Maximum wave speed (first direction)'''
    prim = _primitive_variables(state_vector)
    return np.abs(prim[1]) + np.sqrt(prim[4]/prim[0])


def _max_wave_speed_y(state_vector, t, config_claw):
    '''Maximum wave speed (second direction)'''
    prim = _primitive_variables(state_vector)
    shear_param = config_claw['shear_param']

    st = shear_param*(t % (2/shear_param))
    eta = np.sqrt(1 + st*st)

    return np.abs(prim[2] + st*prim[1]) + np.sqrt(prim[4]/prim[0])*eta


def _max_wave_speed_z(state_vector):
    '''Maximum wave speed (third direction)'''
    prim = _primitive_variables(state_vector)
    return np.abs(prim[3]) + np.sqrt(prim[4]/prim[0])


def flux_from_state(state, coords, time, dim, config_claw):
    '''Flux from state'''
    if dim == 0:
        return _flux_from_state_x(state)
    #if dim == 1:
    #    return _flux_from_state_y(state, time, config_claw)
    return _flux_from_state_z(state)


def multiply_with_left_eigenvectors(prim, state, time, dim, config_claw):
    '''Multiply state with left eigenvectors'''
    if dim == 0:
        return _multiply_with_left_eigenvectors_x(prim, state)
    #if dim == 1:
    #    return _multiply_with_left_eigenvectors_y(prim, state, time, config_claw)
    return _multiply_with_left_eigenvectors_z(prim, state)


def multiply_with_right_eigenvectors(prim, state, time, dim, config_claw):
    '''Multiply state with right eigenvectors'''
    if dim == 0:
        return _multiply_with_right_eigenvectors_x(prim, state)
    #if dim == 1:
    #    return _multiply_with_right_eigenvectors_y(prim, state, time, config_claw)
    return _multiply_with_right_eigenvectors_z(prim, state)


def max_wave_speed(state, coords, time, dim, config_claw):
    '''Maximum wave speed'''
    if dim == 0:
        return _max_wave_speed_x(state)
    #if dim == 1:
    #    return _max_wave_speed_y(state, time, config_claw)
    return _max_wave_speed_z(state)


def source_func(state, coords, time, config_claw):
    '''Source function (right hand side on conservation law)'''

    dust_diff = config_claw['dust_diff']
    shear_param = config_claw['shear_param']
    eta = config_claw['eta']
    stokes = config_claw['stokes']

    ret = np.zeros_like(state)
    x = coords[0]
    dx = x[1] - x[0]
    z = coords[-1]
    dz = z[1] - z[0]
    diff = state[4,...]*np.abs(1 - state[4,...]/state[0,...])/state[0,...]

    for i in range(1, len(z)-1):
        ret[0, ..., i] += dust_diff*(0.5*(state[4, ..., i] + state[4,...,i+1])*(state[0,...,i+1]/state[4,...,i+1] - state[0,...,i]/state[4,...,i]) - \
                                     0.5*(state[4, ..., i] + state[4,...,i-1])*(state[0,...,i]/state[4,...,i] - state[0,...,i-1]/state[4,...,i-1]))/dz**2
        ret[1, ..., i] += 2*eta*state[4, ..., i] + 2*state[2, ..., i]
        ret[2, ..., i] += (shear_param - 2)*state[1, ..., i]
        ret[3, ..., i] -= state[0, ..., i]*z[i]
        ret[4, ..., i] += stokes*(0.5*(diff[..., i] + diff[...,i+1])*(state[4,...,i+1] - state[4,...,i]) - \
                                  0.5*(diff[..., i] + diff[...,i-1])*(state[4,...,i] - state[4,...,i-1]))/dz**2

    for i in range(1, len(x)-1):
        ret[0,i,...] += dust_diff*(0.5*(state[4,i,...] + state[4,i+1,...])*(state[0,i+1,...]/state[4,i+1,...] - state[0,i,...]/state[4,i,...]) - \
                                     0.5*(state[4,i,...] + state[4,i-1,...])*(state[0,i,...]/state[4,i,...] - state[0,i-1,...]/state[4,i-1,...]))/dx**2
        ret[4,i,...] += (stokes*(0.5*(diff[i,...] + diff[i+1,...])*(state[4,i+1,...] - state[4,i,...]) - \
                                  0.5*(diff[i,...] + diff[i-1,...])*(state[4,i,...] - state[4,i-1,...]))/dx**2 -\
                          stokes*eta*(diff[i+1,...]*state[4,i+1,...] - diff[i-1,...]*state[4,i-1,...])/dx)

    return ret


def allowed_state(state):
    '''Physically allowed states'''
    prim = _primitive_variables(state)

    # Want density and pressure positive
    return np.logical_and(prim[0] > 0.0, prim[4] > 0.0)


if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
