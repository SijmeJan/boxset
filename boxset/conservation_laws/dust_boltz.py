'''Dust evolution using Boltzmann equation.'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module


def _flux_from_state_x(state_vector, coords):
    '''Calculate flux from state (first direction)'''
    # y*u
    # state: (1, n_y, n_x)

    flx = np.zeros_like(state_vector)
    for i in range(0, len(coords[0])):
        flx[..., i] = state_vector[..., i]*coords[1]

    return flx


def _flux_from_state_y(state_vector, coords):
    '''Calculate flux from state (second direction)'''
    # -y*u
    # state: (1, n_x, n_y)

    flx = -state_vector*coords[1]

    return flx


def _multiply_with_left_eigenvectors_x(primitive_variables, state_vector):
    '''Multiply state with left eigenvectors (first direction)'''
    return state_vector


def _multiply_with_left_eigenvectors_y(primitive_variables, state_vector):
    '''Multiply state with left eigenvectors (second direction)'''
    return state_vector


def _multiply_with_right_eigenvectors_x(primitive_variables, state_vector):
    '''Multiply state with right eigenvectors (first direction)'''
    return state_vector


def _multiply_with_right_eigenvectors_y(primitive_variables, state_vector):
    '''Multiply state with right eigenvectors (second direction)'''
    return state_vector


def _max_wave_speed_x(state_vector, coords):
    '''Maximum wave speed (first direction)'''
    ret = np.ones_like(state_vector)

    for i in range(0, len(coords[0])):
        ret[..., i] = ret[..., i]*np.abs(coords[1])

    return ret


def _max_wave_speed_y(state_vector, coords):
    '''Maximum wave speed (second direction)'''
    ret = np.ones_like(state_vector)

    ret = ret*np.abs(coords[1])

    return ret


def flux_from_state(state, coords, time, dim):
    '''Flux from state'''
    if dim == 0:
        return _flux_from_state_x(state, coords)
    return _flux_from_state_y(state, coords)


def multiply_with_left_eigenvectors(prim, state, time, dim):
    '''Multiply state with left eigenvectors'''
    if dim == 0:
        return _multiply_with_left_eigenvectors_x(prim, state)
    return _multiply_with_left_eigenvectors_y(prim, state)


def multiply_with_right_eigenvectors(prim, state, time, dim):
    '''Multiply state with right eigenvectors'''
    if dim == 0:
        return _multiply_with_right_eigenvectors_x(prim, state)
    return _multiply_with_right_eigenvectors_y(prim, state)


def max_wave_speed(state, coords, time, dim):
    '''Maximum wave speed'''
    if dim == 0:
        return _max_wave_speed_x(state, coords)
    return _max_wave_speed_y(state, coords)


def source_func(state, coords, time):
    '''Source function (right hand side on conservation law)'''
    ret = np.zeros_like(state)
    y = coords[1]
    dy = y[1] - y[0]
    for i in range(3, len(y)-3):
        ret[..., i] = state[..., i+1] - 2*state[..., i] + state[..., i-1]

    return 0.0002*ret/dy**2


def allowed_state(state):
    '''Physically allowed states'''
    return state[0] > 0.0

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
