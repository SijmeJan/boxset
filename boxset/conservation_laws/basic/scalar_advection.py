'''Scalar advection in one space dimension.'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module


def _flux_from_state_x(state, config_claw):
    '''Calculate flux from state (first direction)'''
    return config_claw['advection_speed']*state


def _multiply_with_left_eigenvectors_x(state, config_claw):
    '''Multiply state with left eigenvectors (first direction)'''
    return state


def _multiply_with_right_eigenvectors_x(state, config_claw):
    '''Multiply state with right eigenvectors (first direction)'''
    return state


def _max_wave_speed_x(coords, config_claw):
    '''Maximum wave speed (first direction)'''
    return config_claw['advection_speed']*np.ones(np.shape(coords[0]))


def flux_from_state(state, coords, time, dim, config_claw):
    '''Flux from state'''
    return _flux_from_state_x(state, config_claw)


def multiply_with_left_eigenvectors(prim, state, time, dim, config_claw):
    '''Multiply state with left eigenvectors'''
    return _multiply_with_left_eigenvectors_x(state, config_claw)


def multiply_with_right_eigenvectors(prim, state, time, dim, config_claw):
    '''Multiply state with right eigenvectors'''
    return _multiply_with_right_eigenvectors_x(state, config_claw)


def max_wave_speed(state, coords, time, dim, config_claw):
    '''Maximum wave speed'''
    return _max_wave_speed_x(coords, config_claw)


def source_func(state, coords, time, config_claw):
    '''Source function (right hand side on conservation law)'''
    return 0.0*state


def allowed_state(state, config_claw):
    '''Physically allowed states'''
    return np.logical_or(state > 0.0, state <= 0.0)


if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
