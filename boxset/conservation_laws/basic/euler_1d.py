'''Euler equations in 1 space dimension'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module


def _primitive_variables(conserved_variables, config_claw):
    '''Calculate primitive variavles from conservative variables'''
    gamma = config_claw['gamma']
    prim = np.zeros_like(conserved_variables)
    prim[0] = conserved_variables[0]
    prim[1] = conserved_variables[1]/prim[0]
    prim[2] = (gamma - 1.0)*(conserved_variables[2] -
                             0.5*conserved_variables[1]**2/prim[0])

    return prim


def _flux_from_state_x(state_vector, config_claw):
    '''Calculate flux from state (first direction)'''
    prim = _primitive_variables(state_vector, config_claw)

    flx = np.zeros_like(state_vector)
    flx[0] = state_vector[1]
    flx[1] = state_vector[1]*prim[1] + prim[2]
    flx[2] = (state_vector[2] + prim[2])*prim[1]

    return flx


def _multiply_with_left_eigenvectors_x(primitive_variables, state_vector, config_claw):
    '''Multiply state with left eigenvectors (first direction)'''
    prim = _primitive_variables(primitive_variables, config_claw)
    gamma = config_claw['gamma']

    # Sound speed
    c = np.sqrt(gamma*prim[2]/prim[0])

    b1 = (gamma-1)/(c*c)
    b2 = 0.5*b1*prim[1]**2

    ret = np.zeros_like(state_vector)

    ret[0] = \
        0.5*(b2 + prim[1]/c)*state_vector[0] \
        - 0.5*(b1*prim[1] + 1/c)*state_vector[1] \
        + 0.5*b1*state_vector[2]
    ret[1] = \
        (1 - b2)*state_vector[0] \
        + b1*prim[1]*state_vector[1] \
        - b1*state_vector[2]
    ret[2] = \
        0.5*(b2 - prim[1]/c)*state_vector[0] \
        - 0.5*(b1*prim[1] - 1/c)*state_vector[1] \
        + 0.5*b1*state_vector[2]

    return ret


def _multiply_with_right_eigenvectors_x(primitive_variables, state_vector, config_claw):
    '''Multiply state with right eigenvectors (first direction)'''
    prim = _primitive_variables(primitive_variables, config_claw)
    gamma = config_claw['gamma']

    ekin = 0.5*prim[1]**2

    # Enthalpy and sound speed
    h = ekin + gamma*prim[2]/(gamma-1)/prim[0]
    c = np.sqrt(gamma*prim[2]/prim[0])

    ret = np.zeros_like(state_vector)

    ret[0] = state_vector[0] + state_vector[1] + state_vector[2]
    ret[1] = (prim[1] - c)*state_vector[0] + \
        prim[1]*state_vector[1] + \
        (prim[1] + c)*state_vector[2]
    ret[2] = (h - c*prim[1])*state_vector[0] +\
        ekin*state_vector[1] +\
        (h + c*prim[1])*state_vector[2]
    return ret


def _max_wave_speed_x(state_vector, config_claw):
    '''Maximum wave speed (first direction)'''
    prim = _primitive_variables(state_vector, config_claw)
    gamma = config_claw['gamma']

    return np.abs(prim[1]) + np.sqrt(gamma*prim[2]/prim[0])


def flux_from_state(state, coords, time, dim, config_claw):
    '''Flux from state'''
    return _flux_from_state_x(state, config_claw)


def multiply_with_left_eigenvectors(prim, state, time, dim, config_claw):
    '''Multiply state with left eigenvectors'''
    return _multiply_with_left_eigenvectors_x(prim, state, config_claw)


def multiply_with_right_eigenvectors(prim, state, time, dim, config_claw):
    '''Multiply state with right eigenvectors'''
    return _multiply_with_right_eigenvectors_x(prim, state, config_claw)


def max_wave_speed(state, coords, time, dim, config_claw):
    '''Maximum wave speed'''
    return _max_wave_speed_x(state, config_claw)


def source_func(state, coords, time, config_claw):
    '''Source function (right hand side on conservation law)'''
    return 0.0*state


def allowed_state(state, config_claw):
    '''Physically allowed states'''
    prim = _primitive_variables(state, config_claw)

    # Want density and pressure positive
    return np.logical_and(prim[0] > 0.0, prim[2] > 0.0)

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
