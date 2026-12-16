'''3D shearing box; adiabatic, shearing coordinates.

TODO: Shearing box subdirectory?
'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module


def _primitive_variables(conserved_variables, config_claw):
    '''Calculate primitive variavles from conservative variables'''
    prim = np.zeros_like(conserved_variables)
    gamma = config_claw['gamma']

    prim[0] = conserved_variables[0]
    prim[1] = conserved_variables[1]/prim[0]
    prim[2] = conserved_variables[2]/prim[0]
    prim[3] = conserved_variables[3]/prim[0]
    prim[4] = (gamma - 1.0)*(conserved_variables[4] -
                             0.5*(conserved_variables[1]**2 +
                                  conserved_variables[2]**2 +
                                  conserved_variables[3]**2)/prim[0])

    return prim


def _flux_from_state_x(state_vector, config_claw):
    '''Calculate flux from state (first direction)'''
    prim = _primitive_variables(state_vector, config_claw)

    flx = np.zeros_like(state_vector)
    flx[0] = state_vector[1]
    flx[1] = state_vector[1]*prim[1] + prim[4]
    flx[2] = state_vector[1]*prim[2]
    flx[3] = state_vector[1]*prim[3]
    flx[4] = (state_vector[4] + prim[4])*prim[1]

    return flx


def _flux_from_state_y(state_vector, t, config_claw):
    '''Calculate flux from state (second direction)'''
    prim = _primitive_variables(state_vector, config_claw)
    shear_param = config_claw['shear_param']

    flx = np.zeros_like(state_vector)
    flx[0] = state_vector[2]
    flx[1] = state_vector[2]*prim[1]
    flx[2] = state_vector[2]*prim[2] + prim[4]
    flx[3] = state_vector[2]*prim[3]
    flx[4] = (state_vector[4] + prim[4])*prim[2]

    return flx + shear_param*(t % (2/shear_param))*_flux_from_state_x(state_vector, config_claw)


def _flux_from_state_z(state_vector, config_claw):
    '''Calculate flux from state (third direction)'''
    prim = _primitive_variables(state_vector, config_claw)

    flx = np.zeros_like(state_vector)
    flx[0] = state_vector[3]
    flx[1] = state_vector[3]*prim[1]
    flx[2] = state_vector[3]*prim[2]
    flx[3] = state_vector[3]*prim[3] + prim[4]
    flx[4] = (state_vector[4] + prim[4])*prim[3]

    return flx

def _multiply_with_left_eigenvectors_x(primitive_variables, state_vector, config_claw):
    '''Multiply state with left eigenvectors (first direction)'''

    prim = _primitive_variables(primitive_variables, config_claw)
    gamma = config_claw['gamma']

    # Sound speed
    c = np.sqrt(gamma*prim[4]/prim[0])

    b1 = (gamma-1)/(c*c)
    b2 = 0.5*b1*(prim[1]**2 + prim[2]**2 + prim[3]**2)

    ret = np.zeros_like(state_vector)

    ret[0] = \
        0.5*(b2 + prim[1]/c)*state_vector[0] \
        - 0.5*(b1*prim[1] + 1/c)*state_vector[1] \
        - 0.5*b1*prim[2]*state_vector[2] \
        - 0.5*b1*prim[3]*state_vector[3] \
        + 0.5*b1*state_vector[4]
    ret[1] = \
        (1 - b2)*state_vector[0] \
        + b1*prim[1]*state_vector[1] \
        + b1*prim[2]*state_vector[2] \
        + b1*prim[3]*state_vector[3] \
        - b1*state_vector[4]
    ret[2] = state_vector[2] - prim[2]*state_vector[0]
    ret[3] = state_vector[3] - prim[3]*state_vector[0]
    ret[4] = \
        0.5*(b2 - prim[1]/c)*state_vector[0] \
        - 0.5*(b1*prim[1] - 1/c)*state_vector[1] \
        - 0.5*b1*prim[2]*state_vector[2] \
        - 0.5*b1*prim[3]*state_vector[3] \
        + 0.5*b1*state_vector[4]

    return ret

def _multiply_with_left_eigenvectors_y(primitive_variables, state_vector, time, config_claw):
    '''Multiply state with left eigenvectors (second direction)'''

    shear_param = config_claw['shear_param']
    st = shear_param*(time % (2/shear_param))
    eta = np.sqrt(1 + st*st)

    prim = _primitive_variables(primitive_variables, config_claw)
    gamma = config_claw['gamma']

    # Sound speed
    c = np.sqrt(gamma*prim[4]/prim[0])

    b1 = (gamma-1)/(c*c)
    b2 = 0.5*b1*(prim[1]**2 + prim[2]**2 + prim[3]**2)

    ret = np.zeros_like(state_vector)

    ret[0] = \
        0.5*(b2 + (prim[2] + st*prim[1])/c/eta)*state_vector[0] \
        - 0.5*(st/c/eta + b1*prim[1])*state_vector[1] \
        - 0.5*(1/c/eta + b1*prim[2])*state_vector[2] \
        - 0.5*b1*prim[3]*state_vector[3] \
        + 0.5*b1*state_vector[4]
    ret[1] = (st*prim[2] - prim[1])*state_vector[0]/eta/eta \
        + state_vector[1]/eta/eta \
        - st*state_vector[2]/eta/eta
    ret[2] = \
        (1 - b2)*state_vector[0] \
        + b1*prim[1]*state_vector[1] \
        + b1*prim[2]*state_vector[2] \
        + b1*prim[3]*state_vector[3] \
        - b1*state_vector[4]
    ret[3] = state_vector[3] - prim[3]*state_vector[0]
    ret[4] = \
        0.5*(b2 - (prim[2] + st*prim[1])/c/eta)*state_vector[0] \
        + 0.5*(st/c/eta - b1*prim[1])*state_vector[1] \
        - 0.5*(b1*prim[2] - 1/c/eta)*state_vector[2] \
        - 0.5*b1*prim[3]*state_vector[3] \
        + 0.5*b1*state_vector[4]

    return ret

def _multiply_with_left_eigenvectors_z(primitive_variables, state_vector, config_claw):
    '''Multiply state with left eigenvectors (third direction)'''

    prim = _primitive_variables(primitive_variables, config_claw)
    gamma = config_claw['gamma']

    # Sound speed
    c = np.sqrt(gamma*prim[4]/prim[0])

    b1 = (gamma-1)/(c*c)
    b2 = 0.5*b1*(prim[1]**2 + prim[2]**2 + prim[3]**2)

    ret = np.zeros_like(state_vector)

    ret[0] = \
        0.5*(b2 + prim[3]/c)*state_vector[0] \
        - 0.5*b1*prim[1]*state_vector[1] \
        - 0.5*b1*prim[2]*state_vector[2] \
        - 0.5*(b1*prim[3] + 1/c)*state_vector[3] \
        + 0.5*b1*state_vector[4]
    ret[1] = state_vector[1] - prim[1]*state_vector[0]
    ret[2] = state_vector[2] - prim[2]*state_vector[0]
    ret[3] = \
        (1 - b2)*state_vector[0] \
        + b1*prim[1]*state_vector[1] \
        + b1*prim[2]*state_vector[2] \
        + b1*prim[3]*state_vector[3] \
        - b1*state_vector[4]
    ret[4] = \
        0.5*(b2 - prim[3]/c)*state_vector[0] \
        - 0.5*b1*prim[1]*state_vector[1] \
        - 0.5*b1*prim[2]*state_vector[2] \
        - 0.5*(b1*prim[3] - 1/c)*state_vector[3] \
        + 0.5*b1*state_vector[4]

    return ret

def _multiply_with_right_eigenvectors_x(primitive_variables, state_vector, config_claw):
    '''Multiply state with right eigenvectors (first direction)'''

    prim = _primitive_variables(primitive_variables, config_claw)
    gamma = config_claw['gamma']

    ekin = 0.5*(prim[1]**2 + prim[2]**2 + prim[3]**2)

    # Enthalpy and sound speed
    h = ekin + gamma*prim[4]/(gamma-1)/prim[0]
    c = np.sqrt(gamma*prim[4]/prim[0])

    ret = np.zeros_like(state_vector)

    ret[0] = state_vector[0] + state_vector[1] + state_vector[4]
    ret[1] = (prim[1] - c)*state_vector[0] + \
        prim[1]*state_vector[1] + \
        (prim[1] + c)*state_vector[4]
    ret[2] = prim[2]*ret[0] + state_vector[2]
    ret[3] = prim[3]*ret[0] + state_vector[3]
    ret[4] = (h - c*prim[1])*state_vector[0] + ekin*state_vector[1] + \
        prim[2]*state_vector[2] + prim[3]*state_vector[3] + \
        (h + c*prim[1])*state_vector[4]

    return ret

def _multiply_with_right_eigenvectors_y(primitive_variables, state_vector, time, config_claw):
    '''Multiply state with right eigenvectors (second direction)'''

    shear_param = config_claw['shear_param']
    st = shear_param*(time % (2/shear_param))
    eta = np.sqrt(1 + st*st)

    prim = _primitive_variables(primitive_variables, config_claw)
    gamma = config_claw['gamma']

    ekin = 0.5*(prim[1]**2 + prim[2]**2 + prim[3]**2)

    # Enthalpy and sound speed
    h = ekin + gamma*prim[4]/(gamma-1)/prim[0]
    c = np.sqrt(gamma*prim[4]/prim[0])

    ret = np.zeros_like(state_vector)

    ret[0] = state_vector[0] \
        + state_vector[2] \
        + state_vector[4]
    ret[1] = (prim[1] - st*c/eta)*state_vector[0] \
        + state_vector[1] \
        + prim[1]*state_vector[2] \
        + (prim[1] + st*c/eta)*state_vector[4]
    ret[2] = (prim[2] - c/eta)*state_vector[0] \
        - st*state_vector[1] \
        + prim[2]*state_vector[2] \
        + (prim[2] + c/eta)*state_vector[4]
    ret[3] = prim[3]*ret[0] + state_vector[3]
    ret[4] = (h - c*(prim[2] + st*prim[1])/eta)*state_vector[0] \
        + (prim[1] - st*prim[2])*state_vector[1] \
        + ekin*state_vector[2] \
        + prim[3]*state_vector[3] \
        + (h + c*(prim[2] + st*prim[1])/eta)*state_vector[4]

    return ret

def _multiply_with_right_eigenvectors_z(primitive_variables, state_vector, config_claw):
    '''Multiply state with right eigenvectors (third direction)'''
    #return state_vector

    prim = _primitive_variables(primitive_variables, config_claw)
    gamma = config_claw['gamma']

    ekin = 0.5*(prim[1]**2 + prim[2]**2 + prim[3]**2)

    # Enthalpy and sound speed
    h = ekin + gamma*prim[4]/(gamma-1)/prim[0]
    c = np.sqrt(gamma*prim[4]/prim[0])

    ret = np.zeros_like(state_vector)

    ret[0] = state_vector[0] + state_vector[3] + state_vector[4]
    ret[1] = prim[1]*ret[0] + state_vector[1]
    ret[2] = prim[2]*ret[0] + state_vector[2]
    ret[3] = (prim[3] - c)*state_vector[0] + prim[3]*state_vector[3] + \
        (prim[3] + c)*state_vector[4]
    ret[4] = (h - c*prim[3])*state_vector[0] + ekin*state_vector[3] + \
        prim[1]*state_vector[1] + prim[2]*state_vector[2] + \
        (h + c*prim[3])*state_vector[4]

    return ret


def _max_wave_speed_x(state_vector, config_claw):
    '''Maximum wave speed (first direction)'''
    prim = _primitive_variables(state_vector, config_claw)
    gamma = config_claw['gamma']
    return np.abs(prim[1]) + np.sqrt(gamma*prim[4]/prim[0])


def _max_wave_speed_y(state_vector, t, config_claw):
    '''Maximum wave speed (second direction)'''
    prim = _primitive_variables(state_vector, config_claw)
    gamma = config_claw['gamma']

    shear_param = config_claw['shear_param']
    st = shear_param*(t % (2/shear_param))
    eta = np.sqrt(1 + st*st)

    return np.abs(prim[2] + st*prim[1]) + np.sqrt(gamma*prim[4]/prim[0])*eta


def _max_wave_speed_z(state_vector, config_claw):
    '''Maximum wave speed (third direction)'''
    prim = _primitive_variables(state_vector, config_claw)
    gamma = config_claw['gamma']
    return np.abs(prim[3]) + np.sqrt(gamma*prim[4]/prim[0])


def flux_from_state(state, coords, time, dim, config_claw):
    '''Flux from state'''
    if dim == 0:
        return _flux_from_state_x(state, config_claw)
    if dim == 1:
        return _flux_from_state_y(state, time, config_claw)
    return _flux_from_state_z(state, config_claw)


def multiply_with_left_eigenvectors(prim, state, time, dim, config_claw):
    '''Multiply state with left eigenvectors'''
    if dim == 0:
        return _multiply_with_left_eigenvectors_x(prim, state, config_claw)
    if dim == 1:
        return _multiply_with_left_eigenvectors_y(prim, state, time, config_claw)
    return _multiply_with_left_eigenvectors_z(prim, state, config_claw)


def multiply_with_right_eigenvectors(prim, state, time, dim, config_claw):
    '''Multiply state with right eigenvectors'''
    if dim == 0:
        return _multiply_with_right_eigenvectors_x(prim, state, config_claw)
    if dim == 1:
        return _multiply_with_right_eigenvectors_y(prim, state, time, config_claw)
    return _multiply_with_right_eigenvectors_z(prim, state, config_claw)


def max_wave_speed(state, coords, time, dim, config_claw):
    '''Maximum wave speed'''
    if dim == 0:
        return _max_wave_speed_x(state, config_claw)
    if dim == 1:
        return _max_wave_speed_y(state, time, config_claw)
    return _max_wave_speed_z(state, config_claw)


def source_func(state, coords, time, config_claw):
    '''Source function (right hand side on conservation law)'''
    ret = np.zeros_like(state)
    z = coords[-1]
    shear_param = config_claw['shear_param']

    for i in range(0, len(z)):
        ret[1, ..., i] = 2*state[2, ..., i]
        ret[2, ..., i] = (shear_param - 2)*state[1, ..., i]
        ret[4, ..., i] = shear_param*state[1, ..., i]*state[2, ..., i]/state[0, ..., i]
    return ret


def allowed_state(state, config_claw):
    '''Physically allowed states'''
    prim = _primitive_variables(state, config_claw)

    # Want density and pressure positive
    return np.logical_and(prim[0] > 0.0, prim[4] > 0.0)


if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
