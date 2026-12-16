'''Third order centralized WENO.'''
import numpy as np

import boxset.user

if boxset.user.use_numba is True:
    from numba import jit_module

# Maximum order 2*r-1
WENO_R = 3

# For CWENO, any symmetric combination will do.
IDEAL_WEIGHTS = np.asarray([3/16, 5/8, 3/16])

def interpolate_to_edge(state, x):
    '''
    Last dimension of state should have 5 elements.
    x is the evaluation point: x=3 for x_{i+1/2}.
    Returns estimates for state using the three-point left-,
    centre- and right-biased stencils.
    '''
    # | i-2 | i-1 | i | i+1 | i+2 |
    # This is where we calculate PL, PC, PR

    u = state[..., 1] - (state[..., 0] - 2*state[..., 1] + state[..., 2])/24
    ux = 0.5*(state[..., 2] - state[..., 0])
    uxx = state[..., 2] - 2*state[..., 1] + state[..., 0]
    state_left = u + ux*(x - 1.5) + 0.5*uxx*(x - 1.5)**2

    u = state[..., 2] - (state[..., 1] - 2*state[..., 2] + state[..., 3])/24
    ux = 0.5*(state[..., 3] - state[..., 1])
    uxx = state[..., 3] - 2*state[..., 2] + state[..., 1]
    state_centre = u + ux*(x - 2.5) + 0.5*uxx*(x - 2.5)**2

    u = state[..., 3] - (state[..., 2] - 2*state[..., 3] + state[..., 4])/24
    ux = 0.5*(state[..., 4] - state[..., 2])
    uxx = state[..., 4] - 2*state[..., 3] + state[..., 2]
    state_right = u + ux*(x - 3.5) + 0.5*uxx*(x - 3.5)**2

    return state_left, state_centre, state_right


def smoothness_coefficients(state):
    '''
    Last dimension of state should have five elements.
    Returns the smoothness coefficients for the left,
    centre and right-biased stencils.
    '''
    beta_left = 13*(state[..., 0] - 2*state[..., 1] + state[..., 2])**2/12 + \
        0.25*(state[..., 0] - 4*state[..., 1] + 3*state[..., 2])**2
    beta_centre = 13*(state[..., 1] - 2*state[..., 2] + state[..., 3])**2/12 + \
        0.25*(state[..., 1] - state[..., 3])**2
    beta_right = 13*(state[..., 2] - 2*state[..., 3] + state[..., 4])**2/12 + \
        0.25*(3*state[..., 2] - 4*state[..., 3] + state[..., 4])**2

    return beta_left, beta_centre, beta_right


def nonlinear_weights(state, epsilon):
    '''
    Calculate nonlinear weights based on the smoothness of the solution.
    Last dimension of state should have 5 elements.
    epsilon is a small number (might need to be tuned).
    Returns: nonlinear weights.
    '''
    beta_left, beta_centre, beta_right = smoothness_coefficients(state)

    # JS-type weights
    w_left = IDEAL_WEIGHTS[0]/(epsilon + beta_left)**2
    w_centre = IDEAL_WEIGHTS[1]/(epsilon + beta_centre)**2
    w_right = IDEAL_WEIGHTS[2]/(epsilon + beta_right)**2

    norm_fac = 1.0/(w_left + w_centre + w_right)

    return w_left*norm_fac, w_centre*norm_fac, w_right*norm_fac


def calc_interface_flux(state, x, epsilon=1.0e-12):
    '''
    Calculate 3rd-order CWENO approximation at position x.
    Last dimension of state should have 5 elements
    x=0 is the leftmost cell edge, x=5 the rightmost cell edge.
    Returns: approximation of state at x.
    '''

    # Calculate the ENO approximation for the 3 different 3-point stencils
    state_left, state_centre, state_right = interpolate_to_edge(state, x)

    # Calculate the nonlinear weights based on the smoothness
    weight_left, weight_centre, weight_right = nonlinear_weights(state, epsilon)

    # Return final approximation
    return weight_left*state_left + weight_centre*state_centre + weight_right*state_right

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
