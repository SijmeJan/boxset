'''Compact version of the central WENO scheme.
'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module

# Maximum order = stencil size = 2*r-1
WENO_R = 2

# For CWENO, any symmetric combination will do.
IDEAL_WEIGHTS = np.asarray([0.25, 0.5, 0.25])


def interpolate_to_edge(state, x):
    '''
    Last dimension of state should have 3 elements.
    x is the evaluation point: x=2 for x_{i+1/2}.
    Returns estimates for state using the left- and right-biased stencils,
    as well as central
    '''

    state_left = state[..., 1] + state[..., 1]*(x - 1.5) - state[..., 0]*(x - 1.5)
    state_right = state[..., 1] + state[..., 2]*(x - 1.5) - state[..., 1]*(x - 1.5)

    uxx = state[..., 2] - 2*state[..., 1] + state[..., 0]
    ux = 0.5*(state[..., 2] - state[..., 0])
    u = state[..., 1] - uxx/24

    state_centre = (u + ux*(x - 1.5) + 0.5*uxx*(x - 1.5)**2 -
          IDEAL_WEIGHTS[0]*state_left - IDEAL_WEIGHTS[2]*state_right)/IDEAL_WEIGHTS[1]

    return state_left, state_right, state_centre


def smoothness_coefficients(state):
    '''
    Last dimension of state should have 3 elements.
    Returns the smoothness coefficients for the left and
    right-biased stencils,as well as central
    '''

    beta_left = (state[..., 0] - state[..., 1])**2
    beta_right = (state[..., 2] - state[..., 1])**2
    beta_centre = 13*(state[..., 2] - 2*state[..., 1] + state[..., 0])**2/3 + \
        0.25*(state[..., 2] - state[..., 0])**2

    return beta_left, beta_right, beta_centre


def nonlinear_weights(state, epsilon):
    '''
    Calculate nonlinear weights based on the smoothness of the solution.
    Last dimension of state should have 5 elements.
    epsilon is a small number (might need to be tuned).
    Returns: nonlinear weights.
    '''
    beta_left, beta_right, beta_centre = smoothness_coefficients(state)

    # JS-type weights
    w_left = IDEAL_WEIGHTS[0]/(epsilon + beta_left)**2
    w_centre = IDEAL_WEIGHTS[1]/(epsilon + beta_centre)**2
    w_right = IDEAL_WEIGHTS[2]/(epsilon + beta_right)**2

    norm_fac = 1.0/(w_left + w_centre + w_right)

    return w_left*norm_fac, w_centre*norm_fac, w_right*norm_fac


def calc_interface_flux(state, x, epsilon=1.0e-12):
    '''
    Calculate 3rd-order CWENO approximation at position x.
    Last dimension of state should have 3 elements
    x=0 is the leftmost cell edge, x=3 the rightmost cell edge.
    Returns: approximation of state at x.
    '''

    # Calculate the ENO approximation for the 3 different 3-point stencils
    u_left, u_right, u_centre = interpolate_to_edge(state, x)

    # Calculate the nonlinear weights based on the smoothness
    w_left, w_centre, w_right = nonlinear_weights(state, epsilon)

    # Return final approximation
    return w_left*u_left + w_centre*u_centre + w_right*u_right

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
