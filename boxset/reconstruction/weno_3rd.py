'''Third order WENO reconstruction.'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module

# Maximum order 2*r-1
WENO_R = 2

def interpolate_to_edge(state, x):
    '''
    Last dimension of state should have 3 elements. x is the evaluation point:
    x=2 for x_{i+1/2}.
    Returns estimates for state using the left- and right-biased stencils.
    '''

    state_left = state[..., 1] + state[..., 1]*(x - 1.5) - state[..., 0]*(x - 1.5)
    state_right = state[..., 1] + state[..., 2]*(x - 1.5) - state[..., 1]*(x - 1.5)

    return state_left, state_right


def smoothness_coefficients(state):
    '''
    Last dimension of state should have 3 elements.
    Returns smoothness coefficients for the left and right-biased stencils.
    '''

    beta_left = (state[..., 0] - state[..., 1])**2
    beta_right = (state[..., 2] - state[..., 1])**2

    return beta_left, beta_right


def nonlinear_weights(state, epsilon):
    '''
    Calculate nonlinear weights based on the smoothness of the solution.
    Last dimension of state should have 5 elements.
    epsilon is a small number (might need to be tuned).
    Returns: nonlinear weights.
    '''
    beta_left, beta_right = smoothness_coefficients(state)

    # JS-type weights
    w_left = (1/(epsilon + beta_left)**2)/3
    w_right = (2/(epsilon + beta_right)**2)/3

    # Z-type weights
    tau = np.abs(beta_left - beta_right)
    w_left = w_left*((epsilon + beta_left)**2 + tau**2)
    w_right = w_right*((epsilon + beta_right)**2 + tau**2)

    # Alternative (better near critical points)
    # w_left = (1 + tau/(beta_left + epsilon)**(0.75))/3
    # w_right = 2*(1 + tau/(beta_right + epsilon)**(0.75))/3

    norm_fac = 1.0/(w_left + w_right)

    return w_left*norm_fac, w_right*norm_fac


def calc_interface_flux(state, x, epsilon=1.0e-12):
    '''
    Calculate 3rd-order WENO approximation at position x.
    Last dimension of state should have 3 elements
    x=0 is the leftmost cell edge, x=3 the rightmost cell edge.
    Returns: approximation of state at x.
    '''

    # Calculate the ENO approximation for the 2 different 2-point stencils
    u_left, u_right = interpolate_to_edge(state, x)

    # Calculate the nonlinear weights based on the smoothness
    w_left, w_right = nonlinear_weights(state, epsilon)

    # Return final approximation
    return w_left*u_left + w_right*u_right

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
