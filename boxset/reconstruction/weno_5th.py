'''Fifth order WENO reconstruction.'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module

# Maximum order 2*r-1
WENO_R = 3


def interpolate_to_edge(state, x):
    '''
    Last dimension of state should have 5 elements. x is the evaluation point:
    x=3 for x_{i+1/2}.
    Returns estimates for state using the three-point left-, centre- and
    right-biased stencils.
    '''

    state_left = 11*state[..., 0]/6 - 7*state[..., 1]/6 + state[..., 2]/3 - \
        2*x*state[..., 0] + 3*x*state[..., 1] - x*state[..., 2] + state[..., 0]*x*x/2 - \
        state[..., 1]*x*x + state[..., 2]*x*x/2
    state_centre = 13*state[..., 1]/3 - 31*state[..., 2]/6 + 11*state[..., 3]/6 - \
        3*state[..., 1]*x + 5*state[..., 2]*x - 2*state[..., 3]*x + state[..., 1]*x*x/2 - \
        state[..., 2]*x*x + state[..., 3]*x*x/2
    state_right = 47*state[..., 2]/6 - 67*state[..., 3]/6 + 13*state[..., 4]/3 - \
        4*state[..., 2]*x + 7*state[..., 3]*x - 3*state[..., 4]*x + state[..., 2]*x*x/2 - \
        state[..., 3]*x*x + state[..., 4]*x*x/2

    return state_left, state_centre, state_right


def smoothness_coefficients(state):
    '''
    Last dimension of state should have five elements.
    Returns the smoothness coefficients for the left, centre and
    right-biased stencils.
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
    w_left = 0.1/(epsilon + beta_left)**2
    w_centre = 0.6/(epsilon + beta_centre)**2
    w_right = 0.3/(epsilon + beta_right)**2

    # Z-type weights
    tau = np.abs(beta_left - beta_right)
    w_left = w_left*((epsilon + beta_left)**2 + tau**2)
    w_centre = w_centre*((epsilon + beta_centre)**2 + tau**2)
    w_right = w_right*((epsilon + beta_right)**2 + tau**2)

    norm_fac = 1.0/(w_left + w_centre + w_right)

    return w_left*norm_fac, w_centre*norm_fac, w_right*norm_fac


def calc_interface_flux(state, x, epsilon=1.0e-12):
    '''
    Calculate 5th-order WENO approximation at position x.
    Last dimension of state should have 5 elements
    x=0 is the leftmost cell edge, x=5 the rightmost cell edge.
    Returns: approximation of state at x.
    '''

    # Calculate the ENO approximation for the 3 different 3-point stencils
    u_left, u_centre, u_right = interpolate_to_edge(state, x)

    # Calculate the nonlinear weights based on the smoothness
    w_left, w_centre, w_right = nonlinear_weights(state, epsilon)

    # Return final approximation
    return w_left*u_left + w_centre*u_centre + w_right*u_right

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
