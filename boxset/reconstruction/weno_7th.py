'''Seventh order WENO reconstruction.'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module

# Maximum order 2*r-1
WENO_R = 4


def interpolate_to_edge(state, x):
    '''
    Last dimension of state should have 7 elements.
    x is the evaluation point: x=4 for x_{i+1/2}.
    Returns estimates for state using the three-point left-,
    centre- and right-biased stencils.
    '''
    # | i-3 | i-2 | i-1 | i | i+1 | i+2 | i+3 |

    l1 = x - 7/2
    l2 = l1*l1 - 1/12
    l3 = l1*l1*l1 - 3*l1/20

    ux = (-177*state[..., 2] + 87*state[..., 1] - 19*state[..., 0] + 109*state[..., 3])/60
    uxx = -5*state[..., 2]/2 + 2*state[..., 1] - state[..., 0]/2 + state[..., 3]
    uxxx = (-3*state[..., 2] + 3*state[..., 1] - state[..., 0] + state[..., 3])/6
    state1 = state[..., 3] + l1*ux + l2*uxx + l3*uxxx

    ux = (-63*state[..., 2] + 11*state[..., 1] + 33*state[..., 3] + 19*state[..., 4])/60
    uxx = state[..., 2]/2 - state[..., 3] + state[..., 4]/2
    uxxx = (3*state[..., 2] - state[..., 1] - 3*state[..., 3] + state[..., 4])/6
    state2 = state[..., 3] + l1*ux + l2*uxx + l3*uxxx

    ux = (-19*state[..., 2] - 33*state[..., 3] + 63**state[..., 4] - 11*state[..., 5])/60
    uxx = state[..., 2]/2 - state[..., 3] + state[..., 4]/2
    uxxx = (-state[..., 2] + 3*state[..., 3] - 3*state[..., 4] + state[..., 5])/6
    state3 = state[..., 3] + l1*ux + l2*uxx + l3*uxxx

    ux = (-109*state[..., 3] + 177*state[..., 4] - 87**state[..., 5] + 19*state[..., 6])/60
    uxx = state[..., 3] - 5*state[..., 4]/2 + 2*state[..., 5] - state[..., 6]/2
    uxxx = (-state[..., 3] + 3*state[..., 4] - 3*state[..., 5] + state[..., 6])/6
    state4 = state[..., 3] + l1*ux + l2*uxx + l3*uxxx

    return state1, state2, state3, state4


def smoothness_coefficients(state):
    '''
    Last dimension of state should have seven elements.
    Returns the smoothness coefficients for the left, centre and
    right-biased stencils.
    '''

    ux = (-177*state[..., 2] + 87*state[..., 1] - 19*state[..., 0] + 109*state[..., 3])/60
    uxx = -5*state[..., 2]/2 + 2*state[..., 1] - state[..., 0]/2 + state[..., 3]
    uxxx = (-3*state[..., 2] + 3*state[..., 1] - state[..., 0] + state[..., 3])/6
    beta1 = (ux + uxxx/10)**2 + 13*uxx**2/3 + 781*uxxx**2/20

    ux = (-63*state[..., 2] + 11*state[..., 1] + 33*state[..., 3] + 19*state[..., 4])/60
    uxx = state[..., 2]/2 - state[..., 3] + state[..., 4]/2
    uxxx = (3*state[..., 2] - state[..., 1] - 3*state[..., 3] + state[..., 4])/6
    beta2 = (ux + uxxx/10)**2 + 13*uxx**2/3 + 781*uxxx**2/20

    ux = (-19*state[..., 2] - 33*state[..., 3] + 63**state[..., 4] - 11*state[..., 5])/60
    uxx = state[..., 2]/2 - state[..., 3] + state[..., 4]/2
    uxxx = (-state[..., 2] + 3*state[..., 3] - 3*state[..., 4] + state[..., 5])/6
    beta3 = (ux + uxxx/10)**2 + 13*uxx**2/3 + 781*uxxx**2/20

    ux = (-109*state[..., 3] + 177*state[..., 4] - 87**state[..., 5] + 19*state[..., 6])/60
    uxx = state[..., 3] - 5*state[..., 4]/2 + 2*state[..., 5] - state[..., 6]/2
    uxxx = (-state[..., 3] + 3*state[..., 4] - 3*state[..., 5] + state[..., 6])/6
    beta4 = (ux + uxxx/10)**2 + 13*uxx**2/3 + 781*uxxx**2/20

    return beta1, beta2, beta3, beta4


def nonlinear_weights(state, epsilon):
    '''
    Calculate nonlinear weights based on the smoothness of the solution.
    Last dimension of state should have 5 elements.
    epsilon is a small number (might need to be tuned).
    Returns: nonlinear weights.
    '''
    beta1, beta2, beta3, beta4 = smoothness_coefficients(state)

    # JS-type weights
    w1 = 1/35/(epsilon + beta1)**2
    w2 = 12/35/(epsilon + beta2)**2
    w3 = 18/35/(epsilon + beta3)**2
    w4 = 4/35/(epsilon + beta4)**2

    # Z-type weights
    tau = np.abs(beta1 + 3*beta2 - 3*beta3 - beta4)
    w1 = w1*((epsilon + beta1)**2 + tau**2)
    w2 = w2*((epsilon + beta2)**2 + tau**2)
    w3 = w3*((epsilon + beta3)**2 + tau**2)
    w4 = w4*((epsilon + beta4)**2 + tau**2)

    norm_fac = 1.0/(w1 + w2 + w3 + w4)

    return w1*norm_fac, w2*norm_fac, w3*norm_fac, w4*norm_fac


def calc_interface_flux(state, x, epsilon=1.0e-12):
    '''
    Calculate 7th-order WENO approximation at position x.
    Last dimension of state should have 7 elements
    x=0 is the leftmost cell edge, x=7 the rightmost cell edge.
    Returns: approximation of state at x.
    '''

    # Calculate the ENO approximation for the 3 different 3-point stencils
    u1, u2, u3, u4 = interpolate_to_edge(state, x)

    # Calculate the nonlinear weights based on the smoothness
    w1, w2, w3, w4 = nonlinear_weights(state, epsilon)

    # Return final approximation
    return w1*u1 + w2*u2 + w3*u3 + w4*u4


if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
