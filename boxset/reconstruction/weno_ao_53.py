'''Adaptive WENO, switch between 5th and 3rd order'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module

# Maximum order 2*r-1
WENO_R = 3

GAMMA_LO = 0.85
GAMMA_HI = 0.95

GAMMA3_5 = GAMMA_HI
GAMMA1_3 = (1 - GAMMA_HI)*(1 - GAMMA_LO)/2
GAMMA2_3 = (1 - GAMMA_HI)*GAMMA_LO
GAMMA3_3 = GAMMA1_3


def interpolate_to_edge(state, x):
    '''
    Last dimension of state should have 5 elements.
    x is the evaluation point: x=3 for x_{i+1/2}.
    Returns estimates for state using the three-point left-, centre- and
    right-biased stencils, as well as an estimate based on the
    5-point centered stencil.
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

    l1 = x - 5/2
    l2 = l1*l1 - 1/12
    l3 = l1*l1*l1 - 3*l1/20
    l4 = l1*l1*l1*l1 - 3*l1*l1/14 + 3/560

    ux = (-82*state[..., 1] + 11*state[..., 0] + 82*state[..., 3] - 11*state[..., 4])/120
    ux2 = (40*state[..., 1] - 3*state[..., 0] - 74*state[..., 2] +
           40*state[..., 3] - 3*state[..., 4])/56
    ux3 = (2*state[..., 1] - state[..., 0] - 2*state[..., 3] + state[..., 4])/12
    ux4 = (-4*state[..., 1] + state[..., 0] + 6*state[..., 2] -
           4*state[..., 3] + state[..., 4])/24

    state5 = state[..., 2] + ux*l1 + ux2*l2 + ux3*l3 + ux4*l4

    return state_left, state_centre, state_right, state5


def smoothness_coefficients(state):
    '''
    Last dimension of state should have five elements.
    Returns the smoothness coefficients for the left, centre and
    right-biased stencils, as well as the smoothness coefficient for the
    5-point centered stencil.
    '''
    beta_left = 13*(state[..., 0] - 2*state[..., 1] + state[..., 2])**2/12 + \
        0.25*(state[..., 0] - 4*state[..., 1] + 3*state[..., 2])**2
    beta_centre = 13*(state[..., 1] - 2*state[..., 2] + state[..., 3])**2/12 + \
        0.25*(state[..., 1] - state[..., 3])**2
    beta_right = 13*(state[..., 2] - 2*state[..., 3] + state[..., 4])**2/12 + \
        0.25*(3*state[..., 2] - 4*state[..., 3] + state[..., 4])**2

    ux = (-82*state[..., 1] + 11*state[..., 0] + 82*state[..., 3] - 11*state[..., 4])/120
    ux2 = (40*state[..., 1] - 3*state[..., 0] - 74*state[..., 2] +
           40*state[..., 3] - 3*state[..., 4])/56
    ux3 = (2*state[..., 1] - state[..., 0] - 2*state[..., 3] + state[..., 4])/12
    ux4 = (-4*state[..., 1] + state[..., 0] + 6*state[..., 2] -
           4*state[..., 3] + state[..., 4])/24

    beta5 = (ux + ux3/10)**2 + 13*(ux2 + 123*ux4/455)**2/3 + \
        781*ux3**2/20 + 1421461*ux4**2/2275

    return beta_left, beta_centre, beta_right, beta5


def nonlinear_weights(state, epsilon):
    '''
    Calculate nonlinear weights based on the smoothness of the solution.
    Last dimension of state should have 5 elements.
    epsilon is a small number (might need to be tuned).
    Returns: nonlinear weights.
    '''
    beta_left, beta_centre, beta_right, beta5 = smoothness_coefficients(state)

    tau = (np.abs(beta5 - beta_right) +
           np.abs(beta5 - beta_centre) +
           np.abs(beta5 - beta_left))/3
    w5 = GAMMA3_5*(1 + (tau/(beta5 + epsilon))**2)
    w_left = GAMMA1_3*(1 + (tau/(beta_left + epsilon))**2)
    w_centre = GAMMA2_3*(1 + (tau/(beta_centre + epsilon))**2)
    w_right = GAMMA3_3*(1 + (tau/(beta_right + epsilon))**2)

    norm_fac = 1.0/(w_left + w_centre + w_right + w5)

    return w_left*norm_fac, w_centre*norm_fac, w_right*norm_fac, w5*norm_fac


def calc_interface_flux(state, x, epsilon=1.0e-12):
    '''
    Calculate 5th/3rd-order WENO-AO approximation at position x.
    Last dimension of state should have 5 elements
    x=0 is the leftmost cell edge, x=5 the rightmost cell edge.
    Returns: approximation of state at x.
    '''

    # Calculate the ENO approximation for the 3 different 3-point stencils
    u_left, u_centre, u_right, u5 = interpolate_to_edge(state, x)

    # Calculate the nonlinear weights based on the smoothness
    w_left, w_centre, w_right, w5 = nonlinear_weights(state, epsilon)

    # Return final approximation
    return w_left*u_left + w_centre*u_centre + w_right*u_right + \
        w5*(u5 - GAMMA1_3*u_left - GAMMA2_3*u_centre - GAMMA3_3*u_right)/GAMMA3_5

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
