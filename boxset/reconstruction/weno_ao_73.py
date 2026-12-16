'''Adaptive WENO, switch between 7th and 3rd order.'''
import numpy as np
import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module

# Maximum order 2*r-1
WENO_R = 4

GAMMA_LO = 0.85
GAMMA_HI = 0.95

GAMMA3_7 = GAMMA_HI
GAMMA1_3 = (1 - GAMMA_HI)*(1 - GAMMA_LO)/2
GAMMA2_3 = (1 - GAMMA_HI)*GAMMA_LO
GAMMA3_3 = GAMMA1_3


def interpolate_to_edge(state, x):
    '''
    Last dimension of state should have 7 elements.
    x is the evaluation point: x=4 for x_{i+1/2}.
    Returns estimates for state using the three-point left-, centre- and
    right-biased stencils, as well as an estimate based on the 7-point
    centered stencil.
    '''
    # | i-3 | i-2 | i-1 | i | i+1 | i+2 | i+3 |
    # This is where we calculate state_left, state_centre, state_right

    u = state[..., 2] - (state[..., 1] - 2*state[..., 2] + state[..., 3])/24
    ux = 0.5*(state[..., 3] - state[..., 1])
    uxx = state[..., 3] - 2*state[..., 2] + state[..., 1]
    state_left = u + ux*(x - 2.5) + 0.5*uxx*(x - 2.5)**2

    u = state[..., 3] - (state[..., 2] - 2*state[..., 3] + state[..., 4])/24
    ux = 0.5*(state[..., 4] - state[..., 2])
    uxx = state[..., 4] - 2*state[..., 3] + state[..., 2]
    state_centre = u + ux*(x - 3.5) + 0.5*uxx*(x - 3.5)**2

    u = state[..., 4] - (state[..., 3] - 2*state[..., 4] + state[..., 5])/24
    ux = 0.5*(state[..., 5] - state[..., 3])
    uxx = state[..., 5] - 2*state[..., 4] + state[..., 3]
    state_right = u + ux*(x - 4.5) + 0.5*uxx*(x - 4.5)**2

    l1 = x - 7/2
    l2 = l1*l1 - 1/12
    l3 = l1*l1*l1 - 3*l1/20
    l4 = l1*l1*l1*l1 - 3*l1*l1/14 + 3/560
    l5 = l1**5 - 5*l1**3/18 + 5*l1/336
    l6 = l1**6 - 15*l1**4/44 + 5*l1**2/176 - 5/14784

    ux = (-7843*state[..., 2] + 1688*state[..., 1] - 191*state[..., 0] + 7843*state[..., 4] -
          1688*state[..., 5] + 191*state[..., 6])/10080
    ux2 = (8385*state[..., 2] - 1014*state[..., 1] + 79*state[..., 0] - 14900*state[..., 3] +
           8385*state[..., 4] - 1014*state[..., 5] + 79*state[..., 6])/10080
    ux3 = (61*state[..., 2] - 38*state[..., 1] + 5*state[..., 0] - 61*state[..., 4] +
           38*state[..., 5] - 5*state[..., 6])/216
    ux4 = (-459*state[..., 2] + 144*state[..., 1] - 13*state[..., 0] + 656*state[..., 3] -
           459*state[..., 4] + 144*state[..., 5] - 13*state[..., 6])/1584
    ux5 = (-5*state[..., 2] + 4*state[..., 1] - state[..., 0] + 5*state[..., 4] -
           4*state[..., 5] + state[..., 6])/240
    ux6 = (15*state[..., 2] - 6*state[..., 1] + state[..., 0] - 20*state[..., 3] +
           15*state[..., 4] - 6*state[..., 5] + state[..., 6])/720

    state7 = state[..., 3] + ux*l1 + ux2*l2 + ux3*l3 + ux4*l4 + ux5*l5 + ux6*l6

    ux = (-82*state[..., 2] + 11*state[..., 1] + 82*state[..., 4] - 11*state[..., 5])/120
    ux2 = (40*state[..., 2] - 3*state[..., 1] - 74*state[..., 3] +
           40*state[..., 4] - 3*state[..., 5])/56
    ux3 = (2*state[..., 2] - state[..., 1] - 2*state[..., 4] + state[..., 5])/12
    ux4 = (-4*state[..., 2] + state[..., 1] + 6*state[..., 3] -
           4*state[..., 4] + state[..., 5])/24

    state5 = state[..., 3] + ux*l1 + ux2*l2 + ux3*l3 + ux4*l4

    return state_left, state_centre, state_right, state5, state7


def smoothness_coefficients(state):
    '''
    Last dimension of state should have five elements.
    Returns the smoothness coefficients for the left, centre and
    right-biased stencils, as well as the smoothness coefficient for
    the 5-point centered stencil.
    '''
    beta_left = 13*(state[..., 1] - 2*state[..., 2] + state[..., 3])**2/12 + \
        0.25*(state[..., 1] - 4*state[..., 2] + 3*state[..., 3])**2
    beta_centre = 13*(state[..., 2] - 2*state[..., 3] + state[..., 4])**2/12 + \
        0.25*(state[..., 2] - state[..., 4])**2
    beta_right = 13*(state[..., 3] - 2*state[..., 4] + state[..., 5])**2/12 + \
        0.25*(3*state[..., 3] - 4*state[..., 4] + state[..., 5])**2

    ux = (-7843*state[..., 2] + 1688*state[..., 1] - 191*state[..., 0] + 7843*state[..., 4] -
          1688*state[..., 5] + 191*state[..., 6])/10080
    ux2 = (8385*state[..., 2] - 1014*state[..., 1] + 79*state[..., 0] - 14900*state[..., 3] +
           8385*state[..., 4] - 1014*state[..., 5] + 79*state[..., 6])/10080
    ux3 = (61*state[..., 2] - 38*state[..., 1] + 5*state[..., 0] - 61*state[..., 4] +
           38*state[..., 5] - 5*state[..., 6])/216
    ux4 = (-459*state[..., 2] + 144*state[..., 1] - 13*state[..., 0] + 656*state[..., 3] -
           459*state[..., 4] + 144*state[..., 5] - 13*state[..., 6])/1584
    ux5 = (-5*state[..., 2] + 4*state[..., 1] - state[..., 0] + 5*state[..., 4] -
           4*state[..., 5] + state[..., 6])/240
    ux6 = (15*state[..., 2] - 6*state[..., 1] + state[..., 0] - 20*state[..., 3] +
           15*state[..., 4] - 6*state[..., 5] + state[..., 6])/720

    beta7 = (ux + ux3/10 + ux5/126)**2 + \
        13*(ux2 + 123*ux4/455 + 85*ux6/2002)**2/3 + \
        781*(ux3 + 26045*ux5/49203)**2/20 + \
        1421461*(ux4 + 81596225*ux6/93816426)**2/2275 + \
        21520059541*ux5**2/1377684 + \
        15510384942580921*ux6**2/27582029244

    ux = (-82*state[..., 2] + 11*state[..., 1] + 82*state[..., 4] - 11*state[..., 5])/120
    ux2 = (40*state[..., 2] - 3*state[..., 1] - 74*state[..., 3] +
           40*state[..., 4] - 3*state[..., 5])/56
    ux3 = (2*state[..., 2] - state[..., 1] - 2*state[..., 4] + state[..., 5])/12
    ux4 = (-4*state[..., 2] + state[..., 1] + 6*state[..., 3] -
           4*state[..., 4] + state[..., 5])/24

    beta5 = (ux + ux3/10)**2 + 13*(ux2 + 123*ux4/455)**2/3 + \
        781*ux3**2/20 + 1421461*ux4**2/2275

    return beta_left, beta_centre, beta_right, beta5, beta7


def nonlinear_weights(state, epsilon):
    '''
    Calculate nonlinear weights based on the smoothness of the solution.
    Last dimension of state should have 7 elements.
    epsilon is a small number (might need to be tuned).
    Returns: nonlinear weights.
    '''
    beta_left, beta_centre, beta_right, beta5, beta7 = smoothness_coefficients(state)

    tau7 = (np.abs(beta7 - beta_right) +
            np.abs(beta7 - beta_centre) +
            np.abs(beta7 - beta_left))/3
    w7 = GAMMA3_7*(1 + (tau7/(beta7 + epsilon))**2)
    w_left7 = GAMMA1_3*(1 + (tau7/(beta_left + epsilon))**2)
    w_centre7 = GAMMA2_3*(1 + (tau7/(beta_centre + epsilon))**2)
    w_right7 = GAMMA3_3*(1 + (tau7/(beta_right + epsilon))**2)

    tau5 = (np.abs(beta5 - beta_right) +
            np.abs(beta5 - beta_centre) +
            np.abs(beta5 - beta_left))/3
    w5 = GAMMA3_7*(1 + (tau5/(beta5 + epsilon))**2)
    w_left5 = GAMMA1_3*(1 + (tau5/(beta_left + epsilon))**2)
    w_centre5 = GAMMA2_3*(1 + (tau5/(beta_centre + epsilon))**2)
    w_right5 = GAMMA3_3*(1 + (tau5/(beta_right + epsilon))**2)

    sigma = np.abs(beta5 - beta7)
    nu73 = GAMMA_HI*(1 + sigma/(beta7 + epsilon))
    nu53 = (1 - GAMMA_HI)*(1 + sigma/(beta5 + epsilon))

    norm_fac7 = 1.0/(w_left7 + w_centre7 + w_right7 + w7)
    norm_fac5 = 1.0/(w_left5 + w_centre5 + w_right5 + w5)
    norm_fac_nu = 1.0/(nu53 + nu73)

    return w_left5*norm_fac5, w_centre5*norm_fac5, w_right5*norm_fac5, w5*norm_fac5, \
        w_left7*norm_fac7, w_centre7*norm_fac7, w_right7*norm_fac7, w7*norm_fac7, \
        nu53*norm_fac_nu, nu73*norm_fac_nu


def calc_interface_flux(state, x, epsilon=1.0e-12):
    '''
    Calculate 5th/3rd-order WENO-AO approximation at position x.
    Last dimension of state should have 7 elements
    x=0 is the leftmost cell edge, x=7 the rightmost cell edge.
    Returns: approximation of state at x.
    '''

    # Calculate the ENO approximation for the 3 different 3-point stencils
    u_left, u_centre, u_right, u5, u7 = interpolate_to_edge(state, x)

    # Calculate the nonlinear weights based on the smoothness
    w_left5, w_centre5, w_right5, w5, w_left7, w_centre7, w_right7, w7, nu53, nu73 = \
        nonlinear_weights(state, epsilon)

    # Return final approximation
    state73 = w_left7*u_left + w_centre7*u_centre + w_right7*u_right + \
        w7*(u7 - GAMMA1_3*u_left - GAMMA2_3*u_centre - GAMMA3_3*u_right)/GAMMA3_7
    state53 = w_left5*u_left + w_centre5*u_centre + w_right5*u_right + \
        w5*(u5 - GAMMA1_3*u_left - GAMMA2_3*u_centre - GAMMA3_3*u_right)/GAMMA3_7
    return nu73*(state73 - (1 - GAMMA_HI)*state53)/GAMMA_HI + nu53*state53


if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
