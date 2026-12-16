'''First order time stepper (Euler).'''

import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module


RK_CFL = 1.0

def time_stepper(state, coords, time, dt, rhs, n_ghost,
                 cpu_grid, safety_factor, periodic_flags, config_claw):
    '''
    Euler time step
    '''
    return state + dt*rhs(state, coords, time, n_ghost,
                          cpu_grid, safety_factor*dt, periodic_flags, config_claw)

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
