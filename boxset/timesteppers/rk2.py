'''Second order time stepper (RK2 SSP)'''

import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module


RK_CFL = 1.0

def time_stepper(state, coords, time, dt, rhs, n_ghost,
                 cpu_grid, safety_factor, periodic_flags, config_claw):
    '''
    SSP RK2 integrator
    '''
    state_1 = state + dt*rhs(state, coords, time, n_ghost,
                        cpu_grid, safety_factor*dt, periodic_flags, config_claw)
    return 0.5*state + 0.5*state_1 + \
        0.5*dt*rhs(state_1, coords, time + dt, n_ghost,
                   cpu_grid, safety_factor*dt, periodic_flags, config_claw)

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
