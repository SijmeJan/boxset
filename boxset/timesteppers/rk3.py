'''Third order time stepper (RK3 SSP)'''

import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module


RK_CFL = 1.0

def time_stepper(state, coords, time, dt, rhs, n_ghost,
                 cpu_grid, safety_factor, periodic_flags, config_claw):
    '''
    Third order SSP RK3 integrator
    '''

    state_1 = state + dt*rhs(state, coords, time, n_ghost,
                             cpu_grid, safety_factor*dt, periodic_flags, config_claw)
    state_2 = 0.75*state + 0.25*state_1 + \
        0.25*dt*rhs(state_1, coords, time + dt, n_ghost,
                    cpu_grid, safety_factor*dt, periodic_flags, config_claw)

    return state/3 + 2*state_2/3 + \
        2*dt*rhs(state_2, coords, time + 0.5*dt, n_ghost,
                 cpu_grid, safety_factor*dt, periodic_flags, config_claw)/3

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
