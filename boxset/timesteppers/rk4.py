'''Fourth order time stepper (RK4 SSP)'''

import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module


# Theoretically, this could be 6
RK_CFL = 3.0

def time_stepper(state, coords, time, dt, rhs, n_ghost,
                 cpu_grid, safety_factor, periodic_flags, config_claw):
    '''
    4th order, 10 stage SSP RK4 integrator
    '''
    state_1 = state + dt*rhs(state, coords, time, n_ghost,
                    cpu_grid, safety_factor*dt, periodic_flags, config_claw)/6
    state_2 = state_1 + dt*rhs(state_1, coords, time, n_ghost,
                     cpu_grid, safety_factor*dt, periodic_flags, config_claw)/6
    state_3 = state_2 + dt*rhs(state_2, coords, time, n_ghost,
                     cpu_grid, safety_factor*dt, periodic_flags, config_claw)/6
    state_4 = state_3 + dt*rhs(state_3, coords, time, n_ghost,
                     cpu_grid, safety_factor*dt, periodic_flags, config_claw)/6
    state_5 = 3*state/5 + 2*(state_4 + dt*rhs(state_4, coords, time, n_ghost,
                                cpu_grid, safety_factor*dt, periodic_flags, config_claw)/6)/5
    state_6 = state_5 + dt*rhs(state_5, coords, time, n_ghost,
                     cpu_grid, safety_factor*dt, periodic_flags, config_claw)/6
    state_7 = state_6 + dt*rhs(state_6, coords, time, n_ghost,
                     cpu_grid, safety_factor*dt, periodic_flags, config_claw)/6
    state_8 = state_7 + dt*rhs(state_7, coords, time, n_ghost,
                     cpu_grid, safety_factor*dt, periodic_flags, config_claw)/6
    state_9 = state_8 + dt*rhs(state_8, coords, time, n_ghost,
                     cpu_grid, safety_factor*dt, periodic_flags, config_claw)/6

    return state/25 + 9*(state_4 + dt*rhs(state_4, coords, time, n_ghost,
                                 cpu_grid, safety_factor*dt,
                                 periodic_flags, config_claw)/6)/25 + \
        3*(state_9 + dt*rhs(state_9, coords, time, n_ghost,
                       cpu_grid, safety_factor*dt, periodic_flags, config_claw)/6)/5

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
