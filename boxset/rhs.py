'''Calculate right hand side of PDE to be used in method of lines.

TODO: make characteristic extrapolation optional in boxset.user
'''
import numpy as np

import boxset.user
if boxset.user.use_numba is True:
    from numba import jit_module

CHAR_VARS = True
if boxset.user.reconstruction_scheme == 'cweno_3rd_compact':
    from .reconstruction.cweno_3rd_compact import calc_interface_flux, WENO_R
    CHAR_VARS = False
if boxset.user.reconstruction_scheme == 'cweno_3rd':
    from .reconstruction.cweno_3rd import calc_interface_flux, WENO_R
    CHAR_VARS = False
if boxset.user.reconstruction_scheme == 'weno_3rd':
    from .reconstruction.weno_3rd import calc_interface_flux, WENO_R
if boxset.user.reconstruction_scheme == 'weno_5th':
    from .reconstruction.weno_5th import calc_interface_flux, WENO_R
if boxset.user.reconstruction_scheme == 'weno_7th':
    from .reconstruction.weno_7th import calc_interface_flux, WENO_R
if boxset.user.reconstruction_scheme == 'weno_ao_53':
    from .reconstruction.weno_ao_53 import calc_interface_flux, WENO_R
if boxset.user.reconstruction_scheme == 'weno_ao_73':
    from .reconstruction.weno_ao_73 import calc_interface_flux, WENO_R

if boxset.user.conservation_law == 'burgers':
    from .conservation_laws.basic.burgers import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'euler_1d':
    from .conservation_laws.basic.euler_1d import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'euler_2d':
    from .conservation_laws.basic.euler_2d import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'euler_3d':
    from .conservation_laws.basic.euler_3d import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'isothermal_euler_1d':
    from .conservation_laws.basic.isothermal_euler_1d import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'isothermal_euler_2d':
    from .conservation_laws.basic.isothermal_euler_2d import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'isothermal_euler_3d':
    from .conservation_laws.basic.isothermal_euler_3d import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'scalar_advection':
    from .conservation_laws.basic.scalar_advection import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'adi_sbox':
    from .conservation_laws.shearing_box.adi_sbox import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'dust_boltz':
    from .conservation_laws.dust_boltz import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'iso_2d_dust':
    from .conservation_laws.iso_2d_dust import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'iso_sbox':
    from .conservation_laws.shearing_box.iso_sbox import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func
if boxset.user.conservation_law == 'tva_sbox':
    from .conservation_laws.shearing_box.tva_sbox import max_wave_speed, \
        multiply_with_left_eigenvectors, multiply_with_right_eigenvectors, \
        flux_from_state, allowed_state, source_func


if boxset.user.use_numba is True:
    from .utils.utils_numba import my_swapaxes
    if boxset.user.use_mpi is True:
        from .mpi.domain_decomposition_numba import send_boundaries
else:
    from .utils.utils import my_swapaxes
    if boxset.user.use_mpi is True:
        from .mpi.domain_decomposition import send_boundaries

def my_atleast_1d(x):
    '''Numba-compatible version of numpy atleast_1d. Only works for floats!'''
    if isinstance(x, float):
        return np.array([x])
    return np.atleast_1d(x)

def my_min(arr):
    '''Numba-compatible min function'''
    minval = arr.flatten()[0]
    for e in arr.flatten():
        #if e < minval:
        #    minval = e
        minval = min(minval, e)
    return minval

def calc_time_step(state, coords, time, n_ghost, config_claw):
    '''Calculate allowed time step based on maximum wave speeds'''
    dt = 1.0e10

    for i in range(0, len(coords)):
        state = boxset.user.boundary_conditions(state, coords, i, n_ghost, config_claw)

    # Loop over all space dimensions
    for i in range(0, len(coords)):
        x = coords[i]
        vmax = max_wave_speed(state, coords, time, i, config_claw)
        dt = my_min(np.asarray([dt, np.min((x[1] - x[0])/vmax)]))

    return dt

def split_flux(state, a, flux):
    '''
    Lax-Friedrichs flux splitting based on state, flux, and wave speed a.
    '''
    # If we are integrating in the x direction,
    # state and flux will have shape (n_eq, ny, nz, 5)
    # if we are using 5th order weno.
    # On the other hand, a will have shape (ny, nz).
    ret = 0*flux
    for i in range(0, 2*WENO_R-1):
        ret[..., i] = flux[..., i] + a*state[..., i]
    return ret

def total_interface_flux(f_plus, f_min):
    '''Add positive and negative contributions of the flux.'''

    return 0.5*(calc_interface_flux(f_plus, WENO_R, epsilon=1.0e-12) +
                calc_interface_flux(f_min, WENO_R-1, epsilon=1.0e-12)), \
        0.5*(f_plus[..., WENO_R-1] + f_min[..., WENO_R-1])

def calculate_interface_flux(state, centre_flux, a, time, dim, config_claw):
    '''Calculate interface fluxes in one particular direction.
    This is where the bulk of the computational time is spent, usually.
    '''
    interface_flux = np.empty_like(state)
    interface_flux_safe = np.empty_like(state)

    for i in range(WENO_R-1, np.shape(state)[-1]-WENO_R):
        # Calculate flux splitting: state and centre_flux provide full stencil
        f_plus = split_flux(state[..., i-WENO_R+1:i+WENO_R], a[..., i],
                           centre_flux[..., i-WENO_R+1:i+WENO_R])
        f_min = split_flux(state[..., i-WENO_R+2:i+WENO_R+1], -a[..., i],
                          centre_flux[..., i-WENO_R+2:i+WENO_R+1])

        # Multiply with left eigenvectors of cell i (only for systems)
        if CHAR_VARS is True:
            for j in range(0, 2*WENO_R-1):
                f_plus[..., j] = \
                    multiply_with_left_eigenvectors(state[..., i], f_plus[..., j],
                                                    time, dim, config_claw)
                f_min[..., j] = \
                    multiply_with_left_eigenvectors(state[..., i], f_min[..., j],
                                                    time, dim, config_claw)

        # Add positive and negative parts: interface_flux[i] = flux_i+1/2
        interface_flux[..., i], interface_flux_safe[..., i] = \
            total_interface_flux(f_plus, f_min)

        # Multiply with right eigenvectors of cell i+2 (only for systems)
        if CHAR_VARS is True:
            interface_flux[..., i] = \
                multiply_with_right_eigenvectors(state[..., i],
                                                 interface_flux[..., i],
                                                 time, dim, config_claw)
            interface_flux_safe[..., i] = \
                multiply_with_right_eigenvectors(state[..., i],
                                                 interface_flux_safe[..., i],
                                                 time, dim, config_claw)

    return interface_flux, interface_flux_safe

def add_to_rhs(rhs, state, coords, time, dim, n_ghost, dt_safe, config_claw):
    '''Add contribution for single dimension to rhs.'''
    dx = coords[dim][1] - coords[dim][0]

    # Calculate fluxes at cell centres.
    # Force a copy of state in case the flux_from_state function returns a view.
    centre_flux = flux_from_state(np.copy(state), coords, time, dim, config_claw)

    # a[..,i] = maximum wave speed associated with interface i+1/2
    a = max_wave_speed(state, coords, time, dim, config_claw)

    for i in range(0, np.shape(state)[-1]-1):
        # Make sure these are arrays even for scalar states
        a0 = my_atleast_1d(a[..., i]).flatten()
        a1 = my_atleast_1d(a[..., i+1]).flatten()

        for j in range(0, len(a0)):
            if a0[j] > a1[j]:
                a1[j] = a0[j]

        a[..., i] = np.reshape(a1, np.shape(a[..., i]))

    interface_flux, interface_flux_safe = \
        calculate_interface_flux(state, centre_flux, a, time, dim, config_claw)

    for i in range(n_ghost, np.shape(state)[-1]-n_ghost):
        # Check if state + dt_safe*rhs is allowed
        state_test = state[..., i] - dt_safe*(interface_flux[..., i] -
                                      interface_flux[..., i-1])/dx
        state_is_physical = allowed_state(state_test, config_claw)

        # If state not allowed, replace by first order flux
        interface_flux[..., i] = \
            np.where(state_is_physical,
                     interface_flux[..., i],
                     interface_flux_safe[..., i])
        interface_flux[..., i-1] = \
            np.where(state_is_physical,
                     interface_flux[..., i-1],
                     interface_flux_safe[..., i-1])

    # Add flux difference to rhs
    for i in range(1, np.shape(state)[-1]):
        rhs[..., i] -= (interface_flux[..., i] - interface_flux[..., i-1])/dx

    return rhs

def calculate_rhs(state, coords, time, n_ghost,
                  cpu_grid, dt_safe, periodic_flags, config_claw):
    '''
    Calculate the right-hand side for the method of lines,
    based on state and coordinates.
    The state should have shape (n_eq, len(dim1), len(dim2), ...)
    The coordinates should be a list with n_dim entries 'dim1', 'dim2', ...
    Conservation law functions are imported from the relevant file.

    Parameters:

    state: state vector
    coords: list of coordinate arrays
    n_ghost: number of ghost cells
    boundary_conditions: function setting boundary conditions
    cpu_grid: grid of cpus for parallel computation
    dt_safe: if state + dt_safe*rhs results in an unphysical state, use more
    diffusive flux.
    periodic_flags: flag whether dimensions are periodic
    user_source_func: user-defined source term function

    Returns:

    right-hand side of dU/dt = S
    '''

    # Return array: dU/dt = rhs
    rhs = np.zeros_like(state)

    # Loop over all space dimensions
    for dim in range(0, len(coords)):
        # Set boundary conditions
        state = boxset.user.boundary_conditions(state, coords, dim, n_ghost, config_claw)

        # MPI: send/recv boundaries
        if boxset.user.use_mpi is True:
            state = send_boundaries(state, cpu_grid, dim, n_ghost, periodic_flags[dim])

        # Swap dimension so that state shape is (n_state, dim1, dim2, ..., dim)
        state = my_swapaxes(state, dim+1, len(coords))
        rhs = my_swapaxes(rhs, dim+1, len(coords))

        # Add contribution from this dimension to rhs
        rhs = add_to_rhs(rhs, state, coords, time, dim, n_ghost, dt_safe, config_claw)

        # Swap back to original shape
        state = my_swapaxes(state, dim+1, len(coords))
        rhs = my_swapaxes(rhs, dim+1, len(coords))


    # Add source terms
    return rhs + \
        boxset.user.user_source_func(state, coords, time, config_claw) + \
            source_func(state, coords, time, config_claw)

if boxset.user.use_numba is True:
    jit_module(nopython=True, error_model="numpy")
