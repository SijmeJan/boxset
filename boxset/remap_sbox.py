'''Remap function for shearing box
'''
import numpy as np
import boxset.user

if boxset.user.use_mpi is True:
    from mpi4py import MPI
    if boxset.user.use_numba is True:
        from .mpi.domain_decomposition_numba import send_boundaries
    else:
        from .mpi.domain_decomposition import send_boundaries

def remap(state, coords, time_shift, cpu_grid, n_ghost, periodic_flags):
    '''Remap using shearing box background velocity.
    Time shift should be 4/3.'''

    x = coords[0]
    y = coords[1]
    velocity = -1.5*x

    # Number of cells to shift in y direction
    n_shift = np.int32(time_shift*velocity/(x[1] - x[0]))

    # Maximum number of grid cells to shift
    n_max_local = np.asarray([np.max(n_shift)])
    n_max = n_max_local.copy()
    if boxset.user.use_mpi is True:
        MPI.COMM_WORLD.Allreduce([n_max_local, MPI.INT],
                                 [n_max, MPI.INT], op=MPI.MAX)
    n_max = n_max[0]

    finished = False
    while finished is False:
        finished = True

        # Boundaries have to be periodic!
        state[:, :, 0:n_ghost, ...] = \
            state[:, :, len(y)-2*n_ghost:len(y)-n_ghost, ...]
        state[:, :, len(y)-n_ghost:len(y), ...] =\
            state[:, :, n_ghost:2*n_ghost, ...]

        if boxset.user.use_mpi is True:
            send_boundaries(state, cpu_grid, 1, n_ghost, periodic_flags[1])

        for i in range(0, len(x)):
            current_shift = \
                np.sign(n_shift[i])*np.min([n_ghost, np.abs(n_shift[i])])
            if current_shift != 0:
                finished = False
                state[:, i, ...] = \
                    np.roll(state[:, i, ...], current_shift, axis=1)
            n_shift[i] = n_shift[i] - current_shift

    return state
