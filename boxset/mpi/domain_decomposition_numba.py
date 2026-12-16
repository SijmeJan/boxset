'''Send ghost cells to neighbouring processes using numba_mpi.

TODO: refactor into mpi directory?
TODO: make numba optional
TODO: make mpi optional
'''
import numpy as np
#from mpi4py import MPI
import numba_mpi
import numba
from numba import jit_module
from numba.np.unsafe.ndarray import to_fixed_tuple, tuple_setitem

from ..utils.utils_numba import my_swapaxes

def sub_array_size(dim, state, n_ghost):
    '''Calculate size of subarrays to send to neighbouring processes.'''
    # Shape of subarray of ghost cells: i.e. (n_eq, n_ghost, ny, nz)
    #sub_size = (np.shape(state)[0],)
    sub_size = (np.shape(state)[0],0,0)

    #pos = to_fixed_tuple(np.arange(a.ndim), a.ndim)
    #tmp = pos[axis1]
    #pos = tuple_setitem(pos, axis1, pos[axis2])

    for i in range(1, len(np.shape(state))):
        if i == dim + 1:
            #sub_size = sub_size + (int(n_ghost),)
            sub_size = tuple_setitem(sub_size, i, int(n_ghost))
        else:
            #sub_size = sub_size + (np.shape(state)[i],)
            sub_size = tuple_setitem(sub_size, i, np.shape(state)[i])

    return sub_size

def numba_send_recv(state, dim, my_position_in_grid, src, dest,
              direction, n_ghost, state_send, state_recv):
    '''Send and receive using numba_mpi'''
    #if my_position_in_grid[dim][0] % 2 == 0:
    if my_position_in_grid[dim] % 2 == 0:
        if src != -1 and src != numba_mpi.rank():
            numba_mpi.recv(state_recv, source=src)
            if direction == -1:
                state[...,np.shape(state)[-1]-n_ghost:np.shape(state)[-1]] = state_recv
            else:
                state[...,0:n_ghost] = state_recv

        if dest != -1 and dest != numba_mpi.rank():
            numba_mpi.send(state_send, dest=dest)
    else:
        if dest != -1 and dest != numba_mpi.rank():
            numba_mpi.send(state_send, dest=dest)
        if src != -1 and src != numba_mpi.rank():
            numba_mpi.recv(state_recv, source=src)
            if direction == -1:
                state[...,np.shape(state)[-1]-n_ghost:np.shape(state)[-1]] = state_recv
            else:
                state[...,0:n_ghost] = state_recv

    return state

def find_destination(my_position_in_grid, cpu_grid, dim, direction, periodic_flag):
    '''Find destination process to send to'''
    dest = -1
    target_idx = my_position_in_grid[dim] + direction
    if periodic_flag is True:
        target_idx = (target_idx + np.shape(cpu_grid)[dim]) \
            % np.shape(cpu_grid)[dim]

    dest_pos = np.copy(my_position_in_grid)

    if 0 <= target_idx < np.shape(cpu_grid)[dim]:
        dest_pos[dim] = target_idx     # direc
        #dest = cpu_grid[tuple(dest_pos)]
        dest = cpu_grid[to_fixed_tuple(dest_pos, cpu_grid.ndim)]

    return dest

def find_source(my_position_in_grid, cpu_grid, dim, direction, periodic_flag):
    '''Find source to send from.'''
    src = -1
    target_idx = my_position_in_grid[dim] - direction
    if periodic_flag is True:
        target_idx = (target_idx + np.shape(cpu_grid)[dim]) \
            % np.shape(cpu_grid)[dim]

    src_pos = np.copy(my_position_in_grid)

    if 0 <= target_idx < np.shape(cpu_grid)[dim]:
        src_pos[dim] = target_idx
        #src = cpu_grid[tuple(src_pos)]
        src = cpu_grid[to_fixed_tuple(src_pos, cpu_grid.ndim)]

    return src

def send_boundaries(state, cpu_grid, dim, n_ghost, periodic_flag):
    '''Send ghost cell variables to neighbouring MPI processes.

    Parameters:

    state: state vector
    cpu_grid: grid of cpus (output of get_cpu_grid)
    dim: current dimension
    n_ghost: number of ghost cells
    periodic_flag: bool whether this dimension is periodic
    Returns:

    updated state'''

    # Last dimension is the one to set boundaries for
    state = my_swapaxes(state, dim+1, len(np.shape(state))-1)

    # Some voodoo needed here: my_pos is a list of arrays, each with a single entry.
    # We want an ndarray, same shape as list, but with single entries.
    my_pos = list(np.asarray(cpu_grid == numba_mpi.rank()).nonzero())
    my_position_in_grid = np.zeros(len(my_pos), dtype=numba.int64)
    for i in range(0, len(my_position_in_grid)):
        my_position_in_grid[i] = my_pos[i][0]

    for direction in [1, -1]:
        # direction == 1: send to right, receive from left
        # direction == -1: send to left, receive from right

        if direction == -1:
            state_send = state[...,n_ghost:2*n_ghost]
        else:
            state_send = state[...,-2*n_ghost:-n_ghost]
        state_recv = 0*state_send

        dest = find_destination(my_position_in_grid, cpu_grid, dim, direction, periodic_flag)
        src = find_source(my_position_in_grid, cpu_grid, dim, direction, periodic_flag)

        state = numba_send_recv(state, dim, my_position_in_grid, src, dest,
                          direction, n_ghost, state_send, state_recv)

    state = my_swapaxes(state, dim+1, len(np.shape(state))-1)

    return state

jit_module(nopython=True, error_model="numpy")
