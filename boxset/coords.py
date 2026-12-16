'''Create list of coordinate arrays based on configuration file.'''
import numpy as np

from .mpi.domain_decomposition import get_pos_in_global_array, get_grid_dimensions


def create_coordinates(config):
    '''Create list of coordinate arrays based on configuration file.

    Parameters:

    config: configparser dictionary object.

    Returns:

    list of coordinate arrays, position of current patch within global array,
    global dimensions of grid.'''

    # Get position of this patch in global array
    pos, local_n = get_pos_in_global_array(config)
    global_dims = get_grid_dimensions(config)

    n_ghost = np.int32(config['Grid']['n_ghost'])

    # List of coordinate arrays
    ret = []
    periodic_flags = []

    # Loop through all spatial dimensions
    for dim in range(0, len(global_dims)):
        xmin = np.float64(config['Grid'][f'min{dim}'])
        xmax = np.float64(config['Grid'][f'max{dim}'])

        nx = np.int32(config['Grid'][f'N{dim}'])
        dx = (xmax - xmin)/nx

        xmin = xmin + pos[dim]*dx
        xmax = xmin + local_n[dim]*dx

        ret.append(np.linspace(xmin - (n_ghost-0.5)*dx,
                               xmax + (n_ghost-0.5)*dx,
                               local_n[dim] + 2*n_ghost))

        #periodic_flags.append(eval(config['Grid'][f'Periodic{dim}']))
        periodic_flags.append(config['Grid'][f'Periodic{dim}'].strip().lower() == "true")
    return ret, pos, global_dims, periodic_flags
