'''Defines the simulation() function that is called to run a simulation.
'''

import boxset.user

import configparser
import numpy as np

if boxset.user.use_mpi is True:
    from mpi4py import MPI
    from .output.parallel import save_dump, restore_from_dump
else:
    from .output.basic import save_dump, restore_from_dump
if boxset.user.use_numba is True:
    from numba.core import types
    from numba.typed import Dict


from .timeloop import timeloop
from .coords import create_coordinates
from .mpi.domain_decomposition import get_cpu_grid

if boxset.user.remap is True:
    from .remap_sbox import remap

def read_config_file(configuration_file):
    '''Read configuration file.

    Parameters:

    configuration_file: name of INI file with grid size etc.

    Returns:

    configparser object
    '''

    if boxset.user.use_mpi is True:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    else:
        comm = None
        rank = 0

    # Read from ini file. Rank 0 reads, then broadcasts to everyone.
    config = []
    if rank == 0:
        config = configparser.ConfigParser()
        config.read(configuration_file)
    if boxset.user.use_mpi is True:
        config = comm.bcast(config, root=0)

    return config


def simulation(configuration_file, restore_index=-1):
    '''Run simulation based on configuration file, and functions for
    setting initial and boundary conditions.

    Parameters:

    configuration_file: name of INI file with grid size etc.
    restore_index: dump number to restore from. Defaults to -1, in which
    case a simulation will start from initial conditions.
    '''


    # Read from ini file. Rank 0 reads, then broadcasts to everyone.
    config = read_config_file(configuration_file)

    # Spatial coordinate list
    coords, pos, global_dims, periodic_flags = create_coordinates(config)

    # CPU grid
    cpu_grid = get_cpu_grid(global_dims)[0]

    # Set initial conditions
    state = boxset.user.initial_conditions(coords, config)

    # Get parameters from config dictionary
    start_time = np.float64(config['Time']['start_time'])
    end_time = np.float64(config['Time']['end_time'])
    dump_dt = np.float64(config['Output']['dump_dt'])
    cfl = np.float64(config['Time']['courant_number'])
    safety_factor = np.float64(config['Time']['safety_factor'])
    n_ghost = np.int32(config['Grid']['n_ghost'])

    t = start_time

    # Next dump index is the dump we're restoring from + 1
    save_index = restore_index + 1

    # Restore from dump if necessary
    if restore_index > -1:
        t, state = restore_from_dump(state, restore_index,
                                     config['Output']['direc'], pos,
                                     global_dims, n_ghost)
    else:
        # First dump
        save_dump(t, state, save_index, config['Output']['direc'],
                  pos, global_dims, n_ghost)
        save_index = save_index + 1

    # Build typed dictionary for claw configuration
    if boxset.user.use_numba is True:
        # The Dict.empty() constructs a typed dictionary.
        # The key and value typed must be explicitly declared.
        config_claw = Dict.empty(key_type=types.unicode_type, value_type=types.float64)
    else:
        config_claw = dict()

    for x, y in config['Claw'].items():
        config_claw[x] = np.float64(y)

    while t < end_time:
        t_stop = t + dump_dt
        # Make sure to end exactly on end_time
        t_stop = min(t_stop, end_time)

        # Evolve until next dump
        state = timeloop(state, coords, t, t_stop, cfl, n_ghost,
                         cpu_grid, safety_factor, periodic_flags, config_claw)
        t = t_stop

        # Remap
        if boxset.user.remap is True:
            state = remap(state, coords, dump_dt, cpu_grid, n_ghost, periodic_flags)

        # Data dump
        save_dump(t, state, save_index, config['Output']['direc'], pos,
                  global_dims, n_ghost)
        save_index = save_index + 1

        if boxset.user.use_mpi is True:
            comm = MPI.COMM_WORLD
            if comm.Get_rank() == 0:
                print('Dump at t = ', t)
            comm.barrier()
        else:
            print('Dump at t = ', t)
