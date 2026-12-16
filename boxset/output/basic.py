'''Sequential I/O

TODO: replace .npz by .dat to be compatible with parallel output?'''

import numpy as np

def save_dump(time, state, save_index, save_path,
              pos, global_dims, n_ghost):
    '''Save current time and state in npz file'''
    t = np.asarray([time])

    filename = save_path + f'dump{save_index}.npz'
    np.savez(filename, time=t, state=state)


def restore_from_dump(state, restore_index, restore_path,
                      pos, global_dims, n_ghost):
    '''Restore simulation time and state from npz file'''

    filename = restore_path + f'dump{restore_index}.npz'
    dump = np.load(filename)
    print('Restoring from ' + filename)

    t = dump['time'][0]
    state = dump['state']

    return t, state
