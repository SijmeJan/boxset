'''Utility funnctions not associated with numba'''
import numpy as np

def my_swapaxes(a, axis1, axis2):
    """ Standard swapaxes """
    return np.swapaxes(a, axis1, axis2)
