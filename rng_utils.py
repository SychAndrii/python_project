"""
Randomness helpers for reproducibility and coin flips.
"""

import numpy as np
import random
try:
    from keras.utils import set_random_seed as keras_set_seed
except Exception:
    keras_set_seed = None  # Keras not strictly required for augmentation

def set_seeds(seed: int) -> None:
    """
    Set RNG seeds across Python's `random`, NumPy, and (optionally) Keras.

    Parameters
    ----------
    seed : int
        Seed value for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    if keras_set_seed is not None:
        keras_set_seed(seed)

def maybe(p: float) -> bool:
    """
    Bernoulli trial to decide whether to apply an operation.

    Parameters
    ----------
    p : float
        Probability in [0, 1] to return True.

    Returns
    -------
    bool
        True with probability p, else False.
    """
    return np.random.rand() < p