import numpy as np
from collections.abc import Callable

from montecarlo.InputDist import InputDist

def error_distribution (inputs: list[InputDist], func: Callable, rng_seed: int, N_SAMPLES: int = 10_000) -> None:
    ''' Return a distribution of the function values based on the statistical error
    in the input values, using the Montecarlo method.

    inputs: list[InputDist] - specifies the error distribution for each variable
                              specified by an InputDist object

    func - Callable to parse input values through and find a distribution for

    rng_seed - random number generator seed for reproducibility'''

    rng = np.random.default_rng(rng_seed)

    samples = []

    for input in inputs:
        dist = input.sample(rng)

        samples.append(dist)

    return func(*samples)