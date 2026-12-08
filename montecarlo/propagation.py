import numpy as np
from collections.abc import Callable

def error_distribution (inputs: list[tuple], func: Callable, rng_seed: int, N_SAMPLES: int = 10_000) -> None:
    ''' Return a distribution of the function values based on the statistical error
    in the input values, using the Montecarlo method.

    inputs - specifies the error distribution for each variable. The following
            options are allowed:

            ("constant", constant: float) - specifies a constant distribution

            ("normal", mu: float, sigma: float) - specifies a normal distribution

            ("poisson", lambda: float) - a poisson distribution

            ("empirical", ...) - a custom hardcoded distribution

            ("uniform", low: float, high: float) - a uniform distribution over a range

    func - Callable to parse input values through and find a distribution for

    rng_seed - random number generator seed for reproducibility'''

    rng = np.random.default_rng(rng_seed)

    samples = []

    for input in inputs:
        # Initialize the variable distribution to be empty
        dist = np.empty(0)
        match input[0]:
            case "poisson":
                lambda_ = input[1]

                dist = np.random.poisson(lambda_, N_SAMPLES)
            case "normal":
                mu = input[1]
                sigma = input[2]

                dist = rng.normal(loc=mu, scale=sigma, size=N_SAMPLES)
            case "constant":
                constant = input[1]

                dist = np.empty(N_SAMPLES)
                dist.fill(constant)
            case "empirical":
                dist = input[1:]
            case "uniform":
                low = input[1]
                high = input[2]

                dist = np.random.uniform(low=low, high=high, size=N_SAMPLES)
            case _:
                print("Invalid input type: ‘", input[0], "‘")

        samples.append(dist)

    return func(*samples)