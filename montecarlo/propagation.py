import numpy as np
from collections.abc import Callable

N_SAMPLES = 5

def error_distribution (inputs: list[tuple], func: Callable, rng_seed) -> None:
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

                dist = rng.normal(mu, sigma, N_SAMPLES)
            case "constant":
                constant = input[1]

                dist = np.empty(N_SAMPLES)
                dist.fill(constant)
            case "empirical":
                dist = input[1:]
            case _:
                print("Invalid input type: ‘", input[0], "‘")

        samples.append(dist)

    return func(*samples)