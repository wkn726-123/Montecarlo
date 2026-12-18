import numpy as np
from collections.abc import Callable
from typing import Any

from montecarlo.RandomInput import RandomInput

class Model(RandomInput):
    def __init__(self, model: Callable[[np.random.Generator], Any]) -> None:
        ''' Blueprint Distribution

            model: Callable[[np.random.Generator], Any] - custom sampling function
        '''
        self.model = model

    def sample(self, rng: np.random.Generator) -> float:
        return self.model(rng)

class Constant(RandomInput):
    def __init__(self, constant: float) -> None:
        ''' Constant Distribution

            constant: float - constant to return for each sample
        '''
        self.constant = constant

    def sample(self, rng: np.random.Generator) -> float:
        return self.constant

class Empirical(RandomInput):
    def __init__(self, observations: tuple[float]):
        ''' Empirical Distribution

            observations: tuple[float] - list from which to draw samples from
        '''
        self.observations = observations

    def sample(self, rng: np.random.Generator) -> float:
        return rng.choice(self.observations)

class Normal(RandomInput):
    def __init__(self, mu: float, sigma: float) -> None:
        ''' Normal Distribution

            mu: float - mean of distribution to sample from

            sigma: float - standard deviation of distribution
        '''
        self.mu = mu
        self.sigma = sigma

    def sample(self, rng: np.random.Generator) -> float:
        return rng.normal(self.mu, self.sigma)

class Uniform(RandomInput):
    def __init__(self, low: float, high: float) -> None:
        ''' Uniform Distribution

            low: float - lower bound for random uniform distribution

            high: float - higher bound for random uniform distribution
        '''
        self.low = low
        self.high = high

    def sample(self, rng: np.random.Generator) -> float:
        return rng.uniform(self.low, self.high)

class Poisson(RandomInput):
    def __init__(self, lam: float) -> None:
        ''' Poisson Distribution

            lam: float - expected value for poisson distribution
        '''
        self.lam = lam

    def sample(self, rng: np.random.Generator) -> float:
        return rng.poisson(self.lam)