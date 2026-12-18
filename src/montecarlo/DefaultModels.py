import numpy as np

from montecarlo.RandomInput import RandomInput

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