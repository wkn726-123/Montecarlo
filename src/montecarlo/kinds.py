import numpy as np
from collections.abc import Callable
from typing import Any

class RandomInput:
    def sample(self, rng: np.random.Generator) -> float:
        ...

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