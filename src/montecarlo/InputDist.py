import numpy as np

class InputDist:
    def sample(self, rng: np.random.Generator) -> float:
        ...