# Monte Carlo

## Why this exists
Supports processing measurement error statistically. Allows the user to create a statistical model of an experiment, and derive results from it.

## Installation
1. git clone https://github.com/wkn726-123/Montecarlo
2. conda activate datf
3. pip install -e .

## Main API
-  Class for random distribution`RandomInput`
- `Model` is a allows you to define a custom distribution.
- `error_distribution`creates a distribution of values given `Random Input`input parameters, and a processing function `func`that takes the samples from `Random Input`as parameters

## Minimal Example
```  
import numpy as np
from montecarlo import error_distribution
from montecarlo import Normal

def R(v_i, theta_i): # Trajectory function
    g = 9.82

    return v_i**2 / g * np.sin(2 * theta_i)

sigma_v = 0.1
mu_v = 10.0

mu_theta = 35 * rad_per_deg
sigma_theta = 1 * rad_per_deg

R_samples = error_distribution([Normal(mu_v, sigma_v), Normal(mu_theta, sigma_theta)], R, 123)
```