"""
RDP Gaussian Bounds — Tight Bounds on the Rate-Distortion-Perception Function
for Gaussian Sources.

A research package providing:
  - Proven closed-form bounds on R(D, P) for scalar and multivariate Gaussian sources
  - Numerical verification via Monte Carlo simulation
  - Rate-premium analysis (the "perception tax")
  - Perception-distortion tradeoff curves

Reference:
  Blau, Y. & Michaeli, T. (2019). "Rethinking Lossy Compression: The
  Rate-Distortion-Perception Tradeoff." ICML 2019.
"""

from rdp_gaussian_bounds.core import (
    classical_R_D,
    classical_test_channel,
    wasserstein_2_sq_gaussian,
    wasserstein_1_gaussian,
    rdp_lower_bound,
    rdp_upper_bound_scalar,
    rdp_scalar_gaussian,
    rdp_multivariate_gaussian,
    verify_classical_rd,
    verify_rdp_bounds,
    rate_premium,
    sweep_perception_tradeoff,
    RDPBounds,
)

__version__ = "0.1.0"
__author__ = "Walker Kirkpatrick"
__license__ = "MIT"