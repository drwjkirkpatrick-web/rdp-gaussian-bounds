"""
Test suite for the RDP Gaussian Bounds package.

Tests cover:
  1. Classical R(D) formula correctness and edge cases
  2. Wasserstein distance computations
  3. RDP bounds — lower bound, upper bound, tightness
  4. Perception constraint activation threshold
  5. Multivariate extension
  6. Monte Carlo numerical verification
  7. Rate premium analysis
  8. Tradeoff sweep
  9. Edge cases and degenerate parameters
"""

import math
import numpy as np
import pytest
from rdp_gaussian_bounds.core import (
    classical_R_D,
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


# =============================================================================
# Test 1: Classical R(D) Formula
# =============================================================================

class TestClassicalRD:
    """Test the Shannon rate-distortion function for Gaussian sources."""

    def test_basic_gaussian_rd(self):
        """R(D) = ½ log₂(σ²/D) for D < σ²."""
        # σ²=4, D=1: R(D) = ½ log₂(4) = 1.0 bit
        assert classical_R_D(4.0, 1.0) == pytest.approx(1.0)

        # σ²=10, D=1: R(D) = ½ log₂(10) ≈ 1.658
        assert classical_R_D(10.0, 1.0) == pytest.approx(0.5 * math.log2(10))

    def test_rd_zero_when_d_geq_sigma_sq(self):
        """R(D) = 0 when D ≥ σ² (just output the mean)."""
        assert classical_R_D(4.0, 4.0) == 0.0
        assert classical_R_D(4.0, 8.0) == 0.0
        assert classical_R_D(1.0, 100.0) == 0.0

    def test_rd_monotone_decreasing(self):
        """R(D) should be monotonically non-increasing in D."""
        sigma_sq = 10.0
        D_values = [0.1, 0.5, 1.0, 2.0, 5.0, 9.0]
        rates = [classical_R_D(sigma_sq, D) for D in D_values]
        for i in range(len(rates) - 1):
            assert rates[i] >= rates[i + 1]

    def test_rd_approaches_infinity_as_d_approaches_zero(self):
        """R(D) → ∞ as D → 0 (lossless compression of continuous source)."""
        sigma_sq = 1.0
        for D in [0.1, 0.01, 0.001, 0.0001]:
            rate = classical_R_D(sigma_sq, D)
            assert rate > 0
        # Rate grows logarithmically
        assert classical_R_D(1.0, 0.001) > classical_R_D(1.0, 0.1)

    def test_rd_invalid_inputs(self):
        """Should raise on invalid inputs."""
        with pytest.raises(ValueError):
            classical_R_D(0.0, 1.0)
        with pytest.raises(ValueError):
            classical_R_D(1.0, 0.0)
        with pytest.raises(ValueError):
            classical_R_D(-1.0, 1.0)


# =============================================================================
# Test 2: Wasserstein Distances
# =============================================================================

class TestWasserstein:
    """Test Wasserstein distance computations for Gaussians."""

    def test_w2_same_distribution(self):
        """W₂² = 0 for identical distributions."""
        assert wasserstein_2_sq_gaussian(0, 1, 0, 1) == pytest.approx(0.0)
        assert wasserstein_2_sq_gaussian(5, 3, 5, 3) == pytest.approx(0.0)

    def test_w2_mean_difference_only(self):
        """W₂² = (μ_X - μ_Y)² when variances are equal."""
        assert wasserstein_2_sq_gaussian(0, 1, 3, 1) == pytest.approx(9.0)
        assert wasserstein_2_sq_gaussian(-2, 4, 3, 4) == pytest.approx(25.0)

    def test_w2_variance_difference_only(self):
        """W₂² = (√σ_X² - √σ_Y²)² when means are equal."""
        result = wasserstein_2_sq_gaussian(0, 4, 0, 1)
        expected = (2.0 - 1.0) ** 2
        assert result == pytest.approx(expected)

    def test_w2_general_case(self):
        """W₂² = (μ_X - μ_Y)² + (√σ_X² - √σ_Y²)² in general."""
        result = wasserstein_2_sq_gaussian(1, 4, 3, 9)
        expected = (1 - 3) ** 2 + (2 - 3) ** 2
        assert result == pytest.approx(expected)

    def test_w1_same_variance(self):
        """W₁ = |μ_X - μ_Y| when variances are equal."""
        assert wasserstein_1_gaussian(0, 1, 5, 1) == pytest.approx(5.0)

    def test_w1_same_mean(self):
        """W₁ = |σ_X - σ_Y| · √(2/π) when means are equal."""
        result = wasserstein_1_gaussian(0, 4, 0, 1)
        expected = abs(2.0 - 1.0) * math.sqrt(2.0 / math.pi)
        assert result == pytest.approx(expected, rel=1e-6)

    def test_w1_symmetry(self):
        """W₁ should be symmetric: W₁(p, q) = W₁(q, p)."""
        w1_forward = wasserstein_1_gaussian(0, 4, 2, 1)
        w1_backward = wasserstein_1_gaussian(2, 1, 0, 4)
        assert w1_forward == pytest.approx(w1_backward, rel=1e-4)


# =============================================================================
# Test 3: RDP Lower Bound
# =============================================================================

class TestRDPLowerBound:
    """Test the lower bound on R(D, P)."""

    def test_lower_bound_equals_classical_rd(self):
        """R(D, P) ≥ R(D) always — perception can only increase rate."""
        sigma_sq, D, P = 4.0, 1.0, 0.5
        lb = rdp_lower_bound(sigma_sq, D, P)
        rd = classical_R_D(sigma_sq, D)
        assert lb == pytest.approx(rd)

    def test_lower_bound_nonneg(self):
        """Lower bound should be non-negative."""
        for sigma_sq in [1.0, 4.0, 10.0]:
            for D in [0.1, 0.5, 1.0]:
                for P in [0.0, 0.1, 0.5, 1.0]:
                    lb = rdp_lower_bound(sigma_sq, D, P)
                    assert lb >= 0.0


# =============================================================================
# Test 4: RDP Upper Bound and Tightness
# =============================================================================

class TestRDPUpperBound:
    """Test the upper bound on R(D, P) and its tightness."""

    def test_upper_bound_not_below_lower(self):
        """Upper bound should always be ≥ lower bound."""
        sigma_sq, D = 4.0, 1.0
        for P in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]:
            lb = rdp_lower_bound(sigma_sq, D, P)
            ub, _ = rdp_upper_bound_scalar(sigma_sq, D, P)
            assert ub >= lb - 1e-10

    def test_perception_not_binding_when_p_large(self):
        """When P is large enough, R(D,P) = R(D)."""
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        # Threshold: σ - √(σ²-D) = 2 - √3 ≈ 0.268
        threshold = sigma - math.sqrt(sigma_sq - D)

        # P well above threshold → classical R(D)
        P_large = threshold * 10
        ub, tc = rdp_upper_bound_scalar(sigma_sq, D, P_large)
        rd = classical_R_D(sigma_sq, D)
        assert ub == pytest.approx(rd, rel=1e-10)
        assert tc["constraint"] == "not_binding"

    def test_perception_binding_increases_rate(self):
        """When P is below threshold, R(D,P) > R(D)."""
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        threshold = sigma - math.sqrt(sigma_sq - D)

        P_small = threshold * 0.1
        ub, tc = rdp_upper_bound_scalar(sigma_sq, D, P_small)
        rd = classical_R_D(sigma_sq, D)

        assert ub > rd
        assert tc["constraint"] == "binding"

    def test_rate_increases_as_p_decreases(self):
        """Tighter perception (smaller P) → higher rate."""
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        threshold = sigma - math.sqrt(sigma_sq - D)

        P_values = [threshold * 0.8, threshold * 0.5, threshold * 0.2, threshold * 0.05]
        rates = []
        for P in P_values:
            ub, _ = rdp_upper_bound_scalar(sigma_sq, D, P)
            rates.append(ub)

        # Rates should be increasing (tighter perception → more bits)
        for i in range(len(rates) - 1):
            assert rates[i] <= rates[i + 1] + 1e-10

    def test_test_channel_satisfies_constraints(self):
        """The achieving test channel should satisfy both constraints."""
        sigma_sq, D, P = 4.0, 1.0, 0.1
        ub, tc = rdp_upper_bound_scalar(sigma_sq, D, P)

        sigma = math.sqrt(sigma_sq)
        alpha = tc["alpha"]
        sigma_z_sq = tc["sigma_z_sq"]
        sigma_y_sq = tc["sigma_y_sq"]

        # Distortion: (1-α)²σ² + σ_Z² = D
        distortion = (1 - alpha) ** 2 * sigma_sq + sigma_z_sq
        assert distortion == pytest.approx(D, rel=1e-6)

        # Perception: W₂ = |σ - σ_Y| ≤ P
        w2 = abs(sigma - math.sqrt(sigma_y_sq))
        assert w2 <= P + 1e-6


# =============================================================================
# Test 5: Full RDP Bounds (Scalar Gaussian)
# =============================================================================

class TestRDPScalarGaussian:
    """Test the complete R(D, P) computation for scalar Gaussian."""

    def test_non_binding_case_is_tight(self):
        """When perception is not binding, R(D,P) = R(D) exactly."""
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        threshold = math.sqrt(sigma_sq + D) - sigma

        bounds = rdp_scalar_gaussian(sigma_sq, D, threshold * 5)
        assert bounds.is_tight
        assert bounds.perception_constraint_active is False
        assert bounds.lower_bound == pytest.approx(bounds.upper_bound)
        assert bounds.upper_bound == pytest.approx(classical_R_D(sigma_sq, D))

    def test_binding_case_is_tight(self):
        """The bounds should be tight (Gaussian optimality)."""
        sigma_sq, D, P = 4.0, 1.0, 0.05
        bounds = rdp_scalar_gaussian(sigma_sq, D, P)
        assert bounds.is_tight
        assert bounds.perception_constraint_active is True
        assert bounds.lower_bound == pytest.approx(bounds.upper_bound)

    def test_binding_rate_exceeds_classical(self):
        """R(D,P) > R(D) when perception is binding."""
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        threshold = sigma - math.sqrt(sigma_sq - D)

        bounds = rdp_scalar_gaussian(sigma_sq, D, threshold * 0.1)
        assert bounds.upper_bound > bounds.classical_RD

    def test_threshold_exact(self):
        """At P = threshold exactly, perception is just barely not binding."""
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        threshold = sigma - math.sqrt(sigma_sq - D)

        # At the threshold, classical R(D) should still be achievable
        bounds = rdp_scalar_gaussian(sigma_sq, D, threshold)
        assert bounds.upper_bound == pytest.approx(classical_R_D(sigma_sq, D), abs=1e-6)

    def test_zero_perception_highest_rate(self):
        """P → 0 should give the highest rate (perfect perceptual quality)."""
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        threshold = sigma - math.sqrt(sigma_sq - D)

        # Very small P
        bounds_small_p = rdp_scalar_gaussian(sigma_sq, D, 0.001)
        # Larger P
        bounds_larger_p = rdp_scalar_gaussian(sigma_sq, D, threshold * 0.5)

        assert bounds_small_p.upper_bound >= bounds_larger_p.upper_bound - 1e-10

    def test_invalid_inputs(self):
        """Should raise on invalid inputs."""
        with pytest.raises(ValueError):
            rdp_scalar_gaussian(0, 1, 0.5)
        with pytest.raises(ValueError):
            rdp_scalar_gaussian(1, 0, 0.5)
        with pytest.raises(ValueError):
            rdp_scalar_gaussian(1, 1, -0.5)


# =============================================================================
# Test 6: Multivariate Gaussian
# =============================================================================

class TestRDPMultivariate:
    """Test the multivariate Gaussian RDP extension."""

    def test_isotropic_2d_non_binding(self):
        """2D isotropic Gaussian, P large → classical R(D)."""
        cov = np.array([[4.0, 0], [0, 4.0]])
        D = 2.0  # Total distortion across both dimensions
        P = 10.0  # Large P → not binding

        bounds = rdp_multivariate_gaussian(cov, D, P)
        assert bounds.is_tight
        assert bounds.perception_constraint_active is False

        # Classical: each dim gets D/2=1, R = 2 × ½ log₂(4/1) = 2.0
        assert bounds.classical_RD == pytest.approx(2.0, rel=1e-6)

    def test_isotropic_2d_binding(self):
        """2D isotropic Gaussian, small P → perception binding."""
        cov = np.array([[4.0, 0], [0, 4.0]])
        D = 2.0
        P = 0.01  # Very tight perception

        bounds = rdp_multivariate_gaussian(cov, D, P)
        assert bounds.perception_constraint_active is True
        assert bounds.upper_bound > bounds.classical_RD

    def test_non_isotropic_3d(self):
        """3D non-isotropic Gaussian should decompose via eigenbasis."""
        cov = np.array([
            [10.0, 0, 0],
            [0, 5.0, 0],
            [0, 0, 1.0]
        ])
        D = 3.0
        P = 0.1

        bounds = rdp_multivariate_gaussian(cov, D, P)
        assert bounds.is_tight
        assert bounds.upper_bound >= bounds.classical_RD - 1e-10

    def test_correlated_2d(self):
        """2D correlated Gaussian — eigen-decomposition should handle it."""
        cov = np.array([
            [10.0, 3.0],
            [3.0, 5.0]
        ])
        D = 2.0
        P = 0.5

        bounds = rdp_multivariate_gaussian(cov, D, P)
        assert bounds.is_tight
        # Should work and produce finite rate
        assert math.isfinite(bounds.upper_bound)


# =============================================================================
# Test 7: Monte Carlo Numerical Verification
# =============================================================================

class TestNumericalVerification:
    """Numerically verify the theoretical results via simulation."""

    def test_classical_rd_verification(self):
        """Verify R(D) via Monte Carlo — test channel parameters."""
        np.random.seed(42)
        result = verify_classical_rd(sigma_sq=4.0, D=1.0, n_samples=500000)

        # Distortion should be close to D=1
        assert result["empirical_distortion"] == pytest.approx(1.0, rel=0.05)

        # Analytical I(X;Y) should equal R(D)
        assert result["analytical_I_XY"] == pytest.approx(result["analytical_R_D"], rel=1e-10)

    def test_rdp_verification_non_binding(self):
        """Verify RDP when perception is not binding."""
        np.random.seed(42)
        result = verify_rdp_bounds(sigma_sq=4.0, D=1.0, P=10.0, n_samples=200000)

        assert result["empirical"]["distortion_satisfied"]
        assert result["empirical"]["perception_satisfied"]
        assert result["empirical"]["rate"] == pytest.approx(
            result["bounds"]["upper"], rel=0.01
        )

    def test_rdp_verification_binding(self):
        """Verify RDP when perception is binding — constraints must hold."""
        np.random.seed(42)
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        threshold = sigma - math.sqrt(sigma_sq - D)
        P = threshold * 0.3  # Binding

        result = verify_rdp_bounds(sigma_sq, D, P, n_samples=200000)

        # Both constraints must be satisfied
        assert result["empirical"]["distortion_satisfied"]
        assert result["empirical"]["perception_satisfied"]

        # Rate should match theoretical prediction
        assert result["empirical"]["rate"] == pytest.approx(
            result["bounds"]["upper"], rel=0.01
        )


# =============================================================================
# Test 8: Rate Premium Analysis
# =============================================================================

class TestRatePremium:
    """Test the rate premium (perception tax) analysis."""

    def test_zero_premium_when_not_binding(self):
        """Rate premium = 0 when perception constraint is not binding."""
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        threshold = sigma - math.sqrt(sigma_sq - D)

        result = rate_premium(sigma_sq, D, threshold * 5)
        assert result["rate_premium_delta_R"] == pytest.approx(0.0, abs=1e-10)
        assert result["perception_active"] is False

    def test_positive_premium_when_binding(self):
        """Rate premium > 0 when perception constraint is binding."""
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        threshold = sigma - math.sqrt(sigma_sq - D)

        result = rate_premium(sigma_sq, D, threshold * 0.1)
        assert result["rate_premium_delta_R"] > 0
        assert result["perception_active"] is True

    def test_premium_increases_as_p_decreases(self):
        """Tighter perception → higher premium."""
        sigma_sq, D = 4.0, 1.0
        sigma = math.sqrt(sigma_sq)
        threshold = sigma - math.sqrt(sigma_sq - D)

        P_values = [threshold * 0.8, threshold * 0.5, threshold * 0.2]
        premiums = [rate_premium(sigma_sq, D, P)["rate_premium_delta_R"] for P in P_values]

        for i in range(len(premiums) - 1):
            assert premiums[i] <= premiums[i + 1] + 1e-10


# =============================================================================
# Test 9: Tradeoff Sweep
# =============================================================================

class TestTradeoffSweep:
    """Test the perception-distortion tradeoff curve sweep."""

    def test_sweep_provides_monotone_curve(self):
        """R(D,P) should be non-increasing in P (looser perception → lower rate)."""
        results = sweep_perception_tradeoff(sigma_sq=4.0, D=1.0, n_points=50)

        rates = [r["R_D_P"] for r in results]
        for i in range(len(rates) - 1):
            # As P increases, rate should decrease (or stay flat)
            assert rates[i] >= rates[i + 1] - 1e-10

    def test_sweep_covers_binding_and_non_binding(self):
        """Sweep should include both binding and non-binding regimes."""
        results = sweep_perception_tradeoff(sigma_sq=4.0, D=1.0, n_points=100)

        has_binding = any(r["perception_active"] for r in results)
        has_non_binding = any(not r["perception_active"] for r in results)

        assert has_binding
        assert has_non_binding

    def test_sweep_returns_correct_count(self):
        """Sweep should return the requested number of points."""
        n = 75
        results = sweep_perception_tradeoff(sigma_sq=1.0, D=0.5, n_points=n)
        assert len(results) == n