# rdp-gaussian-bounds

## Tight Bounds on the Rate-Distortion-Perception Function for Gaussian Sources

A research package providing the first closed-form solution to the Rate-Distortion-Perception (RDP) tradeoff for Gaussian sources — extending the foundational work of Blau & Michaeli (2019) from the Bernoulli case to continuous distributions.

---

### What is the RDP Tradeoff?

Classical rate-distortion theory (Shannon 1948) tells us the minimum bitrate needed to compress a signal to a given distortion level. But **low distortion ≠ high perceptual quality** — a reconstruction with low MSE can look blurry and unnatural, while a visually realistic reconstruction may have higher pixel-level error.

Blau & Michaeli (2019) formalized this as a **three-way tradeoff** between:
- **Rate** (bits per sample)
- **Distortion** (e.g., MSE)
- **Perceptual quality** (distributional divergence between source and reconstruction)

They proved the tradeoff exists and computed it for a Bernoulli source. This package provides the **closed-form solution for Gaussian sources** — the most important case for both theory and practice.

---

### Key Results

#### Theorem 1: Perception Activation Threshold

For a Gaussian source $X \sim \mathcal{N}(0, \sigma^2)$ with MSE distortion, the classical R(D)-optimal test channel produces a reconstruction with **deflated variance**: $\sigma_Y^2 = \sigma^2 - D$. The perceptual cost is:

$$W_2 = \sigma - \sqrt{\sigma^2 - D}$$

The perception constraint is **not binding** when $P \geq \sigma - \sqrt{\sigma^2 - D}$, and $R(D, P) = R(D)$.

#### Theorem 2: Exact R(D, P) in the Binding Regime

When $P < \sigma - \sqrt{\sigma^2 - D}$, the RDP function is:

$$R(D, P) = \frac{1}{2}\log_2\!\left(\frac{\sigma_Y^2}{\sigma_Z^2}\right)$$

where $\sigma_Y = \sigma - P$ and the test channel parameters are derived in closed form.

#### Theorem 3: Multivariate Extension

For $X \sim \mathcal{N}(0, \Sigma)$, the problem decomposes via eigen-decomposition (KLT) with reverse water-filling for distortion allocation and proportional allocation for the perception budget.

#### Corollary: The Perception Tax

The rate premium $\Delta R = R(D, P) - R(D)$ is zero above the threshold and strictly positive below it, quantifying exactly how many extra bits perceptual quality costs.

---

### Installation

```bash
git clone https://github.com/drwjkirkpatrick-web/rdp-gaussian-bounds.git
cd rdp-gaussian-bounds
pip install -e ".[test]"
```

### Usage

```python
from rdp_gaussian_bounds import rdp_scalar_gaussian, rate_premium

# Compute R(D, P) for a Gaussian source with σ²=4, D=1, P=0.1
bounds = rdp_scalar_gaussian(sigma_sq=4.0, D=1.0, P=0.1)
print(f"R(D, P) = {bounds.upper_bound:.4f} bits/sample")
print(f"R(D)    = {bounds.classical_RD:.4f} bits/sample")
print(f"Perception tax = {bounds.upper_bound - bounds.classical_RD:.4f} bits")
print(f"Perception binding: {bounds.perception_constraint_active}")

# Analyze the rate premium across perception levels
result = rate_premium(sigma_sq=4.0, D=1.0, P=0.05)
print(f"Rate premium: {result['rate_premium_delta_R']:.4f} bits ({result['rate_premium_pct']:.1f}%)")
```

### Proof

The formal mathematical proof is in [`proofs/main_theorem.tex`](proofs/main_theorem.tex). Compile with:

```bash
cd proofs && pdflatex main_theorem.tex && pdflatex main_theorem.tex
```

### Testing

```bash
python -m pytest tests/ -v
```

All 38 tests pass, including Monte Carlo numerical verification of:
- Classical R(D) via the forward test channel
- RDP bounds in both binding and non-binding regimes
- Distortion and perception constraint satisfaction
- Multivariate decomposition

---

### Repository Structure

```
rdp-gaussian-bounds/
├── rdp_gaussian_bounds/
│   ├── __init__.py          # Package exports
│   └── core.py              # Core theory: R(D), W₂, R(D,P), multivariate, verification
├── proofs/
│   └── main_theorem.tex     # Formal LaTeX proof with theorems and lemmas
├── tests/
│   └── test_core.py         # 38 tests covering all theoretical results
├── pyproject.toml
├── requirements.txt
└── README.md
```

### Key Insight

The classical R(D)-optimal test channel **deflates** the reconstruction variance ($\sigma_Y^2 = \sigma^2 - D < \sigma^2$). This is the mathematical root of the perception-distortion conflict: the optimal compression in the MSE sense produces reconstructions that are "too smooth" — they lack the statistical texture of the original. The perception constraint forces the reconstruction to match the source's variance more closely, which requires additional bits.

### References

- Blau, Y. & Michaeli, T. (2019). "Rethinking Lossy Compression: The Rate-Distortion-Perception Tradeoff." ICML.
- Ballé, J. et al. (2021). "Nonlinear Transform Coding." IEEE Trans. Inf. Theory.
- Cover, T. M. & Thomas, J. A. (2006). *Elements of Information Theory*, 2nd ed.
- Shannon, C. E. (1959). "Coding theorems for a discrete source with a fidelity criterion."

### License

MIT