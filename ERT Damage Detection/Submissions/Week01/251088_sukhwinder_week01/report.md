# Week 1 report: least squares on a two-layer composite bar

**ID:** 251088_Sukhwinder · **Data:** `Assignments/Week01/data/251088_Sukhwinder.npz`

My setup: N = 25 probes between x = 0.47 cm and 9.06 cm, interface d = 6.29 cm, L = 10 cm, I = 1 mA, A = 10⁻⁴ m², so **J = I/A = 10 A/m²**. `noise_std` = 5 mV.
15 probes are in layer 1 (x < d) and 10 are in layer 2.

All numbers below come from `run_week01.py`, which uses the functions in `week01.py` and writes `figures/` and `answers.json`. Run it with `py run_week01.py`.

---

## Part A: Physics

**A1. Why is J the same in both layers?**
In steady state no charge piles up anywhere, so ∇·**J** = 0. The sides are insulated, so **J** only has an x-component and ∇·**J** = dJₓ/dx = 0, which means Jₓ is constant along the whole bar, including across the interface.
Physically, the same current I that enters layer 1 has to leave through layer 2, through the same area A, so J = I/A in both layers.

**A2. What is continuous at x = d?**

- **J** (the normal component) is **continuous**, from A1.
- **φ** is **continuous**: a jump in potential would need an infinite field at the interface.
- **E** **jumps**: by Ohm's law E = J/σ, and J is the same on both sides, so

  $$\frac{E_2}{E_1} = \frac{J/\sigma_2}{J/\sigma_1} = \frac{\sigma_1}{\sigma_2}$$

  The jump in E comes from a thin layer of surface charge at the interface.
  In my data (offset fit), E₂/E₁ = 29.82 / 6.93 = **4.31** = σ₁/σ₂. So the voltage falls about 4.3× more steeply per cm in layer 2 than in layer 1.

---

## Part C: Fit and explain

### C1. Two-parameter fit (no offset)

|              | value                      |
| ------------ | -------------------------- |
| σ₁           | **1.2803 S/m**             |
| σ₂           | **0.3926 S/m**             |
| residual RMS | 32.6 mV (6.52 × noise_std) |

![C1 residuals](figures/C1_residuals_2param.png)

### C2. Is it random noise?

**No, there is a clear pattern.** If the residuals were noise, they would scatter within about ±5 mV (the green band), change sign often, and show no trend. Instead:

- The RMS is **32.6 mV, 6.52× noise_std**. Pure noise would give about 5 mV.
- The residuals follow a smooth **wave**: about **−15 to −18 mV** at x = 0.5–0.8 cm, rising through 0 near x ≈ 2.3 cm, up to a peak of about **+33 mV** at x ≈ 5.2 cm (just before the interface at 6.29 cm), back through 0 near x ≈ 7.3–7.6 cm, then falling steadily to **−70 to −81 mV** at the grounded end (x = 8.8–9.1 cm).
- They change sign only **2 times in 24 gaps**. Independent noise would change sign about 12 times.
- The worst misfit is at the end nearest ground, where the model _forces_ φ(L) = 0. The data there sit about 80 mV **below** the model.

So the model is missing something. The large negative residuals near x = L suggest that the measured voltages have a constant shift that the model doesn't allow for. The fit tries to absorb that shift by tilting both lines, which pulls σ₁ down and σ₂ up. That tilting is what creates the wave shape.

### C3. Three-parameter fit (with offset v₀)

|              | value                          |
| ------------ | ------------------------------ |
| σ₁           | **1.4437 S/m**                 |
| σ₂           | **0.3353 S/m**                 |
| v₀           | **−126.0 mV**                  |
| residual RMS | **3.58 mV (0.72 × noise_std)** |

![C3 residuals](figures/C3_residuals_3param.png)

With v₀ the residuals look like noise. The RMS is 3.58 mV; adjusted for the 3 fitted parameters, √(SSR/(N−3)) is 3.82 mV, about 0.76 × noise_std. That is a little below 5 mV, but with only 22 degrees of freedom the estimate has roughly ±15% scatter, so this is about 1.5 standard errors low, which is plausible and not a sign of overfitting. The sign changes **10 times in 24 gaps**, close to the ~12 expected for random noise, and there is no trend across the bar or at the interface. **22 of 25 points (88%)** are inside ±5 mV, a bit more than the 68% expected for Gaussian noise, consistent with the slightly low RMS. The largest residuals are +10.3 mV at x = 2.4 cm and +6.6 mV at x = 5.2 cm, about 2σ and 1.3σ.

The fitted v₀ = −126 mV is consistent with the C1 residual of about −80 mV at the ground end: the data go below 0 V as x approaches L, instead of reaching 0 V.
A constant offset like this could come from a contact potential at the electrodes, or from the voltmeter's reference not being exactly at the grounded end.

**I trust the 3-parameter model.** Its residuals match the known noise level and show no structure, while the 2-parameter model's residuals are 6.5× too large and systematic.
Leaving out v₀ doesn't only make the fit worse. It **biases** both conductivities: σ₁ is under-estimated by 11% (1.280 vs 1.444) and σ₂ is over-estimated by 17% (0.393 vs 0.335).

![data and both fits](figures/data_and_fits.png)

### C4. scikit-learn `LinearRegression()`

On `design_matrix(..., offset=False)` with default settings, scikit-learn gives σ₁ = 1.44370 S/m and σ₂ = 0.33529 S/m with intercept −0.12604 V. **This agrees with my offset (3-parameter) fit**, to about 13 significant figures, not with the 2-parameter fit.

The setting responsible is **`fit_intercept=True`**, which is the default. scikit-learn adds its own constant column, so even with only two columns in my matrix it fits ρ₁, ρ₂ _and_ an intercept, and that intercept is exactly v₀.
With `LinearRegression(fit_intercept=False)` it gives 1.28031 and 0.39262, the same as my 2-parameter fit.

### Fields (offset fit)

E₁ = J/σ₁ = **6.93 V/m**, E₂ = J/σ₂ = **29.82 V/m**.

---

## Part D: Predict, then check

**Prediction** (committed first in `predictions.md`): doubling the noise **doubles** the spread of σ̂₁, a factor of 2. The least-squares estimate is linear in the data, and 1/ρ is close to linear for small errors.

**Check.** I used my offset fit (σ₁ = 1.4437, σ₂ = 0.3353, v₀ = −0.1260) as the truth. I made 500 fake datasets at my 25 probe positions with Gaussian noise, fitted each with `offset=True`, and took the standard deviation of the 500 σ̂₁ values (random seed 251088).

| noise                 | std(σ̂₁)         | mean σ̂₁ |
| --------------------- | --------------- | ------- |
| noise_std = 5 mV      | **0.01370 S/m** | 1.4441  |
| 2 × noise_std = 10 mV | **0.02740 S/m** | 1.4454  |
| **ratio**             | **2.00**        |         |

**What I learned.** The ratio is 2.001, matching my prediction of 2. This is partly luck: the standard deviation of 500 samples has roughly 1/√(2·499) ≈ 3% relative error, so the ratio of two of them is uncertain by about 4.5%, and a result anywhere from 1.9 to 2.1 would have been consistent with exactly 2.
I also guessed that nonlinearity might push the ratio slightly _above_ 2. I can't see that effect: with σ₁ uncertain by only about 1%, 1/ρ is essentially linear.
As a cross-check, linear error propagation, std(σ̂₁) ≈ σ₁² · noise_std · √[(AᵀA)⁻¹]₁₁, predicts 0.01361 S/m at 1× noise, within 1% of the simulation.
The mean of σ̂₁ stays at the truth at both noise levels (within 0.1%), so more noise makes the estimate less precise but not biased.

---

## Part E: AI use


I used Claude (Anthropic's AI assistant) as a coding and writing aid during this assignment. Since I was not very familiar with some of the concepts and implementation details at the start, I used AI to help me understand the tasks and develop an initial solution. It helped generate initial versions of the four functions in week01.py, adapt run_week01.py to my dataset, and draft parts of the report and predictions.md. I studied the generated code and explanations, learned from them, ran the experiments myself, and reviewed the outputs to ensure that the plots, results, and discussion were correct.