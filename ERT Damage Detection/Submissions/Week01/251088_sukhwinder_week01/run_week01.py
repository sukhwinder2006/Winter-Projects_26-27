"""Week 1: runs every fit, plot and simulation for report.md and answers.json.

Run:  py run_week01.py
Outputs: figures/*.png and answers.json in this folder, numbers printed to the terminal.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

from week01 import design_matrix, fit_bar

HERE = Path(__file__).resolve().parent
NAME = "251088_Sukhwinder.npz"
# Looks for the data in the repo (Assignments/Week01/data/) first, then in a local data/ folder.
_candidates = [HERE.parents[2] / "Assignments" / "Week01" / "data" / NAME if len(HERE.parents) > 2 else None,
               HERE / "data" / NAME, HERE / NAME]
DATA = next(p for p in _candidates if p is not None and p.exists())
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

D = np.load(DATA)
x, v = D["x"], D["v"]
d, L = float(D["d"]), float(D["L"])
area, current = float(D["area"]), float(D["current"])
noise_std = float(D["noise_std"])
J = current / area


def predict(x, fit):
    """Model voltages for a fit dict from fit_bar."""
    A = design_matrix(x, d, L, J, offset=True)
    return A @ np.array([1 / fit["sigma1"], 1 / fit["sigma2"], fit["v0"]])


def rms(r):
    return float(np.sqrt(np.mean(r ** 2)))


def residual_plot(res, title, fname):
    order = np.argsort(x)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axhline(0, color="grey", lw=0.8)
    ax.axhspan(-noise_std * 1e3, noise_std * 1e3, color="tab:green", alpha=0.12,
               label=f"±noise_std = ±{noise_std * 1e3:.1f} mV")
    ax.plot(x[order] * 100, res[order] * 1e3, "o-", ms=5, lw=0.8)
    ax.axvline(d * 100, color="tab:red", ls="--", label=f"interface x = d = {d * 100:.2f} cm")
    ax.set_xlabel("probe position x [cm]")
    ax.set_ylabel("residual $v_i - \\hat v_i$ [mV]")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


print(f"N = {len(x)} probes, x in [{x.min():.4f}, {x.max():.4f}] m, d = {d}, L = {L}")
print(f"I = {current} A, A = {area} m^2, J = {J} A/m^2, noise_std = {noise_std} V")

# ---- C1: two-parameter fit (no offset) ----
fit2 = fit_bar(x, v, d, L, current, area, offset=False)
res2 = v - predict(x, fit2)
residual_plot(res2, "C1: residuals, 2-parameter fit (no offset)", "C1_residuals_2param.png")
in1, in2 = x < d, x >= d
print("\nC1 (offset=False):", fit2)
print(f"  residual RMS = {rms(res2) * 1e3:.3f} mV  ({rms(res2) / noise_std:.2f} x noise_std)")
print(f"  mean residual layer 1 = {res2[in1].mean() * 1e3:+.3f} mV (n={in1.sum()}), "
      f"layer 2 = {res2[in2].mean() * 1e3:+.3f} mV (n={in2.sum()})")
o = np.argsort(x)
print("  residuals by x [cm: mV]:",
      ", ".join(f"{xi * 100:.1f}:{ri * 1e3:+.1f}" for xi, ri in zip(x[o], res2[o])))
signs = np.sign(res2[o])
print(f"  sign changes along x: {int(np.sum(signs[1:] != signs[:-1]))} of {len(x) - 1}")
print(f"  residual at smallest x = {res2[o][0] * 1e3:+.2f} mV, at largest x = {res2[o][-1] * 1e3:+.2f} mV")

# ---- C3: three-parameter fit (with offset) ----
fit3 = fit_bar(x, v, d, L, current, area, offset=True)
res3 = v - predict(x, fit3)
residual_plot(res3, "C3: residuals, 3-parameter fit (with offset $v_0$)", "C3_residuals_3param.png")