"""Developmental first-order precision correction for separated Dirichlet mixtures.

No fitting or true parameters enter this module. The correction is the plug-in
first-order fixed-dimensional MLE bias of the linear target sum(alpha). Its
separated-component covariance approximation is unsuitable for general overlap
without a missing-information extension and independent coverage validation.
"""
from __future__ import annotations

import numpy as np
from scipy.special import polygamma


def dirichlet_precision_bias_constant(alpha):
    """Return B(alpha), grad B, and the per-observation inverse information.

    E[tau_hat-tau] = B(alpha)/n + O(n^-2), at fixed dimension. With
    J=diag(trigamma(alpha))-trigamma(tau)*11', B is the contraction
    1' J^-1 {psi2(tau)*(1'J^-1 1)-psi2(alpha)*diag(J^-1)}/2.
    No uniform growing-dimension remainder bound is asserted.
    """
    alpha = np.asarray(alpha, dtype=float)
    if alpha.ndim != 1 or len(alpha) < 2 or not np.all(np.isfinite(alpha)) or np.any(alpha <= 0):
        raise ValueError("Shapes must be a finite positive vector with p>=2")
    tau = float(alpha.sum())
    a1, a2, a3 = (polygamma(order, alpha) for order in (1, 2, 3))
    c, cprime, csecond = (float(polygamma(order, tau)) for order in (1, 2, 3))
    u = 1./a1
    up = -a2*u*u
    s = float(u.sum())
    d = 1.-c*s
    if not np.isfinite(d) or d <= 0:
        raise ValueError("Dirichlet information denominator is not positive")
    dp = -cprime*s-c*up
    h = c/d
    hp = cprime/d-c*dp/(d*d)
    variance_constant = s/d
    vp = up/d-s*dp/(d*d)
    r = float(np.sum(a2*u*u))
    q = float(np.sum(a2*u*u*u))
    rp = a3*u*u+2*a2*u*up
    qp = a3*u*u*u+3*a2*u*u*up
    numerator = cprime*variance_constant*s-r-h*q
    numerator_prime = (csecond*variance_constant*s
                       +cprime*(vp*s+variance_constant*up)-rp-hp*q-h*qp)
    bias_constant = numerator/(2*d)
    gradient = numerator_prime/(2*d)-numerator*dp/(2*d*d)
    if not np.isfinite(bias_constant) or not np.all(np.isfinite(gradient)):
        raise ValueError("Nonfinite precision bias contraction")
    return {"bias_constant": float(bias_constant), "gradient": gradient,
            "inverse_diagonal": u, "inverse_rank_one_coefficient": float(h),
            "variance_constant": float(variance_constant)}


def separated_precision_correction(pi, alpha, n):
    """Correct K=2 precision targets using fitted shapes and fitted masses N*pi.

    Delta covariance retains dependence on fitted mixing weights. Under exact
    separation, observed information is block diagonal in (eta,alpha1,alpha2),
    with eta=log(pi1/pi2), I_eta=N*pi1*pi2 and alpha blocks n_k*J_k.
    Conditional SEs omit mixing-weight uncertainty; ``delta_SE`` includes it.
    The caller must independently verify separation/approximation suitability.
    """
    pi, alpha = np.asarray(pi, dtype=float), np.asarray(alpha, dtype=float)
    if (pi.shape != (2,) or alpha.ndim != 2 or alpha.shape[0] != 2
            or not np.isfinite(n) or n <= 0 or not np.all(np.isfinite(pi))
            or np.any(pi <= 0) or not np.isclose(pi.sum(), 1., atol=1e-12, rtol=0)):
        raise ValueError("Require K=2 fitted weights/shapes and positive sample size")
    masses = n*pi
    constants, gradients, estimates, conditional_variances, mle_variances, eta_gradients = [], [], [], [], [], []
    for k in range(2):
        info = dirichlet_precision_bias_constant(alpha[k])
        B, mass = info["bias_constant"], masses[k]
        value = float(alpha[k].sum()-B/mass)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Corrected precision is nonpositive or nonfinite")
        gradient = 1.-info["gradient"]/mass
        u, h = info["inverse_diagonal"], info["inverse_rank_one_coefficient"]
        conditional_variance = float((u@(gradient*gradient)+h*(u@gradient)**2)/mass)
        # d[-B/(N*pi_k)]/d eta, retaining dependence on estimated pi.
        eta_gradient = (B/mass)*(1.-pi[0]) if k == 0 else -(B/mass)*pi[0]
        constants.append(B); gradients.append(gradient); estimates.append(value)
        conditional_variances.append(conditional_variance)
        mle_variances.append(info["variance_constant"]/mass)
        eta_gradients.append(eta_gradient)
    eta_gradients = np.asarray(eta_gradients)
    covariance = np.diag(conditional_variances)+np.outer(eta_gradients, eta_gradients)/(n*pi[0]*pi[1])
    if not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) <= 0):
        raise ValueError("Corrected delta covariance is invalid")
    return {"estimate": np.asarray(estimates), "original_estimate": alpha.sum(axis=1),
            "correction": np.asarray(constants)/masses, "fitted_masses": masses,
            "bias_constant": np.asarray(constants), "shape_gradients": np.asarray(gradients),
            "eta_gradients": eta_gradients, "delta_covariance": covariance,
            "delta_SE": np.sqrt(np.diag(covariance)),
            "conditional_SE": np.sqrt(conditional_variances),
            "ordinary_SE": np.sqrt(mle_variances),
            "covariance_scope": "Separated-component information; includes fitted-weight variability; no general-overlap validity claim"}
