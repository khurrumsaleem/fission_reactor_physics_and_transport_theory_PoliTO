"""Small multigroup diffusion/SPT toolkit used by the teaching notebooks.

The scattering convention is S0[arrival, departure].  Group numbers exposed to
notebook users are one-based; internal NumPy indices are zero-based.
"""

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Optional

import numpy as np


@dataclass
class MGModel:
    name: str
    edges: np.ndarray
    Tot: np.ndarray
    Capt: np.ndarray
    Fiss: np.ndarray
    Nubar: np.ndarray
    Chit: np.ndarray
    S0: np.ndarray
    Diffcoef: np.ndarray

    @property
    def nG(self):
        return len(self.edges) - 1

    def copy(self):
        values = {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in self.__dict__.items()
        }
        return MGModel(**values)


@dataclass
class EigenSolution:
    k: float
    phi: np.ndarray
    adjoint: np.ndarray
    direct_residual: float
    adjoint_residual: float


def model_from_mgc(material):
    """Copy the fields needed by the eigenvalue and perturbation problems."""
    return MGModel(
        name=material.UniName,
        edges=np.asarray(material.energygrid, dtype=float).copy(),
        Tot=np.asarray(material.Tot, dtype=float).copy(),
        Capt=np.asarray(material.Capt, dtype=float).copy(),
        Fiss=np.asarray(material.Fiss, dtype=float).copy(),
        Nubar=np.asarray(material.Nubar, dtype=float).copy(),
        Chit=np.asarray(material.Chit, dtype=float).copy(),
        S0=np.asarray(material.S0, dtype=float).copy(),
        Diffcoef=np.asarray(material.Diffcoef, dtype=float).copy(),
    )


def operators(model, b2):
    """Return loss A and production F for A phi = (1/k) F phi."""
    A = np.diag(model.Tot + model.Diffcoef * b2) - model.S0
    F = np.outer(model.Chit, model.Nubar * model.Fiss)
    return A, F


def _dominant_eigenpair(matrix):
    # in a real problem, np.linalg.eig is replaced by the power iteration method,
    # which includes the outer-inner iteration scheme discussed in the lecture
    # about the numerical solution of the S_N problem.
    # Here we use linalg.eig as the matrix is small and the eigenvalue problem is well-conditioned.

    values, vectors = np.linalg.eig(matrix)
    physical = np.isfinite(values) & (np.abs(values.imag) < 1.0e-8) & (values.real > 0.0)
    if not np.any(physical):
        raise RuntimeError("No positive real eigenvalue was found.")
    candidates = np.flatnonzero(physical)
    index = candidates[np.argmax(values.real[candidates])]
    vector = vectors[:, index].real
    return float(values[index].real), vector


def solve_direct_adjoint(model, b2):
    """Solve direct and adjoint k problems and pair the dominant physical mode."""
    A, F = operators(model, b2)
    # usually solving for the direct and adjoint fluxes is expensive (in a full-scale problem)
    k, phi = _dominant_eigenpair(np.linalg.solve(A, F))
    k_adj, adjoint = _dominant_eigenpair(np.linalg.solve(A.T, F.T))

    if not np.isclose(k, k_adj, rtol=2.0e-8, atol=1.0e-12):
        raise RuntimeError(f"Direct and adjoint eigenvalues differ: {k} vs {k_adj}.")
    # I normalise because I want the eigenvector to be positive, but the sign is arbitrary. Why? 
    # Because we are solving an eigenvalue problem, whose solution has one degree of freedom/arbitrary constant
    if phi.sum() < 0.0: 
        phi *= -1.0
    phi /= phi.sum()

    denominator = float(adjoint @ F @ phi)
    if denominator < 0.0:
        adjoint *= -1.0
        denominator *= -1.0
    if abs(denominator) < 1.0e-15:
        raise RuntimeError("Direct and adjoint modes have zero fission-weighted overlap.")
    # convenient normalisation for the sensitivity formula, the denominator is 1!
    # This avoids us evaluating the integral at the denominator a lot of times
    adjoint /= denominator  # adjoint.T F phi = 1 

    direct_residual = np.linalg.norm(F @ phi - k * A @ phi) / np.linalg.norm(F @ phi)
    adjoint_residual = np.linalg.norm(F.T @ adjoint - k * A.T @ adjoint) / np.linalg.norm(F.T @ adjoint)
    return EigenSolution(k, phi, adjoint, direct_residual, adjoint_residual)


def _group_index(group, n_groups, label="group"):
    if group is None:
        raise ValueError(f"{label} is required.")
    index = int(group) - 1
    if not 0 <= index < n_groups:
        raise ValueError(f"{label}={group} is outside 1..{n_groups}.")
    return index


def unit_relative_operator_change(model, b2, parameter, group=None, to_group=None):
    """Return dA/dln(P), dF/dln(P), and a human-readable case label.

    Sigma_f and Sigma_c are treated as physical reaction cross sections, so a
    change also updates Sigma_t.  Sigma_s changes its transfer element and the
    departure-group total cross section.  Sigma_t is offered separately as an
    independent operator coefficient.
    """
    A, F = operators(model, b2)
    dA = np.zeros_like(A)
    dF = np.zeros_like(F)
    key = parameter.strip().lower().replace("σ", "sigma_")
    aliases = {
        "diffcoef": "d", "diffusion": "d", "sigmaf": "sigma_f",
        "fiss": "sigma_f", "sigmac": "sigma_c", "capt": "sigma_c",
        "nu": "nubar", "sigmat": "sigma_t", "tot": "sigma_t",
        "chi": "chi", "chit": "chi", "s0": "sigma_s",
        "sigmas": "sigma_s", "buckling": "b2",
    }
    key = aliases.get(key, key)

    if key in {"b", "b2"}:
        if b2 <= 0.0:
            raise ValueError("Relative B or B2 sensitivities require B2 > 0.")
        factor = 2.0 if key == "b" else 1.0
        dA += np.diag(factor * model.Diffcoef * b2)
        label = r"$B$" if key == "b" else r"$B^2$"
        value = np.sqrt(b2) if key == "b" else b2
        return dA, dF, label, {"parameter": key, "value": value}

    g = _group_index(group, model.nG)
    if key == "d":
        value = model.Diffcoef[g]
        dA[g, g] += b2 * value
        label = rf"$D_{{{g + 1}}}$"
    elif key == "sigma_f":
        value = model.Fiss[g]
        dA[g, g] += value
        dF[:, g] += model.Chit * model.Nubar[g] * value
        label = rf"$\Sigma_{{f,{g + 1}}}$"
    elif key == "sigma_c":
        value = model.Capt[g]
        dA[g, g] += value
        label = rf"$\Sigma_{{c,{g + 1}}}$"
    elif key == "nubar":
        value = model.Nubar[g]
        dF[:, g] += model.Chit * model.Fiss[g] * value
        label = rf"$\nu_{{{g + 1}}}$"
    elif key == "chi":
        value = model.Chit[g]
        # chi is a probability density: perturb its unnormalised component and
        # renormalise, so d chi / d ln(chi_g) = chi_g (e_g - chi).
        dchi = -model.Chit * value
        dchi[g] += value
        dF += np.outer(dchi, model.Nubar * model.Fiss)
        label = rf"$\chi_{{{g + 1}}}$"
    elif key == "sigma_t":
        value = model.Tot[g]
        dA[g, g] += value
        label = rf"$\Sigma_{{t,{g + 1}}}$"
    elif key == "sigma_s":
        arrival = _group_index(to_group, model.nG, "to_group")
        value = model.S0[arrival, g]
        dA[g, g] += value
        dA[arrival, g] -= value
        label = rf"$\Sigma_{{s,{g + 1}\to {arrival + 1}}}$"
    else:
        allowed = "D, Sigma_f, Sigma_c, Nubar, Chi, Sigma_t, Sigma_s, B, B2"
        raise ValueError(f"Unknown parameter {parameter!r}. Allowed: {allowed}.")

    if value == 0.0:
        raise ValueError(f"{label} is zero; a logarithmic sensitivity is undefined.")
    return dA, dF, label, {"parameter": key, "group": g, "to_group": locals().get("arrival"), "value": value}


def apply_relative_perturbation(model, b2, metadata, fraction):
    """Apply an exact multiplicative perturbation matching the SPT derivative."""
    perturbed = model.copy()
    key = metadata["parameter"]
    if key == "b2":
        return perturbed, b2 * (1.0 + fraction)
    if key == "b":
        return perturbed, b2 * (1.0 + fraction)**2

    g = metadata["group"]
    if key == "d":
        perturbed.Diffcoef[g] *= 1.0 + fraction
    elif key == "sigma_f":
        delta = perturbed.Fiss[g] * fraction
        perturbed.Fiss[g] += delta
        perturbed.Tot[g] += delta
    elif key == "sigma_c":
        delta = perturbed.Capt[g] * fraction
        perturbed.Capt[g] += delta
        perturbed.Tot[g] += delta
    elif key == "nubar":
        perturbed.Nubar[g] *= 1.0 + fraction
    elif key == "chi":
        if fraction <= -1.0:
            raise ValueError("A relative Chi perturbation must be greater than -100%.")
        perturbed.Chit[g] *= 1.0 + fraction
        perturbed.Chit /= perturbed.Chit.sum()
    elif key == "sigma_t":
        perturbed.Tot[g] *= 1.0 + fraction
    elif key == "sigma_s":
        arrival = metadata["to_group"]
        delta = perturbed.S0[arrival, g] * fraction
        perturbed.S0[arrival, g] += delta
        perturbed.Tot[g] += delta
    return perturbed, b2


def _operator_difference_spt(model, b2, solution, metadata, fraction, A, F, denominator):
    """Use perturbed operators and the unperturbed modes; never solve a new mode."""
    perturbed, b2_perturbed = apply_relative_perturbation(model, b2, metadata, fraction)
    Ap, Fp = operators(perturbed, b2_perturbed)
    coefficient = float(solution.adjoint @ (
        (Fp - F) / fraction - solution.k * (Ap - A) / fraction
    ) @ solution.phi / denominator)
    return coefficient, Ap, Fp


def numerical_spt(model, b2, solution, parameter, fraction, group=None, to_group=None):
    """Estimate S_P from operator differences without a perturbed eigenvalue solve."""
    if fraction == 0.0:
        raise ValueError("fraction must be non-zero for numerical SPT.")
    A, F = operators(model, b2)
    _, _, _, metadata = unit_relative_operator_change(
        model, b2, parameter, group=group, to_group=to_group
    )
    denominator = float(solution.adjoint @ F @ solution.phi)
    coefficient, _, _ = _operator_difference_spt(
        model, b2, solution, metadata, fraction, A, F, denominator
    )
    return coefficient


def evaluate_case(model, b2, solution, parameter, fraction, group=None, to_group=None):
    """Compare analytical SPT, operator-difference SPT and direct k differences."""
    if fraction == 0.0:
        raise ValueError("fraction must be non-zero for the direct finite-difference comparison.")
    start = perf_counter()
    A, F = operators(model, b2)
    dA, dF, label, metadata = unit_relative_operator_change(
        model, b2, parameter, group=group, to_group=to_group
    )
    denominator = float(solution.adjoint @ F @ solution.phi)
    spt = float(solution.adjoint @ (dF - solution.k * dA) @ solution.phi / denominator)
    analytical_seconds = perf_counter() - start

    start = perf_counter()
    numerical, Ap, Fp = _operator_difference_spt(
        model, b2, solution, metadata, fraction, A, F, denominator
    )
    numerical_seconds = perf_counter() - start

    start = perf_counter()
    # Direct FD requires a new eigenvalue solve; numerical SPT above does not.
    k_perturbed, _ = _dominant_eigenpair(np.linalg.solve(Ap, Fp))
    fd_seconds = perf_counter() - start
    relative_dk = k_perturbed / solution.k - 1.0
    direct = relative_dk / fraction
    return {
        "parameter": label,
        "fraction": fraction,
        "S_analytical": spt,
        "S_numerical": numerical,
        "S_FD": direct,
        "numerical_error": abs(numerical - spt),
        "FD_error": abs(direct - spt),
        "analytical_seconds": analytical_seconds,
        "numerical_seconds": numerical_seconds,
        "FD_eigensolve_seconds": fd_seconds,
        "FD_eigensolves": 1,
        "dk_over_k_SPT": spt * fraction,
        "dk_over_k_direct": relative_dk,
        "k_perturbed": k_perturbed,
    }


def groupwise_sensitivities(model, b2, solution, parameter):
    """Return S_Pg=(P_g/k) dk/dP_g for every group of a vector parameter."""
    key = parameter.strip().lower().replace("σ", "sigma_")
    aliases = {
        "diffcoef": "d", "diffusion": "d", "sigmaf": "sigma_f",
        "fiss": "sigma_f", "sigmac": "sigma_c", "capt": "sigma_c",
        "nu": "nubar", "sigmat": "sigma_t", "tot": "sigma_t",
        "chi": "chi", "chit": "chi",
    }
    key = aliases.get(key, key)
    _, F = operators(model, b2)
    phi = solution.phi
    adjoint = solution.adjoint
    denominator = float(adjoint @ F @ phi)
    importance = adjoint * phi

    if key == "d":
        values = -solution.k * b2 * model.Diffcoef * importance / denominator
    elif key == "sigma_f":
        production = (adjoint @ model.Chit) * model.Nubar * phi
        values = model.Fiss * (production - solution.k * importance) / denominator
    elif key == "sigma_c":
        values = -solution.k * model.Capt * importance / denominator
    elif key == "nubar":
        values = (
            model.Nubar * (adjoint @ model.Chit) * model.Fiss * phi / denominator
        )
    elif key == "chi":
        fission_source = float((model.Nubar * model.Fiss) @ phi)
        values = model.Chit * (adjoint - adjoint @ model.Chit) * fission_source / denominator
    elif key == "sigma_t":
        values = -solution.k * model.Tot * importance / denominator
    else:
        allowed = "D, Sigma_f, Sigma_c, Nubar, Chi, Sigma_t"
        raise ValueError(f"{parameter!r} is not a group-vector parameter. Allowed: {allowed}.")
    return np.asarray(values, dtype=float)


def expand_and_evaluate(model, b2, solution, specifications):
    """Expand intuitive group lists into one independently perturbed case per row."""
    rows = []
    for spec in specifications:
        parameter = spec["parameter"]
        fraction = float(spec.get("fraction", 0.01))
        if parameter.strip().lower() in {"b", "b2", "buckling"}:
            rows.append(evaluate_case(model, b2, solution, parameter, fraction))
            continue
        groups = spec.get("groups", [spec.get("group")])
        if groups == [None]:
            raise ValueError(f"Specify 'group' or 'groups' for {parameter}.")
        for group in groups:
            # A relative perturbation is undefined for an empty chi component.
            # Skip it in a batch request; the interactive evaluator explains it.
            if parameter.strip().lower() in {"chi", "chit"} and model.Chit[int(group) - 1] == 0.0:
                continue
            rows.append(evaluate_case(
                model, b2, solution, parameter, fraction,
                group=group, to_group=spec.get("to_group"),
            ))
    return rows
