"""Generate the four Python notebooks in this exercise directory."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


HERE = Path(__file__).parent


def md(text):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(dedent(text).strip())


def write(name, cells):
    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python (Pyodide)", "language": "python", "name": "python"},
            "language_info": {"name": "python", "version": "3.11"},
        },
    )
    nbf.write(notebook, HERE / name)


IMPORTS = r"""
from pathlib import Path
import importlib

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from MGC import MGC
import spt

# Reload the local support module so re-running the notebook after an edit does
# not retain an older module object in an already-running Jupyter kernel.
importlib.reload(spt)
from spt import (
    model_from_mgc, solve_direct_adjoint, expand_and_evaluate, evaluate_case,
    groupwise_sensitivities,
)

plt.rcParams.update({"figure.figsize": (8.5, 4.8), "font.size": 11})
pd.options.display.float_format = "{:,.6e}".format
"""


ENERGY_GRIDS = r"""
# Energy boundaries [MeV], ordered from high to low energy.
e120_asc = np.r_[
    1.0e-11,
    np.geomspace(5.0e-7, 1.0e-5, 6),
    np.geomspace(1.0e-5, 1.0e1, 114)[1:],
    2.0e1,
]
E_LFR = e120_asc[::-1]

E_LWR = np.array([
    1.00000e-11, 5.00000e-09, 1.00000e-08, 1.50000e-08, 2.00000e-08,
    2.50000e-08, 3.00000e-08, 3.50000e-08, 4.20000e-08, 5.00000e-08,
    5.80000e-08, 6.70000e-08, 8.00000e-08, 1.00000e-07, 1.40000e-07,
    1.80000e-07, 2.20000e-07, 2.50000e-07, 2.80000e-07, 3.00000e-07,
    3.20000e-07, 3.50000e-07, 4.00000e-07, 5.00000e-07, 6.25000e-07,
    7.80000e-07, 8.50000e-07, 9.10000e-07, 9.50000e-07, 9.72000e-07,
    9.96000e-07, 1.02000e-06, 1.04500e-06, 1.07100e-06, 1.09700e-06,
    1.12300e-06, 1.15000e-06, 1.30000e-06, 1.50000e-06, 1.85500e-06,
    2.10000e-06, 2.60000e-06, 3.30000e-06, 4.00000e-06, 9.87700e-06,
    1.59680e-05, 2.77000e-05, 4.80520e-05, 7.55014e-05, 1.48728e-04,
    3.67262e-04, 9.06898e-04, 1.42510e-03, 2.23945e-03, 3.51910e-03,
    5.53000e-03, 9.11800e-03, 1.50300e-02, 2.47800e-02, 4.08500e-02,
    6.74300e-02, 1.11000e-01, 1.83000e-01, 3.02500e-01, 5.00000e-01,
    8.21000e-01, 1.35300e+00, 2.23100e+00, 3.67900e+00, 6.06550e+00,
    2.00000e+01,
])[::-1]

assert len(E_LWR) == 71 and len(E_LFR) == 121
"""


THEORY = r"""
## Standard Perturbation Theory

For the multigroup diffusion problem in buckling form,

$$
A\phi=\frac{1}{k}F\phi,\qquad
A=\operatorname{diag}(\Sigma_t+DB^2)-S,qquad
F=\chi(\nu\Sigma_f)^T,
$$

where `S0[arrival, departure]`.  The adjoint mode solves
$A^T\phi^\dagger=k^{-1}F^T\phi^\dagger$.  To first order,

$$
\frac{\delta k}{k}=
\frac{{\phi^\dagger}^T(\delta F-k\,\delta A)\phi}
     {{\phi^\dagger}^TF\phi}.
$$

For a parameter $P$, the relative sensitivity coefficient is

$$S_P=\frac{P}{k}\frac{\partial k}{\partial P}
=\frac{\partial k/k}{\partial P/P}.$$

The tables below compare this first-order coefficient with a direct finite
difference obtained by solving the perturbed eigenvalue problem again.  A
smaller perturbation makes the direct coefficient converge to SPT.
"""


TABLE_AND_PLOT = r"""
rows = expand_and_evaluate(model, B2, solution, PERTURBATIONS)
results = pd.DataFrame(rows).set_index("parameter")
display(results[[
    "fraction", "S_SPT", "S_direct", "relative_difference_percent",
    "dk_over_k_SPT", "dk_over_k_direct", "k_perturbed",
]])

x = np.arange(len(results))
width = 0.38
fig, ax = plt.subplots(figsize=(max(8.5, 0.75 * len(results)), 4.8))
ax.bar(x - width/2, results["S_SPT"], width, label="SPT")
ax.bar(x + width/2, results["S_direct"], width, label="direct finite difference")
ax.axhline(0.0, color="black", lw=0.8)
ax.set_xticks(x, results.index, rotation=35, ha="right")
ax.set_ylabel(r"relative sensitivity $S_P$")
ax.grid(axis="y", alpha=0.25)
ax.legend()
plt.tight_layout()
plt.show()
"""


SINGLE_PERTURBATION_CONFIGURATION = r"""
# Edit these values, then run the following cell once.
SINGLE_PARAMETER = "Sigma_f"  # D, Sigma_f, Sigma_c, Nubar, Chi, Sigma_t, Sigma_s, B, B2
SINGLE_GROUP = 1               # departure group; unused for B and B2
SINGLE_TO_GROUP = 2            # arrival group; used only for Sigma_s
SINGLE_CHANGE_PERCENT = 1.0
"""


SINGLE_PERTURBATION_RENDER = r"""
def render_single_perturbation(parameter, group, to_group, fraction_percent):
    try:
        row = evaluate_case(
            model, B2, solution, parameter, fraction_percent / 100.0,
            group=group, to_group=to_group,
        )
        display(pd.DataFrame([row]).set_index("parameter"))
    except (ValueError, RuntimeError) as error:
        print(error)

render_single_perturbation(
    SINGLE_PARAMETER, SINGLE_GROUP, SINGLE_TO_GROUP, SINGLE_CHANGE_PERCENT
)
"""


GROUPWISE_SENSITIVITY_PLOT = r"""
def plot_groupwise_sensitivity(parameter):
    sensitivities = groupwise_sensitivities(model, B2, solution, parameter)
    group_edges = np.arange(1, model.nG + 2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    # One value belongs to each multigroup interval: use step representations
    # rather than connecting values evaluated at group centres.
    axes[0].stairs(sensitivities, group_edges, lw=1.8)
    axes[0].set(xlabel="energy-group index (1 = highest energy)",
                ylabel=rf"$S^k_{{{parameter},g}}$",
                title=f"Sensitivity vector versus group — {model.nG}G")

    axes[1].stairs(sensitivities[::-1], model.edges[::-1], lw=1.8, color="C1")
    axes[1].set(xscale="log", xlabel="energy [MeV]",
                ylabel=rf"$S^k_{{{parameter},g}}$",
                title="The same vector on the energy grid")
    for ax in axes:
        ax.axhline(0.0, color="black", lw=0.8)
        ax.grid(which="both", alpha=0.22)
    plt.show()

    strongest = np.argsort(np.abs(sensitivities))[::-1][:min(10, model.nG)]
    summary = pd.DataFrame({
        "group": strongest + 1,
        "E high [MeV]": model.edges[strongest],
        "E low [MeV]": model.edges[strongest + 1],
        "sensitivity": sensitivities[strongest],
    }).set_index("group")
    print(f"Sum over groups (uniform relative change of {parameter}): {sensitivities.sum():+.6e}")
    display(summary)

plot_groupwise_sensitivity(GROUPWISE_PARAMETER)
"""


GROUPWISE_SENSITIVITY_CONFIGURATION = r"""
# Choose D, Sigma_f, Sigma_c, Nubar, Chi, or Sigma_t, then run the next cell.
GROUPWISE_PARAMETER = "D"
"""


write("CR_calibration_1G.ipynb", [
    code(r"""
    import numpy as np
    import matplotlib.pyplot as plt
    try:
        import ipywidgets as widgets
    except ModuleNotFoundError:
        import piplite
        await piplite.install('ipywidgets==8.1.7')
        import ipywidgets as widgets
    from IPython.display import display
    from scipy.special import j0, j1, jn_zeros

    plt.rcParams.update({"figure.figsize": (8, 4.5), "font.size": 11})

    H, R = 300.0, 100.0                    # cylinder dimensions [cm]
    D, Sigma_a, nuSigma_f = 0.8, 0.45, 0.52
    j01 = float(jn_zeros(0, 1)[0])
    B2 = (np.pi/H)**2 + (j01/R)**2
    L2 = D/Sigma_a
    k_initial = (nuSigma_f/Sigma_a)/(1.0 + L2*B2)
    nuSigma_f /= k_initial                  # make the reference system critical
    k_reference = (nuSigma_f/Sigma_a)/(1.0 + L2*B2)

    r_sample = np.linspace(0.0, R, 10_001)
    z_sample = np.linspace(0.0, H, 10_001)
    phi_r = j0(j01*r_sample/R)
    phi_z = np.sin(np.pi*z_sample/H)
    radial_norm = np.trapezoid(2*np.pi*r_sample*phi_r**2, r_sample)
    axial_norm = np.trapezoid(phi_z**2, z_sample)
    normalization = nuSigma_f * radial_norm * axial_norm / k_reference

    print(f"B² = {B2:.6e} cm⁻²; k before calibration = {k_initial:.6f}")
    print(f"calibrated reference k = {k_reference:.12f}")
    """),
    md(r"""
    # Calibration formula

    Thanks to the first order perturbation theory, the reactivity insertion
    (negative/positive) due to the control rod (insertion/withdrawal) for a
    bare, cylindrical reactor can be expressed as

    $$
    \rho = -\frac{\displaystyle \int \Phi(\vec{r})^+
    \delta\hat{L}\Phi(\vec{r})\,d\vec{r}}
    {\frac{1}{k}\displaystyle \int \Phi(\vec{r})^+
    \hat{F}\Phi(\vec{r})\,d\vec{r}}.
    $$
    """),
    code(r"""
    def calibration_curve(cr_radius=10.0, insertion=210.0, delta_D=0.0, delta_Sigma_a=0.005):
        r_cr = np.linspace(0.0, cr_radius, 2_001)
        z = np.linspace(0.0, H, 1_001)
        radial_phi2 = np.trapezoid(r_cr*j0(j01*r_cr/R)**2, r_cr)
        radial_grad2 = np.trapezoid(r_cr*j1(j01*r_cr/R)**2, r_cr)

        c_abs = 2*np.pi*delta_Sigma_a*radial_phi2/normalization
        rho_abs = c_abs/2 * (z - H/(2*np.pi)*np.sin(2*np.pi*z/H))
        c_dz = 2*np.pi*delta_D*(np.pi/H)**2*radial_phi2/normalization
        rho_dz = c_dz/2 * (z + H/(2*np.pi)*np.sin(2*np.pi*z/H))
        c_dr = 2*np.pi*delta_D*(j01/R)**2*radial_grad2/normalization
        rho_dr = c_dr/2 * (z - H/(2*np.pi)*np.sin(2*np.pi*z/H))
        rho = -(rho_abs + rho_dz + rho_dr)

        rho_at_insertion = np.interp(insertion, z, rho)
        full_worth = rho[-1]
        normalized = rho/full_worth if full_worth != 0.0 else np.zeros_like(rho)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
        axes[0].plot(z, normalized, lw=2)
        axes[0].axvline(H/2, color="black", ls="--", lw=1)
        axes[0].axvline(insertion, color="C3", ls=":", lw=1.5)
        axes[0].set(xlabel="insertion z [cm]", ylabel=r"$\rho(z)/\rho(H)$",
                    xlim=(0, H), ylim=(0, 1.02), title="Normalized calibration curve")
        axes[1].plot(z, 1e5*rho, lw=2)
        axes[1].axvline(insertion, color="C3", ls=":", lw=1.5)
        axes[1].set(xlabel="insertion z [cm]", ylabel=r"$\rho(z)$ [pcm]",
                    xlim=(0, H), title=f"ρ({insertion:.0f} cm) = {1e5*rho_at_insertion:.2f} pcm")
        for ax in axes:
            ax.grid(alpha=0.25)
        plt.show()

    controls = {
        "cr_radius": widgets.FloatSlider(value=10, min=0.5, max=20, step=0.5, description="CR radius [cm]"),
        "insertion": widgets.FloatSlider(value=210, min=0, max=300, step=10, description="insertion [cm]"),
        "delta_D": widgets.FloatSlider(value=0, min=-0.01, max=0.01, step=0.001, readout_format=".3f", description="ΔD [cm]"),
        "delta_Sigma_a": widgets.FloatSlider(value=0.005, min=-0.01, max=0.01, step=0.001, readout_format=".3f", description="ΔΣa [cm⁻¹]"),
    }
    ui = widgets.VBox([controls[name] for name in controls])
    output = widgets.interactive_output(calibration_curve, controls)
    display(ui, output)
    """),
])


write("sensitivity_analysis.ipynb", [
    md(r"""
    $$
    \hat{A}=\begin{bmatrix}a&b\\c&d\end{bmatrix}
    $$

    $$
    \operatorname{tr}(\hat{A})=a+d
    $$

    $$
    \det(\hat{A})=ad-bc
    $$

    $$
    \lambda_{1,2}=\frac{1}{2}\operatorname{tr}(\hat{A})
    \pm\frac{1}{2}\sqrt{\operatorname{tr}^2(\hat{A})-4\det(\hat{A})}
    $$
    """),
    code(r"""
    import numpy as np
    import matplotlib.pyplot as plt
    try:
        import ipywidgets as widgets
    except ModuleNotFoundError:
        import piplite
        await piplite.install('ipywidgets==8.1.7')
        import ipywidgets as widgets
    from IPython.display import display

    def paired_modes(A):
        values, direct = np.linalg.eig(A)
        order = np.argsort(values.real)
        values, direct = values[order].real, direct[:, order].real
        adj_values, adjoint = np.linalg.eig(A.T)
        paired = []
        for value in values:
            candidates = [j for j in range(len(adj_values)) if j not in paired]
            paired.append(min(candidates, key=lambda j: abs(adj_values[j]-value)))
        return values, direct, adjoint[:, paired].real

    def analyze(a=60.0, b=1.0, c=106_959_589.0, d=30.0,
                delta_a=1.0, delta_b=0.0, delta_c=-73.0, delta_d=0.0):
        A = np.array([[a, b], [c, d]], dtype=float)
        percent = np.array([[delta_a, delta_b], [delta_c, delta_d]], dtype=float)
        dA = A * percent/100.0
        Ap = A + dA
        values, direct, adjoint = paired_modes(A)
        perturbed_values = np.sort(np.linalg.eigvals(Ap).real)

        shifts = np.empty(2)
        contributions = np.empty((2, 4))
        for mode in range(2):
            denominator = adjoint[:, mode] @ direct[:, mode]
            shifts[mode] = adjoint[:, mode] @ dA @ direct[:, mode] / denominator
            for flat_index, (row, column) in enumerate([(0,0), (0,1), (1,0), (1,1)]):
                elementary = np.zeros((2,2))
                elementary[row, column] = dA[row, column]
                contributions[mode, flat_index] = (
                    adjoint[:, mode] @ elementary @ direct[:, mode] / denominator
                )

        print("A =\n", A)
        print("δA =\n", dA)
        print("reference λ:          ", values)
        print("direct perturbed λ:   ", perturbed_values)
        print("first-order λ + δλ:   ", values + shifts)

        labels = ["a", "b", "c", "d"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for mode, ax in enumerate(axes):
            relative = np.divide(contributions[mode], values[mode],
                                 out=np.zeros(4), where=values[mode] != 0)
            ax.bar(labels, relative)
            ax.axhline(0, color="black", lw=0.8)
            ax.set(title=rf"$\lambda_{mode+1}$", xlabel="matrix entry",
                   ylabel=r"contribution $\delta\lambda/\lambda$")
            ax.grid(axis="y", alpha=0.25)
        plt.show()

    controls = {
        "a": widgets.FloatText(value=60, description="a"),
        "b": widgets.FloatText(value=1, description="b"),
        "c": widgets.FloatText(value=106_959_589, description="c"),
        "d": widgets.FloatText(value=30, description="d"),
        "delta_a": widgets.FloatSlider(value=1, min=-100, max=100, step=1, description="δa [%]"),
        "delta_b": widgets.FloatSlider(value=0, min=-100, max=100, step=1, description="δb [%]"),
        "delta_c": widgets.FloatSlider(value=-73, min=-100, max=100, step=1, description="δc [%]"),
        "delta_d": widgets.FloatSlider(value=0, min=-100, max=100, step=1, description="δd [%]"),
    }
    ui = widgets.HBox([
        widgets.VBox([controls[k] for k in ("a", "b", "c", "d")]),
        widgets.VBox([controls[k] for k in ("delta_a", "delta_b", "delta_c", "delta_d")]),
    ])
    output = widgets.interactive_output(analyze, controls)
    display(ui, output)
    """),
    md("""
    Why do we need sensitivity analysis? Well, it is a fundamental tool in
    each physics and engineering field. It allows to explore the parameter
    space and to see where it is worth to start the exploration.

    Mixed effects: perturb both a and b to show that b has a non-null
    sensitivity that is induced by the change in a.
    """),
])


write("SPT_2G_collapsed.ipynb", [
    md(r"""
    # Standard Perturbation Theory — 2-group model collapsed from 70 groups

    This notebook loads the LWR 70-group dataset, solves its direct spectrum,
    and calls **`MGC.collapse` exactly once** to obtain a two-group model.  All
    subsequent direct, adjoint, SPT, and perturbed calculations operate on that
    fixed 2G dataset.
    """),
    md(THEORY),
    code(IMPORTS),
    code(ENERGY_GRIDS),
    md("## Configuration\n\nEdit the buckling, the fast/thermal boundary, or the perturbation list. Group indices are **1-based**."),
    code(r"""
    B2 = 1.80e-3                         # cm^-2
    TWO_GROUP_BOUNDARY = 1.123e-6        # MeV; must be a 70G boundary
    DATA_DIR = Path("data")

    # One independent direct recalculation is performed for every listed group.
    PERTURBATIONS = [
        {"parameter": "D",       "groups": [1, 2], "fraction": 0.01},
        {"parameter": "Sigma_f", "groups": [1, 2], "fraction": 0.01},
        {"parameter": "Sigma_c", "groups": [1, 2], "fraction": 0.01},
        {"parameter": "Nubar",   "groups": [1, 2], "fraction": 0.01},
        {"parameter": "Chi",     "groups": [1, 2], "fraction": 0.01},
        {"parameter": "B",                        "fraction": 0.01},
        # Example transfer perturbation (departure group 1 -> arrival group 2):
        {"parameter": "Sigma_s", "group": 1, "to_group": 2, "fraction": 0.01},
    ]
    """),
    code(r"""
    material_70G = MGC(
        uniName="LWR_70G", energygrid=E_LWR, datapath=str(DATA_DIR),
        P1consistent=False, datacheck=True,
    )
    fine_model = model_from_mgc(material_70G)
    fine_solution = solve_direct_adjoint(fine_model, B2)

    # The only energy-collapse call in this notebook. MGC mutates material_70G.
    edges_2G = np.array([E_LWR[0], TWO_GROUP_BOUNDARY, E_LWR[-1]])
    material_70G.collapse(
        edges_2G, spectrum=fine_solution.phi, egridname="2G", datacheck=True
    )
    assert material_70G.nE == 2
    model = model_from_mgc(material_70G)
    solution = solve_direct_adjoint(model, B2)

    print(f"70G reference: k = {fine_solution.k:.8f}")
    print(f"2G collapsed:  k = {solution.k:.8f}  (Δk = {1e5*(solution.k-fine_solution.k):+.2f} pcm)")
    print(f"2G direct/adjoint residuals: {solution.direct_residual:.2e}, {solution.adjoint_residual:.2e}")
    display(pd.DataFrame({
        "energy interval [MeV]": [f"{model.edges[g+1]:.3e} – {model.edges[g]:.3e}" for g in range(2)],
        "D [cm]": model.Diffcoef,
        "Sigma_f [cm^-1]": model.Fiss,
        "Sigma_c [cm^-1]": model.Capt,
        "nu": model.Nubar,
    }, index=["group 1", "group 2"]))
    """),
    code(r"""
    x = np.arange(1, 3)
    fig, ax1 = plt.subplots()
    ax1.step(x, solution.phi, where="mid", marker="o", lw=2, label="direct flux")
    ax1.step(x, solution.adjoint/np.max(solution.adjoint), where="mid", marker="s", lw=2,
             label="adjoint importance (normalized)")
    ax1.set(xticks=x, xlabel="energy group (1 = fast)", ylabel="normalized amplitude")
    ax1.grid(alpha=0.25)
    ax1.legend()
    plt.show()
    """),
    md("## Group-wise sensitivities and direct verification"),
    code(TABLE_AND_PLOT),
    md("### Single-perturbation explorer\n\nEdit the inputs in the next cell and run it, then run the rendering cell once. `SINGLE_TO_GROUP` is used only for `Sigma_s`."),
    code(SINGLE_PERTURBATION_CONFIGURATION),
    code(SINGLE_PERTURBATION_RENDER),
    md(r"""
    `S_direct` is a finite-difference estimate at the selected `fraction`, while
    `S_SPT` is the derivative at the unperturbed state.  Their discrepancy is a
    truncation/nonlinearity effect, not an adjoint-solver error.  Reduce
    `fraction` to verify first-order convergence.
    """),
])


write("SPT_multigroup.ipynb", [
    md(r"""
    # Standard Perturbation Theory — native 70G or 120G model

    Select the LWR 70-group or LFR 120-group dataset.  No energy collapse is
    performed: direct, adjoint, SPT, and perturbed calculations all use the
    original group structure.
    """),
    md(THEORY),
    code(IMPORTS),
    code(ENERGY_GRIDS),
    md("## Configuration\n\nSet `SYSTEM` to `\"LWR\"` or `\"LFR\"`. Group indices are **1-based**."),
    code(r"""
    SYSTEM = "LWR"                       # "LWR" (70G) or "LFR" (120G)
    B2 = 1.80e-3                         # cm^-2
    DATA_DIR = Path("data")

    SELECTED_GROUPS = {"LWR": [1, 35, 70], "LFR": [1, 60, 120]}
    groups = SELECTED_GROUPS[SYSTEM]
    PERTURBATIONS = [
        {"parameter": "D",       "groups": groups, "fraction": 0.005},
        {"parameter": "Sigma_f", "groups": groups, "fraction": 0.005},
        {"parameter": "Sigma_c", "groups": groups, "fraction": 0.005},
        {"parameter": "Nubar",   "groups": groups, "fraction": 0.005},
        {"parameter": "Chi",     "groups": groups, "fraction": 0.005},
        {"parameter": "B",                         "fraction": 0.005},
        # Add, for example: {"parameter": "Sigma_t", "groups": [10], "fraction": 0.005}
        # or {"parameter": "Sigma_s", "group": 10, "to_group": 11, "fraction": 0.005}
    ]
    """),
    code(r"""
    settings = {
        "LWR": ("LWR_70G", E_LWR),
        "LFR": ("LFR_120G", E_LFR),
    }
    name, edges = settings[SYSTEM]
    material = MGC(
        uniName=name, energygrid=edges, datapath=str(DATA_DIR),
        P1consistent=False, datacheck=True,
    )
    model = model_from_mgc(material)
    solution = solve_direct_adjoint(model, B2)
    print(f"{model.name}: {model.nG} groups; k = {solution.k:.8f}")
    print(f"direct residual = {solution.direct_residual:.2e}")
    print(f"adjoint residual = {solution.adjoint_residual:.2e}")
    """),
    code(r"""
    du = np.log(model.edges[:-1]/model.edges[1:])
    centers = np.sqrt(model.edges[:-1]*model.edges[1:])
    adjoint_plot = solution.adjoint/np.max(solution.adjoint)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    axes[0].step(centers, solution.phi/du, where="mid", lw=2)
    axes[0].set(xscale="log", yscale="log", ylabel=r"$\phi_g/\Delta u_g$",
                title=f"Direct spectrum — {model.name}")
    axes[1].step(centers, adjoint_plot, where="mid", lw=2, color="C1")
    axes[1].set(xscale="log", xlabel="energy [MeV]", ylabel="adjoint importance (normalized)")
    for ax in axes:
        ax.grid(which="both", alpha=0.2)
    plt.show()
    """),
    md(r"""
    ## Multigroup sensitivity vector

    Select a group-dependent input parameter $P$. The cell plots every
    component

    $$
    S^k_{P_g}=\frac{P_g}{k}\frac{\partial k}{\partial P_g},
    \qquad g=1,\ldots,G,
    $$

    Edit the parameter in the next cell and run it, then run the following
    rendering cell. It plots the vector both against the group index and against the energy grid. The table lists
the ten groups with the largest absolute contribution. For `Chi`, a relative
change is applied to one unnormalised component and then $\chi$ is renormalised
so that $\sum_g\chi_g=1$.
    """),
    code(GROUPWISE_SENSITIVITY_CONFIGURATION),
    code(GROUPWISE_SENSITIVITY_PLOT),
    md("## Group-wise sensitivities and direct verification"),
    code(TABLE_AND_PLOT),
    md("### Single-perturbation explorer\n\nEdit the inputs in the next cell and run it, then run the rendering cell once. `SINGLE_TO_GROUP` is used only for `Sigma_s`."),
    code(SINGLE_PERTURBATION_CONFIGURATION),
    code(SINGLE_PERTURBATION_RENDER),
    md(r"""
    Each table row is an independent perturbation.  For `Sigma_f` and
    `Sigma_c`, the total cross section changes consistently with the reaction
    cross section.  For `Sigma_s`, both the transfer element and the
    departure-group total cross section change.  `Sigma_t` is available when
    an independent loss-operator coefficient is intentionally desired.
    """),
])


print("Generated CR_calibration_1G.ipynb, sensitivity_analysis.ipynb, SPT_2G_collapsed.ipynb, SPT_multigroup.ipynb")
