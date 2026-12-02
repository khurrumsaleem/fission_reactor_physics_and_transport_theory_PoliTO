# Perturbation-theory notebooks

This directory contains four executable Python notebooks:

- `CR_calibration_1G.ipynb`: interactive translation of the one-group MATLAB
  Live Script for the control-rod calibration curve;
- `sensitivity_analysis.ipynb`: interactive translation of the 2x2 matrix
  sensitivity Live Script;
- `SPT_2G_collapsed.ipynb`: 70G LWR solution, one call to `MGC.collapse`, and
  direct/adjoint perturbation analysis on the resulting 2G model;
- `SPT_multigroup.ipynb`: direct/adjoint perturbation analysis on the native
  LWR 70G or LFR 120G model, including an interactive plot of the complete
  groupwise sensitivity vector for a selected input parameter.

The SPT notebooks accept one-based group indices and the parameters `D`,
`Sigma_f`, `Sigma_c`, `Nubar`, `Sigma_t`, `Sigma_s`, `B`, and `B2`.  Scattering
perturbations use separate departure (`group`) and arrival (`to_group`) indices.
`B` and `B2` are intentionally distinct: their relative sensitivity
coefficients differ by a factor of two.

Every requested perturbation is evaluated independently.  The notebooks show
both the first-order relative coefficient

$$S_P=\frac{P}{k}\frac{\partial k}{\partial P}$$

and a direct finite-difference estimate from a newly solved perturbed model.

`create_notebooks.py` regenerates the notebooks from source.  `MGC.py` and the
two JSON datasets are copied into this directory so the exercise can later be
built as an isolated JupyterLite site.
