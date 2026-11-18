# CLAUDE.md — Fracture module

Guidance for `mfemplus/SolidMechanics/Fracture` (variational / phase-field fracture integrators, library target
`mfemplus::fracture`). Build notes are in the root `CLAUDE.md`; shared solid-mechanics conventions (Voigt, isotropic kernels) are in
`mfemplus/SolidMechanics/CLAUDE.md`.

## Layout
- `bilininteg.*`: BilinearFormIntegrators (elasticity with degraded stiffness, and damage-equation
  terms of the form `∫ 2W(u) d φ`).
- `lininteg.*`: matching LinearFormIntegrators (damage RHS, body forces/eigenstrain).
- `energy.*`: strain energy evaluators and the shared `QuadratureFunction` path.
- `operators.*` (empty), `fracture_utils.hpp` (internal helpers, namespace `mfemplus::detail`, included only by the `.cpp` files).

## Conventions
- The integrator's own element matrix/vector is for the scalar damage space (the displacement `GridFunction` is read
  via `GetElementVDofs`, see the SolidMechanics guidance).
- Integrators assemble 2W, not W (factor absorbed by the caller's coefficients).
- The `...VolumetricEigenStrain...` pair (`bilininteg.cpp` and `lininteg.cpp`) must stay in sync: both
  assemble 2W = (ε−ε*)ᵀC(ε−ε*) with ε* = α·I, i.e. εᵀCε − 2α(CI)·ε + α²IᵀCI. The quadratic term is
  `0.5 * α * InnerProduct(C·I·α, I)`; `volumetric_stress` already contains one factor of α.
- Damage forms depend on u, so the element matrix can be exactly zero at the first assembly; build such
  `BilinearForm`s with `Assemble(0)`/`Finalize(0)` (skip_zeros=0) or MFEM throws
  "Entry for column N is not allocated" on later reassembly.
- The two VolumetricEigenStrain integrators apply a Gershgorin-type check on (stress - volumetric stress)
  (`detail::EffectiveStressBoundIsNegative`, in `fracture_utils.hpp`); if it fails, the energy is scaled by 1e-20
  (effectively dropped). The check is on by default and can be disabled with the trailing `use_gershgorin_check`
  constructor argument (matrix, LF and evaluator must be given the same value; with a shared `QuadratureFunction`
  this is automatic). The Pressure integrators/evaluator support the same trailing `use_gershgorin_check` argument
  (checked against the pressure vector), but it is OFF by default there. The other integrators have no such check.
- Use the shared kernels in `fracture_utils.hpp` (Gershgorin check, fracture helpers) and `solid_mechanics_utils.hpp`
  instead of re-implementing them.
- Quadrature default is order 2p + `OrderGrad` for all fracture integrators (bilinear and linear forms must match).
- Tension/compression split (Miehe spectral): `SpectralSplitDamagedElasticityIntegrator` (`nonlininteg.*`, a
  `NonlinearFormIntegrator`: residual + tangent, solve with Newton; damage frozen) degrades only psi+. The kernels
  (`SpectralSplit3D`, `SplitStressTangent`, `PlaneStressStrainZZ`, in `fracture_utils.hpp`) always use the 3D Lame
  parameters (`IsotropicLame(E, nu, 3, 0, ...)`), also in 2D. Quantities are built as sigma = sigma_total + (g-1) sigma+,
  C = C_total + (g-1) C+. 2D plane stress has two treatments, chosen by the trailing `PlaneStressSplit` argument of the
  integrator and of the tensile evaluator (`energy.hpp`; the two must match). `Exact` (default): eps_zz is solved per
  point from sigma_zz = g sigma+_zz + sigma-_zz = 0 (piecewise linear, closed form) and the tangent is condensed with a
  Schur complement; this needs k_eps > 0, and psi+ then depends on the damage. `Approximate`: effective 2D lambda
  (`detail::SpectralSplitLame`) and the in-plane split through the plane strain branch (eps_zz not part of the split);
  cheaper, no k_eps > 0 needed, psi+ independent of the damage, but sigma_zz = 0 only holds for the undegraded material.
  The damage equation is driven by `IsotropicTensileStrainEnergyEvaluator` (2 psi+;
  pass it to the `std::unique_ptr<StrainEnergyEvaluator>` constructor of `IsotropicStrainEnergyDamageIntegrator` /
  `...LFIntegrator`, or fill a shared `QuadratureFunction` with it). In exact plane stress it also takes the damage field, so
  re-`Evaluate` after each damage update too (not needed for `Approximate`). Verified with finite-difference checks of residual/tangent/dE/dd (2D tri/quad,
  plane strain and stress, 3D tet/hex) and Newton solves; there is no test suite in the repo.
- Damage-equation energy 2W lives in `energy.*` (`Isotropic...Evaluator` classes, one per variant: plain,
  Pressure, VolumetricEigenStrain). The matching bilinear and LF integrators each have two constructors: the usual one
  (E, ν, u, ...) evaluates 2W on the fly through an evaluator; the other takes a `QuadratureFunction` filled by
  `Evaluator::Evaluate(W)` (call it after every displacement update) and integrates with the rule of its
  `QuadratureSpace`, so matrix and RHS share one energy and one rule. The matrix and LF therefore always use the same
  2D formulas too.
