# CLAUDE.md — CompressibleFlow module

Guidance for `mfemplus/FluidMechanics/CompressibleFlow` (compressible Euler numerical fluxes for MFEM's hyperbolic
framework). Build notes are in the root `CLAUDE.md`.

## Layout
- `flux.{hpp,cpp}`: numerical fluxes (namespace `mfemplus`), derived from `mfem::NumericalFlux`. `HLLCFlux` and `HLLFlux` (HLL,
  same Einfeldt wave speeds and conventions, shared helper `ComputeEulerWaves`).
- `limiter.{hpp,cpp}`: limiters for the DG solution. `PositivityLimiter` (Zhang–Shu) and
  `BarthJespersenLimiter` (slope limiter on face-neighbor means).
- `shock_sensor.{hpp,cpp}`: `PerssonPeraireSensor`, modal-decay shock sensor producing a per-element viscosity, and
  `KXRCFIndicator`, troubled-cell indicator (inflow-face jumps) for gating a slope limiter.
- `artificial_viscosity.{hpp,cpp}`: `ArtificialViscosityIntegrator`, SIPG diffusive flux ε∇u on the conserved variables.
- `CMakeLists.txt`: library target `mfemplus::compressible_flow` (`flux.cpp`, `limiter.cpp`, `shock_sensor.cpp`,
  `artificial_viscosity.cpp`).
- `reference_files/`: read-only third-party references, do not edit and do not build.
  - `hyperbolic.{hpp,cpp}`: MFEM's own hyperbolic module (`FluxFunction`, `NumericalFlux`, `RusanovFlux`, `EulerFlux`,
    `HyperbolicFormIntegrator`).
  - `Godunov_3D.cpp`, `Hydro_cmpflx.H`, `Hydro_riemann.H`: CAMR (AMReX) finite-volume scheme with PLM/PPM
    reconstruction, CTU transverse terms and an acoustic-type Riemann solver (`riemannus`).

## Conventions
- `HLLCFlux` is for the Euler equations, state `(ρ, ρu, E)`, `num_equations = dim + 2`. It takes the `FluxFunction`
  (e.g. `mfem::EulerFlux`) plus γ explicitly, because `EulerFlux` keeps γ private; the two must match.
- Only `Eval()` is implemented. `Grad`, `Average` and `AverageGrad` are not overridden and abort, so use it with
  explicit time integration.
- `nor` is not a unit normal. Fluxes are scaled by `|nor|`, like `FluxFunction::ComputeFluxDotN`. The returned speed
  is unscaled.
- Wave speeds are Einfeldt (Roe-averaged). ρ and p are floored (`small_dens`, `small_pres`, default 1e-12) only in the
  wave speed and star state computation. The upwind fluxes `F(u)n` use the raw states.
- `fluxN1`/`fluxN2` are `mutable` members, so an instance is not thread-safe (the `MFEM_THREAD_SAFE` branches of
  `RusanovFlux` were not carried over).
- The intended use is DG through `HyperbolicFormIntegrator`. The CAMR reconstruction and transverse-correction code
  is finite-volume specific and is not ported.
- Not implemented (ideas from CAMR): passive scalars advected by the sign of S*, pressure-based S_L/S_R estimates,
  general EOS.
- Code in this folder uses 3-space indentation inside `namespace mfemplus` and `using namespace` in the `.cpp`
  (the header still qualifies with `mfem::`).
- `PositivityLimiter(fes, gamma, small_dens, small_pres, int_order_offset = 1)` with `int Apply(ParGridFunction &u)`.
  Per element it keeps the mean and scales the solution about it by the smallest θ ∈ [0,1] that gives ρ ≥ floor and
  p ≥ floor at the volume quadrature points and the face quadrature points (order 2p + `int_order_offset`).
  The density step is followed by an exact quadratic solve for the pressure.
  - Element-local, no MPI communication, no cached or `mutable` state.
  - Needs a nodal partition-of-unity basis (checked with `MFEM_VERIFY`).
  - If an element mean is already below a floor, θ is set to 0 (the element becomes its mean) and the element is
    counted in the return value, which is local to the rank. The mean is never floored, to keep conservation.
  - Positivity is guaranteed only at the checked points.
  - Supported geometries: segment, triangle, square, tetrahedron, cube. The face points are mapped from the
    reference face vertices, so no face transformations are needed.
- `BarthJespersenLimiter(pfes, int_order_offset = 1)` with `int Apply(ParGridFunction &u, const Array<bool> *troubled = nullptr)`.
  Any vdim, acts on the conserved variables with a single θ per element (min over components and over the volume and
  face quadrature points) from the min/max of the own and face-neighbor element means; scales about the mean. With a
  mask only troubled elements are limited (means of all elements still bound them). `GetTheta()` gives θ of the last
  Apply per element. Round-off tolerance per component: max(1e-12 (|u_max|+|u_min|), 1e-10 s_v), s = ρ̄, Ē and
  sqrt(ρ̄ Ē) for the momenta (vdim = dim + 2), |ū_v| otherwise. Conforming and nonconforming meshes: the neighbor lists
  (built once in the constructor, deduplicated) use the face loops of `NonlinearForm::Mult` / `ParNonlinearForm::Mult`
  (local faces with `Elem2No >= 0`, i.e. NC slave faces as (slave, master); shared faces with Elem1 local, Elem2 >= NE).
  After a mesh change create a new limiter. `Apply` communicates the neighbor means through `ExchangeFaceNbrData`.
  Returns the number of limited elements. Does not enforce positivity, so apply `PositivityLimiter` afterwards.
- `KXRCFIndicator(pfes, threshold = 1, int_order_offset = 1)` with `int Update(const ParGridFunction &u)` (collective,
  exchanges u's face-neighbor data), `GetIndicator()` (Vector, NE) and `GetTroubled()` (`Array<bool>`). Krivodonova et al.
  2004 on ρ and E: I_K = |∫_{∂K⁻}(q_K - q_nbr)| / (h^{(p+1)/2} |∂K⁻| ‖q_K‖_∞), max over ρ and E, troubled if > threshold.
  ∂K⁻ = face points with K's own trace m·n_K < -1e-8 |m||n_K| (faces tangential to the flow are excluded; without the
  tolerance round-off decided them and I_K differed by up to 2x between partitions). Same face loops as the DG operator (NC and shared faces), boundary faces
  ignored, h = `GetElementSize(e, 0)` (dimensional: the threshold depends on the length unit).
- `PerssonPeraireSensor(fes, gamma, Variable, s0, kappa, eps0 = 1, small_dens, int_order_offset = 1)` with
  `int Update(const ParGridFunction &u)` (collective). Per element s = log10(‖f - Π_{p-1}f‖²/‖f‖²) for f = density or
  pressure, by quadrature and local L2 projection onto order p-1 (no modal basis needed). ε = a(s) ε0 (h/p) λ with the
  sine ramp a over s0 ± κ, h = `Mesh::GetElementSize(e, 0)`, λ = max(|u| + c) at the quadrature points. Outputs
  `GetSmoothness()` and `GetViscosity()` (order 0 L2 `ParGridFunction`s; the viscosity has face-neighbor data).
- `ArtificialViscosityIntegrator(eps, num_equations, penalty = 1, int_order_offset = 1, sign = 1)`: add with
  `AddDomainIntegrator` and `AddInteriorFaceIntegrator` to the same `ParNonlinearForm` as `HyperbolicFormIntegrator`.
  Same sign convention as `HyperbolicFormIntegrator` (form = right-hand side of M du/dt). SIPG, boundary faces give
  zero (Neumann). Only element/face vectors, explicit time stepping, extra dt ~ h²/ε limit. Shared faces read the
  neighbor ε through `FaceNbrData()` (`Elem2No` ≥ NE means face neighbor).
- Status: `PerssonPeraireSensor` and `ArtificialViscosityIntegrator` were checked once on a serial 16x16 Q2 mesh (smooth
  density not flagged, a jump flagged only its column, constant state gives zero residual, per-component sums vanish,
  u·R ≤ 0); not run in a time loop, not run with MPI > 1 or on simplices/3D.
- Status (Dec 2026, through BlastTubeFlow_mfem's `bt::TroubledCellLimiter`): `BarthJespersenLimiter` with a
  `KXRCFIndicator` or `PerssonPeraireSensor` (smoothness only) mask was run on 1D Sod (P1/P2; KXRCF flags just the
  shock and contact cells; np 1 = np 8), on a 2D P1 cylinder run to t = 0.3, and with NC AMR in 2D and 3D (np 8 vs np 2
  agree to round-off until the AMR itself diverges). `HLLCFlux`, `HLLFlux`, `PositivityLimiter` are used by that solver.
  `limiter.cpp` pass `mpicxx -fsyntax-only -Wall -Wextra` (they need `-I/opt/homebrew/opt/adios2/include` besides the
  MFEM, hypre and metis includes).
