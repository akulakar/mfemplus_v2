//------------------------------------------------------------------------------------------------------------
// Internal helpers shared by the fracture bilinear and linear form integrators (Voigt notation kernels).
//------------------------------------------------------------------------------------------------------------

#ifndef MFEMPLUS_FRACTURE_UTILS
#define MFEMPLUS_FRACTURE_UTILS

#include "mfem.hpp"
#include "mfemplus/SolidMechanics/solid_mechanics_utils.hpp"
#include <algorithm>
#include <cmath>

namespace mfemplus
{
    namespace detail
    {
        /// Degradation function (1 - d)^2 + k_epsilon.
        inline mfem::real_t Degradation(mfem::real_t damage, mfem::real_t k_epsilon)
        {
            return (1.0 - damage) * (1.0 - damage) + k_epsilon;
        }

        /// Gershgorin-type lower bound on the eigenvalues of the effective stress (stress - volumetric_stress), in
        /// Voigt form. Returns true if the bound is negative, i.e. the point is not guaranteed to be in tension
        /// and the damage driving energy is switched off by the eigenstrain integrators.
        /// In 2D the exact smallest principal value is used.
        inline bool EffectiveStressBoundIsNegative(int dim, const mfem::Vector &stress, const mfem::Vector &volumetric_stress)
        {
            if (dim == 2)
            {
                const mfem::real_t mean = (stress(0) - volumetric_stress(0) + stress(1) - volumetric_stress(1)) / 2.0;
                const mfem::real_t radius = std::sqrt(std::pow((stress(0) - stress(1)) / 2.0, 2.0) + std::pow(stress(2), 2.0));
                return (mean - radius) < 0.0;
            }
            const mfem::real_t lambda1 = stress(0) - volumetric_stress(0) - std::abs(stress(5)) - std::abs(stress(4)); // s11 - |s12| - |s13|
            const mfem::real_t lambda2 = stress(1) - volumetric_stress(1) - std::abs(stress(5)) - std::abs(stress(3)); // s22 - |s12| - |s23|
            const mfem::real_t lambda3 = stress(2) - volumetric_stress(2) - std::abs(stress(4)) - std::abs(stress(3)); // s33 - |s13| - |s23|
            return std::min({lambda1, lambda2, lambda3}) < 0.0;
        }

        //--------------------------------------------------------------------------------------------------------
        // Spectral (Miehe) tension/compression split of the isotropic elastic energy.
        //
        //   psi+ = lambda/2 <tr eps>+^2 + mu sum_a <eps_a>+^2,  eps+ = sum_a <eps_a>+ n_a n_a,
        //   sigma+ = lambda <tr eps>+ I + 2 mu eps+,  psi- = psi - psi+,  sigma- = sigma - sigma+,
        // with <x>+ = max(x, 0). The degraded quantities are
        //   psi = g psi+ + psi-,  sigma = sigma_total + (g - 1) sigma+,  C = C_total + (g - 1) C+,
        // so only the "+" parts are computed here. Everything is evaluated in 3D Voigt form (xx, yy, zz, yz, xz, xy,
        // engineering shear, so C_voigt(I,J) = C_ijkl); 2D is handled in SplitStressTangent. lambda is always the 3D
        // Lame parameter: the plane stress strain eps_zz is solved for, not folded into lambda, because
        // sigma_zz = g sigma+_zz + sigma-_zz = 0 makes eps_zz depend on the damage and on the sign pattern.
        //--------------------------------------------------------------------------------------------------------

        /// Scratch storage and results of the 3D spectral split. Construct it once (it is a member of the integrators /
        /// evaluator that use it) and pass it to SpectralSplit3D / SplitStressTangent for every quadrature point, so no
        /// matrix or vector is allocated per point. All sizes are fixed (3D Voigt form). Not thread-safe.
        struct SpectralSplitWorkspace
        {
            // Inputs and eigen-decomposition: strain e (Voigt), tensor T, eigenvalues w (ascending), eigenvectors V (column a = n_a).
            mfem::Vector e, w, ep, H, col;
            mfem::DenseMatrix T, V, Ep, theta, D, q, dEp;
            // Results: energies and stresses of the "+" part and of the undegraded material, tangent of the "+" part
            // (only filled if requested), and the full degraded 3D tangent used by SplitStressTangent.
            mfem::real_t psi_plus = 0.0, psi_total = 0.0;
            mfem::Vector sigma_plus, sigma_total;
            mfem::DenseMatrix C_plus, C6;

            // Parentheses, not braces: Vector{6} would pick the initializer-list constructor.
            SpectralSplitWorkspace()
                : e(6), w(3), ep(3), H(3), col(6), T(3), V(3), Ep(3), theta(3), D(3), q(3), dEp(3), sigma_plus(6), sigma_total(6), C_plus(6), C6(6)
            {
                theta = 0.0;
            }
        };

        /// Spectral split at the 3D Voigt strain ws.e (engineering shear) for an isotropic material. Fills the results in `ws`.
        inline void SpectralSplit3D(SpectralSplitWorkspace &ws, mfem::real_t lambda, mfem::real_t mu, bool tangent)
        {
            // voigt strain with engineering shear
            const mfem::Vector &e = ws.e;

            mfem::Vector &w = ws.w, &ep = ws.ep, &H = ws.H;
            mfem::DenseMatrix &V = ws.V, &Ep = ws.Ep, &theta = ws.theta, &D = ws.D, &q = ws.q, &dEp = ws.dEp;

            // Strain tensor and its eigen-decomposition. MFEM's symmetric 2x2/3x3 eigen-solver does not need LAPACK
            // (DenseMatrix::Eigensystem does).
            VoigtStrainToTensor(3, e, ws.T);

            // strain e is symmetric. Calculate eigenvalues.
            ws.T.CalcEigenvalues(w.GetData(), V.GetData());

            // trace and positive trace
            const mfem::real_t trace = w(0) + w(1) + w(2); // trace is invariant so equivalent to e(0) + e(1) + e(2)
            const mfem::real_t trace_plus = std::max(trace, 0.0);

            // sum of eigenvalues sqaured
            mfem::real_t sumsq_plus = 0.0;
            for (int a = 0; a < 3; a++)
            {
                ep(a) = std::max(w(a), 0.0); // epsilon_plus in the eigen basis
                sumsq_plus += ep(a) * ep(a);
            }

            // tensile strain energy
            ws.psi_plus = 0.5 * lambda * trace_plus * trace_plus + mu * sumsq_plus;

            // psi_plus returned and stored

            // eps+ = sum_a <eps_a>+ n_a n_a, then sigma+ and Voigt packing.
            for (int i = 0; i < 3; i++)
            {
                for (int j = 0; j < 3; j++)
                {
                    Ep(i, j) = 0.0;
                    for (int a = 0; a < 3; a++)
                    {
                        Ep(i, j) += ep(a) * V(i, a) * V(j, a); // \sum_{a} eps_{a} V_{a} \otimes V_{a}
                    }
                }
            }

            // sigma+ = lambda <tr eps>+ I + 2 mu eps+ (Ep is overwritten by it), in Voigt form (shear stress, factor 1).
            Ep *= 2.0 * mu;

            for (int i = 0; i < 3; i++)
            {
                Ep(i, i) += lambda * trace_plus;
            }
            // now Ep is set to sigma+

            TensorToVoigt(3, Ep, 1.0, ws.sigma_plus);
            IsotropicStress(e, 3, lambda, mu, ws.sigma_total);

            ws.psi_total = 0.5 * InnerProduct(ws.sigma_total, e);

            // sigma_plus, sigma_total, psi_total have been returned to ws. psi_plus alsready returned

            if (!tangent)
            {
                return;
            }
            // compute tangent. Yet to check this.

            // d eps+ = sum_a H_a (n_a.d eps.n_a) n_a n_a + sum_{a<b} theta_ab (n_a.d eps.n_b)(n_a n_b + n_b n_a),
            // theta_ab = (<eps_a>+ - <eps_b>+) / (eps_a - eps_b) (1 if both > 0, 0 if both <= 0).

            for (int a = 0; a < 3; a++)
            {
                H(a) = (w(a) > 0.0) ? 1.0 : 0.0;
            }

            for (int a = 0; a < 3; a++)
            {
                for (int b = a + 1; b < 3; b++)
                {
                    if (w(a) > 0.0 && w(b) > 0.0)
                    {
                        theta(a, b) = 1.0;
                    }
                    else if (w(a) <= 0.0 && w(b) <= 0.0)
                    {
                        theta(a, b) = 0.0;
                    }
                    else
                    {
                        theta(a, b) = (ep(a) - ep(b)) / (w(a) - w(b));
                    }
                }
            }

            const mfem::real_t H_trace = (trace > 0.0) ? 1.0 : 0.0;

            for (int J = 0; J < 6; J++)
            {
                VoigtUnitStrainTensor(3, J, D); // Unit Voigt strain J as a symmetric tensor.
                const mfem::real_t dtrace = D(0, 0) + D(1, 1) + D(2, 2);

                // q_ab = n_a . D . n_b
                for (int a = 0; a < 3; a++)
                {
                    for (int b = 0; b < 3; b++)
                    {
                        q(a, b) = 0.0;
                        for (int i = 0; i < 3; i++)
                        {
                            for (int j = 0; j < 3; j++)
                            {
                                q(a, b) += V(i, a) * D(i, j) * V(j, b);
                            }
                        }
                    }
                }
                for (int i = 0; i < 3; i++)
                {
                    for (int j = 0; j < 3; j++)
                    {
                        mfem::real_t v = 0.0;
                        for (int a = 0; a < 3; a++)
                        {
                            v += H(a) * q(a, a) * V(i, a) * V(j, a);
                            for (int b = a + 1; b < 3; b++)
                            {
                                v += theta(a, b) * q(a, b) * (V(i, a) * V(j, b) + V(i, b) * V(j, a));
                            }
                        }
                        dEp(i, j) = v;
                    }
                }
                // Column J of C+: the stress lambda H(tr) dtr I + 2 mu d eps+ in Voigt form.
                dEp *= 2.0 * mu;
                for (int i = 0; i < 3; i++)
                {
                    dEp(i, i) += lambda * H_trace * dtrace;
                }
                TensorToVoigt(3, dEp, 1.0, ws.col);
                for (int I = 0; I < 6; I++)
                {
                    ws.C_plus(I, J) = ws.col(I);
                }
            }
        }

        /// Lame parameters used by the spectral split: the 3D ones, except for the approximate 2D plane stress model
        /// (`planeApprox` 1 and not `exact_plane_stress`), which uses the effective 2D lambda E nu/(1 - nu^2). In that
        /// model eps_zz = 0 is appended to the in-plane strain, i.e. it runs through the plane strain branch of
        /// SplitStressTangent (pass planeApprox 0 there).
        inline void SpectralSplitLame(mfem::real_t E, mfem::real_t NU, int dim, int planeApprox, bool exact_plane_stress,
                                      mfem::real_t &lambda, mfem::real_t &mu)
        {
            if (dim == 2 && planeApprox == 1 && !exact_plane_stress)
            {
                IsotropicLame(E, NU, 2, 1, lambda, mu);
            }
            else
            {
                IsotropicLame(E, NU, 3, 0, lambda, mu);
            }
        }

        /// Plane stress out-of-plane strain: solves sigma_zz = g (lambda <s + ez>+ + 2 mu <ez>+) + lambda <s + ez>- +
        /// 2 mu <ez>- = 0 for ez, with s = eps_xx + eps_yy and 3D lambda, mu. sigma_zz depends only on s and ez; it is
        /// monotone and piecewise linear in ez with breakpoints at 0 and -s, so the solution is exact. Needs g > 0.
        inline mfem::real_t PlaneStressStrainZZ(mfem::real_t s, mfem::real_t g, mfem::real_t lambda, mfem::real_t mu)
        {
            auto f = [&](mfem::real_t ez)
            {
                const mfem::real_t t = s + ez;
                return g * (lambda * std::max(t, 0.0) + 2.0 * mu * std::max(ez, 0.0)) + lambda * std::min(t, 0.0) + 2.0 * mu * std::min(ez, 0.0);
            };
            const mfem::real_t b1 = std::min(0.0, -s), b2 = std::max(0.0, -s);
            const mfem::real_t f1 = f(b1), f2 = f(b2);
            if (f1 >= 0.0)
            {
                return b1 - f1 / (lambda + 2.0 * mu); // Left of both breakpoints: slope lambda + 2 mu.
            }
            if (f2 <= 0.0)
            {
                return b2 - f2 / (g * (lambda + 2.0 * mu)); // Right of both: slope g (lambda + 2 mu).
            }
            return b1 - f1 * (b2 - b1) / (f2 - f1); // Between the breakpoints: linear.
        }

        /// Degraded stress, tangent and split energies at a point for the spectral split, in the Voigt form of `dim`
        /// ((xx, yy, xy) in 2D, 6 components in 3D). `strain` is the Voigt strain (size NumStrainComponents(dim)),
        /// `lambda`, `mu` the 3D Lame parameters, g the degradation. planeApprox 0 = plane strain, 1 = plane stress
        /// (eps_zz solved from sigma_zz = 0, tangent condensed with a Schur complement; needs g > 0). `stress` is
        /// sigma = sigma_total + (g - 1) sigma+, `C` the tangent C_total + (g - 1) C+ (only if `tangent`).
        /// psi_plus and psi_minus are the undegraded tensile / compressive energy densities. `ws` is scratch.
        inline void SplitStressTangent(SpectralSplitWorkspace &ws, int dim, int planeApprox, const mfem::Vector &strain, mfem::real_t lambda, mfem::real_t mu,
                                       mfem::real_t g, bool tangent, mfem::Vector &stress, mfem::DenseMatrix &C,
                                       mfem::real_t &psi_plus, mfem::real_t &psi_minus)
        {
            if (dim == 3)
            {
                ws.e = strain;
            }
            else
            {
                ws.e = 0.0;
                for (int i = 0; i < 3; i++)
                {
                    ws.e(Voigt3DIndex(2, i)) = strain(i);
                }
                ws.e(2) = (planeApprox == 1) ? PlaneStressStrainZZ(strain(0) + strain(1), g, lambda, mu) : 0.0;
            }

            SpectralSplit3D(ws, lambda, mu, tangent);
            psi_plus = ws.psi_plus;
            psi_minus = ws.psi_total - ws.psi_plus;

            const int n = NumStrainComponents(dim);

            for (int i = 0; i < n; i++)
            {
                stress(i) = ws.sigma_total(Voigt3DIndex(dim, i)) + (g - 1.0) * ws.sigma_plus(Voigt3DIndex(dim, i));
            }
            if (!tangent)
            {
                return;
            }

            // Full 3D tangent C_total + (g - 1) C+. C_total = lambda I(x)I + 2 mu I_sym in Voigt form.
            mfem::DenseMatrix &C6 = ws.C6;
            for (int I = 0; I < 6; I++)
            {
                for (int J = 0; J < 6; J++)
                {
                    mfem::real_t total = 0.0;
                    if (IsVoigtNormal(3, I) && IsVoigtNormal(3, J))
                    {
                        total = lambda + ((I == J) ? 2.0 * mu : 0.0);
                    }
                    else if (I == J)
                    {
                        total = mu;
                    }
                    C6(I, J) = total + (g - 1.0) * ws.C_plus(I, J);
                }
            }

            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    const int I = Voigt3DIndex(dim, i), J = Voigt3DIndex(dim, j);
                    C(i, j) = C6(I, J);
                    if (dim == 2 && planeApprox == 1)
                    {
                        C(i, j) -= C6(I, 2) * C6(2, J) / C6(2, 2); // Schur complement of eps_zz
                    }
                }
            }
        }

    } // namespace detail
} // namespace mfemplus

#endif
