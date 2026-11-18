//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------
// Nonlinear form integrators for fracture
//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------

#ifndef MFEMPLUS_FRACTURE_NONLININTEG
#define MFEMPLUS_FRACTURE_NONLININTEG

#include "mfem.hpp"
#include <memory>
#include "mfemplus/SolidMechanics/Fracture/energy.hpp"

namespace mfemplus
{
    namespace detail
    {
        struct SpectralSplitWorkspace; // Scratch of the spectral split (fracture_utils.hpp, internal).
    }

    //------------------------------------------------------------------------------------------------------------
    //------------------------------------------------------------------------------------------------------------
    // Nonlinear form integrators for regularized variational fracture.
    //------------------------------------------------------------------------------------------------------------
    //------------------------------------------------------------------------------------------------------------

    class RVFT_AT2_Integrator : public mfem::BlockNonlinearFormIntegrator
    {
    private:
        mfem::Coefficient *Ey_coeff, *nu_coeff, *gOverEps_coeff, *gTimesEps_coeff;
        double k_eps;
        mfem::ParFiniteElementSpace *dispfes, *dmgfes;
        mfem::ParGridFunction *disp, *dmg;

        // Scratch storage, sized per element in the methods.
        mfem::DenseMatrix dshape_u, gshape_u, dshape_d;
        mfem::Vector shape_d, grad_d, strain, stress;

    public:
        RVFT_AT2_Integrator(mfem::Coefficient &Ey_, mfem::Coefficient &nu_, mfem::Coefficient &gOverEps_, mfem::Coefficient &gTimesEps_, double k_eps_ = 1e-8)
            : k_eps(k_eps_), dispfes(nullptr), dmgfes(nullptr), disp(nullptr), dmg(nullptr)
        {
            ReadCoefficient(Ey_, nu_, gOverEps_, gTimesEps_);
        }

        void ReadCoefficient(mfem::Coefficient &Ey_, mfem::Coefficient &nu_, mfem::Coefficient &gOverEps_, mfem::Coefficient &gTimesEps_)
        {
            Ey_coeff = &Ey_;
            nu_coeff = &nu_;
            gOverEps_coeff = &gOverEps_;
            gTimesEps_coeff = &gTimesEps_;
        }

        void FESpacesGridFunctions(mfem::ParFiniteElementSpace &dispfes_, mfem::ParFiniteElementSpace &dmgfes_, mfem::ParGridFunction &disp_gf, mfem::ParGridFunction &dmg_gf)
        {
            dispfes = &dispfes_;
            dmgfes = &dmgfes_;
            disp = &disp_gf;
            dmg = &dmg_gf;
        }

        mfem::real_t GetElementEnergy(const mfem::Array<const mfem::FiniteElement *> &el,
                                      mfem::ElementTransformation &Tr,
                                      const mfem::Array<const mfem::Vector *> &elfun) override;

        /// Perform the local action of the NonlinearFormIntegrator
        void AssembleElementVector(const mfem::Array<const mfem::FiniteElement *> &el,
                                   mfem::ElementTransformation &Tr,
                                   const mfem::Array<const mfem::Vector *> &elfun,
                                   const mfem::Array<mfem::Vector *> &elvec) override;

        /// Assemble the local gradient matrix
        void AssembleElementGrad(const mfem::Array<const mfem::FiniteElement *> &el,
                                 mfem::ElementTransformation &Tr,
                                 const mfem::Array<const mfem::Vector *> &elfun,
                                 const mfem::Array2D<mfem::DenseMatrix *> &elmats) override;
    };

    //------------------------------------------------------------------------------------------------------------
    // Integrators for the elasticity equation with a tension/compression split.
    //------------------------------------------------------------------------------------------------------------

    /** Integrator for the damaged elasticity equation of an isotropic material (Young's modulus E, Poisson's ratio nu)
       with the spectral (Miehe) tension/compression split: only the tensile part of the energy is degraded.
       $$
         \psi(\varepsilon, d) = g(d)\,\psi^{+}(\varepsilon) + \psi^{-}(\varepsilon), \quad g = (1 - d)^{2} + k_{\epsilon}
       $$
       $$
         \psi^{\pm} = \tfrac{\lambda}{2}\langle \mathrm{tr}\,\varepsilon\rangle_{\pm}^{2} + \mu\,\mathrm{tr}(\varepsilon_{\pm}^{2}), \quad
         \sigma = g\,\sigma^{+} + \sigma^{-}
       $$
       The stress is nonlinear in u, so this is a NonlinearFormIntegrator (residual B^T sigma and tangent B^T C_tan B, with
       the Miehe projector for C_tan) to be solved with Newton's method. The damage d is read from `damage_gf` (frozen)
       and interpolated at each integration point; it must use the scalar basis of the displacement element (as in
       DamagedIsotropicElasticityIntegrator). E and nu are evaluated at the first integration point (constant per element).
       The optional `damage_flag` coefficient is handled as in DamagedIsotropicElasticityIntegrator (0 = undamaged, g = 1).
       In 2D, `plane_approximation` selects plane strain (0) or plane stress (1), and `plane_stress_split` how plane stress
       is treated (see PlaneStressSplit). Exact (default): eps_zz is found at each integration point from
       sigma_zz = g sigma+_zz + sigma-_zz = 0 and the tangent is condensed with a Schur complement; it needs k_eps > 0.
       Approximate: the effective 2D lambda E nu/(1 - nu^2) is used and the in-plane strain is split (eps_zz not included),
       which is cheaper and needs no k_eps > 0, but sigma_zz = 0 then holds exactly only for the undegraded material.
       The displacement dofs are ordered component by component. This is a 'Vector' integrator.
    **/
    class SpectralSplitDamagedElasticityIntegrator : public mfem::NonlinearFormIntegrator
    {

    protected:
        mfem::Coefficient *young_mod, *poisson_ratio;
        mfem::Coefficient *damage_flag;
        mfem::real_t k_epsilon;
        mfem::GridFunction *damage_gf;
        mfem::FiniteElementSpace *damage_fes;
        int planeApprox;
        bool exact_plane_stress; // 2D plane stress with PlaneStressSplit::Exact
        mfem::Array<int> eldofs; // scalar for damage
        mfem::Vector eldofdamage;
        mfem::Vector shape, strain, stress;
        mfem::DenseMatrix dshape, gshape, B, C, CB, elmat_input;
        std::unique_ptr<detail::SpectralSplitWorkspace> split; // Allocated once, reused at every quadrature point.

        /// Sizes the scratch members and gathers the element damage.
        void PrepareElement(const mfem::FiniteElement &el, mfem::ElementTransformation &Tr);

        /// Degradation at the current integration point (after Tr.SetIntPoint(&ip) and the shape function evaluation).
        mfem::real_t PointDegradation(mfem::ElementTransformation &Tr, const mfem::IntegrationPoint &ip) const;

        /// Hook applied to the Voigt strain at each integration point before the split. No-op here; overridden by
        /// SpectralSplitDamagedPressureElasticityIntegrator to subtract the volumetric eigenstrain.
        virtual void ShiftStrain(mfem::ElementTransformation &Tr, const mfem::IntegrationPoint &ip, mfem::Vector &voigt_strain) const {}

    public:
        SpectralSplitDamagedElasticityIntegrator(mfem::Coefficient &e, mfem::Coefficient &nu, mfem::real_t k_eps, mfem::GridFunction &damage_gridfunc, mfem::FiniteElementSpace *damage_fespace, int plane_approximation = 0, mfem::Coefficient *damage_flag_coeff = nullptr, PlaneStressSplit plane_stress_split = PlaneStressSplit::Exact);
        ~SpectralSplitDamagedElasticityIntegrator() override;

        /// Elastic energy sum w (g psi+ + psi-) of the element; its gradient is AssembleElementVector.
        mfem::real_t GetElementEnergy(const mfem::FiniteElement &el, mfem::ElementTransformation &Tr, const mfem::Vector &elfun) override;

        /// Residual sum w B^T (g sigma+ + sigma-).
        void AssembleElementVector(const mfem::FiniteElement &el, mfem::ElementTransformation &Tr, const mfem::Vector &elfun, mfem::Vector &elvect) override;

        /// Tangent sum w B^T (g C+ + C-) B.
        void AssembleElementGrad(const mfem::FiniteElement &el, mfem::ElementTransformation &Tr, const mfem::Vector &elfun, mfem::DenseMatrix &elmat) override;
    };

    /** Spectral split of the strain shifted by the volumetric eigenstrain equivalent of a hydrostatic pressure p:
       eps* = eps - a I with a = p (1 - 2 nu)/E (= p/(3K)), so that sigma = C eps - p I. The residual B^T sigma(eps*) then
       already contains the pressure body force, the tangent is unchanged (a does not depend on u), and the energy is
       g psi+(eps*) + psi-(eps*). The same conversion holds in 3D and in 2D plane stress (Exact and Approximate); plane
       strain is not implemented and raises an error. The pressure coefficient is evaluated at every integration point,
       E and nu are taken at the first one like in the base class.
    **/
    class SpectralSplitDamagedPressureElasticityIntegrator : public SpectralSplitDamagedElasticityIntegrator
    {
    protected:
        mfem::Coefficient *pressure;
        void ShiftStrain(mfem::ElementTransformation &Tr, const mfem::IntegrationPoint &ip, mfem::Vector &voigt_strain) const override;

    public:
        SpectralSplitDamagedPressureElasticityIntegrator(mfem::Coefficient &e, mfem::Coefficient &nu, mfem::Coefficient &pressure_coeff, mfem::real_t k_eps, mfem::GridFunction &damage_gridfunc, mfem::FiniteElementSpace *damage_fespace, int plane_approximation = 1, mfem::Coefficient *damage_flag_coeff = nullptr, PlaneStressSplit plane_stress_split = PlaneStressSplit::Exact);
    };

    //------------------------------------------------------------------------------------------------------------
    //------------------------------------------------------------------------------------------------------------
    // Regularized variational fracture nonlinear form integrators end here.
    //------------------------------------------------------------------------------------------------------------
    //------------------------------------------------------------------------------------------------------------
}

#endif
