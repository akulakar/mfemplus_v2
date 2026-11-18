//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------
// Nonlinear form integrators for fracture
//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------

#include "mfemplus/SolidMechanics/Fracture/nonlininteg.hpp"
#include "mfemplus/SolidMechanics/Fracture/fracture_utils.hpp"

using namespace std;
using namespace mfem;

namespace mfemplus
{
    // -------------------------------------------------------------------------------------------------------------------------
    // -------------------------------------------------------------------------------------------------------------------------
    // Nonlinear form integrators for regularized variational fracture.
    // -------------------------------------------------------------------------------------------------------------------------
    // -------------------------------------------------------------------------------------------------------------------------

    // Get RVFT energy for a given state. May be used in modified Newton methods.
    real_t RVFT_AT2_Integrator::GetElementEnergy(const Array<const FiniteElement *> &el, ElementTransformation &Tr, const Array<const Vector *> &elfun)
    {
        if (el.Size() != 2)
            mfem_error("RVFT_AT2_Integrator::GetElementEnergy has incorrect block finite element space size!");

        // Blocks: 0 = displacement (vector), 1 = damage (scalar).
        const int dof_u = el[0]->GetDof();
        const int dof_d = el[1]->GetDof();
        const int dim = el[0]->GetDim();

        // Psi = g(phi) W(u) + gOverEps/2 phi^2 + gTimesEps/2 |grad phi|^2, with W = 0.5 * (2W) from the isotropic kernel.
        const IntegrationRule &ir = detail::IntRuleOrDefault(nullptr, *el[0], Tr);

        dshape_u.SetSize(dof_u, dim);
        gshape_u.SetSize(dof_u, dim);
        dshape_d.SetSize(dof_d, dim);
        shape_d.SetSize(dof_d);
        grad_d.SetSize(dim);

        real_t lambda(0.0), mu(0.0);
        real_t energy = 0.0;
        for (int i = 0; i < ir.GetNPoints(); i++)
        {
            const IntegrationPoint &ip = ir.IntPoint(i);
            Tr.SetIntPoint(&ip);

            el[0]->CalcDShape(ip, dshape_u);
            Mult(dshape_u, Tr.InverseJacobian(), gshape_u);
            el[1]->CalcPhysShape(Tr, shape_d);
            el[1]->CalcPhysDShape(Tr, dshape_d);

            if (i == 0)
            {
                // E and nu are assumed constant per element; plane strain in 2D.
                detail::IsotropicLame(Ey_coeff->Eval(Tr, ip), nu_coeff->Eval(Tr, ip), dim, 0, lambda, mu);
            }

            const real_t phi = shape_d * *elfun[1];
            dshape_d.MultTranspose(*elfun[1], grad_d);

            const real_t W = 0.5 * detail::TwiceIsotropicStrainEnergy(gshape_u, dim, *elfun[0], lambda, mu, strain, stress);
            const real_t psi = detail::Degradation(phi, k_eps) * W + 0.5 * gOverEps_coeff->Eval(Tr, ip) * phi * phi + 0.5 * gTimesEps_coeff->Eval(Tr, ip) * (grad_d * grad_d);

            energy += ip.weight * Tr.Weight() * psi;
        }
        return energy;
    }

    // Evaluates action of RVFT AT2 weak form on a given state
    void RVFT_AT2_Integrator::AssembleElementVector(const Array<const FiniteElement *> &el,
                                                    ElementTransformation &Tr,
                                                    const Array<const Vector *> &elfun,
                                                    const Array<Vector *> &elvec)
    {
    }

    // Assembled the element Jacobian
    void RVFT_AT2_Integrator::AssembleElementGrad(const Array<const FiniteElement *> &el,
                                                  ElementTransformation &Tr,
                                                  const Array<const Vector *> &elfun,
                                                  const Array2D<DenseMatrix *> &elmats)
    {
    }

    // -------------------------------------------------------------------------------------------------------------------------
    // Spectral tension/compression split elasticity integrator. Strain, stress and tangent come from
    // detail::SplitStressTangent (3D lambda and mu, also in 2D; the approximate plane stress option uses the effective 2D
    // lambda through detail::SpectralSplitLame and the plane strain branch).
    // -------------------------------------------------------------------------------------------------------------------------

    SpectralSplitDamagedElasticityIntegrator::SpectralSplitDamagedElasticityIntegrator(
        Coefficient &e, Coefficient &nu, real_t k_eps, GridFunction &damage_gridfunc, FiniteElementSpace *damage_fespace,
        int plane_approximation, Coefficient *damage_flag_coeff, PlaneStressSplit plane_stress_split)
        : young_mod(&e), poisson_ratio(&nu), damage_flag(damage_flag_coeff), k_epsilon(k_eps), damage_gf(&damage_gridfunc),
          damage_fes(damage_fespace), planeApprox(plane_approximation),
          exact_plane_stress(plane_approximation == 1 && plane_stress_split == PlaneStressSplit::Exact),
          split(std::make_unique<detail::SpectralSplitWorkspace>())
    {
        if (exact_plane_stress && k_epsilon <= 0.0)
            mfem_error("SpectralSplitDamagedElasticityIntegrator: exact plane stress needs k_epsilon > 0.");
    }

    SpectralSplitDamagedElasticityIntegrator::~SpectralSplitDamagedElasticityIntegrator() = default;

    void SpectralSplitDamagedElasticityIntegrator::PrepareElement(const FiniteElement &el, ElementTransformation &Tr)
    {
        const int dof = el.GetDof();
        const int dim = el.GetDim();
        const int str_comp = detail::NumStrainComponents(dim);

        dshape.SetSize(dof, dim);
        gshape.SetSize(dof, dim);
        shape.SetSize(dof);
        strain.SetSize(str_comp);
        stress.SetSize(str_comp);
        detail::GatherElementValues(*damage_gf, *damage_fes, Tr.ElementNo, eldofs, eldofdamage);
    }

    real_t SpectralSplitDamagedElasticityIntegrator::PointDegradation(ElementTransformation &Tr, const IntegrationPoint &ip) const
    {
        if (damage_flag != nullptr && damage_flag->Eval(Tr, ip) == 0.0)
        {
            return 1.0;
        }
        return detail::Degradation(InnerProduct(shape, eldofdamage), k_epsilon);
    }

    real_t SpectralSplitDamagedElasticityIntegrator::GetElementEnergy(const FiniteElement &el, ElementTransformation &Tr, const Vector &elfun)
    {
        const int dim = el.GetDim();
        PrepareElement(el, Tr);
        C.SetSize(detail::NumStrainComponents(dim)); // Unused: no tangent is requested.

        const IntegrationRule &ir = detail::IntRuleOrDefault(GetIntegrationRule(el, Tr), el, Tr);

        real_t lambda(0.0), mu(0.0), psi_plus(0.0), psi_minus(0.0);
        real_t energy = 0.0;
        for (int i = 0; i < ir.GetNPoints(); i++)
        {
            const IntegrationPoint &ip = ir.IntPoint(i);

            el.CalcDShape(ip, dshape);
            Tr.SetIntPoint(&ip);
            el.CalcPhysShape(Tr, shape);
            Mult(dshape, Tr.InverseJacobian(), gshape);

            if (i == 0)
            {
                detail::SpectralSplitLame(young_mod->Eval(Tr, ip), poisson_ratio->Eval(Tr, ip), dim, planeApprox, exact_plane_stress, lambda, mu);
            }
            const real_t g = PointDegradation(Tr, ip);

            detail::VoigtStrain(gshape, dim, elfun, strain);
            ShiftStrain(Tr, ip, strain);
            detail::SplitStressTangent(*split, dim, exact_plane_stress ? 1 : 0, strain, lambda, mu, g, false, stress, C, psi_plus, psi_minus);

            energy +=ip.weight * Tr.Weight() * (g * psi_plus + psi_minus);
        }
        return energy;
    }

    void SpectralSplitDamagedElasticityIntegrator::AssembleElementVector(const FiniteElement &el, ElementTransformation &Tr, const Vector &elfun, Vector &elvect)
    {
        const int dof = el.GetDof();
        const int dim = el.GetDim();
        const int str_comp = detail::NumStrainComponents(dim);
        PrepareElement(el, Tr);
        C.SetSize(str_comp); // Unused: no tangent is requested.
        B.SetSize(str_comp, dof * dim);
        B = 0.0;
        elvect.SetSize(dof * dim);
        elvect = 0.0;

        const IntegrationRule &ir = detail::IntRuleOrDefault(GetIntegrationRule(el, Tr), el, Tr);

        real_t lambda(0.0), mu(0.0), psi_plus(0.0), psi_minus(0.0);
        for (int i = 0; i < ir.GetNPoints(); i++)
        {
            const IntegrationPoint &ip = ir.IntPoint(i);

            el.CalcDShape(ip, dshape);
            Tr.SetIntPoint(&ip);
            el.CalcPhysShape(Tr, shape);
            Mult(dshape, Tr.InverseJacobian(), gshape);

            if (i == 0)
            {
                detail::SpectralSplitLame(young_mod->Eval(Tr, ip), poisson_ratio->Eval(Tr, ip), dim, planeApprox, exact_plane_stress, lambda, mu);
            }
            const real_t g = PointDegradation(Tr, ip);

            detail::VoigtStrain(gshape, dim, elfun, strain);
            ShiftStrain(Tr, ip, strain);
            detail::SplitStressTangent(*split, dim, exact_plane_stress ? 1 : 0, strain, lambda, mu, g, false, stress, C, psi_plus, psi_minus);

            detail::FillStrainDisplacement(gshape, dim, B);
            B.AddMultTranspose(stress, elvect, ip.weight * Tr.Weight());
        }
    }

    void SpectralSplitDamagedElasticityIntegrator::AssembleElementGrad(const FiniteElement &el, ElementTransformation &Tr, const Vector &elfun, DenseMatrix &elmat)
    {
        const int dof = el.GetDof();
        const int dim = el.GetDim();
        const int str_comp = detail::NumStrainComponents(dim);
        PrepareElement(el, Tr);
        C.SetSize(str_comp);
        B.SetSize(str_comp, dof * dim);
        CB.SetSize(str_comp, dof * dim);
        elmat_input.SetSize(dof * dim);
        B = 0.0;
        elmat.SetSize(dof * dim);
        elmat = 0.0;

        const IntegrationRule &ir = detail::IntRuleOrDefault(GetIntegrationRule(el, Tr), el, Tr);

        real_t lambda(0.0), mu(0.0), psi_plus(0.0), psi_minus(0.0);
        for (int i = 0; i < ir.GetNPoints(); i++)
        {
            const IntegrationPoint &ip = ir.IntPoint(i);

            el.CalcDShape(ip, dshape);
            Tr.SetIntPoint(&ip);
            el.CalcPhysShape(Tr, shape);
            Mult(dshape, Tr.InverseJacobian(), gshape);

            if (i == 0)
            {
                detail::SpectralSplitLame(young_mod->Eval(Tr, ip), poisson_ratio->Eval(Tr, ip), dim, planeApprox, exact_plane_stress, lambda, mu);
            }
            const real_t g = PointDegradation(Tr, ip);

            detail::VoigtStrain(gshape, dim, elfun, strain);
            ShiftStrain(Tr, ip, strain);
            detail::SplitStressTangent(*split, dim, exact_plane_stress ? 1 : 0, strain, lambda, mu, g, true, stress, C, psi_plus, psi_minus);

            detail::FillStrainDisplacement(gshape, dim, B);
            Mult(C, B, CB);
            MultAtB(B, CB, elmat_input);
            elmat.Add(ip.weight * Tr.Weight(), elmat_input);
        }
    }

    SpectralSplitDamagedPressureElasticityIntegrator::SpectralSplitDamagedPressureElasticityIntegrator(
        Coefficient &e, Coefficient &nu, Coefficient &pressure_coeff, real_t k_eps, GridFunction &damage_gridfunc,
        FiniteElementSpace *damage_fespace, int plane_approximation, Coefficient *damage_flag_coeff, PlaneStressSplit plane_stress_split)
        : SpectralSplitDamagedElasticityIntegrator(e, nu, k_eps, damage_gridfunc, damage_fespace, plane_approximation, damage_flag_coeff, plane_stress_split),
          pressure(&pressure_coeff)
    {
    }

    // eps* = eps - a I on the normal components, a = p (1 - 2 nu)/E.
    void SpectralSplitDamagedPressureElasticityIntegrator::ShiftStrain(ElementTransformation &Tr, const IntegrationPoint &ip, Vector &voigt_strain) const
    {
        const int dim = (voigt_strain.Size() == 6) ? 3 : (voigt_strain.Size() == 3 ? 2 : 1);
        if (dim == 2 && planeApprox == 0)
            mfem_error("SpectralSplitDamagedPressureElasticityIntegrator: pressure is not implemented for plane strain.");
        const real_t E = young_mod->Eval(Tr, ip);
        const real_t NU = poisson_ratio->Eval(Tr, ip);
        const real_t a = pressure->Eval(Tr, ip) * (1.0 - 2.0 * NU) / E;
        for (int i = 0; i < dim; i++)
        {
            voigt_strain(i) -= a;
        }
    }

    //------------------------------------------------------------------------------------------------------------
    //------------------------------------------------------------------------------------------------------------
    // Regularized variational fracture nonlinear form integrators end here.
    //------------------------------------------------------------------------------------------------------------
    //------------------------------------------------------------------------------------------------------------
}
