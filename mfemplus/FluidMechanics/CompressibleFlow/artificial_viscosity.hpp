//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------
// Artificial viscosity (diffusive flux on the conserved variables) for DG discretizations.
//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------

#ifndef MFEMPLUS_COMPRESSIBLEFLOW_ARTIFICIAL_VISCOSITY
#define MFEMPLUS_COMPRESSIBLEFLOW_ARTIFICIAL_VISCOSITY

#include "mfem.hpp"

namespace mfemplus
{

   /**
    * @brief Artificial viscosity for a system of conservation laws on a DG (L2) space: the diffusive flux
    * ε_e ∇u on every component of the conserved state u (any vdim), with ε_e piecewise constant per element,
    * e.g. from PerssonPeraireSensor::GetViscosity().
    *
    * Discretizes ∂u/∂t = ... + ∇·(ε ∇u) with the symmetric interior penalty method. Per component, with
    * [w] = w⁻ - w⁺, {w} = (w⁻ + w⁺)/2 and the normal n pointing out of the first element:
    *   (v, ∂u/∂t) = -(ε∇u, ∇v) + <{ε∇u}·n, [v]> + <{ε∇v}·n, [u]> - <σ {ε}/h [u], [v]>
    * The penalty is σ/h ≈ σ0 (p+1)² |nor|² (1/w₁ + 1/w₂)/2, where w₁, w₂ are the transformation weights of
    * the two elements at the face point (σ0 = penalty).
    *
    * @note The sign convention is that of mfem::HyperbolicFormIntegrator (sign = 1): the form is the
    * right-hand side of M du/dt = form(u). Add this integrator to the same ParNonlinearForm, with
    * AddDomainIntegrator() and AddInteriorFaceIntegrator(). Faces on the boundary are not handled (zero
    * contribution), which is a homogeneous Neumann condition for the viscous flux.
    * @note The integrator is conservative, the element sums of the right-hand side vanish for every component.
    * @note Only AssembleElementVector() and AssembleFaceVector() are implemented, so use it with explicit
    * time integration. The explicit time step is limited by dt ~ h²/ε in addition to the CFL condition.
    * @note ε is read from a piecewise constant (order 0 L2) ParGridFunction. Its face-neighbor data must be
    * current on shared faces (PerssonPeraireSensor::Update() does it). The grid function is held by
    * reference and must outlive the integrator.
    * @note Not thread-safe. The assembly uses cached work data.
    */
   class ArtificialViscosityIntegrator : public mfem::NonlinearFormIntegrator
   {
   protected:
      const mfem::ParGridFunction &eps; // ε_e, order 0 L2
      const int num_equations;          // number of components
      const mfem::real_t penalty;       // σ0
      const int int_order_offset;       // quadrature order = 2p + int_order_offset
      const mfem::real_t sign;          // 1 for the right-hand side convention

      mfem::Vector shape1, shape2, nor, fl, jump;
      mfem::DenseMatrix dshape, dshape1, dshape2, grad1, grad2;
      mfem::Array<int> nbr_vdofs;

      // ε of the element with index e as given by FaceElementTransformations::Elem2No
      // (local, or NumElements + neighbor index on a shared face)
      mfem::real_t Eps(int e);

   public:
      /**
       * @brief Constructor
       * @param eps element viscosity (order 0 L2), must outlive the integrator
       * @param num_equations number of components of the state, vdim of the space
       * @param penalty interior penalty parameter σ0, > 0
       * @param int_order_offset quadrature order is 2p + int_order_offset
       * @param sign 1 for the right-hand side convention of HyperbolicFormIntegrator, -1 for the residual
       */
      ArtificialViscosityIntegrator(const mfem::ParGridFunction &eps, int num_equations,
                                    mfem::real_t penalty = 1.0, int int_order_offset = 1,
                                    mfem::real_t sign = 1.0);

      /// Implements -(ε∇u, ∇v)
      void AssembleElementVector(const mfem::FiniteElement &el, mfem::ElementTransformation &Tr,
                                 const mfem::Vector &elfun, mfem::Vector &elvect) override;

      /// Implements the interior face terms, zero on boundary faces
      void AssembleFaceVector(const mfem::FiniteElement &el1, const mfem::FiniteElement &el2,
                              mfem::FaceElementTransformations &Tr, const mfem::Vector &elfun,
                              mfem::Vector &elvect) override;
   };

} // namespace mfemplus

#endif // MFEMPLUS_COMPRESSIBLEFLOW_ARTIFICIAL_VISCOSITY
