//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------
// Shock sensor for DG discretizations of the compressible Euler equations.
//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------

#ifndef MFEMPLUS_COMPRESSIBLEFLOW_SHOCK_SENSOR
#define MFEMPLUS_COMPRESSIBLEFLOW_SHOCK_SENSOR

#include "mfem.hpp"

#include <map>
#include <memory>

namespace mfemplus
{

   /**
    * @brief Persson–Peraire modal-decay shock sensor on a DG (L2) space, state u = (ρ, ρu, E).
    *
    * Per element, for a scalar field f (density or pressure) of polynomial order p:
    *   s_e = log10( ‖f - Π_{p-1} f‖² / ‖f‖² )
    * where Π_{p-1} is the L2 projection onto the polynomials of order p-1 on the element (P_{p-1} on
    * simplices, Q_{p-1} on squares and cubes) and the norms are the element L2 norms. This is the energy
    * fraction in the highest modes. It is computed by quadrature and local projection, so it works for any
    * L2 basis and every element geometry, without a modal (Legendre/Dubiner) basis. For the pressure, f is
    * sampled at the quadrature points.
    *
    * The smoothness is mapped to a viscosity per element with the sine ramp of Persson and Peraire
    *   a = 0                                  if s < s0 - κ
    *       ½ (1 + sin(π (s - s0)/(2κ)))       if s0 - κ ≤ s ≤ s0 + κ
    *       1                                  if s > s0 + κ
    *   ε_e = a ε0 (h_e / p) λ_e
    * with h_e = Mesh::GetElementSize(e, 0) and λ_e the maximum of |u| + c at the quadrature points. The ε
    * is meant to multiply the diffusive flux in ArtificialViscosityIntegrator.
    *
    * Persson and Peraire suggest s0 ~ 1/p⁴ for the energy fraction, i.e. s0 = -4 log10(p), and κ of order one.
    * The values depend on the problem and the smoothness measure, so s0 and κ are inputs.
    *
    * @note Element-local, but Update() must be called on all ranks (it calls ExchangeFaceNbrData() on the
    * viscosity so that ArtificialViscosityIntegrator can read the neighbor values on shared faces).
    * @note For p = 0 an element has no modes to compare, so s = -300 and ε = 0.
    * @note Not thread-safe. Update() uses cached work data.
    */
   class PerssonPeraireSensor
   {
   public:
      enum class Variable
      {
         Density,
         Pressure
      };

   protected:
      const mfem::ParFiniteElementSpace &fes; // vector DG space, vdim = dim + 2
      const mfem::real_t gamma;               // specific heat ratio, γ
      const Variable variable;                // scalar field that is tested
      const mfem::real_t s0, kappa, eps0;     // threshold, ramp half-width, viscosity scale
      const mfem::real_t small_dens;          // density floor for the wave speed
      const int int_order_offset;             // quadrature order = 2p + int_order_offset
      const int dim;                          // spatial dimension
      const int nvar;                         // dim + 2

      std::unique_ptr<mfem::FiniteElementCollection> ccoll; // order 0 L2, one value per element
      std::unique_ptr<mfem::ParFiniteElementSpace> cfes;
      mfem::ParGridFunction smooth; // s_e
      mfem::ParGridFunction visc;   // ε_e

      // L2 collections of order p-1 used for the truncated projection, keyed by p-1
      std::map<int, std::unique_ptr<mfem::L2_FECollection>> low_coll;

      // work data
      mfem::Array<int> vdofs;
      mfem::Vector el_u, shape, shape_lo, state, rhs, coef, fq, wq;
      mfem::DenseMatrix lo_mass, shape_lo_q;

   public:
      /**
       * @brief Constructor
       * @param fes vector DG space of the state, vdim = dim + 2, must outlive the sensor
       * @param gamma specific heat ratio γ
       * @param variable scalar field the sensor is applied to
       * @param s0 smoothness threshold (log10 of the energy fraction in the highest modes)
       * @param kappa half-width of the ramp, > 0
       * @param eps0 scale of the maximal viscosity ε0 in ε = ε0 (h/p) λ
       * @param small_dens density floor used in the wave speed
       * @param int_order_offset quadrature order is 2p + int_order_offset
       */
      PerssonPeraireSensor(const mfem::ParFiniteElementSpace &fes, mfem::real_t gamma,
                           Variable variable, mfem::real_t s0, mfem::real_t kappa,
                           mfem::real_t eps0 = 1.0, mfem::real_t small_dens = 1e-12,
                           int int_order_offset = 1);

      /**
       * @brief Recompute s_e and ε_e from the state. Collective.
       * @param u state (ρ, ρu, E) in the space given to the constructor
       * @return number of local elements with ε > 0, local to the MPI rank
       */
      int Update(const mfem::ParGridFunction &u);

      /// Smoothness s_e, one value per element (valid after Update())
      const mfem::ParGridFunction &GetSmoothness() const { return smooth; }

      /// Viscosity ε_e, one value per element, with face-neighbor data (valid after Update())
      const mfem::ParGridFunction &GetViscosity() const { return visc; }
   };

   /**
    * @brief KXRCF troubled-cell indicator (Krivodonova, Xin, Remacle, Chevaugeon, Flaherty 2004) on a DG (L2)
    * space, state u = (ρ, ρu, E).
    *
    * Per element K and for q = ρ and q = E:
    *   I_K = |∫_{∂K⁻} (q_K - q_nbr) ds| / (h_K^{(p+1)/2} |∂K⁻| ‖q_K‖_∞)
    * where ∂K⁻ is the inflow part of the boundary of K (the face quadrature points where the velocity of
    * K's own trace has v·n_K < -1e-8 |v| |n_K|, n_K outward; the tolerance keeps faces tangential to the flow out
    * of ∂K⁻, where round-off would otherwise decide), q_nbr the trace of the neighbor, h_K = Mesh::GetElementSize(e, 0)
    * and ‖q_K‖_∞ the maximum of |q| at the element's volume quadrature points. The indicator is the maximum
    * over ρ and E, and K is troubled if I_K > threshold (1 in the paper). Near a discontinuity the face jump is
    * O(1) and I_K grows like h^{-(p+1)/2}; in smooth flow the jump is O(h^{p+1}) and I_K → 0.
    *
    * Only interior faces are used (boundary faces contribute nothing). An element without an inflow face
    * has I_K = 0.
    *
    * @note The faces are the ones the DG operator couples (NonlinearForm::Mult and ParNonlinearForm::Mult):
    * local interior faces, including nonconforming slave faces, and shared faces. Works on conforming and
    * nonconforming (NC AMR) meshes. The per-element data has the size of the mesh at Update() time.
    * @note h_K is dimensional, so the scaling and the threshold depend on the length unit.
    * @note Update() is collective (exchanges the face-neighbor data of u).
    * @note Not thread-safe. Update() uses cached work data.
    */
   class KXRCFIndicator
   {
   protected:
      const mfem::ParFiniteElementSpace &fes; // vector DG space, vdim = dim + 2
      const mfem::real_t threshold;           // troubled if I_K > threshold
      const int int_order_offset;             // quadrature order = 2p + int_order_offset
      const int dim;                          // spatial dimension
      const int nvar;                         // dim + 2

      mfem::Vector indicator;        // I_K, one per local element
      mfem::Array<bool> troubled;    // I_K > threshold
      mfem::Vector jump, area, qmax; // ∫(q_K - q_nbr) per (element, ρ/E), |∂K⁻|, ‖q_K‖_∞ per (element, ρ/E)

      // work data
      mfem::Array<int> vdofs1, vdofs2;
      mfem::Vector el_u1, el_u2, shape1, shape2, state1, state2, nor;

      // Adds the contribution of one face to the elements e1 (local) and e2 (local, or -1 if not accumulated)
      void AddFace(mfem::FaceElementTransformations &Tr, const mfem::FiniteElement &fe1,
                   const mfem::FiniteElement &fe2, const mfem::Vector &u1, const mfem::Vector &u2, int e1, int e2);

   public:
      /**
       * @brief Constructor
       * @param fes vector DG space of the state, vdim = dim + 2, must outlive the indicator
       * @param threshold an element is troubled if I_K > threshold
       * @param int_order_offset quadrature order is 2p + int_order_offset
       */
      KXRCFIndicator(const mfem::ParFiniteElementSpace &fes, mfem::real_t threshold = 1.0,
                     int int_order_offset = 1);

      /**
       * @brief Recompute I_K and the troubled flags from the state. Collective.
       * @param u state (ρ, ρu, E) in the space given to the constructor
       * @return number of local troubled elements, local to the MPI rank
       */
      int Update(const mfem::ParGridFunction &u);

      /// I_K, one value per local element (valid after Update())
      const mfem::Vector &GetIndicator() const { return indicator; }

      /// Troubled flags, one per local element (valid after Update())
      const mfem::Array<bool> &GetTroubled() const { return troubled; }
   };

} // namespace mfemplus

#endif // MFEMPLUS_COMPRESSIBLEFLOW_SHOCK_SENSOR
