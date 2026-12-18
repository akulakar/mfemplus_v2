//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------
// Artificial viscosity (diffusive flux on the conserved variables) for DG discretizations.
//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------

#include "mfemplus/FluidMechanics/CompressibleFlow/artificial_viscosity.hpp"

#include <algorithm>

using namespace std;
using namespace mfem;

namespace mfemplus
{

   ArtificialViscosityIntegrator::ArtificialViscosityIntegrator(const ParGridFunction &eps_,
                                                                int num_equations_, real_t penalty_,
                                                                int int_order_offset_, real_t sign_)
       : eps(eps_), num_equations(num_equations_), penalty(penalty_),
         int_order_offset(int_order_offset_), sign(sign_)
   {
      MFEM_VERIFY(penalty > 0.0, "ArtificialViscosityIntegrator: penalty must be positive.");
   }

   real_t ArtificialViscosityIntegrator::Eps(int e)
   {
      const ParFiniteElementSpace &pfes = *eps.ParFESpace();
      const int ne = pfes.GetNE();
      if (e < ne)
      {
         return eps(e);
      }
      // Shared face: index into the face-neighbor data
      pfes.GetFaceNbrElementVDofs(e - ne, nbr_vdofs);
      return eps.FaceNbrData()(nbr_vdofs[0]);
   }

   void ArtificialViscosityIntegrator::AssembleElementVector(const FiniteElement &el,
                                                             ElementTransformation &Tr,
                                                             const Vector &elfun, Vector &elvect)
   {
      const int dof = el.GetDof();
      const int sdim = Tr.GetSpaceDim();

      dshape.SetSize(dof, sdim);
      grad1.SetSize(num_equations, sdim);

      elvect.SetSize(dof * num_equations);
      elvect = 0.0;

      const real_t e_el = eps(Tr.ElementNo);
      if (e_el == 0.0)
      {
         return;
      }

      const DenseMatrix elfun_mat(elfun.GetData(), dof, num_equations);
      DenseMatrix elvect_mat(elvect.GetData(), dof, num_equations);

      const IntegrationRule &ir = IntRules.Get(el.GetGeomType(), 2 * el.GetOrder() + int_order_offset);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetIntPoint(&ip);
         el.CalcPhysDShape(Tr, dshape);

         // ∇u, num_equations x sdim
         MultAtB(elfun_mat, dshape, grad1);

         // -(ε∇u, ∇v)
         AddMult_a_ABt(-sign * ip.weight * Tr.Weight() * e_el, dshape, grad1, elvect_mat);
      }
   }

   void ArtificialViscosityIntegrator::AssembleFaceVector(const FiniteElement &el1,
                                                          const FiniteElement &el2,
                                                          FaceElementTransformations &Tr,
                                                          const Vector &elfun, Vector &elvect)
   {
      const int dof1 = el1.GetDof();
      const int dof2 = (Tr.Elem2No >= 0) ? el2.GetDof() : 0;

      elvect.SetSize((dof1 + dof2) * num_equations);
      elvect = 0.0;
      if (dof2 == 0)
      {
         return; // boundary face
      }

      const int sdim = Tr.GetSpaceDim();
      shape1.SetSize(dof1);
      shape2.SetSize(dof2);
      dshape1.SetSize(dof1, sdim);
      dshape2.SetSize(dof2, sdim);
      grad1.SetSize(num_equations, sdim);
      grad2.SetSize(num_equations, sdim);
      nor.SetSize(sdim);
      fl.SetSize(num_equations);
      jump.SetSize(num_equations);

      const real_t eps1 = Eps(Tr.Elem1No);
      const real_t eps2 = Eps(Tr.Elem2No);
      if (eps1 == 0.0 && eps2 == 0.0)
      {
         return;
      }
      const real_t eps_avg = 0.5 * (eps1 + eps2);

      const DenseMatrix elfun1(elfun.GetData(), dof1, num_equations);
      const DenseMatrix elfun2(elfun.GetData() + dof1 * num_equations, dof2, num_equations);
      DenseMatrix elvect1(elvect.GetData(), dof1, num_equations);
      DenseMatrix elvect2(elvect.GetData() + dof1 * num_equations, dof2, num_equations);

      const int pmax = max(el1.GetOrder(), el2.GetOrder());
      const IntegrationRule &ir = IntRules.Get(Tr.GetGeometryType(), 2 * pmax + int_order_offset);

      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetAllIntPoints(&ip);

         // Normal out of element 1, scaled by the face measure. In 1D it is ±1.
         if (sdim == 1)
         {
            nor(0) = 2 * Tr.GetElement1IntPoint().x - 1.0;
         }
         else
         {
            CalcOrtho(Tr.Jacobian(), nor);
         }

         el1.CalcShape(Tr.GetElement1IntPoint(), shape1);
         el2.CalcShape(Tr.GetElement2IntPoint(), shape2);
         el1.CalcPhysDShape(*Tr.Elem1, dshape1);
         el2.CalcPhysDShape(*Tr.Elem2, dshape2);

         // Jump of the state and gradients on each side
         MultAtB(elfun1, dshape1, grad1);
         MultAtB(elfun2, dshape2, grad2);
         for (int k = 0; k < num_equations; k++)
         {
            real_t u1 = 0.0, u2 = 0.0, g1n = 0.0, g2n = 0.0;
            for (int i = 0; i < dof1; i++)
            {
               u1 += elfun1(i, k) * shape1(i);
            }
            for (int i = 0; i < dof2; i++)
            {
               u2 += elfun2(i, k) * shape2(i);
            }
            for (int d = 0; d < sdim; d++)
            {
               g1n += grad1(k, d) * nor(d);
               g2n += grad2(k, d) * nor(d);
            }
            jump(k) = u1 - u2;
            fl(k) = 0.5 * (eps1 * g1n + eps2 * g2n); // {ε∇u}·n
         }

         // Penalty σ/h ≈ σ0 (p+1)² |nor|² (1/w1 + 1/w2)/2
         real_t nor2 = 0.0;
         for (int d = 0; d < sdim; d++)
         {
            nor2 += nor(d) * nor(d);
         }
         const real_t pen = penalty * (pmax + 1) * (pmax + 1) * nor2 * 0.5 *
                            (1.0 / Tr.Elem1->Weight() + 1.0 / Tr.Elem2->Weight());

         const real_t w = sign * ip.weight;
         for (int k = 0; k < num_equations; k++)
         {
            // <{ε∇u}·n - σ{ε}/h [u], [v]>
            const real_t f = fl(k) - pen * eps_avg * jump(k);
            for (int i = 0; i < dof1; i++)
            {
               real_t dvn = 0.0; // ∇v·n
               for (int d = 0; d < sdim; d++)
               {
                  dvn += dshape1(i, d) * nor(d);
               }
               // + <{ε∇v}·n, [u]> with v on element 1
               elvect1(i, k) += w * (f * shape1(i) + 0.5 * eps1 * dvn * jump(k));
            }
            for (int i = 0; i < dof2; i++)
            {
               real_t dvn = 0.0;
               for (int d = 0; d < sdim; d++)
               {
                  dvn += dshape2(i, d) * nor(d);
               }
               // [v] = -v on element 2
               elvect2(i, k) += w * (-f * shape2(i) + 0.5 * eps2 * dvn * jump(k));
            }
         }
      }
   }

} // namespace mfemplus
