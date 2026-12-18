//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------
// Shock sensor for DG discretizations of the compressible Euler equations.
//------------------------------------------------------------------------------------------------------------
//------------------------------------------------------------------------------------------------------------

#include "mfemplus/FluidMechanics/CompressibleFlow/shock_sensor.hpp"

#include <algorithm>
#include <cmath>

using namespace std;
using namespace mfem;

namespace mfemplus
{

   PerssonPeraireSensor::PerssonPeraireSensor(const ParFiniteElementSpace &fes_, real_t gamma_,
                                              Variable variable_, real_t s0_, real_t kappa_,
                                              real_t eps0_, real_t small_dens_, int int_order_offset_)
       : fes(fes_), gamma(gamma_), variable(variable_), s0(s0_), kappa(kappa_), eps0(eps0_),
         small_dens(small_dens_), int_order_offset(int_order_offset_),
         dim(fes_.GetParMesh()->Dimension()), nvar(fes_.GetVDim())
   {
      MFEM_VERIFY(nvar == dim + 2, "PerssonPeraireSensor: the space must have vdim = dim + 2.");
      MFEM_VERIFY(kappa > 0.0, "PerssonPeraireSensor: kappa must be positive.");
      MFEM_VERIFY(gamma > 1.0, "PerssonPeraireSensor: gamma must be larger than 1.");

      ccoll.reset(new L2_FECollection(0, dim));
      cfes.reset(new ParFiniteElementSpace(fes_.GetParMesh(), ccoll.get()));
      smooth.SetSpace(cfes.get());
      visc.SetSpace(cfes.get());
      smooth = -300.0;
      visc = 0.0;
   }

   int PerssonPeraireSensor::Update(const ParGridFunction &u)
   {
      MFEM_VERIFY(u.ParFESpace() == &fes, "PerssonPeraireSensor::Update: u is not in the sensor space.");

      ParMesh *pmesh = fes.GetParMesh();
      const real_t pi = acos(-1.0);
      int nvisc = 0;

      for (int e = 0; e < fes.GetNE(); e++)
      {
         const FiniteElement &fe = *fes.GetFE(e);
         const int p = fe.GetOrder();
         const int dof = fe.GetDof();

         if (p == 0)
         {
            smooth(e) = -300.0;
            visc(e) = 0.0;
            continue;
         }

         ElementTransformation &Tr = *fes.GetElementTransformation(e);
         const IntegrationRule &ir = IntRules.Get(fe.GetGeomType(), 2 * p + int_order_offset);
         const int nq = ir.GetNPoints();

         // Lower order space, order p-1
         auto it = low_coll.find(p - 1);
         if (it == low_coll.end())
         {
            it = low_coll.emplace(p - 1, unique_ptr<L2_FECollection>(
                                             new L2_FECollection(p - 1, dim, BasisType::GaussLegendre)))
                     .first;
         }
         const FiniteElement &fe_lo = *it->second->FiniteElementForGeometry(fe.GetGeomType());
         const int dof_lo = fe_lo.GetDof();

         // Element dofs, component blocks of length dof
         fes.GetElementVDofs(e, vdofs);
         u.GetSubVector(vdofs, el_u);
         const DenseMatrix elfun(el_u.GetData(), dof, nvar);

         shape.SetSize(dof);
         shape_lo.SetSize(dof_lo);
         state.SetSize(nvar);
         fq.SetSize(nq);
         wq.SetSize(nq);
         shape_lo_q.SetSize(dof_lo, nq);
         lo_mass.SetSize(dof_lo);
         lo_mass = 0.0;
         rhs.SetSize(dof_lo);
         rhs = 0.0;

         real_t lambda = 0.0; // maximum of |u| + c
         for (int q = 0; q < nq; q++)
         {
            const IntegrationPoint &ip = ir.IntPoint(q);
            Tr.SetIntPoint(&ip);
            const real_t w = ip.weight * Tr.Weight();

            fe.CalcShape(ip, shape);
            elfun.MultTranspose(shape, state);

            const real_t rho = max(state(0), small_dens);
            real_t m2 = 0.0;
            for (int d = 0; d < dim; d++)
            {
               m2 += state(1 + d) * state(1 + d);
            }
            const real_t pres = (gamma - 1.0) * (state(dim + 1) - 0.5 * m2 / rho);
            const real_t c = sqrt(gamma * max(pres, 0.0) / rho);
            lambda = max(lambda, sqrt(m2) / rho + c);

            fq(q) = (variable == Variable::Density) ? state(0) : pres;
            wq(q) = w;

            fe_lo.CalcShape(ip, shape_lo);
            for (int i = 0; i < dof_lo; i++)
            {
               shape_lo_q(i, q) = shape_lo(i);
               rhs(i) += w * fq(q) * shape_lo(i);
               for (int j = 0; j < dof_lo; j++)
               {
                  lo_mass(i, j) += w * shape_lo(i) * shape_lo(j);
               }
            }
         }

         // Projection of f onto the order p-1 space, c = M⁻¹ rhs
         coef.SetSize(dof_lo);
         DenseMatrixInverse minv(lo_mass, true);
         minv.Mult(rhs, coef);

         // ‖f - Πf‖² and ‖f‖², evaluated directly to avoid cancellation
         real_t num = 0.0, den = 0.0;
         for (int q = 0; q < nq; q++)
         {
            real_t fl = 0.0;
            for (int i = 0; i < dof_lo; i++)
            {
               fl += coef(i) * shape_lo_q(i, q);
            }
            const real_t diff = fq(q) - fl;
            num += wq(q) * diff * diff;
            den += wq(q) * fq(q) * fq(q);
         }

         const real_t s = (den > 0.0) ? log10(max(num / den, 1e-300)) : -300.0;
         smooth(e) = s;

         // Sine ramp
         real_t a;
         if (s < s0 - kappa)
         {
            a = 0.0;
         }
         else if (s > s0 + kappa)
         {
            a = 1.0;
         }
         else
         {
            a = 0.5 * (1.0 + sin(0.5 * pi * (s - s0) / kappa));
         }

         const real_t h = pmesh->GetElementSize(&Tr, 0);
         visc(e) = a * eps0 * h / p * lambda;
         if (visc(e) > 0.0)
         {
            nvisc++;
         }
      }

      visc.ExchangeFaceNbrData();
      return nvisc;
   }

   KXRCFIndicator::KXRCFIndicator(const ParFiniteElementSpace &fes_, real_t threshold_, int int_order_offset_)
       : fes(fes_), threshold(threshold_), int_order_offset(int_order_offset_),
         dim(fes_.GetParMesh()->Dimension()), nvar(fes_.GetVDim())
   {
      MFEM_VERIFY(nvar == dim + 2, "KXRCFIndicator: the space must have vdim = dim + 2.");
      MFEM_VERIFY(threshold > 0.0, "KXRCFIndicator: the threshold must be positive.");
   }

   void KXRCFIndicator::AddFace(FaceElementTransformations &Tr, const FiniteElement &fe1,
                                const FiniteElement &fe2, const Vector &u1, const Vector &u2, int e1, int e2)
   {
      const int NE = fes.GetNE();
      const int dof1 = fe1.GetDof(), dof2 = fe2.GetDof();
      const int iE = dim + 1;
      shape1.SetSize(dof1);
      shape2.SetSize(dof2);
      state1.SetSize(nvar);
      state2.SetSize(nvar);
      nor.SetSize(dim);

      const int order = 2 * max(fe1.GetOrder(), fe2.GetOrder()) + int_order_offset;
      const IntegrationRule &ir = IntRules.Get(Tr.GetGeometryType(), order);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         Tr.SetAllIntPoints(&ip);
         fe1.CalcShape(Tr.GetElement1IntPoint(), shape1);
         fe2.CalcShape(Tr.GetElement2IntPoint(), shape2);
         for (int v = 0; v < nvar; v++)
         {
            real_t s1 = 0.0, s2 = 0.0;
            for (int j = 0; j < dof1; j++)
            {
               s1 += shape1(j) * u1(v * dof1 + j);
            }
            for (int j = 0; j < dof2; j++)
            {
               s2 += shape2(j) * u2(v * dof2 + j);
            }
            state1(v) = s1;
            state2(v) = s2;
         }

         // Normal from element 1 to element 2 (not unit, only its direction is used)
         if (dim == 1)
         {
            nor(0) = 2.0 * Tr.GetElement1IntPoint().x - 1.0;
         }
         else
         {
            CalcOrtho(Tr.Jacobian(), nor);
         }
         real_t mn1 = 0.0, mn2 = 0.0; // ρ v·n of both traces (ρ > 0, so the sign of v·n)
         real_t m1 = 0.0, m2 = 0.0, nn = 0.0;
         for (int i = 0; i < dim; i++)
         {
            mn1 += state1(1 + i) * nor(i);
            mn2 += state2(1 + i) * nor(i);
            m1 += state1(1 + i) * state1(1 + i);
            m2 += state2(1 + i) * state2(1 + i);
            nn += nor(i) * nor(i);
         }
         // Faces tangential to the flow (|v·n| at round-off level relative to |v|) are not inflow faces.
         // Otherwise they join ∂K⁻ at random and change |∂K⁻|, so that I_K depends on round-off.
         const real_t tol1 = 1e-8 * sqrt(m1 * nn), tol2 = 1e-8 * sqrt(m2 * nn);
         const real_t w = ip.weight * Tr.Weight();

         // Inflow into element 1: v1·n < 0; into element 2: v2·(-n) < 0
         if (mn1 < -tol1)
         {
            jump(e1) += w * (state1(0) - state2(0));
            jump(e1 + NE) += w * (state1(iE) - state2(iE));
            area(e1) += w;
         }
         if (e2 >= 0 && mn2 > tol2)
         {
            jump(e2) += w * (state2(0) - state1(0));
            jump(e2 + NE) += w * (state2(iE) - state1(iE));
            area(e2) += w;
         }
      }
   }

   int KXRCFIndicator::Update(const ParGridFunction &u)
   {
      MFEM_VERIFY(u.ParFESpace() == &fes, "KXRCFIndicator::Update: u is not in the indicator space.");

      ParMesh *pmesh = fes.GetParMesh();
      const int NE = fes.GetNE();
      const int iE = dim + 1;

      indicator.SetSize(NE);
      troubled.SetSize(NE);
      jump.SetSize(2 * NE);
      area.SetSize(NE);
      qmax.SetSize(2 * NE);
      jump = 0.0;
      area = 0.0;
      qmax = 0.0;

      // ‖q_K‖_∞ at the volume quadrature points
      for (int e = 0; e < NE; e++)
      {
         const FiniteElement &fe = *fes.GetFE(e);
         const int dof = fe.GetDof();
         const IntegrationRule &ir = IntRules.Get(fe.GetGeomType(), 2 * fe.GetOrder() + int_order_offset);
         fes.GetElementVDofs(e, vdofs1);
         u.GetSubVector(vdofs1, el_u1);
         shape1.SetSize(dof);
         for (int q = 0; q < ir.GetNPoints(); q++)
         {
            fe.CalcShape(ir.IntPoint(q), shape1);
            real_t r = 0.0, E = 0.0;
            for (int j = 0; j < dof; j++)
            {
               r += shape1(j) * el_u1(j);
               E += shape1(j) * el_u1(iE * dof + j);
            }
            qmax(e) = max(qmax(e), abs(r));
            qmax(e + NE) = max(qmax(e + NE), abs(E));
         }
      }

      // Local interior faces (as in NonlinearForm::Mult), including nonconforming slave faces
      for (int f = 0; f < pmesh->GetNumFaces(); f++)
      {
         FaceElementTransformations *Tr = pmesh->GetInteriorFaceTransformations(f);
         if (Tr == nullptr)
         {
            continue;
         }
         const int e1 = Tr->Elem1No, e2 = Tr->Elem2No;
         fes.GetElementVDofs(e1, vdofs1);
         fes.GetElementVDofs(e2, vdofs2);
         u.GetSubVector(vdofs1, el_u1);
         u.GetSubVector(vdofs2, el_u2);
         AddFace(*Tr, *fes.GetFE(e1), *fes.GetFE(e2), el_u1, el_u2, e1, e2);
      }

      // Shared faces (as in ParNonlinearForm::Mult): element 1 is local, element 2 a face neighbor
      ParGridFunction &uc = const_cast<ParGridFunction &>(u);
      uc.ExchangeFaceNbrData();
      const Vector &nbr_data = uc.FaceNbrData();
      for (int sf = 0; sf < pmesh->GetNSharedFaces(); sf++)
      {
         FaceElementTransformations *Tr = pmesh->GetSharedFaceTransformations(sf, true);
         const int e1 = Tr->Elem1No;
         const int nbr = Tr->Elem2No - NE;
         MFEM_VERIFY(e1 >= 0 && e1 < NE && nbr >= 0, "KXRCFIndicator: unexpected shared face element indices.");
         fes.GetElementVDofs(e1, vdofs1);
         u.GetSubVector(vdofs1, el_u1);
         fes.GetFaceNbrElementVDofs(nbr, vdofs2);
         nbr_data.GetSubVector(vdofs2, el_u2);
         AddFace(*Tr, *fes.GetFE(e1), *fes.GetFaceNbrFE(nbr), el_u1, el_u2, e1, -1);
      }

      int ntroubled = 0;
      for (int e = 0; e < NE; e++)
      {
         const int p = fes.GetFE(e)->GetOrder();
         const real_t hp = pow(pmesh->GetElementSize(e, 0), 0.5 * (p + 1));
         real_t I = 0.0;
         if (area(e) > 0.0)
         {
            for (int c = 0; c < 2; c++)
            {
               const real_t qn = qmax(e + c * NE);
               if (qn > 0.0)
               {
                  I = max(I, abs(jump(e + c * NE)) / (hp * area(e) * qn));
               }
            }
         }
         indicator(e) = I;
         troubled[e] = (I > threshold);
         ntroubled += troubled[e] ? 1 : 0;
      }
      return ntroubled;
   }

} // namespace mfemplus
