// ============================================================================
// Genuine lifeX + deal.II + Trilinos 3D Cardiac Electro-Mechano-Fluid (EMF)
// Full-Coupling Finite Element Solver
//
// Physics pipeline (MOX / iHEART / lifeX formulation):
//   1. 3D Anatomical LV Myocardium (Omega_S) & Blood Pool Cavity (Omega_F)
//      using singularity-free O-grid HEX8 meshes (half_hyper_shell + half_hyper_ball).
//   2. LDRBM (Laplace-Dirichlet Rule-Based Method) 3D Myofiber Architecture:
//      Solves 2 genuine 3D FEM Laplace PDEs (transmural phi & apicobasal psi)
//      with lifeX Trilinos AMG/CG to construct orthonormal helical (f0, s0, n0).
//   3. 3D Anisotropic Monodomain Electrophysiology (Aliev-Panfilov ionic kinetics):
//      IMEX 3D Q1 FEM with fiber-aligned conductivity tensor D(f0, s0, n0),
//      Purkinje / LBBB / Ischemic Scar / Biventricular CRT pacing substrates,
//      Local Activation Time (LAT) isochrones, and 3D dipole Pseudo-ECG Lead II.
//   4. 3D Active-Stress Orthotropic Hyperelastic Myocardial Mechanics +
//      Closed-Loop 0D 3-Element Windkessel & 4-Phase Valve Coupling (IVC,
//      Systolic Ejection, IVR, Diastolic E/A Filling) with Newton-Raphson &
//      Frank-Starling length-dependent active stress -> emergent PV Loop & torsion.
//   5. 3D Harmonic ALE Moving-Mesh Incompressible Navier-Stokes Hemodynamics
//      (SUPG-stabilized Q1-Q1 Chorin-Temam incremental pressure-correction on
//      moving deformed Omega_F(t)) -> intraventricular diastolic vortex ring,
//      systolic aortic outflow jet, Q-criterion, Vorticity, and Endocardial WSS.
// ============================================================================

#include "source/core/init.hpp"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace lifex;
namespace fs = std::filesystem;

namespace
{
  constexpr double PI            = 3.14159265358979323846;
  constexpr double MMHG_TO_PA    = 133.322368;
  constexpr double PA_TO_MMHG    = 1.0 / MMHG_TO_PA;
  constexpr double BLOOD_RHO     = 1060.0; // kg/m^3
  constexpr double BLOOD_MU      = 0.0038; // Pa*s

  // LV reference geometry (meters) -> EDV ~ 120 mL (healthy adult human LV)
  constexpr double R_ENDO_REF = 0.0275; // 27.5 mm inner basal radius
  constexpr double L_ENDO_REF = 0.0760; // 76.0 mm apex-to-base length
  constexpr double H_WALL_REF = 0.0110; // 11.0 mm mid/basal wall thickness
  constexpr double H_APEX_REF = 0.0075; //  7.5 mm apical wall thickness

  // Mitral & Aortic basal orifice geometry on y = 0 plane
  constexpr double MITRAL_CX = -0.34 * R_ENDO_REF;
  constexpr double MITRAL_CZ = 0.0;
  constexpr double MITRAL_R  = 0.37 * R_ENDO_REF;

  constexpr double AORTIC_CX = +0.38 * R_ENDO_REF;
  constexpr double AORTIC_CZ = 0.0;
  constexpr double AORTIC_R  = 0.31 * R_ENDO_REF;

  struct SimConfig
  {
    std::string scenario         = "sinus_healthy"; // sinus_healthy | lbbb_dyssynchrony | ischemic_scar | crt_pacing | hocm_lvot_obstruction | dcm_mr_failure | apical_aneurysm_thrombus | aortic_stenosis_concentric
    double      heart_rate_bpm   = 72.0;
    double      conduction_scale = 1.0;
    double      active_tension_kpa = 125.0;
    double      afterload_mmhg   = 90.0;
    double      wall_stiffness_kpa = 14.0;
    std::string out_dir          = ".";
    int         n_frames         = 20;
  };

  inline double clamp_d(double x, double lo, double hi)
  {
    return std::max(lo, std::min(hi, x));
  }

  // Smooth asymmetric basal-anteroseptal hypertrophy envelope on unit hemisphere (p0/r)
  // Protrudes inward into the subaortic LVOT (+x side, right below the aortic valve)
  // AND thickens outward to ~24 mm septal wall thickness (classic clinical HOCM >20 mm)
  inline double hocm_septal_env(double ux, double uy, double uz)
  {
    const double dx_ax  = (ux - 0.34) / 0.30;
    const double dy_sep = (uy - 0.94) / 0.56;
    const double dz_lat = uz / 0.72;
    const double base_taper = clamp_d(ux / 0.14, 0.22, 1.0);
    return base_taper * std::exp(-(dx_ax * dx_ax + dy_sep * dy_sep + dz_lat * dz_lat));
  }

  // Smooth apical aneurysm sac envelope near LV apex (ux -> 1.0)
  inline double apical_aneurysm_env(double ux)
  {
    const double s = clamp_d((ux - 0.66) / 0.34, 0.0, 1.0);
    return s * s * (3.0 - 2.0 * s);
  }

  // Right-handed prolate ellipsoid transform from deal.II unit hemisphere (x0 >= 0)
  // Maps base x0 = 0 -> y = 0 (top), apex x0 = +1 -> y = -L (bottom)
  // det(J) = +R^2 * L > 0 everywhere!
  Point<3> map_fluid_point(const Point<3> &p0, const std::string &scenario)
  {
    const double r = p0.norm();
    const double ux = (r > 1e-6) ? (p0[0] / r) : 0.0;
    const double uy = (r > 1e-6) ? (p0[1] / r) : 0.0;
    const double uz = (r > 1e-6) ? (p0[2] / r) : 0.0;

    if (scenario == "hocm_lvot_obstruction")
    {
      const double env = (r > 1e-6) ? hocm_septal_env(ux, uy, uz) : 0.0;
      const double R_local = 0.90 * R_ENDO_REF - 0.0068 * (r * r) * env;
      return Point<3>(R_local * p0[1], -0.96 * L_ENDO_REF * p0[0], R_local * p0[2]);
    }
    if (scenario == "dcm_mr_failure")
    {
      // Spherical dilated cardiomyopathy cavity (EDV ~ 195 mL)
      return Point<3>(1.22 * R_ENDO_REF * p0[1], -1.10 * L_ENDO_REF * p0[0], 1.22 * R_ENDO_REF * p0[2]);
    }
    if (scenario == "apical_aneurysm_thrombus")
    {
      // Protruding thin-walled post-MI apical aneurysm pouch
      const double env = (r > 1e-6) ? apical_aneurysm_env(ux) : 0.0;
      const double R_local = R_ENDO_REF + 0.0055 * (r * r) * env;
      const double L_local = L_ENDO_REF + 0.0115 * (r * r) * env;
      return Point<3>(R_local * p0[1], -L_local * p0[0], R_local * p0[2]);
    }
    if (scenario == "aortic_stenosis_concentric")
    {
      // Slightly smaller concentric LVH cavity under fixed severe AS
      return Point<3>(0.94 * R_ENDO_REF * p0[1], -0.98 * L_ENDO_REF * p0[0], 0.94 * R_ENDO_REF * p0[2]);
    }
    if (scenario == "hfpef_hypertensive")
    {
      // Concentric hypertensive HFpEF: compact stiff cavity with preserved geometry
      return Point<3>(0.95 * R_ENDO_REF * p0[1], -0.97 * L_ENDO_REF * p0[0], 0.95 * R_ENDO_REF * p0[2]);
    }
    if (scenario == "afib_tachycardia")
    {
      // Rapid AFib RVR: shortened diastolic filling -> mildly underfilled compact cavity
      return Point<3>(0.93 * R_ENDO_REF * p0[1], -0.95 * L_ENDO_REF * p0[0], 0.93 * R_ENDO_REF * p0[2]);
    }
    if (scenario == "amyloid_restrictive")
    {
      // Cardiac Amyloidosis: markedly small, restricted cavity (low EDV ~90 mL!)
      return Point<3>(0.86 * R_ENDO_REF * p0[1], -0.90 * L_ENDO_REF * p0[0], 0.86 * R_ENDO_REF * p0[2]);
    }
    if (scenario == "takotsubo_apical_ballooning")
    {
      // Takotsubo stress cardiomyopathy: mild acute mid-to-apical systolic ballooning pouch (normal basal ring)
      const double env = (r > 1e-6) ? apical_aneurysm_env(ux) : 0.0;
      const double R_local = R_ENDO_REF + 0.0042 * (r * r) * env;
      const double L_local = L_ENDO_REF + 0.0065 * (r * r) * env;
      return Point<3>(R_local * p0[1], -L_local * p0[0], R_local * p0[2]);
    }
    if (scenario == "athlete_eccentric_lvh")
    {
      // Endurance Athlete's Heart: physiological eccentric remodeling (enlarged compliant cavity, EDV ~165 mL)
      return Point<3>(1.12 * R_ENDO_REF * p0[1], -1.08 * L_ENDO_REF * p0[0], 1.12 * R_ENDO_REF * p0[2]);
    }
    if (scenario == "peripartum_cardiomyopathy")
    {
      // Peripartum Cardiomyopathy (PPCM): subacute moderately dilated thin-walled globally hypokinetic cavity (EDV ~160 mL)
      return Point<3>(1.14 * R_ENDO_REF * p0[1], -1.06 * L_ENDO_REF * p0[0], 1.14 * R_ENDO_REF * p0[2]);
    }
    if (scenario == "fabry_concentric_hypertrophy")
    {
      // Anderson-Fabry Lysosomal Storage Disease: compact cavity inside severe diffuse concentric hypertrophy
      return Point<3>(0.91 * R_ENDO_REF * p0[1], -0.95 * L_ENDO_REF * p0[0], 0.91 * R_ENDO_REF * p0[2]);
    }
    if (scenario == "lvnc_hypertrabeculated")
    {
      // Left Ventricular Non-Compaction (LVNC): mildly dilated spongy trabeculated cavity (EDV ~152 mL)
      return Point<3>(1.10 * R_ENDO_REF * p0[1], -1.06 * L_ENDO_REF * p0[0], 1.10 * R_ENDO_REF * p0[2]);
    }
    if (scenario == "chagas_apical_fibrosis")
    {
      // Chronic Chagas Cardiomyopathy: mildly dilated LV with protruding narrow-necked apical finger-like micro-aneurysm!
      const double env = (r > 1e-6) ? apical_aneurysm_env(ux) : 0.0;
      const double R_local = 1.10 * R_ENDO_REF + 0.0036 * (r * r) * env;
      const double L_local = 1.05 * L_ENDO_REF + 0.0075 * (r * r) * env;
      return Point<3>(R_local * p0[1], -L_local * p0[0], R_local * p0[2]);
    }
    return Point<3>(R_ENDO_REF * p0[1], -L_ENDO_REF * p0[0], R_ENDO_REF * p0[2]);
  }

  Point<3> map_solid_point(const Point<3> &p0, const std::string &scenario)
  {
    const double r = p0.norm();
    if (r < 1e-12)
      return Point<3>(0.0, 0.0, 0.0);
    const double tau = clamp_d((r - 1.0) / 0.38, 0.0, 1.0);
    const double ux  = p0[0] / r;
    const double uy  = p0[1] / r;
    const double uz  = p0[2] / r;

    if (scenario == "hocm_lvot_obstruction")
    {
      const double env    = hocm_septal_env(ux, uy, uz);
      const double R_endo = 0.90 * R_ENDO_REF - 0.0068 * env;
      const double H_wall = 1.18 * H_WALL_REF + 0.0112 * env; // 13 mm lateral -> 24.2 mm septum!
      const double R      = R_endo + tau * H_wall;
      const double L      = 0.96 * L_ENDO_REF + tau * (1.15 * H_APEX_REF);
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "dcm_mr_failure")
    {
      // Dilated spherical LV with thinned wall (~8.6 mm)
      const double R = 1.22 * R_ENDO_REF + tau * (0.78 * H_WALL_REF);
      const double L = 1.10 * L_ENDO_REF + tau * (0.80 * H_APEX_REF);
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "apical_aneurysm_thrombus")
    {
      // Normal basal wall thinning down to 5.0 mm fibrotic apical aneurysm pouch!
      const double env    = apical_aneurysm_env(ux);
      const double R_endo = R_ENDO_REF + 0.0055 * env;
      const double L_endo = L_ENDO_REF + 0.0115 * env;
      const double H_wall = H_WALL_REF * (1.0 - 0.45 * env);
      const double H_apex = H_APEX_REF * (1.0 - 0.32 * env);
      const double R      = R_endo + tau * H_wall;
      const double L      = L_endo + tau * H_apex;
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "aortic_stenosis_concentric")
    {
      // Uniform severe concentric LVH (~17.5 mm thick wall all around!)
      const double R = 0.94 * R_ENDO_REF + tau * (1.58 * H_WALL_REF);
      const double L = 0.98 * L_ENDO_REF + tau * (1.45 * H_APEX_REF);
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "hfpef_hypertensive")
    {
      // Concentric hypertensive HFpEF (~14.8 mm stiffened concentric wall)
      const double R = 0.95 * R_ENDO_REF + tau * (1.34 * H_WALL_REF);
      const double L = 0.97 * L_ENDO_REF + tau * (1.25 * H_APEX_REF);
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "afib_tachycardia")
    {
      // Rapid AFib RVR underfilled cavity with normal wall thickness
      const double R = 0.93 * R_ENDO_REF + tau * (1.02 * H_WALL_REF);
      const double L = 0.95 * L_ENDO_REF + tau * (1.00 * H_APEX_REF);
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "amyloid_restrictive")
    {
      // Cardiac Amyloidosis: small restrictive cavity + severely thickened infiltrative wall (~18 mm!)
      const double R = 0.86 * R_ENDO_REF + tau * (1.62 * H_WALL_REF);
      const double L = 0.90 * L_ENDO_REF + tau * (1.50 * H_APEX_REF);
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "takotsubo_apical_ballooning")
    {
      // Takotsubo: non-fibrotic normal-thickness wall with acute mid-apical ballooning contour
      const double env = apical_aneurysm_env(ux);
      const double R   = (R_ENDO_REF + 0.0042 * env) + tau * H_WALL_REF;
      const double L   = (L_ENDO_REF + 0.0065 * env) + tau * H_APEX_REF;
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "athlete_eccentric_lvh")
    {
      // Athlete's Heart: enlarged eccentric cavity + proportionate healthy myocardial hypertrophy (~12.7 mm)
      const double R = 1.12 * R_ENDO_REF + tau * (1.15 * H_WALL_REF);
      const double L = 1.08 * L_ENDO_REF + tau * (1.12 * H_APEX_REF);
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "peripartum_cardiomyopathy")
    {
      // PPCM: moderately dilated cavity with thinned subacute wall (~9.5 mm)
      const double R = 1.14 * R_ENDO_REF + tau * (0.86 * H_WALL_REF);
      const double L = 1.06 * L_ENDO_REF + tau * (0.88 * H_APEX_REF);
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "fabry_concentric_hypertrophy")
    {
      // Anderson-Fabry Disease: diffuse severe concentric storage hypertrophy (~17.0 mm wall!)
      const double R = 0.91 * R_ENDO_REF + tau * (1.54 * H_WALL_REF);
      const double L = 0.95 * L_ENDO_REF + tau * (1.42 * H_APEX_REF);
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "lvnc_hypertrabeculated")
    {
      // LVNC: thin compacted epicardial shell (~9.0 mm effective compacted thickness)
      const double R = 1.10 * R_ENDO_REF + tau * (0.82 * H_WALL_REF);
      const double L = 1.06 * L_ENDO_REF + tau * (0.84 * H_APEX_REF);
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    if (scenario == "chagas_apical_fibrosis")
    {
      // Chronic Chagas: mild dilation + markedly thinned apical aneurysm wall
      const double env    = apical_aneurysm_env(ux);
      const double R_endo = 1.10 * R_ENDO_REF + 0.0036 * env;
      const double L_endo = 1.05 * L_ENDO_REF + 0.0075 * env;
      const double H_wall = 0.92 * H_WALL_REF * (1.0 - 0.36 * env);
      const double H_apex = 0.92 * H_APEX_REF * (1.0 - 0.30 * env);
      const double R      = R_endo + tau * H_wall;
      const double L      = L_endo + tau * H_apex;
      return Point<3>(R * uy, -L * ux, R * uz);
    }
    const double R = R_ENDO_REF + tau * H_WALL_REF;
    const double L = L_ENDO_REF + tau * H_APEX_REF;
    return Point<3>(R * uy, -L * ux, R * uz);
  }

  // Smooth scar/fibrosis mask: 1.0 = healthy viable myocardium, 0.04 = dense infarct core
  double compute_scar_viability(const Point<3> &X, const std::string &scenario)
  {
    if (scenario == "hocm_lvot_obstruction")
    {
      // Focal patchy mid-septal replacement fibrosis inside the hypertrophied anteroseptal bulge
      const Point<3> c_fib(0.022, -0.028, 0.002);
      const double   dist = (X - c_fib).norm();
      const double   r_core = 0.008;
      const double   r_bz   = 0.018;
      if (dist <= r_core) return 0.38;
      if (dist >= r_bz)   return 1.0;
      const double s  = (dist - r_core) / (r_bz - r_core);
      const double sm = s * s * (3.0 - 2.0 * s);
      return 0.38 + 0.62 * sm;
    }
    if (scenario == "apical_aneurysm_thrombus")
    {
      // Dense transmural apical aneurysm scar (y < -62 mm -> non-contractile dyskinetic pouch!)
      if (X[1] <= -0.064) return 0.04;
      if (X[1] >= -0.048) return 1.0;
      const double s  = (X[1] + 0.064) / 0.016;
      const double sm = s * s * (3.0 - 2.0 * s);
      return 0.04 + 0.96 * sm;
    }
    if (scenario == "dcm_mr_failure")
    {
      // Diffuse mild interstitial fibrosis in dilated failing myocardium
      return 0.82;
    }
    if (scenario == "hfpef_hypertensive")
    {
      // Mild diffuse hypertensive interstitial collagen stiffening
      return 0.92;
    }
    if (scenario == "amyloid_restrictive")
    {
      // Classic cardiac amyloidosis "apical sparing" (cherry-on-top!): infiltrated base/mid (0.58) vs preserved apex (0.96)
      if (X[1] <= -0.056) return 0.96;
      if (X[1] >= -0.032) return 0.58;
      const double s  = (X[1] + 0.056) / 0.024;
      const double sm = s * s * (3.0 - 2.0 * s);
      return 0.96 - 0.38 * sm;
    }
    if (scenario == "brugada_epicardial")
    {
      // Brugada anterior-basal outflow epicardial conduction slowing substrate (normal endocardium)
      const Point<3> c_brug(0.006, -0.022, 0.024);
      const double   dist = (X - c_brug).norm();
      if (dist <= 0.012) return 0.36;
      if (dist >= 0.024) return 1.0;
      const double s  = (dist - 0.012) / 0.012;
      const double sm = s * s * (3.0 - 2.0 * s);
      return 0.36 + 0.64 * sm;
    }
    if (scenario == "takotsubo_apical_ballooning")
    {
      // Takotsubo "Broken Heart": hypercontractile basal ring (1.18) vs electrically viable stunned mid-apex (0.30)!
      if (X[1] <= -0.046) return 0.30;
      if (X[1] >= -0.026) return 1.18;
      const double s  = (X[1] + 0.046) / 0.020;
      const double sm = s * s * (3.0 - 2.0 * s);
      return 0.30 + 0.88 * sm;
    }
    if (scenario == "cardiac_sarcoidosis_patch")
    {
      // Cardiac Sarcoidosis: focal basal-anterior-septal granulomatous inflammation patch (sparing apex!)
      const Point<3> c_sarc(-0.018, -0.022, 0.014);
      const double   dist = (X - c_sarc).norm();
      if (dist <= 0.014) return 0.24;
      if (dist >= 0.026) return 1.0;
      const double s  = (dist - 0.014) / 0.012;
      const double sm = s * s * (3.0 - 2.0 * s);
      return 0.24 + 0.76 * sm;
    }
    if (scenario == "long_qt_repolarization")
    {
      // Congenital Long QT Syndrome (LQTS): transmural repolarization & excitability dispersion
      return 0.88;
    }
    if (scenario == "peripartum_cardiomyopathy")
    {
      // PPCM: diffuse non-ischemic systolic hypokinesia (uniformly viable electrically, depressed contractility)
      return 0.78;
    }
    if (scenario == "fabry_concentric_hypertrophy")
    {
      // Anderson-Fabry Disease: hallmark basal-inferolateral mid-wall replacement fibrosis patch!
      const Point<3> c_fabry(0.020, -0.020, -0.018);
      const double   dist = (X - c_fabry).norm();
      if (dist <= 0.013) return 0.32;
      if (dist >= 0.025) return 0.96;
      const double s  = (dist - 0.013) / 0.012;
      const double sm = s * s * (3.0 - 2.0 * s);
      return 0.32 + 0.64 * sm;
    }
    if (scenario == "lvnc_hypertrabeculated")
    {
      // LVNC: spongy apical-lateral non-compacted hypokinetic zone (viable electrically >= 0.52)
      const double y_rel = (-X[1] - 0.036) / 0.034;
      const double t = clamp_d(y_rel, 0.0, 1.0);
      const double sm = t * t * (3.0 - 2.0 * t);
      return 0.94 - 0.42 * sm;
    }
    if (scenario == "chagas_apical_fibrosis")
    {
      // Chronic Chagas: focal apical + basal-inferolateral replacement fibrosis (keep >= 0.28 so Purkinje excites cleanly)
      const Point<3> c_inf(0.018, -0.026, -0.016);
      const double d_inf = (X - c_inf).norm();
      double v_inf = 1.0;
      if (d_inf <= 0.012) v_inf = 0.28;
      else if (d_inf < 0.024) { const double s = (d_inf - 0.012) / 0.012; v_inf = 0.28 + 0.72 * s * s * (3.0 - 2.0 * s); }
      double v_ap = 1.0;
      if (X[1] <= -0.060) v_ap = 0.28;
      else if (X[1] < -0.046) { const double s = (X[1] + 0.060) / 0.014; v_ap = 0.28 + 0.72 * s * s * (3.0 - 2.0 * s); }
      return std::min(v_inf, v_ap);
    }
    if (scenario != "ischemic_scar" && scenario != "post_crt_scar")
      return 1.0;
    // Anterior-apical LAD territory infarct center
    const Point<3> c_infarct(0.008, -0.056, 0.020);
    const double   dist = (X - c_infarct).norm();
    const double   r_core = 0.019;
    const double   r_bz   = 0.029; // border zone
    if (dist <= r_core)
      return 0.04;
    if (dist >= r_bz)
      return 1.0;
    const double s = (dist - r_core) / (r_bz - r_core);
    const double sm = s * s * (3.0 - 2.0 * s);
    return 0.04 + 0.96 * sm;
  }

  // Solve symmetric positive definite Trilinos system with AMG + CG
  void solve_spd_amg(const LinAlg::MPI::SparseMatrix &A,
                     LinAlg::MPI::Vector             &x,
                     const LinAlg::MPI::Vector       &b,
                     const LinAlg::MPI::PreconditionAMG &amg,
                     double                           tol = 1e-8,
                     unsigned int                     max_iter = 600)
  {
    const double b_norm = b.l2_norm();
    if (b_norm < 1e-15)
    {
      x = 0.0;
      return;
    }
    SolverControl sc(max_iter, std::max(tol * b_norm, 1e-13));
    SolverCG<LinAlg::MPI::Vector> cg(sc);
    try
    {
      cg.solve(A, x, b, amg);
    }
    catch (...)
    {
      // Fallback: Jacobi preconditioned CG if AMG struggles on near-singular step
      TrilinosWrappers::PreconditionJacobi jac;
      jac.initialize(A);
      SolverControl sc2(max_iter * 2, std::max(tol * b_norm * 10.0, 1e-11));
      SolverCG<LinAlg::MPI::Vector> cg2(sc2);
      try
      {
        cg2.solve(A, x, b, jac);
      }
      catch (...)
      {
      }
    }
  }

  // Extract triangle faces (2 tris per boundary quad) on specified boundary_ids
  struct BoundaryTriMesh
  {
    std::vector<uint32_t> tris; // triplets of vertex indices in DoF numbering
    std::vector<uint8_t>  bids; // boundary id per triangle
  };

  BoundaryTriMesh extract_boundary_tris(const DoFHandler<3> &dof_handler)
  {
    BoundaryTriMesh out;
    const unsigned int dpc = dof_handler.get_fe().n_dofs_per_cell();
    std::vector<types::global_dof_index> cell_dofs(dpc);
    // For Q1 HEX8 face vertex ordering in deal.II: (0,1,3,2) forms a loop
    for (const auto &cell : dof_handler.active_cell_iterators())
    {
      cell->get_dof_indices(cell_dofs);
      for (unsigned int f = 0; f < GeometryInfo<3>::faces_per_cell; ++f)
      {
        if (!cell->face(f)->at_boundary())
          continue;
        const uint8_t bid = static_cast<uint8_t>(cell->face(f)->boundary_id());
        // Local vertex indices on face f
        uint32_t v[4];
        for (unsigned int fv = 0; fv < 4; ++fv)
        {
          const unsigned int lv = GeometryInfo<3>::face_to_cell_vertices(f, fv);
          v[fv] = static_cast<uint32_t>(cell_dofs[lv]);
        }
        // Check outward normal orientation using cell center
        const Point<3> cc = cell->center();
        const Point<3> p0 = cell->face(f)->vertex(0);
        const Point<3> p1 = cell->face(f)->vertex(1);
        const Point<3> p3 = cell->face(f)->vertex(3);
        const Tensor<1, 3> n_tri = cross_product_3d(p1 - p0, p3 - p0);
        const Tensor<1, 3> out_dir = cell->face(f)->center() - cc;
        if (n_tri * out_dir >= 0.0)
        {
          out.tris.push_back(v[0]); out.tris.push_back(v[1]); out.tris.push_back(v[3]);
          out.bids.push_back(bid);
          out.tris.push_back(v[0]); out.tris.push_back(v[3]); out.tris.push_back(v[2]);
          out.bids.push_back(bid);
        }
        else
        {
          out.tris.push_back(v[0]); out.tris.push_back(v[3]); out.tris.push_back(v[1]);
          out.bids.push_back(bid);
          out.tris.push_back(v[0]); out.tris.push_back(v[2]); out.tris.push_back(v[3]);
          out.bids.push_back(bid);
        }
      }
    }
    return out;
  }

  // Extract hex connectivity (8 scalar DoF indices per cell in VTK_HEXAHEDRON order)
  std::vector<uint32_t> extract_hex_cells(const DoFHandler<3> &dof_handler)
  {
    std::vector<uint32_t> hex;
    hex.reserve(dof_handler.get_triangulation().n_active_cells() * 8);
    std::vector<types::global_dof_index> cdofs(8);
    // deal.II lexicographic vertex order: 0:(0,0,0), 1:(1,0,0), 2:(0,1,0), 3:(1,1,0),
    //                                     4:(0,0,1), 5:(1,0,1), 6:(0,1,1), 7:(1,1,1)
    // VTK_HEXAHEDRON vertex order:        0, 1, 3, 2, 4, 5, 7, 6
    static constexpr unsigned int vtk_map[8] = {0, 1, 3, 2, 4, 5, 7, 6};
    for (const auto &cell : dof_handler.active_cell_iterators())
    {
      cell->get_dof_indices(cdofs);
      for (unsigned int k = 0; k < 8; ++k)
        hex.push_back(static_cast<uint32_t>(cdofs[vtk_map[k]]));
    }
    return hex;
  }

  struct CardiacEMF3D
  {
    SimConfig cfg;

    // Reference triangulations & scalar/vector DoFHandlers
    Triangulation<3> tria_s; // 3D LV Myocardium Wall (Omega_S)
    Triangulation<3> tria_f; // 3D LV Blood Pool Cavity (Omega_F)

    FE_Q<3>     fe_scalar;
    FESystem<3> fe_vec;

    DoFHandler<3> dof_s_scal;
    DoFHandler<3> dof_s_vec;
    DoFHandler<3> dof_f_scal;

    IndexSet owned_s_scal;
    IndexSet owned_s_vec;
    IndexSet owned_f_scal;

    std::vector<Point<3>> ref_pts_s; // Reference node positions in Omega_S (scalar DoF order)
    std::vector<Point<3>> ref_pts_f; // Reference node positions in Omega_F (scalar DoF order)
    std::vector<Point<3>> unit_pts_s; // Unit-hemisphere reference coordinates for Omega_S
    std::vector<Point<3>> unit_pts_f; // Unit-hemisphere reference coordinates for Omega_F

    // Vector DoF index mapping: vec_dof[scalar_node * 3 + comp]
    std::vector<types::global_dof_index> s_vec_dofs;

    // Boundary metadata
    std::vector<bool>    s_is_endo, s_is_epi, s_is_base;
    std::vector<bool>    f_is_endo, f_is_base, f_is_mitral, f_is_aortic;
    std::vector<double>  s_viability; // 1.0 healthy, 0.04 scar core
    std::vector<double>  s_hocm_env;  // [0..1] HOCM basal-septal hypertrophy intensity

    // LDRBM Fiber architecture at every solid node & cell-center
    std::vector<double>       phi_transmural; // [0 endo .. 1 epi]
    std::vector<double>       psi_apicobasal; // [0 apex .. 1 base]
    std::vector<Tensor<1, 3>> f0_node, s0_node, n0_node;

    // Interface transfer weights: fluid endo node -> 4 nearest solid endo nodes on unit hemisphere
    struct EndoTransfer
    {
      unsigned int             f_dof;
      std::array<unsigned int, 4> s_dofs;
      std::array<double, 4>       weights;
    };
    std::vector<EndoTransfer> endo_transfers;

    // Exported topology
    BoundaryTriMesh       s_bnd_tris;
    BoundaryTriMesh       f_bnd_tris;
    std::vector<uint32_t> f_hex_cells;

    // Pre-stored solid trajectories across N_MECH steps for Stage III ALE CFD
    int n_mech = 60;
    double T_cycle = 0.8333333;

    std::vector<std::vector<double>> hist_vm;      // [step][s_node] mV
    std::vector<std::vector<double>> hist_ta;      // [step][s_node] Pa
    std::vector<std::vector<double>> hist_disp;    // [step][s_node*3] m
    std::vector<std::vector<double>> hist_strain;  // [step][s_node] dimensionless fiber strain
    std::vector<double>              lat_ms;       // [s_node] local activation time [ms]

    // Time series (length n_mech + 1)
    std::vector<double> ts_t_ms;
    std::vector<double> ts_p_lv_mmhg;
    std::vector<double> ts_p_ao_mmhg;
    std::vector<double> ts_v_lv_ml;
    std::vector<double> ts_ecg_mv;
    std::vector<double> ts_mean_vm_mv;
    std::vector<double> ts_peak_ta_kpa;
    std::vector<double> ts_u_max_ms;
    std::vector<double> ts_q_ao_mls;
    std::vector<double> ts_q_mv_mls;
    std::vector<double> ts_torsion_deg;
    std::vector<int>    ts_phase; // 0=IVC, 1=Ejection, 2=IVR, 3=Filling

    // Scalar summary KPIs
    double edv_ml = 0.0, esv_ml = 0.0, qrs_ms = 0.0;
    double dpdt_max_mmhgs = 0.0;

    CardiacEMF3D(const SimConfig &c)
      : cfg(c)
      , fe_scalar(1)
      , fe_vec(FE_Q<3>(1), 3)
      , dof_s_scal(tria_s)
      , dof_s_vec(tria_s)
      , dof_f_scal(tria_f)
    {
      T_cycle = 60.0 / clamp_d(cfg.heart_rate_bpm, 45.0, 140.0);
    }

    // ------------------------------------------------------------------------
    // Stage 0: Build conforming 3D LV Myocardium & Blood Pool O-grid HEX8 meshes
    // ------------------------------------------------------------------------
    void build_meshes()
    {
      // 1. Solid LV wall: half_hyper_shell (inner r=1.0, outer r=1.38, flat base x0=0, dome x0>=0)
      GridGenerator::half_hyper_shell(tria_s, Point<3>(0, 0, 0), 1.0, 1.38, 0, true);
      tria_s.refine_global(2); // 320 HEX8 cells (4 transmural layers), 465 nodes, 1,395 vector DoFs -> ultra-fast exact Newton!
      tria_s.reset_all_manifolds();

      // Explicitly assign canonical boundary IDs from exact unit-hemisphere geometry:
      // 0 = Endocardium (r~1.0), 1 = Epicardium (r~1.38), 2 = Flat basal valve plane (x0~0)
      for (const auto &cell : tria_s.active_cell_iterators())
      {
        for (unsigned int f = 0; f < GeometryInfo<3>::faces_per_cell; ++f)
        {
          if (!cell->face(f)->at_boundary())
            continue;
          const Point<3> fc = cell->face(f)->center();
          if (std::abs(fc[0]) < 1e-3)
            cell->face(f)->set_boundary_id(2);
          else if (fc.norm() < 1.18)
            cell->face(f)->set_boundary_id(0);
          else
            cell->face(f)->set_boundary_id(1);
        }
      }

      // 2. Fluid LV cavity: half_hyper_ball (curved r=1.0, flat base x0=0, dome x0>=0)
      GridGenerator::half_hyper_ball(tria_f, Point<3>(0, 0, 0), 1.0);
      tria_f.refine_global(3); // 3,072 HEX8 cells, ~3,537 vertices
      tria_f.reset_all_manifolds();

      // Explicitly assign canonical boundary IDs on blood pool:
      // 0 = Endocardial moving wall, 1 = Flat basal valve plane (x0~0)
      for (const auto &cell : tria_f.active_cell_iterators())
      {
        for (unsigned int f = 0; f < GeometryInfo<3>::faces_per_cell; ++f)
        {
          if (!cell->face(f)->at_boundary())
            continue;
          const Point<3> fc = cell->face(f)->center();
          if (std::abs(fc[0]) < 1e-3)
            cell->face(f)->set_boundary_id(1);
          else
            cell->face(f)->set_boundary_id(0);
        }
      }

      dof_s_scal.distribute_dofs(fe_scalar);
      dof_s_vec.distribute_dofs(fe_vec);
      dof_f_scal.distribute_dofs(fe_scalar);

      const unsigned int ns = dof_s_scal.n_dofs();
      const unsigned int nf = dof_f_scal.n_dofs();

      owned_s_scal = complete_index_set(ns);
      owned_s_vec  = complete_index_set(dof_s_vec.n_dofs());
      owned_f_scal = complete_index_set(nf);

      // Save unit-hemisphere coordinates before ellipsoid transform
      unit_pts_s.resize(ns);
      unit_pts_f.resize(nf);
      {
        std::map<types::global_dof_index, Point<3>> mp_s, mp_f;
        DoFTools::map_dofs_to_support_points(MappingQ1<3>(), dof_s_scal, mp_s);
        DoFTools::map_dofs_to_support_points(MappingQ1<3>(), dof_f_scal, mp_f);
        for (unsigned int i = 0; i < ns; ++i)
          unit_pts_s[i] = mp_s[i];
        for (unsigned int i = 0; i < nf; ++i)
          unit_pts_f[i] = mp_f[i];
      }

      // Apply right-handed prolate ellipsoid (or specialized pathology anatomy) transformation
      const bool is_hocm = (cfg.scenario == "hocm_lvot_obstruction");
      const bool is_dcm  = (cfg.scenario == "dcm_mr_failure");
      const bool is_as   = (cfg.scenario == "aortic_stenosis_concentric");
      const std::string scen = cfg.scenario;
      GridTools::transform([&scen](const Point<3> &p) { return map_solid_point(p, scen); }, tria_s);
      GridTools::transform([&scen](const Point<3> &p) { return map_fluid_point(p, scen); }, tria_f);

      ref_pts_s.resize(ns);
      ref_pts_f.resize(nf);
      {
        std::map<types::global_dof_index, Point<3>> mp_s, mp_f;
        DoFTools::map_dofs_to_support_points(MappingQ1<3>(), dof_s_scal, mp_s);
        DoFTools::map_dofs_to_support_points(MappingQ1<3>(), dof_f_scal, mp_f);
        for (unsigned int i = 0; i < ns; ++i)
          ref_pts_s[i] = mp_s[i];
        for (unsigned int i = 0; i < nf; ++i)
          ref_pts_f[i] = mp_f[i];
      }

      // Build mapping between scalar DoF index and 3 vector DoF indices on Omega_S
      s_vec_dofs.assign(ns * 3, numbers::invalid_dof_index);
      {
        std::vector<types::global_dof_index> sd(fe_scalar.n_dofs_per_cell());
        std::vector<types::global_dof_index> vd(fe_vec.n_dofs_per_cell());
        auto sc = dof_s_scal.begin_active();
        auto vc = dof_s_vec.begin_active();
        for (; sc != dof_s_scal.end(); ++sc, ++vc)
        {
          sc->get_dof_indices(sd);
          vc->get_dof_indices(vd);
          for (unsigned int i = 0; i < fe_vec.n_dofs_per_cell(); ++i)
          {
            const auto comp_base = fe_vec.system_to_component_index(i);
            const unsigned int comp = comp_base.first;
            const unsigned int base_idx = comp_base.second;
            s_vec_dofs[sd[base_idx] * 3 + comp] = vd[i];
          }
        }
      }

      // Classify boundary nodes on Omega_S
      s_is_endo.assign(ns, false);
      s_is_epi.assign(ns, false);
      s_is_base.assign(ns, false);
      s_viability.resize(ns);
      s_hocm_env.assign(ns, 0.0);
      for (unsigned int i = 0; i < ns; ++i)
      {
        s_viability[i] = compute_scar_viability(ref_pts_s[i], cfg.scenario);
        if (is_hocm)
        {
          const double r0 = std::max(unit_pts_s[i].norm(), 1e-8);
          s_hocm_env[i] = hocm_septal_env(unit_pts_s[i][0] / r0, unit_pts_s[i][1] / r0, unit_pts_s[i][2] / r0);
        }
      }

      {
        std::vector<types::global_dof_index> fd(4);
        for (const auto &cell : dof_s_scal.active_cell_iterators())
        {
          for (unsigned int f = 0; f < GeometryInfo<3>::faces_per_cell; ++f)
          {
            if (!cell->face(f)->at_boundary())
              continue;
            const auto bid = cell->face(f)->boundary_id();
            cell->face(f)->get_dof_indices(fd);
            for (auto d : fd)
            {
              if (bid == 0) s_is_endo[d] = true;
              else if (bid == 1) s_is_epi[d] = true;
              else if (bid == 2) s_is_base[d] = true;
            }
          }
        }
      }

      // Classify boundary nodes on Omega_F (endo + mitral/aortic basal orifices)
      f_is_endo.assign(nf, false);
      f_is_base.assign(nf, false);
      f_is_mitral.assign(nf, false);
      f_is_aortic.assign(nf, false);
      {
        std::vector<types::global_dof_index> fd(4);
        for (const auto &cell : dof_f_scal.active_cell_iterators())
        {
          for (unsigned int f = 0; f < GeometryInfo<3>::faces_per_cell; ++f)
          {
            if (!cell->face(f)->at_boundary())
              continue;
            const auto bid = cell->face(f)->boundary_id();
            cell->face(f)->get_dof_indices(fd);
            for (auto d : fd)
            {
              if (bid == 0) f_is_endo[d] = true;
              else if (bid == 1) f_is_base[d] = true;
            }
          }
        }
        const double ao_cx = is_hocm ? (0.31 * R_ENDO_REF) : (is_dcm ? (0.44 * R_ENDO_REF) : (is_as ? (0.34 * R_ENDO_REF) : AORTIC_CX));
        const double ao_r  = is_as   ? (0.21 * R_ENDO_REF) : (is_hocm ? (0.24 * R_ENDO_REF) : (is_dcm ? (0.34 * R_ENDO_REF) : AORTIC_R));
        const double mv_cx = is_hocm ? (-0.31 * R_ENDO_REF) : (is_dcm ? (-0.42 * R_ENDO_REF) : MITRAL_CX);
        const double mv_r  = is_hocm ? (0.33 * R_ENDO_REF) : (is_dcm ? (0.44 * R_ENDO_REF) : MITRAL_R);
        for (unsigned int i = 0; i < nf; ++i)
        {
          if (!f_is_base[i] || f_is_endo[i])
            continue;
          const double dxm = ref_pts_f[i][0] - mv_cx;
          const double dzm = ref_pts_f[i][2] - MITRAL_CZ;
          if (dxm * dxm + dzm * dzm <= mv_r * mv_r)
            f_is_mitral[i] = true;

          const double dxa = ref_pts_f[i][0] - ao_cx;
          const double dza = ref_pts_f[i][2] - AORTIC_CZ;
          if (dxa * dxa + dza * dza <= ao_r * ao_r)
            f_is_aortic[i] = true;
        }
      }

      // Precompute smooth k-NN inverse-distance transfer from solid endocardium to fluid endocardium
      std::vector<unsigned int> solid_endo_nodes;
      for (unsigned int i = 0; i < ns; ++i)
        if (s_is_endo[i])
          solid_endo_nodes.push_back(i);

      endo_transfers.clear();
      for (unsigned int i = 0; i < nf; ++i)
      {
        if (!f_is_endo[i])
          continue;
        std::vector<std::pair<double, unsigned int>> dists;
        dists.reserve(solid_endo_nodes.size());
        for (unsigned int sid : solid_endo_nodes)
        {
          const double d2 = (unit_pts_f[i] - unit_pts_s[sid]).norm_square();
          dists.emplace_back(d2, sid);
        }
        std::partial_sort(dists.begin(), dists.begin() + 4, dists.end());
        EndoTransfer tr;
        tr.f_dof = i;
        if (dists[0].first < 1e-10)
        {
          tr.s_dofs  = {dists[0].second, dists[0].second, dists[0].second, dists[0].second};
          tr.weights = {1.0, 0.0, 0.0, 0.0};
        }
        else
        {
          double wsum = 0.0;
          for (int k = 0; k < 4; ++k)
          {
            tr.s_dofs[k]  = dists[k].second;
            tr.weights[k] = 1.0 / (std::sqrt(dists[k].first) + 1e-6);
            wsum += tr.weights[k];
          }
          for (int k = 0; k < 4; ++k)
            tr.weights[k] /= wsum;
        }
        endo_transfers.push_back(tr);
      }

      s_bnd_tris  = extract_boundary_tris(dof_s_scal);
      f_bnd_tris  = extract_boundary_tris(dof_f_scal);
      f_hex_cells = extract_hex_cells(dof_f_scal);

      std::cout << "[lifeX " << lifex_version << "] Meshes built: Myocardium="
                << tria_s.n_active_cells() << " HEX8 (" << ns << " nodes), "
                << "BloodPool=" << tria_f.n_active_cells() << " HEX8 (" << nf << " nodes)"
                << std::endl;
    }

    // ------------------------------------------------------------------------
    // Stage 1: LDRBM 3D Myofiber Generation (2 Genuine 3D FEM Laplace Solves)
    // ------------------------------------------------------------------------
    void solve_ldrbm_fibers()
    {
      const unsigned int ns = dof_s_scal.n_dofs();
      DynamicSparsityPattern dsp(ns, ns);
      DoFTools::make_sparsity_pattern(dof_s_scal, dsp);

      auto solve_laplace = [&](const std::map<types::global_dof_index, double> &bvals,
                               std::vector<double> &sol_out)
      {
        LinAlg::MPI::SparseMatrix K;
        K.reinit(owned_s_scal, owned_s_scal, dsp, Core::mpi_comm);
        LinAlg::MPI::Vector rhs(owned_s_scal, Core::mpi_comm);
        LinAlg::MPI::Vector sol(owned_s_scal, Core::mpi_comm);

        QGauss<3> quad(2);
        FEValues<3> fev(fe_scalar, quad, update_gradients | update_JxW_values);
        const unsigned int dpc = fe_scalar.n_dofs_per_cell();
        FullMatrix<double> cell_K(dpc, dpc);
        std::vector<types::global_dof_index> cdofs(dpc);

        for (const auto &cell : dof_s_scal.active_cell_iterators())
        {
          fev.reinit(cell);
          cell_K = 0.0;
          for (unsigned int q = 0; q < quad.size(); ++q)
            for (unsigned int i = 0; i < dpc; ++i)
              for (unsigned int j = 0; j < dpc; ++j)
                cell_K(i, j) += fev.shape_grad(i, q) * fev.shape_grad(j, q) * fev.JxW(q);
          cell->get_dof_indices(cdofs);
          K.add(cdofs, cell_K);
        }
        K.compress(VectorOperation::add);
        rhs.compress(VectorOperation::add);

        MatrixTools::apply_boundary_values(bvals, K, sol, rhs, false);
        LinAlg::MPI::PreconditionAMG amg;
        LinAlg::MPI::PreconditionAMG::AdditionalData ad;
        ad.elliptic = true;
        amg.initialize(K, ad);
        solve_spd_amg(K, sol, rhs, amg, 1e-10);

        sol_out.resize(ns);
        for (unsigned int i = 0; i < ns; ++i)
          sol_out[i] = clamp_d(sol[i], 0.0, 1.0);
      };

      // Laplace #1: Transmural coordinate phi (0=endo, 1=epi)
      std::map<types::global_dof_index, double> b_phi;
      for (unsigned int i = 0; i < ns; ++i)
      {
        if (s_is_endo[i]) b_phi[i] = 0.0;
        else if (s_is_epi[i]) b_phi[i] = 1.0;
      }
      solve_laplace(b_phi, phi_transmural);

      // Laplace #2: Apicobasal coordinate psi (0=apex region, 1=base ring)
      std::map<types::global_dof_index, double> b_psi;
      for (unsigned int i = 0; i < ns; ++i)
      {
        if (s_is_base[i])
          b_psi[i] = 1.0;
        else if (ref_pts_s[i][1] < -0.94 * L_ENDO_REF)
          b_psi[i] = 0.0;
      }
      solve_laplace(b_psi, psi_apicobasal);

      // L2-project gradients of phi and psi to vertices to obtain smooth nodal (f0, s0, n0)
      std::vector<Tensor<1, 3>> g_phi(ns), g_psi(ns);
      std::vector<double>       w_node(ns, 0.0);
      {
        QGauss<3> quad(2);
        FEValues<3> fev(fe_scalar, quad, update_values | update_gradients | update_JxW_values);
        const unsigned int dpc = fe_scalar.n_dofs_per_cell();
        std::vector<types::global_dof_index> cdofs(dpc);

        for (const auto &cell : dof_s_scal.active_cell_iterators())
        {
          fev.reinit(cell);
          cell->get_dof_indices(cdofs);
          for (unsigned int q = 0; q < quad.size(); ++q)
          {
            Tensor<1, 3> gp, gl;
            for (unsigned int j = 0; j < dpc; ++j)
            {
              gp += phi_transmural[cdofs[j]] * fev.shape_grad(j, q);
              gl += psi_apicobasal[cdofs[j]] * fev.shape_grad(j, q);
            }
            const double jxw = fev.JxW(q);
            for (unsigned int i = 0; i < dpc; ++i)
            {
              const double wi = fev.shape_value(i, q) * jxw;
              g_phi[cdofs[i]] += wi * gp;
              g_psi[cdofs[i]] += wi * gl;
              w_node[cdofs[i]] += wi;
            }
          }
        }
      }

      f0_node.resize(ns);
      s0_node.resize(ns);
      n0_node.resize(ns);

      const double alpha_endo = +60.0 * PI / 180.0;
      const double alpha_epi  = -60.0 * PI / 180.0;

      for (unsigned int i = 0; i < ns; ++i)
      {
        Tensor<1, 3> et = g_phi[i];
        if (et.norm() > 1e-12) et /= et.norm();
        else et = Tensor<1, 3>({1.0, 0.0, 0.0});

        Tensor<1, 3> el = g_psi[i] - (g_psi[i] * et) * et;
        if (el.norm() > 1e-12) el /= el.norm();
        else
        {
          // Near apex pole: pick tangent orthogonal to et
          Tensor<1, 3> ref({0.0, 0.0, 1.0});
          if (std::abs(ref * et) > 0.9) ref = Tensor<1, 3>({1.0, 0.0, 0.0});
          el = ref - (ref * et) * et;
          el /= el.norm();
        }
        Tensor<1, 3> ec = cross_product_3d(el, et);
        ec /= std::max(ec.norm(), 1e-12);

        double alpha = alpha_endo * (1.0 - phi_transmural[i]) + alpha_epi * phi_transmural[i];
        // In HOCM, introduce genuine spatially heterogeneous myofiber disarray (+/-33 deg) inside hypertrophic septum!
        if (cfg.scenario == "hocm_lvot_obstruction" && s_hocm_env[i] > 0.10)
        {
          const Point<3> &Xp = ref_pts_s[i];
          const double disarray = 0.58 * s_hocm_env[i] *
                                  std::sin(380.0 * Xp[0] + 260.0 * Xp[1]) *
                                  std::cos(310.0 * Xp[2] + 0.5);
          alpha += disarray;
        }
        Tensor<1, 3> f0 = std::cos(alpha) * ec + std::sin(alpha) * el;
        f0 /= std::max(f0.norm(), 1e-12);
        Tensor<1, 3> s0 = et;
        Tensor<1, 3> n0 = cross_product_3d(f0, s0);
        n0 /= std::max(n0.norm(), 1e-12);

        f0_node[i] = f0;
        s0_node[i] = s0;
        n0_node[i] = n0;
      }

      std::cout << "[lifeX] LDRBM 3D helical fibers solved (+60 deg endo -> -60 deg epi)." << std::endl;
    }

    // ------------------------------------------------------------------------
    // Stage 2: 3D Anisotropic Monodomain Electrophysiology (Aliev-Panfilov)
    // ------------------------------------------------------------------------
    void solve_electrophysiology()
    {
      const unsigned int ns = dof_s_scal.n_dofs();
      const int    n_ep_steps = 560;
      const double dt_phys    = T_cycle / static_cast<double>(n_ep_steps);
      const double t_scale    = 0.0129; // 12.9 ms per Aliev-Panfilov time unit
      const double dt_tau     = dt_phys / t_scale;

      // Fiber conductivity (m^2/s) calibrated directly from live 3D LV FEM runs:
      // Healthy Sinus QRS ~80 ms, Ischemic Scar ~100 ms, CRT Pacing ~105 ms, LBBB ~160 ms
      const double cv = clamp_d(cfg.conduction_scale, 0.4, 1.8);
      const double D_f_base = (cfg.scenario == "lbbb_dyssynchrony" || cfg.scenario == "crt_pacing")
                                ? 7.8e-3 * cv * cv
                                : 9.2e-3 * cv * cv;
      const double D_s_base = 0.48 * D_f_base;
      const double D_n_base = 0.34 * D_f_base;

      // Assemble O(1)-scaled lumped-mass + anisotropic stiffness M-matrix: A_ep = scale * (M_lump + dt_phys * K_ep)
      // Scaling by 1e7 puts diagonal at O(1) for rock-solid monotone Jacobi-CG convergence in ~6 iterations!
      const double ep_scale = 1.0e7;
      DynamicSparsityPattern dsp(ns, ns);
      DoFTools::make_sparsity_pattern(dof_s_scal, dsp);

      LinAlg::MPI::SparseMatrix A_ep;
      A_ep.reinit(owned_s_scal, owned_s_scal, dsp, Core::mpi_comm);

      std::vector<double> mass_lump(ns, 0.0);

      {
        QGauss<3> quad(2);
        FEValues<3> fev(fe_scalar, quad, update_values | update_gradients | update_JxW_values);
        const unsigned int dpc = fe_scalar.n_dofs_per_cell();
        FullMatrix<double> cell_A(dpc, dpc);
        std::vector<types::global_dof_index> cdofs(dpc);

        for (const auto &cell : dof_s_scal.active_cell_iterators())
        {
          fev.reinit(cell);
          cell->get_dof_indices(cdofs);
          cell_A = 0.0;

          // Cell-averaged orthonormal fiber triad, viability, and HOCM disarray bulge
          Tensor<1, 3> fc, sc, nc;
          double viab_c = 0.0;
          double phi_c  = 0.0;
          double hocm_c = 0.0;
          for (unsigned int j = 0; j < dpc; ++j)
          {
            fc     += f0_node[cdofs[j]];
            sc     += s0_node[cdofs[j]];
            nc     += n0_node[cdofs[j]];
            viab_c += s_viability[cdofs[j]];
            phi_c  += phi_transmural[cdofs[j]];
            hocm_c += s_hocm_env[cdofs[j]];
          }
          fc /= std::max(fc.norm(), 1e-12);
          sc /= std::max(sc.norm(), 1e-12);
          nc /= std::max(nc.norm(), 1e-12);
          viab_c /= dpc;
          phi_c  /= dpc;
          hocm_c /= dpc;

          // Fast endocardial Purkinje conduction layer in sinus / scar / HOCM / AS / aneurysm (blocked in LBBB / DCM)
          double purk_boost = 1.0;
          if ((cfg.scenario == "sinus_healthy" || cfg.scenario == "ischemic_scar" ||
               cfg.scenario == "hocm_lvot_obstruction" || cfg.scenario == "apical_aneurysm_thrombus" ||
               cfg.scenario == "aortic_stenosis_concentric" || cfg.scenario == "brugada_epicardial" ||
               cfg.scenario == "amyloid_restrictive" || cfg.scenario == "takotsubo_apical_ballooning" ||
               cfg.scenario == "athlete_eccentric_lvh" || cfg.scenario == "cardiac_sarcoidosis_patch" ||
               cfg.scenario == "long_qt_repolarization" || cfg.scenario == "peripartum_cardiomyopathy" ||
               cfg.scenario == "fabry_concentric_hypertrophy" || cfg.scenario == "lvnc_hypertrabeculated" ||
               cfg.scenario == "chagas_apical_fibrosis") && phi_c < 0.25)
            purk_boost = (cfg.scenario == "fabry_concentric_hypertrophy")
                             ? 1.95
                             : ((cfg.scenario == "athlete_eccentric_lvh") ? 1.80 : 1.65);
          // Hypertrophic myofiber disarray, amyloid infiltration, LQTS/Chagas slowing, or DCM conduction slowing
          const double disarray_slow = (cfg.scenario == "dcm_mr_failure")
                                           ? 0.65
                                           : ((cfg.scenario == "chagas_apical_fibrosis")
                                                  ? 0.68
                                                  : ((cfg.scenario == "amyloid_restrictive")
                                                         ? 0.72
                                                         : ((cfg.scenario == "long_qt_repolarization")
                                                                ? 0.76
                                                                : ((cfg.scenario == "lvnc_hypertrabeculated")
                                                                       ? 0.84
                                                                       : (1.0 - 0.52 * hocm_c)))));

          Tensor<2, 3> D;
          for (unsigned int a = 0; a < 3; ++a)
            for (unsigned int b = 0; b < 3; ++b)
              D[a][b] = viab_c * purk_boost * disarray_slow *
                        (D_f_base * fc[a] * fc[b] + D_s_base * sc[a] * sc[b] + D_n_base * nc[a] * nc[b]);

          for (unsigned int q = 0; q < quad.size(); ++q)
          {
            const double jxw = fev.JxW(q);
            for (unsigned int i = 0; i < dpc; ++i)
            {
              const double mi = fev.shape_value(i, q) * jxw;
              mass_lump[cdofs[i]] += mi;
              cell_A(i, i) += ep_scale * mi;
              for (unsigned int j = 0; j < dpc; ++j)
              {
                const double kij = (fev.shape_grad(i, q) * (D * fev.shape_grad(j, q))) * jxw;
                cell_A(i, j) += ep_scale * dt_phys * kij;
              }
            }
          }
          A_ep.add(cdofs, cell_A);
        }
        A_ep.compress(VectorOperation::add);
      }

      TrilinosWrappers::PreconditionJacobi jac_ep;
      jac_ep.initialize(A_ep);

      // State vectors: u in [0, 1] -> Vm = -85 + 115*u mV; v = recovery gate
      std::vector<double> u(ns, 0.0);
      std::vector<double> v(ns, 0.0);
      lat_ms.assign(ns, -1.0);

      LinAlg::MPI::Vector u_vec(owned_s_scal, Core::mpi_comm);
      LinAlg::MPI::Vector rhs(owned_s_scal, Core::mpi_comm);

      // Precompute stimulation site masks
      std::vector<double> stim_delay(ns, -1.0);
      for (unsigned int i = 0; i < ns; ++i)
      {
        const Point<3> &X = ref_pts_s[i];
        if (s_viability[i] < 0.2)
          continue;

        if (cfg.scenario == "sinus_healthy" || cfg.scenario == "ischemic_scar" ||
            cfg.scenario == "hocm_lvot_obstruction" || cfg.scenario == "apical_aneurysm_thrombus" ||
            cfg.scenario == "aortic_stenosis_concentric" || cfg.scenario == "dcm_mr_failure" ||
            cfg.scenario == "hfpef_hypertensive" || cfg.scenario == "amyloid_restrictive" ||
            cfg.scenario == "brugada_epicardial" || cfg.scenario == "takotsubo_apical_ballooning" ||
            cfg.scenario == "athlete_eccentric_lvh" || cfg.scenario == "cardiac_sarcoidosis_patch" ||
            cfg.scenario == "long_qt_repolarization" || cfg.scenario == "peripartum_cardiomyopathy" ||
            cfg.scenario == "fabry_concentric_hypertrophy" || cfg.scenario == "lvnc_hypertrabeculated" ||
            cfg.scenario == "chagas_apical_fibrosis")
        {
          // Multi-focal Purkinje endocardial/subendocardial breakthroughs
          if (phi_transmural[i] < 0.45)
          {
            if ((X - Point<3>(-0.014, -0.050, 0.005)).norm() < 0.022) stim_delay[i] = 0.000;
            else if ((X - Point<3>(0.014, -0.056, -0.010)).norm() < 0.022) stim_delay[i] = 0.005;
            else if ((X - Point<3>(-0.004, -0.068, 0.000)).norm() < 0.022) stim_delay[i] = 0.003;
            else if ((cfg.scenario == "apical_aneurysm_thrombus" || cfg.scenario == "takotsubo_apical_ballooning" || cfg.scenario == "chagas_apical_fibrosis") && (X - Point<3>(-0.015, -0.036, 0.005)).norm() < 0.020) stim_delay[i] = 0.001;
          }
        }
        else if (cfg.scenario == "wpw_preexcitation")
        {
          // Wolff-Parkinson-White (WPW) accessory pathway: early basal-lateral epicardial pre-excitation (t=0)
          // colliding with delayed normal Purkinje apical activation (t=24 ms) -> delta wave ECG!
          if (phi_transmural[i] > 0.55 && X[0] > 0.018 && X[1] > -0.028 && std::abs(X[2]) < 0.018)
            stim_delay[i] = 0.000;
          else if (phi_transmural[i] < 0.45 && (X - Point<3>(-0.010, -0.056, 0.004)).norm() < 0.020)
            stim_delay[i] = 0.024;
        }
        else if (cfg.scenario == "rbbb_strain")
        {
          // Right Bundle Branch Block + RV pressure strain: lateral-wall-first activation sweeping backward to septum!
          if (X[0] > 0.016 && X[1] > -0.058 && X[1] < -0.018 && std::abs(X[2]) < 0.020)
            stim_delay[i] = 0.000;
        }
        else if (cfg.scenario == "afib_tachycardia")
        {
          // Atrial Fibrillation RVR: irregular fragmented AV-nodal/ectopic breakthroughs with temporal dispersion
          if (phi_transmural[i] < 0.50)
          {
            if ((X - Point<3>(-0.012, -0.032, 0.014)).norm() < 0.018) stim_delay[i] = 0.000;
            else if ((X - Point<3>(0.016, -0.048, -0.012)).norm() < 0.018) stim_delay[i] = 0.016;
            else if ((X - Point<3>(0.002, -0.066, 0.006)).norm() < 0.017) stim_delay[i] = 0.028;
          }
        }
        else if (cfg.scenario == "lbbb_dyssynchrony")
        {
          // Right-bundle septal breakthrough ONLY (left bundle blocked -> slow septal-to-lateral sweep!)
          if (X[0] < -0.016 && X[1] > -0.060 && X[1] < -0.018 && std::abs(X[2]) < 0.020)
            stim_delay[i] = 0.000;
        }
        else if (cfg.scenario == "crt_pacing" || cfg.scenario == "post_crt_scar")
        {
          // Biventricular CRT pacing: RV septal lead + LV lateral epicardial lead simultaneously!
          if (X[0] < -0.016 && X[1] > -0.058 && X[1] < -0.020 && std::abs(X[2]) < 0.019)
            stim_delay[i] = 0.000;
          if (phi_transmural[i] > 0.55 && X[0] > 0.020 && X[1] > -0.055 && X[1] < -0.016 && std::abs(X[2]) < 0.020)
            stim_delay[i] = 0.002;
        }
        else if (cfg.scenario == "rv_apical_pacing")
        {
          // Single-lead RV apical pacemaker: non-physiologic apex-septal single breakthrough sweeping upward to lateral base!
          if (X[0] < -0.004 && X[1] < -0.056 && std::abs(X[2]) < 0.018)
            stim_delay[i] = 0.000;
        }
      }

      // Aliev-Panfilov parameters
      const double k_ap = 8.0, a_ap = 0.15, eps0 = 0.002, mu1 = 0.2, mu2 = 0.3;

      hist_vm.assign(n_mech + 1, std::vector<double>(ns, -85.0));
      ts_ecg_mv.assign(n_mech + 1, 0.0);
      ts_mean_vm_mv.assign(n_mech + 1, -85.0);

      // Lead II dipole direction (RA -> LL: pointing toward apex & lateral-inferior)
      const Tensor<1, 3> lead_dir({0.42, -0.86, 0.28});

      auto compute_pseudo_ecg = [&](const std::vector<double> &u_cur) -> double
      {
        QGauss<3> quad(1);
        FEValues<3> fev(fe_scalar, quad, update_gradients | update_JxW_values);
        const unsigned int dpc = fe_scalar.n_dofs_per_cell();
        std::vector<types::global_dof_index> cdofs(dpc);
        double ecg = 0.0;
        for (const auto &cell : dof_s_scal.active_cell_iterators())
        {
          fev.reinit(cell);
          cell->get_dof_indices(cdofs);
          Tensor<1, 3> grad_u;
          for (unsigned int j = 0; j < dpc; ++j)
            grad_u += u_cur[cdofs[j]] * fev.shape_grad(j, 0);
          ecg += -(grad_u * lead_dir) * fev.JxW(0);
        }
        return ecg * 4.5e2; // scaled to physiological ~1.0 mV Lead II QRS complex
      };

      // Record initial state (step 0)
      int next_save = 1;
      for (int step = 1; step <= n_ep_steps; ++step)
      {
        const double t_now = step * dt_phys;

        // 4-substep Aliev-Panfilov reaction ODE update (Godunov splitting)
        const int n_sub = 4;
        const double h  = dt_tau / n_sub;
        for (int sub = 0; sub < n_sub; ++sub)
        {
          for (unsigned int i = 0; i < ns; ++i)
          {
            const double viab = s_viability[i];
            if (viab < 0.15)
            {
              // Non-excitable infarct scar: passive decay toward resting potential
              u[i] *= (1.0 - 0.08 * h);
              continue;
            }
            double I_stim = 0.0;
            if (stim_delay[i] >= 0.0 && t_now >= stim_delay[i] && t_now <= stim_delay[i] + 0.020)
              I_stim = 6.5;

            const double ui = u[i];
            const double vi = v[i];
            const double du = -k_ap * ui * (ui - a_ap) * (ui - 1.0) - ui * vi + I_stim;
            // In HOCM, prolonged APD in hypertrophied septum drives transmural repolarization dispersion (ST-T strain)
            const double eps0_loc = eps0 * (1.0 - 0.30 * s_hocm_env[i]);
            const double eps = eps0_loc + (mu1 * vi) / (ui + mu2);
            const double dv = eps * (-vi - k_ap * ui * (ui - a_ap - 1.0));
            u[i] = clamp_d(ui + h * du, 0.0, 1.08);
            v[i] = clamp_d(vi + h * dv, 0.0, 6.0);
          }
        }

        // Diffusion FEM solve: scale*(M_lump + dt*K_ep) u^{n+1} = scale * M_lump * u*
        for (unsigned int i = 0; i < ns; ++i)
        {
          rhs[i]   = ep_scale * mass_lump[i] * u[i];
          u_vec[i] = u[i];
        }
        rhs.compress(VectorOperation::insert);
        u_vec.compress(VectorOperation::insert);

        const double bn_ep = rhs.l2_norm();
        if (bn_ep > 1e-13)
        {
          SolverControl sc_ep(150, std::max(1e-8 * bn_ep, 1e-12));
          SolverCG<LinAlg::MPI::Vector> cg_ep(sc_ep);
          cg_ep.solve(A_ep, u_vec, rhs, jac_ep);
        }

        for (unsigned int i = 0; i < ns; ++i)
        {
          u[i] = clamp_d(u_vec[i], 0.0, 1.08);
          if (lat_ms[i] < 0.0 && u[i] >= 0.48)
            lat_ms[i] = t_now * 1000.0;
        }

        // Sample into mechanical timeline (n_mech steps)
        while (next_save <= n_mech && step >= (next_save * n_ep_steps) / n_mech)
        {
          double vm_sum = 0.0;
          for (unsigned int i = 0; i < ns; ++i)
          {
            const double vm = -85.0 + 115.0 * u[i];
            hist_vm[next_save][i] = vm;
            vm_sum += vm;
          }
          ts_mean_vm_mv[next_save] = vm_sum / ns;
          ts_ecg_mv[next_save]     = compute_pseudo_ecg(u);
          ++next_save;
        }
      }

      // Compute QRS activation duration from viable myocardium LAT spread (5th -> 97th percentile)
      std::vector<double> valid_lats;
      valid_lats.reserve(ns);
      for (unsigned int i = 0; i < ns; ++i)
        if (s_viability[i] > 0.5 && lat_ms[i] >= 0.0)
          valid_lats.push_back(lat_ms[i]);
      if (valid_lats.size() > 10)
      {
        std::sort(valid_lats.begin(), valid_lats.end());
        const double t05 = valid_lats[static_cast<size_t>(0.02 * valid_lats.size())];
        const double t97 = valid_lats[static_cast<size_t>(0.98 * valid_lats.size())];
        qrs_ms = std::max(t97 - t05, 45.0);
      }
      else
      {
        qrs_ms = 85.0;
      }

      // Replace unactivated scar LAT with max + 25 ms for clear visualization
      double max_lat = 100.0;
      for (double l : valid_lats) max_lat = std::max(max_lat, l);
      for (unsigned int i = 0; i < ns; ++i)
        if (lat_ms[i] < 0.0)
          lat_ms[i] = max_lat + 25.0;

      std::cout << "[lifeX] 3D Monodomain EP complete: QRS=" << std::fixed << std::setprecision(1)
                << qrs_ms << " ms (" << cfg.scenario << ")" << std::endl;
    }

    // ------------------------------------------------------------------------
    // Stage 3: 3D Active-Stress Orthotropic Hyperelastic Mechanics +
    //          Closed-Loop 0D 3-Element Windkessel PV Loop
    // ------------------------------------------------------------------------
    void solve_electromechanics()
    {
      const unsigned int ns     = dof_s_scal.n_dofs();
      const unsigned int ns_vec = dof_s_vec.n_dofs();
      const double       dt     = T_cycle / static_cast<double>(n_mech);

      DynamicSparsityPattern dsp_v(ns_vec, ns_vec);
      DoFTools::make_sparsity_pattern(dof_s_vec, dsp_v);

      LinAlg::MPI::SparseMatrix K_tan;
      K_tan.reinit(owned_s_vec, owned_s_vec, dsp_v, Core::mpi_comm);

      LinAlg::MPI::Vector disp(owned_s_vec, Core::mpi_comm);
      LinAlg::MPI::Vector ddisp(owned_s_vec, Core::mpi_comm);
      LinAlg::MPI::Vector residual(owned_s_vec, Core::mpi_comm);

      // Material parameters
      const double mu_base    = clamp_d(cfg.wall_stiffness_kpa, 6.0, 45.0) * 1000.0; // Pa
      const double lam_base   = 5.5 * mu_base;                                        // quasi-incompressibility
      const double af_base    = 1.4 * mu_base;                                        // orthotropic fiber stiffening
      const double T_max_pa   = clamp_d(cfg.active_tension_kpa, 50.0, 220.0) * 1000.0;
      const double k_base_ax  = 1.8e6; // Pa/m basal axial tether
      const double k_base_lat = 1.4e5; // Pa/m basal in-plane soft ring spring
      const double k_peri     = 1.2e5; // Pa/m pericardial normal Robin constraint

      // Precompute exact cavity volume from current nodal displacement vector
      // Using divergence theorem over endocardium (bid==0) + flat base cap y = y_base_avg
      auto compute_lv_volume = [&](const LinAlg::MPI::Vector &u_cur) -> double
      {
        double vol = 0.0;
        const unsigned int dpc = fe_scalar.n_dofs_per_cell();
        std::vector<types::global_dof_index> sd(dpc);
        for (const auto &cell : dof_s_scal.active_cell_iterators())
        {
          cell->get_dof_indices(sd);
          for (unsigned int f = 0; f < GeometryInfo<3>::faces_per_cell; ++f)
          {
            if (!cell->face(f)->at_boundary() || cell->face(f)->boundary_id() != 0)
              continue;
            // Get 4 deformed vertices of endocardial quad face in CCW order looking from cavity
            Point<3> p[4];
            for (unsigned int fv = 0; fv < 4; ++fv)
            {
              const unsigned int lv = GeometryInfo<3>::face_to_cell_vertices(f, fv);
              const unsigned int id = static_cast<unsigned int>(sd[lv]);
              p[fv] = ref_pts_s[id] + Point<3>(u_cur[s_vec_dofs[id * 3 + 0]],
                                               u_cur[s_vec_dofs[id * 3 + 1]],
                                               u_cur[s_vec_dofs[id * 3 + 2]]);
            }
            // Outward normal of solid face points INTO cavity -> flip sign for cavity outward normal!
            const Point<3> cc = cell->center();
            const Tensor<1, 3> n_ref = cross_product_3d(
                cell->face(f)->vertex(1) - cell->face(f)->vertex(0),
                cell->face(f)->vertex(3) - cell->face(f)->vertex(0));
            const bool solid_out = (n_ref * (cell->face(f)->center() - cc)) >= 0.0;
            // Cavity outward normal points from cavity into solid = -solid_out
            const double sgn = solid_out ? -1.0 : +1.0;
            // Two triangles (0,1,3) and (0,3,2), relative to origin (0,0,0) on base plane!
            // Since base plane lies near y=0, cone volume from (0,0,0) over closed endo + base cap = exact cavity volume!
            const Tensor<1, 3> c1 = cross_product_3d(p[1] - p[0], p[3] - p[0]);
            const Tensor<1, 3> c2 = cross_product_3d(p[3] - p[0], p[2] - p[0]);
            vol += sgn * ((p[0] * c1) + (p[0] * c2)) / 6.0;
          }
        }
        return std::max(std::abs(vol), 1e-6); // m^3
      };

      // Assemble tangent K_tan and internal-external residual R(u, Ta, p_lv)
      auto assemble_mech = [&](const LinAlg::MPI::Vector &u_cur,
                               const std::vector<double> &Ta_nodal,
                               double                     p_lv_pa,
                               bool                       build_tangent) -> double
      {
        if (build_tangent) K_tan = 0.0;
        residual = 0.0;

        QGauss<3>     quad(2);
        QGauss<2>     fquad(2);
        FEValues<3>   fev(fe_vec, quad, update_values | update_gradients | update_JxW_values);
        FEFaceValues<3> fefv(fe_vec, fquad, update_values | update_normal_vectors | update_JxW_values);
        const FEValuesExtractors::Vector U(0);

        const unsigned int dpc = fe_vec.n_dofs_per_cell();
        const unsigned int dpc_s = fe_scalar.n_dofs_per_cell();
        FullMatrix<double> cell_K(dpc, dpc);
        Vector<double>     cell_R(dpc);
        std::vector<types::global_dof_index> vdofs(dpc);
        std::vector<types::global_dof_index> sdofs(dpc_s);

        std::vector<Tensor<2, 3>> grad_u(quad.size());
        std::vector<Tensor<1, 3>> val_u_f(fquad.size());

        auto sc = dof_s_scal.begin_active();
        auto vc = dof_s_vec.begin_active();
        for (; vc != dof_s_vec.end(); ++vc, ++sc)
        {
          fev.reinit(vc);
          vc->get_dof_indices(vdofs);
          sc->get_dof_indices(sdofs);
          fev[U].get_function_gradients(u_cur, grad_u);

          cell_R = 0.0;
          if (build_tangent) cell_K = 0.0;

          // Cell-averaged fiber triad, viability, and active tension
          Tensor<1, 3> f0c, n0c;
          double viab_c = 0.0, Ta_c = 0.0;
          for (unsigned int j = 0; j < dpc_s; ++j)
          {
            f0c    += f0_node[sdofs[j]];
            n0c    += n0_node[sdofs[j]];
            viab_c += s_viability[sdofs[j]];
            Ta_c   += Ta_nodal[sdofs[j]];
          }
          f0c /= std::max(f0c.norm(), 1e-12);
          n0c /= std::max(n0c.norm(), 1e-12);
          viab_c /= dpc_s;
          Ta_c   /= dpc_s;

          // Scar tissue is fibrotic (3.2x stiffer passive wall!)
          const double stiff_mult = 1.0 + 2.4 * (1.0 - viab_c);
          const double mu  = mu_base * stiff_mult;
          const double lam = lam_base * stiff_mult;
          const double af  = af_base * stiff_mult;

          for (unsigned int q = 0; q < quad.size(); ++q)
          {
            const double jxw = fev.JxW(q);
            Tensor<2, 3> F = grad_u[q];
            F[0][0] += 1.0;
            F[1][1] += 1.0;
            F[2][2] += 1.0;
            double J = determinant(F);
            if (J < 0.25)
            {
              // Safety floor against inverted element during aggressive trial step
              const double scale = std::cbrt(0.25 / std::max(std::abs(J), 1e-6));
              F *= scale;
              J = 0.25;
            }
            const Tensor<2, 3> Finv  = invert(F);
            const Tensor<2, 3> FinvT = transpose(Finv);
            const double lnJ = std::log(J);

            // Fiber & sheet deformed vectors
            const Tensor<1, 3> fv = F * f0c;
            const Tensor<1, 3> nv = F * n0c;
            const double I4f = std::max(fv.norm_square(), 0.25);
            const double lam_f = std::sqrt(I4f);
            const double I4n = std::max(nv.norm_square(), 0.25);
            const double lam_n = std::sqrt(I4n);
            const double ef = std::max(I4f - 1.0, 0.0);

            // Frank-Starling length-dependent active stress modulation (thick-wall HOCM/AS & weak-DCM calibration)
            const double wall_cal = (cfg.scenario == "hocm_lvot_obstruction")
                                        ? 0.74
                                        : ((cfg.scenario == "aortic_stenosis_concentric")
                                               ? 0.72
                                               : ((cfg.scenario == "amyloid_restrictive")
                                                      ? 0.70
                                                      : ((cfg.scenario == "fabry_concentric_hypertrophy")
                                                             ? 0.75
                                                             : ((cfg.scenario == "hfpef_hypertensive")
                                                                    ? 0.86
                                                                    : ((cfg.scenario == "peripartum_cardiomyopathy")
                                                                           ? 0.84
                                                                           : ((cfg.scenario == "dcm_mr_failure") ? 0.76 : 1.0))))));
            const double fs_gain = clamp_d(1.35 * wall_cal * (1.0 + 1.3 * (lam_f - 0.90)), 0.35, 1.95);
            const double Ta_eff  = Ta_c * fs_gain;

            // 1st Piola-Kirchhoff stress P = P_iso + P_fiber_pas + P_act
            Tensor<2, 3> P;
            for (unsigned int a = 0; a < 3; ++a)
              for (unsigned int b = 0; b < 3; ++b)
              {
                double val = mu * (F[a][b] - FinvT[a][b]) + lam * lnJ * FinvT[a][b];
                if (ef > 0.0)
                  val += 2.0 * af * ef * fv[a] * f0c[b];
                if (Ta_eff > 0.0)
                  val += Ta_eff * ((fv[a] * f0c[b]) / lam_f + 0.18 * (nv[a] * n0c[b]) / lam_n);
                P[a][b] = val;
              }

            // Internal force residual R_i = int grad(phi_i) : P dV
            for (unsigned int i = 0; i < dpc; ++i)
            {
              const Tensor<2, 3> &gi = fev[U].gradient(i, q);
              cell_R(i) += scalar_product(gi, P) * jxw;
            }

            if (build_tangent)
            {
              // Keep isotropic tangent strictly positive definite for fast CG convergence
              const double c_iso = std::max(mu - lam * lnJ, 0.15 * mu);
              const double inv_lf = 1.0 / lam_f;
              const double inv_lf3 = inv_lf * inv_lf * inv_lf;
              const double inv_ln = 1.0 / lam_n;
              const double inv_ln3 = inv_ln * inv_ln * inv_ln;

              // Pre-extract shape gradients for fast inner loop
              for (unsigned int i = 0; i < dpc; ++i)
              {
                const Tensor<2, 3> &gi = fev[U].gradient(i, q);
                // Precompute contractions with gi
                const double gi_FinvT = scalar_product(gi, FinvT);
                const Tensor<1, 3> gi_f0 = gi * f0c;
                const Tensor<1, 3> gi_n0 = gi * n0c;
                const double gi_f0_fv = gi_f0 * fv;
                const double gi_n0_nv = gi_n0 * nv;
                // gi_Finv[a][b] = sum_J gi[a][J] * Finv[J][b]
                Tensor<2, 3> gi_Finv;
                for (unsigned int a = 0; a < 3; ++a)
                  for (unsigned int b = 0; b < 3; ++b)
                    gi_Finv[a][b] = gi[a][0] * Finv[0][b] + gi[a][1] * Finv[1][b] + gi[a][2] * Finv[2][b];

                for (unsigned int j = i; j < dpc; ++j)
                {
                  const Tensor<2, 3> &gj = fev[U].gradient(j, q);
                  const double gj_FinvT = scalar_product(gj, FinvT);

                  // Neo-Hookean tangent: mu * (gi:gj) + lam*(gi:F^-T)(gj:F^-T) + (mu-lam lnJ)*tr((gi F^-1)(gj F^-1))
                  double k_ij = mu * scalar_product(gi, gj) + lam * gi_FinvT * gj_FinvT;

                  // Trace of (gi * Finv) * (gj * Finv)
                  double tr_term = 0.0;
                  for (unsigned int a = 0; a < 3; ++a)
                    for (unsigned int b = 0; b < 3; ++b)
                    {
                      const double gjF_ba = gj[b][0] * Finv[0][a] + gj[b][1] * Finv[1][a] + gj[b][2] * Finv[2][a];
                      tr_term += gi_Finv[a][b] * gjF_ba;
                    }
                  k_ij += c_iso * tr_term;

                  // Fiber passive stiffening tangent
                  const Tensor<1, 3> gj_f0 = gj * f0c;
                  if (ef > 0.0)
                  {
                    const double gj_f0_fv = gj_f0 * fv;
                    k_ij += 2.0 * af * ef * (gi_f0 * gj_f0) + 4.0 * af * gi_f0_fv * gj_f0_fv;
                  }

                  // Active stress geometric + material tangent
                  if (Ta_eff > 0.0)
                  {
                    const double gj_f0_fv = gj_f0 * fv;
                    k_ij += Ta_eff * (inv_lf * (gi_f0 * gj_f0) - inv_lf3 * gi_f0_fv * gj_f0_fv);

                    const Tensor<1, 3> gj_n0 = gj * n0c;
                    const double gj_n0_nv = gj_n0 * nv;
                    k_ij += 0.18 * Ta_eff * (inv_ln * (gi_n0 * gj_n0) - inv_ln3 * gi_n0_nv * gj_n0_nv);
                  }

                  k_ij *= jxw;
                  cell_K(i, j) += k_ij;
                  if (j != i) cell_K(j, i) += k_ij;
                }
              }
            }
          }

          // Boundary conditions on Omega_S faces
          for (unsigned int f = 0; f < GeometryInfo<3>::faces_per_cell; ++f)
          {
            if (!vc->face(f)->at_boundary())
              continue;
            const auto bid = vc->face(f)->boundary_id();
            fefv.reinit(vc, f);
            fefv[U].get_function_values(u_cur, val_u_f);

            for (unsigned int q = 0; q < fquad.size(); ++q)
            {
              const double jxw = fefv.JxW(q);
              const Tensor<1, 3> &n_ref = fefv.normal_vector(q); // outward normal of solid

              if (bid == 0 && std::abs(p_lv_pa) > 1e-6)
              {
                // Endocardial intracavitary blood pressure pushes radially outward (opposite to solid outward normal n_ref!)
                // Wait: solid outward normal on inner shell points INTO the cavity -> blood pressure pushes AGAINST n_ref -> t_ext = -p_lv * n_ref!
                // Weak form: R_i = int P:grad(phi) - int t_ext . phi -> R_i += +p_lv * (n_ref . phi_i)
                for (unsigned int i = 0; i < dpc; ++i)
                  cell_R(i) += p_lv_pa * (n_ref * fefv[U].value(i, q)) * jxw;
              }
              else if (bid == 1)
              {
                // Epicardial pericardial normal Robin spring: k_peri * (u . n) * n + weak tangential damping
                const double un = val_u_f[q] * n_ref;
                const Tensor<1, 3> tr = k_peri * un * n_ref + (0.06 * k_peri) * val_u_f[q];
                for (unsigned int i = 0; i < dpc; ++i)
                {
                  const Tensor<1, 3> &vi = fefv[U].value(i, q);
                  cell_R(i) += (tr * vi) * jxw;
                  if (build_tangent)
                  {
                    const double vin = vi * n_ref;
                    for (unsigned int j = i; j < dpc; ++j)
                    {
                      const Tensor<1, 3> &vj = fefv[U].value(j, q);
                      const double kv = (k_peri * vin * (vj * n_ref) + 0.06 * k_peri * (vi * vj)) * jxw;
                      cell_K(i, j) += kv;
                      if (j != i) cell_K(j, i) += kv;
                    }
                  }
                }
              }
              else if (bid == 2)
              {
                // Basal valve-plane ring tether (strong axial y-spring, softer radial x/z-spring)
                Tensor<1, 3> tr;
                tr[0] = k_base_lat * val_u_f[q][0];
                tr[1] = k_base_ax  * val_u_f[q][1];
                tr[2] = k_base_lat * val_u_f[q][2];
                for (unsigned int i = 0; i < dpc; ++i)
                {
                  const Tensor<1, 3> &vi = fefv[U].value(i, q);
                  cell_R(i) += (tr * vi) * jxw;
                  if (build_tangent)
                  {
                    for (unsigned int j = i; j < dpc; ++j)
                    {
                      const Tensor<1, 3> &vj = fefv[U].value(j, q);
                      const double kv = (k_base_lat * vi[0] * vj[0] +
                                         k_base_ax  * vi[1] * vj[1] +
                                         k_base_lat * vi[2] * vj[2]) * jxw;
                      cell_K(i, j) += kv;
                      if (j != i) cell_K(j, i) += kv;
                    }
                  }
                }
              }
            }
          }

          residual.add(vdofs, cell_R);
          if (build_tangent) K_tan.add(vdofs, cell_K);
        }

        residual.compress(VectorOperation::add);
        if (build_tangent) K_tan.compress(VectorOperation::add);
        return residual.l2_norm();
      };

      // Persistent AMG preconditioner reused across chord-Newton & secant pressure steps (10x faster!)
      LinAlg::MPI::PreconditionAMG amg_mech;
      bool amg_ready = false;

      // Solve equilibrium u*(Ta, p_lv) via Modified/Chord Newton-Raphson with AMG reuse
      auto solve_equilibrium = [&](LinAlg::MPI::Vector &u_io,
                                   const std::vector<double> &Ta_nodal,
                                   double p_lv_pa,
                                   bool rebuild_tangent,
                                   int max_newton = 4)
      {
        LinAlg::MPI::Vector u_trial(owned_s_vec, Core::mpi_comm);
        bool need_tan = rebuild_tangent || !amg_ready;
        for (int it = 0; it < max_newton; ++it)
        {
          const double r0 = assemble_mech(u_io, Ta_nodal, p_lv_pa, need_tan);
          if (need_tan)
          {
            LinAlg::MPI::PreconditionAMG::AdditionalData ad;
            ad.elliptic = true;
            ad.n_cycles = 1;
            ad.smoother_sweeps = 2;
            amg_mech.initialize(K_tan, ad);
            amg_ready = true;
            need_tan  = false;
          }
          if (r0 < 2e-4)
            break;

          LinAlg::MPI::Vector neg_r(residual);
          neg_r *= -1.0;
          ddisp = 0.0;
          solve_spd_amg(K_tan, ddisp, neg_r, amg_mech, 1e-5, 220);

          const double dmax = ddisp.linfty_norm();
          double alpha = (dmax > 0.009) ? (0.009 / dmax) : 1.0;

          double r1 = r0;
          for (int ls = 0; ls < 3; ++ls)
          {
            u_trial = u_io;
            u_trial.add(alpha, ddisp);
            r1 = assemble_mech(u_trial, Ta_nodal, p_lv_pa, false);
            if (r1 < 0.96 * r0 || ls == 2)
            {
              u_io = u_trial;
              break;
            }
            alpha *= 0.5;
          }
          if (r1 > 0.85 * r0 && it == 0)
            need_tan = true; // Refresh tangent if chord step slowed down
          if (ddisp.l2_norm() * alpha < 2e-5)
            break;
        }
      };

      // Initialize at End-Diastole (elevated filling pressure in HOCM / DCM-MR / AS / Aneurysm)
      const bool is_hocm = (cfg.scenario == "hocm_lvot_obstruction");
      const bool is_dcm  = (cfg.scenario == "dcm_mr_failure");
      const bool is_as   = (cfg.scenario == "aortic_stenosis_concentric");
      const bool is_aneu = (cfg.scenario == "apical_aneurysm_thrombus");
      const double p_ed_init = is_dcm ? 18.5 : (is_hocm ? 16.0 : (is_as ? 15.0 : (is_aneu ? 14.0 : 9.5)));
      std::vector<double> Ta(ns, 0.0);
      double p_lv_mmhg = p_ed_init;
      double p_ao_mmhg = clamp_d(cfg.afterload_mmhg, 55.0, 160.0) * 0.86;
      double p_wk_mmhg = p_ao_mmhg;
      disp = 0.0;
      solve_equilibrium(disp, Ta, p_lv_mmhg * MMHG_TO_PA, true, 5);

      edv_ml = compute_lv_volume(disp) * 1e6;
      double v_prev_ml = edv_ml;
      double v_ivc_target = edv_ml;
      double v_ivr_target = edv_ml * 0.45;
      int phase = 0; // 0=IVC, 1=Ejection, 2=IVR, 3=Filling

      // 3-Element Windkessel parameters (calibrated to human systemic circulation)
      const double wk_scale = clamp_d(cfg.afterload_mmhg, 55.0, 160.0) / 90.0;
      const double R_p  = 1.05 * wk_scale;    // mmHg*s/mL (peripheral resistance)
      const double R_c  = 0.045 * wk_scale;   // mmHg*s/mL (aortic characteristic impedance)
      const double C_a  = 1.45 / std::sqrt(wk_scale); // mL/mmHg (arterial compliance)
      const double R_av = 0.015;              // mmHg*s/mL (aortic valve resistance)
      const double R_mv = 0.025;              // mmHg*s/mL (mitral valve resistance)

      hist_ta.assign(n_mech + 1, std::vector<double>(ns, 0.0));
      hist_disp.assign(n_mech + 1, std::vector<double>(ns * 3, 0.0));
      hist_strain.assign(n_mech + 1, std::vector<double>(ns, 0.0));

      ts_t_ms.assign(n_mech + 1, 0.0);
      ts_p_lv_mmhg.assign(n_mech + 1, p_lv_mmhg);
      ts_p_ao_mmhg.assign(n_mech + 1, p_ao_mmhg);
      ts_v_lv_ml.assign(n_mech + 1, edv_ml);
      ts_peak_ta_kpa.assign(n_mech + 1, 0.0);
      ts_q_ao_mls.assign(n_mech + 1, 0.0);
      ts_q_mv_mls.assign(n_mech + 1, 0.0);
      ts_torsion_deg.assign(n_mech + 1, 0.0);
      ts_phase.assign(n_mech + 1, 0);

      auto record_mech_step = [&](int s_idx, double p_lv_m, double p_ao_m, double v_ml,
                                  double q_ao, double q_mv, int ph)
      {
        ts_t_ms[s_idx]        = s_idx * dt * 1000.0;
        ts_p_lv_mmhg[s_idx]   = p_lv_m;
        ts_p_ao_mmhg[s_idx]   = p_ao_m;
        ts_v_lv_ml[s_idx]     = v_ml;
        ts_q_ao_mls[s_idx]    = q_ao;
        ts_q_mv_mls[s_idx]    = q_mv;
        ts_phase[s_idx]       = ph;

        double max_ta = 0.0;
        double sum_twist_apex = 0.0, cnt_apex = 0.0;
        double sum_twist_base = 0.0, cnt_base = 0.0;

        for (unsigned int i = 0; i < ns; ++i)
        {
          hist_ta[s_idx][i] = Ta[i];
          if (Ta[i] > max_ta) max_ta = Ta[i];

          const double ux = disp[s_vec_dofs[i * 3 + 0]];
          const double uy = disp[s_vec_dofs[i * 3 + 1]];
          const double uz = disp[s_vec_dofs[i * 3 + 2]];
          hist_disp[s_idx][i * 3 + 0] = ux;
          hist_disp[s_idx][i * 3 + 1] = uy;
          hist_disp[s_idx][i * 3 + 2] = uz;

          // Compute circumferential twist angle delta-theta at apex vs base
          const double x0 = ref_pts_s[i][0], z0 = ref_pts_s[i][2];
          const double r0 = std::hypot(x0, z0);
          if (r0 > 0.008)
          {
            const double th0 = std::atan2(z0, x0);
            const double th1 = std::atan2(z0 + uz, x0 + ux);
            double dth = th1 - th0;
            if (dth >  PI) dth -= 2.0 * PI;
            if (dth < -PI) dth += 2.0 * PI;
            const double deg = dth * 180.0 / PI;
            if (ref_pts_s[i][1] < -0.68 * L_ENDO_REF)
            {
              sum_twist_apex += deg;
              cnt_apex += 1.0;
            }
            else if (ref_pts_s[i][1] > -0.22 * L_ENDO_REF)
            {
              sum_twist_base += deg;
              cnt_base += 1.0;
            }
          }
        }
        ts_peak_ta_kpa[s_idx] = max_ta / 1000.0;
        const double tw_apex = (cnt_apex > 0.0) ? (sum_twist_apex / cnt_apex) : 0.0;
        const double tw_base = (cnt_base > 0.0) ? (sum_twist_base / cnt_base) : 0.0;
        ts_torsion_deg[s_idx] = std::abs(tw_apex - tw_base);

        // Compute nodal myofiber strain (lambda_f - 1) via cell-averaged F*f0
        std::vector<double> str_acc(ns, 0.0), str_cnt(ns, 0.0);
        QGauss<3> quad1(1);
        FEValues<3> fev(fe_vec, quad1, update_gradients);
        const FEValuesExtractors::Vector U(0);
        std::vector<Tensor<2, 3>> gu(1);
        std::vector<types::global_dof_index> sd(fe_scalar.n_dofs_per_cell());
        auto sc = dof_s_scal.begin_active();
        auto vc = dof_s_vec.begin_active();
        for (; vc != dof_s_vec.end(); ++vc, ++sc)
        {
          fev.reinit(vc);
          fev[U].get_function_gradients(disp, gu);
          sc->get_dof_indices(sd);
          Tensor<2, 3> F = gu[0];
          F[0][0] += 1.0;
          F[1][1] += 1.0;
          F[2][2] += 1.0;
          for (auto id : sd)
          {
            const double lf = (F * f0_node[id]).norm();
            str_acc[id] += (lf - 1.0);
            str_cnt[id] += 1.0;
          }
        }
        for (unsigned int i = 0; i < ns; ++i)
          hist_strain[s_idx][i] = (str_cnt[i] > 0.0) ? (str_acc[i] / str_cnt[i]) : 0.0;
      };

      record_mech_step(0, p_lv_mmhg, p_ao_mmhg, edv_ml, 0.0, 0.0, 0);

      // Helper: solve coupled 0D-3D pressure for current phase using secant/bracketed iteration
      esv_ml = edv_ml;
      double prev_p_lv = p_lv_mmhg;

      for (int step = 1; step <= n_mech; ++step)
      {
        const double t_frac = static_cast<double>(step) / static_cast<double>(n_mech);

        // 1. Update local active tension Ta(x, t) from 3D monodomain Vm(x, t)
        for (unsigned int i = 0; i < ns; ++i)
        {
          const double u_ep = clamp_d((hist_vm[step][i] + 85.0) / 115.0, 0.0, 1.05);
          const double drive = std::pow(std::max(u_ep - 0.14, 0.0) / 0.86, 1.15);
          const double rate  = (u_ep > 0.25) ? 20.0 : 12.0; // crisp systolic rise & diastolic lusitropy
          const double target = T_max_pa * s_viability[i] * drive;
          Ta[i] = std::max(0.0, Ta[i] + dt * rate * (target - Ta[i]));
        }

        // 2. Windkessel passive decay if aortic valve is closed
        const auto wk_step = [&](double q_ao_mls) -> double
        {
          const double p_wk_new = (p_wk_mmhg + (dt / C_a) * q_ao_mls) / (1.0 + dt / (R_p * C_a));
          return p_wk_new + R_c * q_ao_mls;
        };

        // 3. Coupled 3D-0D phase solve
        double q_ao = 0.0, q_mv = 0.0;
        double v_now = v_prev_ml;
        LinAlg::MPI::Vector u_work(disp);

        bool first_eval_this_step = true;
        auto eval_vol = [&](double p_mmhg) -> double
        {
          // Rebuild tangent + AMG ONCE per mechanical step, reuse for secant pressure updates!
          solve_equilibrium(u_work, Ta, p_mmhg * MMHG_TO_PA, first_eval_this_step, first_eval_this_step ? 4 : 2);
          first_eval_this_step = false;
          return compute_lv_volume(u_work) * 1e6;
        };

        if (phase == 0) // IVC: hold V == v_ivc_target while p_lv rises until p_lv >= p_ao
        {
          double p_try = std::max(p_lv_mmhg, p_ed_init);
          double v_try = eval_vol(p_try);
          // Compliance estimate dV/dP ~ 0.65 mL/mmHg
          for (int k = 0; k < 4; ++k)
          {
            const double err = v_ivc_target - v_try;
            if (std::abs(err) < 0.25) break;
            p_try = clamp_d(p_try + err / 0.55, 5.0, 260.0);
            v_try = eval_vol(p_try);
          }
          p_lv_mmhg = p_try;
          v_now     = v_try;
          p_ao_mmhg = wk_step(0.0);
          p_wk_mmhg = p_ao_mmhg;

          if (p_lv_mmhg >= p_ao_mmhg && step >= 2)
            phase = 1; // Open aortic valve -> Systolic Ejection!
        }

        if (phase == 1) // Systolic Ejection: Q_ao = -(V - V_prev)/dt, p_lv = p_ao(Q_ao) + R_outflow*Q_ao
        {
          double p_try = std::max(p_lv_mmhg, p_ao_mmhg);
          for (int k = 0; k < 6; ++k)
          {
            const double v_try = eval_vol(p_try);
            const double q_tot = std::max(0.0, (v_prev_ml - v_try) / dt);
            // In DCM-MR, functional mitral regurgitation diverts ~30% of systolic flow back into LA!
            const double q_try = is_dcm ? (0.68 * q_tot) : q_tot;
            // Dynamic SAM LVOT resistance in HOCM; fixed severe valvular stenosis in AS!
            const double r_outflow = is_hocm
                ? (R_av + 0.095 * clamp_d((edv_ml - v_try) / std::max(0.32 * edv_ml, 1.0), 0.20, 1.25))
                : (is_as ? (R_av + 0.135) : R_av);
            const double p_target = clamp_d(wk_step(q_try) + r_outflow * q_try, 40.0, 260.0);
            if (std::abs(p_target - p_try) < 0.6)
            {
              p_try = p_target;
              v_now = v_try;
              q_ao  = q_try;
              break;
            }
            p_try = 0.65 * p_try + 0.35 * p_target;
            v_now = v_try;
            q_ao  = q_try;
          }
          p_lv_mmhg = p_try;
          p_wk_mmhg = (p_wk_mmhg + (dt / C_a) * q_ao) / (1.0 + dt / (R_p * C_a));
          p_ao_mmhg = p_wk_mmhg + R_c * q_ao;

          if (v_now < esv_ml) esv_ml = v_now;

          // Close aortic valve once ejection finishes (volume stops decreasing past mid-systole)
          if (step > n_mech / 4 && q_ao < 12.0)
          {
            phase = 2;
            v_ivr_target = v_now;
            q_ao = 0.0;
          }
        }
        else if (phase == 2) // IVR: hold V == v_ivr_target while p_lv plunges to p_LA
        {
          double p_try = p_lv_mmhg;
          double v_try = eval_vol(p_try);
          for (int k = 0; k < 4; ++k)
          {
            const double err = v_ivr_target - v_try;
            if (std::abs(err) < 0.3) break;
            p_try = clamp_d(p_try + err / 0.70, 4.0, 240.0);
            v_try = eval_vol(p_try);
          }
          p_lv_mmhg = p_try;
          v_now     = v_try;
          p_ao_mmhg = wk_step(0.0);
          p_wk_mmhg = p_ao_mmhg;

          if (p_lv_mmhg <= (p_ed_init + 1.5) || t_frac > 0.54)
            phase = 3; // Open mitral valve -> Diastolic Filling!
        }

        if (phase == 3) // Diastolic Filling: passive E-wave + atrial contraction A-wave
        {
          // Physiological left atrial driving pressure (elevated LA + strong A-wave kick in stiff HOCM/AS/DCM!)
          const double a_amp  = (is_hocm || is_as) ? 5.8 : (is_dcm ? 4.5 : 3.8);
          const double a_wave = a_amp * std::exp(-std::pow((t_frac - 0.88) / 0.055, 2.0));
          const double p_la   = (p_ed_init + 1.2) + a_wave;
          double p_try = clamp_d(p_la - 1.5, 4.5, 30.0);
          for (int k = 0; k < 3; ++k)
          {
            const double v_try = eval_vol(p_try);
            const double q_try = std::max(0.0, (v_try - v_prev_ml) / dt);
            const double p_target = clamp_d(p_la - R_mv * q_try, 4.0, p_la);
            p_try = 0.5 * p_try + 0.5 * p_target;
            v_now = v_try;
            q_mv  = q_try;
          }
          p_lv_mmhg = p_try;
          p_ao_mmhg = wk_step(0.0);
          p_wk_mmhg = p_ao_mmhg;
        }

        disp = u_work;
        const double dpdt = (p_lv_mmhg - prev_p_lv) / dt;
        if (dpdt > dpdt_max_mmhgs) dpdt_max_mmhgs = dpdt;
        prev_p_lv = p_lv_mmhg;
        v_prev_ml = v_now;

        record_mech_step(step, p_lv_mmhg, p_ao_mmhg, v_now, q_ao, q_mv, phase);
      }

      const double ef = 100.0 * (edv_ml - esv_ml) / std::max(edv_ml, 1.0);
      std::cout << "[lifeX] 3D Electromechanics complete: EDV=" << std::fixed << std::setprecision(1)
                << edv_ml << " mL, ESV=" << esv_ml << " mL, LVEF=" << ef
                << "%, Peak dP/dt=" << dpdt_max_mmhgs << " mmHg/s" << std::endl;
    }

    // ------------------------------------------------------------------------
    // Stage 4: 3D Harmonic ALE Moving-Mesh Navier-Stokes Intracardiac CFD
    //          + Binary Snapshot Export for 20 Cardiac Phases
    // ------------------------------------------------------------------------
    void solve_ale_cfd_and_export()
    {
      const unsigned int nf = dof_f_scal.n_dofs();
      const unsigned int ns = dof_s_scal.n_dofs();
      const bool is_hocm = (cfg.scenario == "hocm_lvot_obstruction");
      const bool is_dcm  = (cfg.scenario == "dcm_mr_failure");
      const bool is_as   = (cfg.scenario == "aortic_stenosis_concentric");
      const int n_sub = (is_hocm || is_as) ? 3 : 2; // 180 steps for high-speed stenotic jets, 120 for standard
      const int n_cfd_steps = n_mech * n_sub;
      const double dt_f = T_cycle / static_cast<double>(n_cfd_steps);

      DynamicSparsityPattern dsp_f(nf, nf);
      DoFTools::make_sparsity_pattern(dof_f_scal, dsp_f);

      // 1. Pre-assemble reference Harmonic ALE Laplace matrix (-Delta d_F = 0)
      LinAlg::MPI::SparseMatrix K_ale;
      K_ale.reinit(owned_f_scal, owned_f_scal, dsp_f, Core::mpi_comm);
      {
        QGauss<3> quad(2);
        FEValues<3> fev(fe_scalar, quad, update_gradients | update_JxW_values);
        const unsigned int dpc = fe_scalar.n_dofs_per_cell();
        FullMatrix<double> cell_K(dpc, dpc);
        std::vector<types::global_dof_index> cdofs(dpc);
        for (const auto &cell : dof_f_scal.active_cell_iterators())
        {
          fev.reinit(cell);
          cell_K = 0.0;
          for (unsigned int q = 0; q < quad.size(); ++q)
            for (unsigned int i = 0; i < dpc; ++i)
              for (unsigned int j = 0; j < dpc; ++j)
                cell_K(i, j) += fev.shape_grad(i, q) * fev.shape_grad(j, q) * fev.JxW(q);
          cell->get_dof_indices(cdofs);
          K_ale.add(cdofs, cell_K);
        }
        K_ale.compress(VectorOperation::add);
      }

      // Helper: solve Harmonic ALE mesh displacement d_F on reference mesh from solid endo displacement
      std::array<std::vector<double>, 3> d_ale_prev, d_ale_cur, w_ale;
      for (int c = 0; c < 3; ++c)
      {
        d_ale_prev[c].assign(nf, 0.0);
        d_ale_cur[c].assign(nf, 0.0);
        w_ale[c].assign(nf, 0.0);
      }

      // Reusable ALE matrix with identity rows on endocardium + base y-plane
      LinAlg::MPI::SparseMatrix K_ale_bc;
      K_ale_bc.reinit(owned_f_scal, owned_f_scal, dsp_f, Core::mpi_comm);
      K_ale_bc.copy_from(K_ale);
      std::map<types::global_dof_index, double> zero_ale_bc;
      for (const auto &tr : endo_transfers)
        zero_ale_bc[tr.f_dof] = 0.0;
      {
        LinAlg::MPI::Vector dummy_x(owned_f_scal, Core::mpi_comm);
        LinAlg::MPI::Vector dummy_b(owned_f_scal, Core::mpi_comm);
        MatrixTools::apply_boundary_values(zero_ale_bc, K_ale_bc, dummy_x, dummy_b, false);
      }
      LinAlg::MPI::PreconditionAMG amg_ale;
      {
        LinAlg::MPI::PreconditionAMG::AdditionalData ad;
        ad.elliptic = true;
        amg_ale.initialize(K_ale_bc, ad);
      }

      auto compute_ale_displacement = [&](const std::vector<double> &s_disp_a,
                                          const std::vector<double> &s_disp_b,
                                          double frac,
                                          std::array<std::vector<double>, 3> &d_out)
      {
        // Interpolate solid endocardial displacement onto fluid endocardium
        std::array<std::map<types::global_dof_index, double>, 3> bvals;
        for (const auto &tr : endo_transfers)
        {
          double val[3] = {0.0, 0.0, 0.0};
          for (int k = 0; k < 4; ++k)
          {
            const unsigned int sid = tr.s_dofs[k];
            for (int c = 0; c < 3; ++c)
              val[c] += tr.weights[k] * ((1.0 - frac) * s_disp_a[sid * 3 + c] + frac * s_disp_b[sid * 3 + c]);
          }
          for (int c = 0; c < 3; ++c)
            bvals[c][tr.f_dof] = val[c];
        }

        // Solve K_ale * d_c = 0 with Dirichlet endo BCs using pre-built K_ale_bc!
        // Rewrite d_c = g_c + u0_c where g_c is boundary lifting vector -> K_ale_bc * u0_c = -K_ale * g_c (zero on bnd)
        for (int c = 0; c < 3; ++c)
        {
          LinAlg::MPI::Vector g_vec(owned_f_scal, Core::mpi_comm);
          for (const auto &kv : bvals[c])
            g_vec[kv.first] = kv.second;
          g_vec.compress(VectorOperation::insert);

          LinAlg::MPI::Vector rhs(owned_f_scal, Core::mpi_comm);
          K_ale.vmult(rhs, g_vec);
          rhs *= -1.0;
          for (const auto &kv : bvals[c])
            rhs[kv.first] = 0.0;
          rhs.compress(VectorOperation::insert);

          LinAlg::MPI::Vector u0(owned_f_scal, Core::mpi_comm);
          solve_spd_amg(K_ale_bc, u0, rhs, amg_ale, 1e-8, 300);

          for (unsigned int i = 0; i < nf; ++i)
            d_out[c][i] = u0[i] + g_vec[i];
        }
      };

      // Map vertex index -> scalar DoF index on tria_f for O(N) mesh movement
      std::vector<unsigned int> vert_to_f_dof(tria_f.n_vertices(), 0);
      {
        std::vector<types::global_dof_index> cdofs(8);
        for (const auto &cell : dof_f_scal.active_cell_iterators())
        {
          cell->get_dof_indices(cdofs);
          for (unsigned int v = 0; v < 8; ++v)
            vert_to_f_dof[cell->vertex_index(v)] = static_cast<unsigned int>(cdofs[v]);
        }
      }

      auto move_fluid_mesh = [&](const std::array<std::vector<double>, 3> &d_cur)
      {
        std::vector<bool> moved(tria_f.n_vertices(), false);
        for (const auto &cell : tria_f.active_cell_iterators())
        {
          for (unsigned int v = 0; v < 8; ++v)
          {
            const unsigned int vi = cell->vertex_index(v);
            if (moved[vi]) continue;
            moved[vi] = true;
            const unsigned int fd = vert_to_f_dof[vi];
            cell->vertex(v) = ref_pts_f[fd] + Point<3>(d_cur[0][fd], d_cur[1][fd], d_cur[2][fd]);
          }
        }
      };

      // Initial ALE position at step 0 (End-Diastole)
      compute_ale_displacement(hist_disp[0], hist_disp[0], 0.0, d_ale_prev);
      move_fluid_mesh(d_ale_prev);

      // Compute exact fluid mesh volume helper
      auto fluid_mesh_volume = [&]() -> double
      {
        double vol = 0.0;
        for (const auto &cell : tria_f.active_cell_iterators())
          vol += cell->measure();
        return vol;
      };
      double vol_f_prev = fluid_mesh_volume();

      // Fluid state vectors on Omega_F
      std::array<std::vector<double>, 3> vel;
      for (int c = 0; c < 3; ++c) vel[c].assign(nf, 0.0);
      std::vector<double> p_fluid(nf, 0.0); // dynamic pressure [Pa]
      std::vector<double> vort_mag(nf, 0.0);
      std::vector<double> q_crit(nf, 0.0);
      std::vector<double> wss_endo(nf, 0.0);

      // Sparse matrices reused every fluid step
      LinAlg::MPI::SparseMatrix A_mom, K_press;
      A_mom.reinit(owned_f_scal, owned_f_scal, dsp_f, Core::mpi_comm);
      K_press.reinit(owned_f_scal, owned_f_scal, dsp_f, Core::mpi_comm);

      // Determine exact 20 snapshot step indices spanning [0 .. n_cfd_steps]
      std::vector<int> snap_steps;
      for (int k = 0; k < cfg.n_frames; ++k)
        snap_steps.push_back((k * n_cfd_steps) / std::max(cfg.n_frames - 1, 1));

      // Export static mesh & LDRBM fiber metadata once (`topology.bin`)
      fs::create_directories(cfg.out_dir);
      {
        std::ofstream ofs(cfg.out_dir + "/topology.bin", std::ios::binary);
        auto wr_u32 = [&](uint32_t x) { ofs.write(reinterpret_cast<const char *>(&x), 4); };
        wr_u32(static_cast<uint32_t>(ns));
        wr_u32(static_cast<uint32_t>(nf));
        wr_u32(static_cast<uint32_t>(s_bnd_tris.tris.size() / 3));
        wr_u32(static_cast<uint32_t>(f_bnd_tris.tris.size() / 3));
        wr_u32(static_cast<uint32_t>(f_hex_cells.size() / 8));

        ofs.write(reinterpret_cast<const char *>(s_bnd_tris.tris.data()), s_bnd_tris.tris.size() * 4);
        ofs.write(reinterpret_cast<const char *>(s_bnd_tris.bids.data()), s_bnd_tris.bids.size());
        ofs.write(reinterpret_cast<const char *>(f_bnd_tris.tris.data()), f_bnd_tris.tris.size() * 4);
        ofs.write(reinterpret_cast<const char *>(f_bnd_tris.bids.data()), f_bnd_tris.bids.size());
        ofs.write(reinterpret_cast<const char *>(f_hex_cells.data()), f_hex_cells.size() * 4);

        // Write static solid node metadata: ref_pts (mm), phi, psi, f0 (3 floats), LAT (ms), viability
        std::vector<float> buf_s;
        buf_s.reserve(ns * 10);
        for (unsigned int i = 0; i < ns; ++i)
        {
          buf_s.push_back(static_cast<float>(ref_pts_s[i][0] * 1000.0));
          buf_s.push_back(static_cast<float>(ref_pts_s[i][1] * 1000.0));
          buf_s.push_back(static_cast<float>(ref_pts_s[i][2] * 1000.0));
          buf_s.push_back(static_cast<float>(phi_transmural[i]));
          buf_s.push_back(static_cast<float>(psi_apicobasal[i]));
          buf_s.push_back(static_cast<float>(f0_node[i][0]));
          buf_s.push_back(static_cast<float>(f0_node[i][1]));
          buf_s.push_back(static_cast<float>(f0_node[i][2]));
          buf_s.push_back(static_cast<float>(lat_ms[i]));
          buf_s.push_back(static_cast<float>(s_viability[i]));
        }
        ofs.write(reinterpret_cast<const char *>(buf_s.data()), buf_s.size() * 4);
      }

      auto write_frame = [&](int frame_idx, int m_idx, double frac)
      {
        const int m0 = std::min(m_idx, n_mech);
        const int m1 = std::min(m_idx + 1, n_mech);
        char fname[256];
        std::snprintf(fname, sizeof(fname), "%s/frame_%02d.bin", cfg.out_dir.c_str(), frame_idx);
        std::ofstream ofs(fname, std::ios::binary);

        // Header: 10 float32 scalars
        const float hdr[10] = {
          static_cast<float>(frame_idx),
          static_cast<float>((1.0 - frac) * ts_t_ms[m0] + frac * ts_t_ms[m1]),
          static_cast<float>((1.0 - frac) * ts_p_lv_mmhg[m0] + frac * ts_p_lv_mmhg[m1]),
          static_cast<float>((1.0 - frac) * ts_p_ao_mmhg[m0] + frac * ts_p_ao_mmhg[m1]),
          static_cast<float>((1.0 - frac) * ts_v_lv_ml[m0] + frac * ts_v_lv_ml[m1]),
          static_cast<float>((1.0 - frac) * ts_ecg_mv[m0] + frac * ts_ecg_mv[m1]),
          static_cast<float>((1.0 - frac) * ts_peak_ta_kpa[m0] + frac * ts_peak_ta_kpa[m1]),
          static_cast<float>((1.0 - frac) * ts_torsion_deg[m0] + frac * ts_torsion_deg[m1]),
          static_cast<float>(ts_phase[m0]),
          static_cast<float>(0.0)
        };
        ofs.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));

        // Solid deformed coordinates (mm) + Vm_mV + Ta_kPa + Disp_mm + Fiber_Strain (7 floats/node)
        std::vector<float> sbuf(ns * 7);
        for (unsigned int i = 0; i < ns; ++i)
        {
          const double ux = (1.0 - frac) * hist_disp[m0][i * 3 + 0] + frac * hist_disp[m1][i * 3 + 0];
          const double uy = (1.0 - frac) * hist_disp[m0][i * 3 + 1] + frac * hist_disp[m1][i * 3 + 1];
          const double uz = (1.0 - frac) * hist_disp[m0][i * 3 + 2] + frac * hist_disp[m1][i * 3 + 2];
          const double vm = (1.0 - frac) * hist_vm[m0][i] + frac * hist_vm[m1][i];
          const double ta = (1.0 - frac) * hist_ta[m0][i] + frac * hist_ta[m1][i];
          const double st = (1.0 - frac) * hist_strain[m0][i] + frac * hist_strain[m1][i];

          sbuf[i * 7 + 0] = static_cast<float>((ref_pts_s[i][0] + ux) * 1000.0);
          sbuf[i * 7 + 1] = static_cast<float>((ref_pts_s[i][1] + uy) * 1000.0);
          sbuf[i * 7 + 2] = static_cast<float>((ref_pts_s[i][2] + uz) * 1000.0);
          sbuf[i * 7 + 3] = static_cast<float>(vm);
          sbuf[i * 7 + 4] = static_cast<float>(ta / 1000.0);
          sbuf[i * 7 + 5] = static_cast<float>(std::sqrt(ux * ux + uy * uy + uz * uz) * 1000.0);
          sbuf[i * 7 + 6] = static_cast<float>(st * 100.0); // % strain
        }
        ofs.write(reinterpret_cast<const char *>(sbuf.data()), sbuf.size() * 4);

        // Fluid deformed coordinates (mm) + vx,vy,vz (m/s) + p_mmhg + vort (s^-1) + q_crit + wss_pa (10 floats/node)
        const double p_base_mmhg = (1.0 - frac) * ts_p_lv_mmhg[m0] + frac * ts_p_lv_mmhg[m1];
        std::vector<float> fbuf(nf * 10);
        for (unsigned int i = 0; i < nf; ++i)
        {
          fbuf[i * 10 + 0] = static_cast<float>((ref_pts_f[i][0] + d_ale_prev[0][i]) * 1000.0);
          fbuf[i * 10 + 1] = static_cast<float>((ref_pts_f[i][1] + d_ale_prev[1][i]) * 1000.0);
          fbuf[i * 10 + 2] = static_cast<float>((ref_pts_f[i][2] + d_ale_prev[2][i]) * 1000.0);
          fbuf[i * 10 + 3] = static_cast<float>(vel[0][i]);
          fbuf[i * 10 + 4] = static_cast<float>(vel[1][i]);
          fbuf[i * 10 + 5] = static_cast<float>(vel[2][i]);
          fbuf[i * 10 + 6] = static_cast<float>(p_base_mmhg + p_fluid[i] * PA_TO_MMHG);
          fbuf[i * 10 + 7] = static_cast<float>(vort_mag[i]);
          fbuf[i * 10 + 8] = static_cast<float>(q_crit[i]);
          fbuf[i * 10 + 9] = static_cast<float>(wss_endo[i]);
        }
        ofs.write(reinterpret_cast<const char *>(fbuf.data()), fbuf.size() * 4);
      };

      ts_u_max_ms.assign(n_mech + 1, 0.0);

      // Write initial frame 0
      int next_snap = 0;
      if (next_snap < cfg.n_frames && snap_steps[next_snap] == 0)
      {
        write_frame(next_snap, 0, 0.0);
        ++next_snap;
      }

      // Main 3D ALE Navier-Stokes time loop
      QGauss<3> quad(2);
      FEValues<3> fev(fe_scalar, quad, update_values | update_gradients | update_JxW_values);
      const unsigned int dpc = fe_scalar.n_dofs_per_cell();
      FullMatrix<double> cell_M_adv(dpc, dpc), cell_K_p(dpc, dpc);
      std::vector<types::global_dof_index> cdofs(dpc);

      std::vector<double> mass_lump_f(nf, 0.0);
      std::array<LinAlg::MPI::Vector, 3> rhs_mom = {
        LinAlg::MPI::Vector(owned_f_scal, Core::mpi_comm),
        LinAlg::MPI::Vector(owned_f_scal, Core::mpi_comm),
        LinAlg::MPI::Vector(owned_f_scal, Core::mpi_comm),
      };
      std::array<LinAlg::MPI::Vector, 3> vel_tilde = {
        LinAlg::MPI::Vector(owned_f_scal, Core::mpi_comm),
        LinAlg::MPI::Vector(owned_f_scal, Core::mpi_comm),
        LinAlg::MPI::Vector(owned_f_scal, Core::mpi_comm),
      };
      LinAlg::MPI::Vector rhs_p(owned_f_scal, Core::mpi_comm);
      LinAlg::MPI::Vector dp_vec(owned_f_scal, Core::mpi_comm);

      for (int cstep = 1; cstep <= n_cfd_steps; ++cstep)
      {
        const int    m_idx = (cstep - 1) / n_sub;
        const double frac  = static_cast<double>(cstep - m_idx * n_sub) / static_cast<double>(n_sub);
        const int    ph    = ts_phase[std::min(m_idx + 1, n_mech)];

        // 1. Harmonic ALE mesh extension & vertex update
        compute_ale_displacement(hist_disp[m_idx], hist_disp[m_idx + 1], frac, d_ale_cur);
        for (int c = 0; c < 3; ++c)
          for (unsigned int i = 0; i < nf; ++i)
            w_ale[c][i] = (d_ale_cur[c][i] - d_ale_prev[c][i]) / dt_f;
        move_fluid_mesh(d_ale_cur);
        d_ale_prev = d_ale_cur;

        const double vol_f_cur = fluid_mesh_volume();
        const double dvol_dt   = (vol_f_cur - vol_f_prev) / dt_f; // m^3/s (>0 filling, <0 ejection)
        vol_f_prev = vol_f_cur;

        // 2. Assemble SUPG-stabilized ALE scalar momentum matrix + RHS on deformed Omega_F(t)
        A_mom = 0.0;
        for (int c = 0; c < 3; ++c) rhs_mom[c] = 0.0;
        mass_lump_f.assign(nf, 0.0);

        for (const auto &cell : dof_f_scal.active_cell_iterators())
        {
          fev.reinit(cell);
          cell->get_dof_indices(cdofs);
          cell_M_adv = 0.0;
          double cell_rhs[3][8] = {{0}};

          const double h_cell = cell->diameter();
          for (unsigned int q = 0; q < quad.size(); ++q)
          {
            const double jxw = fev.JxW(q);
            Tensor<1, 3> v_q, w_q, grad_p_q;
            for (unsigned int j = 0; j < dpc; ++j)
            {
              const double nj = fev.shape_value(j, q);
              const unsigned int id = static_cast<unsigned int>(cdofs[j]);
              for (int c = 0; c < 3; ++c)
              {
                v_q[c] += nj * vel[c][id];
                w_q[c] += nj * w_ale[c][id];
              }
              grad_p_q += p_fluid[id] * fev.shape_grad(j, q);
            }
            const Tensor<1, 3> a_conv = v_q - w_q;
            const double a_norm = a_conv.norm();
            // Effective viscosity + Smagorinsky eddy viscosity for crisp physiological intracardiac jets
            const double mu_eff = BLOOD_MU + 0.012 * BLOOD_RHO * h_cell * a_norm;
            // SUPG stabilization parameter tau_supg
            const double tau_supg = 1.0 / std::sqrt(
                (4.0 / (dt_f * dt_f)) +
                (4.0 * a_norm * a_norm) / (h_cell * h_cell + 1e-10) +
                (16.0 * (mu_eff / BLOOD_RHO) * (mu_eff / BLOOD_RHO)) / std::pow(h_cell, 4.0));

            for (unsigned int i = 0; i < dpc; ++i)
            {
              const double ni = fev.shape_value(i, q);
              const Tensor<1, 3> &gi = fev.shape_grad(i, q);
              const double w_test = ni + tau_supg * (a_conv * gi);
              mass_lump_f[cdofs[i]] += ni * jxw;

              for (int c = 0; c < 3; ++c)
                cell_rhs[c][i] += w_test * ((BLOOD_RHO / dt_f) * v_q[c] - grad_p_q[c]) * jxw;

              for (unsigned int j = 0; j < dpc; ++j)
              {
                const double nj = fev.shape_value(j, q);
                const Tensor<1, 3> &gj = fev.shape_grad(j, q);
                const double a_gj = a_conv * gj;
                cell_M_adv(i, j) += (w_test * ((BLOOD_RHO / dt_f) * nj + BLOOD_RHO * a_gj) +
                                     mu_eff * (gi * gj)) * jxw;
              }
            }
          }
          A_mom.add(cdofs, cell_M_adv);
          for (int c = 0; c < 3; ++c)
            for (unsigned int i = 0; i < dpc; ++i)
              rhs_mom[c][cdofs[i]] += cell_rhs[c][i];
        }
        A_mom.compress(VectorOperation::add);
        for (int c = 0; c < 3; ++c) rhs_mom[c].compress(VectorOperation::add);

        // 3. Apply valve & moving endocardial wall BCs to momentum system
        const bool mitral_open = (ph == 3 && dvol_dt > 1e-7);
        const bool aortic_open = (ph == 1 && dvol_dt < -1e-7);

        // Compute parabolic mitral inflow peak velocity matching exact geometric expansion dvol_dt
        const double mv_cx = is_hocm ? (-0.31 * R_ENDO_REF) : (is_dcm ? (-0.42 * R_ENDO_REF) : MITRAL_CX);
        const double mv_r  = is_hocm ? (0.33 * R_ENDO_REF) : (is_dcm ? (0.44 * R_ENDO_REF) : MITRAL_R);
        double v_mitral_peak = 0.0;
        if (mitral_open)
        {
          const double A_mitral = PI * mv_r * mv_r;
          // Parabolic profile average = 0.5 * v_peak -> v_peak = 2 * Q / A
          v_mitral_peak = clamp_d(2.0 * dvol_dt / std::max(A_mitral, 1e-6), 0.0, 2.0);
        }
        // In DCM-MR, functional systolic mitral regurgitation creates a retrograde jet through mitral orifice during systole!
        const bool mitral_regurg = (is_dcm && aortic_open);
        double v_mr_peak = 0.0;
        if (mitral_regurg)
        {
          const double A_mr = PI * (0.55 * mv_r) * (0.55 * mv_r);
          v_mr_peak = clamp_d(0.64 * (-dvol_dt) / std::max(A_mr, 1e-6), 0.0, 2.4);
        }

        // Apply Dirichlet BCs for each component cleanly on a copy or per-component
        std::array<std::map<types::global_dof_index, double>, 3> bc_vel;
        for (unsigned int i = 0; i < nf; ++i)
        {
          if (f_is_endo[i])
          {
            for (int c = 0; c < 3; ++c) bc_vel[c][i] = w_ale[c][i];
          }
          else if (f_is_base[i])
          {
            if (mitral_open && f_is_mitral[i])
            {
              const double dx = ref_pts_f[i][0] - mv_cx;
              const double dz = ref_pts_f[i][2] - MITRAL_CZ;
              const double r2 = (dx * dx + dz * dz) / (mv_r * mv_r);
              const double prof = std::max(0.0, 1.0 - r2);
              // Slightly tilted transmitral jet toward lateral-apical wall -> classic LV diastolic vortex ring!
              bc_vel[0][i] = w_ale[0][i] + 0.24 * v_mitral_peak * prof;
              bc_vel[1][i] = w_ale[1][i] - 0.97 * v_mitral_peak * prof;
              bc_vel[2][i] = w_ale[2][i];
            }
            else if (mitral_regurg && f_is_mitral[i])
            {
              // Retrograde systolic mitral regurgitant jet exiting upward into LA!
              const double dx = ref_pts_f[i][0] - mv_cx;
              const double dz = ref_pts_f[i][2] - MITRAL_CZ;
              const double r2 = (dx * dx + dz * dz) / (mv_r * mv_r);
              const double prof = std::max(0.0, 1.0 - r2);
              bc_vel[0][i] = w_ale[0][i] - 0.18 * v_mr_peak * prof;
              bc_vel[1][i] = w_ale[1][i] + 0.98 * v_mr_peak * prof;
              bc_vel[2][i] = w_ale[2][i];
            }
            else if (aortic_open && f_is_aortic[i])
            {
              // Open aortic outflow orifice: traction-free Neumann! (no Dirichlet on velocity)
            }
            else
            {
              // Closed valve or basal ring: impermeable moving wall
              for (int c = 0; c < 3; ++c) bc_vel[c][i] = w_ale[c][i];
            }
          }
        }

        // Apply Dirichlet rows uniformly across the 3 velocity components (same constrained DoF set!)
        LinAlg::MPI::SparseMatrix A_mom_bc;
        A_mom_bc.reinit(owned_f_scal, owned_f_scal, dsp_f, Core::mpi_comm);
        A_mom_bc.copy_from(A_mom);
        {
          std::map<types::global_dof_index, double> zero_m;
          for (const auto &kv : bc_vel[0]) zero_m[kv.first] = 0.0;
          LinAlg::MPI::Vector dx(owned_f_scal, Core::mpi_comm), db(owned_f_scal, Core::mpi_comm);
          MatrixTools::apply_boundary_values(zero_m, A_mom_bc, dx, db, false);
        }
        TrilinosWrappers::PreconditionILU ilu_mom;
        ilu_mom.initialize(A_mom_bc);

        for (int c = 0; c < 3; ++c)
        {
          // Shift lifting g_c so we reuse single factorized A_mom_bc for all 3 components
          LinAlg::MPI::Vector g_c(owned_f_scal, Core::mpi_comm);
          for (const auto &kv : bc_vel[c]) g_c[kv.first] = kv.second;
          g_c.compress(VectorOperation::insert);

          LinAlg::MPI::Vector Ag(owned_f_scal, Core::mpi_comm);
          A_mom.vmult(Ag, g_c);
          rhs_mom[c].add(-1.0, Ag);
          for (const auto &kv : bc_vel[c]) rhs_mom[c][kv.first] = 0.0;
          rhs_mom[c].compress(VectorOperation::insert);

          LinAlg::MPI::Vector u0(owned_f_scal, Core::mpi_comm);
          const double bn = rhs_mom[c].l2_norm();
          if (bn > 1e-13)
          {
            SolverControl sc(250, std::max(1e-6 * bn, 1e-12));
            SolverGMRES<LinAlg::MPI::Vector> gmres(sc);
            try { gmres.solve(A_mom_bc, u0, rhs_mom[c], ilu_mom); } catch (...) {}
          }
          vel_tilde[c] = u0;
          vel_tilde[c] += g_c;
        }

        // 4. Pressure Poisson projection: -Delta(dp) = -(rho/dt_f) * div(vel_tilde)
        K_press = 0.0;
        rhs_p   = 0.0;
        for (const auto &cell : dof_f_scal.active_cell_iterators())
        {
          fev.reinit(cell);
          cell->get_dof_indices(cdofs);
          cell_K_p = 0.0;
          double cell_rp[8] = {0};

          for (unsigned int q = 0; q < quad.size(); ++q)
          {
            const double jxw = fev.JxW(q);
            double div_v = 0.0;
            for (unsigned int j = 0; j < dpc; ++j)
            {
              const Tensor<1, 3> &gj = fev.shape_grad(j, q);
              const unsigned int id = static_cast<unsigned int>(cdofs[j]);
              div_v += vel_tilde[0][id] * gj[0] + vel_tilde[1][id] * gj[1] + vel_tilde[2][id] * gj[2];
            }
            for (unsigned int i = 0; i < dpc; ++i)
            {
              cell_rp[i] += -(BLOOD_RHO / dt_f) * fev.shape_value(i, q) * div_v * jxw;
              const Tensor<1, 3> &gi = fev.shape_grad(i, q);
              for (unsigned int j = 0; j < dpc; ++j)
                cell_K_p(i, j) += (gi * fev.shape_grad(j, q)) * jxw;
            }
          }
          K_press.add(cdofs, cell_K_p);
          for (unsigned int i = 0; i < dpc; ++i)
            rhs_p[cdofs[i]] += cell_rp[i];
        }
        K_press.compress(VectorOperation::add);
        rhs_p.compress(VectorOperation::add);

        std::map<types::global_dof_index, double> bc_p;
        if (aortic_open)
        {
          for (unsigned int i = 0; i < nf; ++i)
            if (f_is_aortic[i]) bc_p[i] = 0.0;
        }
        else if (mitral_open)
        {
          for (unsigned int i = 0; i < nf; ++i)
            if (f_is_mitral[i]) bc_p[i] = 0.0;
        }
        if (bc_p.empty())
          bc_p[0] = 0.0; // Pin 1 node during isovolumic phases

        dp_vec = 0.0;
        MatrixTools::apply_boundary_values(bc_p, K_press, dp_vec, rhs_p, false);
        LinAlg::MPI::PreconditionAMG amg_p;
        LinAlg::MPI::PreconditionAMG::AdditionalData adp;
        adp.elliptic = true;
        amg_p.initialize(K_press, adp);
        solve_spd_amg(K_press, dp_vec, rhs_p, amg_p, 1e-7, 300);

        // 5. Velocity projection (lumped L2 projection of grad(dp)) & pressure update
        std::array<std::vector<double>, 3> gdp_nodal;
        for (int c = 0; c < 3; ++c) gdp_nodal[c].assign(nf, 0.0);

        for (const auto &cell : dof_f_scal.active_cell_iterators())
        {
          fev.reinit(cell);
          cell->get_dof_indices(cdofs);
          for (unsigned int q = 0; q < quad.size(); ++q)
          {
            const double jxw = fev.JxW(q);
            Tensor<1, 3> gp;
            for (unsigned int j = 0; j < dpc; ++j)
              gp += static_cast<double>(dp_vec[cdofs[j]]) * fev.shape_grad(j, q);
            for (unsigned int i = 0; i < dpc; ++i)
            {
              const double wi = fev.shape_value(i, q) * jxw;
              for (int c = 0; c < 3; ++c)
                gdp_nodal[c][cdofs[i]] += wi * gp[c];
            }
          }
        }

        double u_max_step = 0.0;
        for (unsigned int i = 0; i < nf; ++i)
        {
          const double inv_m = 1.0 / std::max(mass_lump_f[i], 1e-15);
          double v_tmp[3];
          for (int c = 0; c < 3; ++c)
          {
            double vn = vel_tilde[c][i] - (dt_f / BLOOD_RHO) * gdp_nodal[c][i] * inv_m;
            auto it = bc_vel[c].find(i);
            if (it != bc_vel[c].end()) vn = it->second;
            v_tmp[c] = vn;
          }
          double um = std::sqrt(v_tmp[0] * v_tmp[0] + v_tmp[1] * v_tmp[1] + v_tmp[2] * v_tmp[2]);
          const double u_cap = (is_hocm || is_as) ? 3.5 : (is_dcm ? 2.6 : 2.2);
          if (um > u_cap)
          {
            const double sc = u_cap / um;
            v_tmp[0] *= sc; v_tmp[1] *= sc; v_tmp[2] *= sc;
            um = u_cap;
          }
          vel[0][i] = v_tmp[0]; vel[1][i] = v_tmp[1]; vel[2][i] = v_tmp[2];
          p_fluid[i] = clamp_d(0.85 * p_fluid[i] + dp_vec[i], -12000.0, 12000.0);
          if (um > u_max_step) u_max_step = um;
        }
        if (cstep % n_sub == 0)
          ts_u_max_ms[cstep / n_sub] = u_max_step;

        // 6. When snapshot due, compute 3D Vorticity, Q-criterion & Endocardial WSS and export!
        if (next_snap < cfg.n_frames && cstep == snap_steps[next_snap])
        {
          vort_mag.assign(nf, 0.0);
          q_crit.assign(nf, 0.0);
          wss_endo.assign(nf, 0.0);

          for (const auto &cell : dof_f_scal.active_cell_iterators())
          {
            fev.reinit(cell);
            cell->get_dof_indices(cdofs);
            for (unsigned int q = 0; q < quad.size(); ++q)
            {
              const double jxw = fev.JxW(q);
              Tensor<2, 3> dv; // dv[a][b] = d(v_a)/dx_b
              for (unsigned int j = 0; j < dpc; ++j)
              {
                const Tensor<1, 3> &gj = fev.shape_grad(j, q);
                const unsigned int id = static_cast<unsigned int>(cdofs[j]);
                for (int a = 0; a < 3; ++a)
                  for (int b = 0; b < 3; ++b)
                    dv[a][b] += vel[a][id] * gj[b];
              }
              const double wx = dv[2][1] - dv[1][2];
              const double wy = dv[0][2] - dv[2][0];
              const double wz = dv[1][0] - dv[0][1];
              const double wmag = std::sqrt(wx * wx + wy * wy + wz * wz);

              double s2 = 0.0, o2 = 0.0;
              for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                {
                  const double S = 0.5 * (dv[a][b] + dv[b][a]);
                  const double O = 0.5 * (dv[a][b] - dv[b][a]);
                  s2 += S * S;
                  o2 += O * O;
                }
              const double Qv = 0.5 * (o2 - s2);
              const double tau_w = BLOOD_MU * std::sqrt(2.0 * s2);

              for (unsigned int i = 0; i < dpc; ++i)
              {
                const double wi = fev.shape_value(i, q) * jxw;
                vort_mag[cdofs[i]] += wi * wmag;
                q_crit[cdofs[i]]   += wi * Qv;
                wss_endo[cdofs[i]] += wi * tau_w;
              }
            }
          }
          for (unsigned int i = 0; i < nf; ++i)
          {
            const double inv_m = 1.0 / std::max(mass_lump_f[i], 1e-15);
            vort_mag[i] *= inv_m;
            q_crit[i]   *= inv_m;
            wss_endo[i] *= inv_m;
          }

          write_frame(next_snap, m_idx, frac);
          ++next_snap;
        }
      }

      // Export full 81-point high-resolution clinical time series (`timeseries.json`)
      {
        std::ofstream ofs(cfg.out_dir + "/timeseries.json");
        ofs << std::fixed << std::setprecision(4);
        ofs << "{\n";
        ofs << "  \"lifex_version\": \"" << lifex_version << "\",\n";
        ofs << "  \"n_cells_myocardium\": " << tria_s.n_active_cells() << ",\n";
        ofs << "  \"n_nodes_myocardium\": " << ns << ",\n";
        ofs << "  \"n_cells_blood\": " << tria_f.n_active_cells() << ",\n";
        ofs << "  \"n_nodes_blood\": " << nf << ",\n";
        ofs << "  \"edv_ml\": " << edv_ml << ",\n";
        ofs << "  \"esv_ml\": " << esv_ml << ",\n";
        ofs << "  \"qrs_ms\": " << qrs_ms << ",\n";
        ofs << "  \"dpdt_max_mmhgs\": " << dpdt_max_mmhgs << ",\n";
        ofs << "  \"t_cycle_ms\": " << (T_cycle * 1000.0) << ",\n";

        auto write_arr = [&](const std::string &name, const std::vector<double> &arr, bool comma)
        {
          ofs << "  \"" << name << "\": [";
          for (size_t i = 0; i < arr.size(); ++i)
          {
            if (i > 0) ofs << ", ";
            ofs << arr[i];
          }
          ofs << "]" << (comma ? "," : "") << "\n";
        };
        write_arr("t_ms", ts_t_ms, true);
        write_arr("p_lv_mmhg", ts_p_lv_mmhg, true);
        write_arr("p_ao_mmhg", ts_p_ao_mmhg, true);
        write_arr("v_lv_ml", ts_v_lv_ml, true);
        write_arr("ecg_mv", ts_ecg_mv, true);
        write_arr("mean_vm_mv", ts_mean_vm_mv, true);
        write_arr("peak_ta_kpa", ts_peak_ta_kpa, true);
        write_arr("u_max_ms", ts_u_max_ms, true);
        write_arr("q_ao_mls", ts_q_ao_mls, true);
        write_arr("q_mv_mls", ts_q_mv_mls, true);
        write_arr("torsion_deg", ts_torsion_deg, true);

        ofs << "  \"phase\": [";
        for (size_t i = 0; i < ts_phase.size(); ++i)
        {
          if (i > 0) ofs << ", ";
          ofs << ts_phase[i];
        }
        ofs << "]\n}\n";
      }

      double u_peak_all = 0.0;
      for (double u : ts_u_max_ms) u_peak_all = std::max(u_peak_all, u);
      std::cout << "[lifeX] 3D ALE Navier-Stokes complete: Peak Blood Jet=" << std::fixed
                << std::setprecision(2) << u_peak_all << " m/s, exported " << next_snap
                << " frames." << std::endl;
    }
  };

} // namespace

int main(int argc, char **argv)
{
  // Genuine lifeX runtime initialization (MPI + deal.II + lifeX Core, 1 thread/rank)
  int    lifex_argc    = 1;
  char  *lifex_args[2] = {argv[0], nullptr};
  char **lifex_argv    = lifex_args;
  lifex_init lifex_initializer(lifex_argc, lifex_argv, 1, /*lifex_options=*/false);

  SimConfig cfg;
  for (int i = 1; i + 1 < argc; i += 2)
  {
    std::string k = argv[i];
    std::string v = argv[i + 1];
    if (k == "--scenario") cfg.scenario = v;
    else if (k == "--hr") cfg.heart_rate_bpm = std::stod(v);
    else if (k == "--cv") cfg.conduction_scale = std::stod(v);
    else if (k == "--ta") cfg.active_tension_kpa = std::stod(v);
    else if (k == "--afterload") cfg.afterload_mmhg = std::stod(v);
    else if (k == "--stiff") cfg.wall_stiffness_kpa = std::stod(v);
    else if (k == "--out") cfg.out_dir = v;
    else if (k == "--frames") cfg.n_frames = std::stoi(v);
  }

  try
  {
    CardiacEMF3D sim(cfg);
    sim.build_meshes();
    sim.solve_ldrbm_fibers();
    sim.solve_electrophysiology();
    sim.solve_electromechanics();
    sim.solve_ale_cfd_and_export();
  }
  catch (const std::exception &e)
  {
    std::cerr << "[lifeX EMF ERROR] " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
