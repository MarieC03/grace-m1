/**
 * @file variable_indices.h
 * @author Carlo Musolino (musolino@itp.uni-frankfurt.de)
 * @brief Global utilities for variable registration / indexing in GRACE.
 * @version 0.1
 * @date 2023-06-13
 * 
 * @copyright This file is part of GRACE.
 * GRACE is an evolution framework that uses Finite Difference
 * methods to simulate relativistic astrophysical systems and plasma
 * dynamics.
 * Copyright (C) 2023-2026 Carlo Musolino and GRACE Contributors
 *                                                                    
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * any later version.
 *  
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *  
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * 
 */

#ifndef INCLUDE_GRACE_DATA_STRUCTURES_VARIABLE_INDICES
#define INCLUDE_GRACE_DATA_STRUCTURES_VARIABLE_INDICES

#include <grace_config.h>
#include <code_modules.h> 

#include <grace/utils/device.h>

#include <grace/data_structures/variable_properties.hh>

#include <vector>
#include <array>
#include <unordered_map> 

namespace grace { namespace variables { 
//*****************************************************************************************************
/**
 * \defgroup variables Routines and classes to hadle variables and their storage/access. 
 */
//*****************************************************************************************************
/**
 * @brief Enum for variable types in GRACE.
 * \ingroup variables
 */
enum grace_variable_types {
    EVOLVED=0,
    AUXILIARY,
    FACE_STAGGERED,
    FACE_STAGGERED_AUXILIARY,
    EDGE_STAGGERED,
    EDGE_STAGGERED_AUXILIARY,
    CORNER_STAGGERED,
    CORNER_STAGGERED_AUXILIARY,
    N_GRACE_VARIABLE_TYPES 
} ; 
//*****************************************************************************************************
namespace detail {
/****************************************************/
/*                Variable arrays sizes             */
/****************************************************/
extern int num_vector_vars ;
extern int num_tensor_vars ; 
/****************************************************/
/****************************************************/

/****************************************************/
/*                Variable name arrays              */
/****************************************************/
extern std::vector<std::string> _varnames ; 
extern std::vector<std::string> _auxnames ; 

extern std::vector<std::string> _facex_staggered_varnames ;

extern std::vector<std::string> _facey_staggered_varnames ;

extern std::vector<std::string> _facez_staggered_varnames ;

extern std::vector<std::string> _edgexy_staggered_varnames ; 

extern std::vector<std::string> _edgexz_staggered_varnames ; 

extern std::vector<std::string> _edgeyz_staggered_varnames ; 

extern std::vector<std::string> _corner_staggered_varnames ; 
/****************************************************/
/****************************************************/
 
/****************************************************/
/*             Boundary condition arrays            */
/****************************************************/
extern std::vector<grace::bc_t> _var_bc_types ;

extern std::vector<grace::bc_t> _facex_vars_bc_types ;

extern std::vector<grace::bc_t> _facey_vars_bc_types ;

extern std::vector<grace::bc_t> _facez_vars_bc_types ;

extern std::vector<grace::bc_t> _edgexy_vars_bc_types ;

extern std::vector<grace::bc_t> _edgexz_vars_bc_types ;

extern std::vector<grace::bc_t> _edgeyz_vars_bc_types ;

extern std::vector<grace::bc_t> _corner_vars_bc_types ;
/****************************************************/
/*      Prolong/Restrict operator arrays            */
/****************************************************/
extern std::vector<grace::var_amr_interp_t> _var_interp_types ;

extern std::vector<grace::var_amr_interp_t> _facex_vars_interp_types ;

extern std::vector<grace::var_amr_interp_t> _facey_vars_interp_types ;

extern std::vector<grace::var_amr_interp_t> _facez_vars_interp_types ;

extern std::vector<grace::var_amr_interp_t> _edgexy_vars_interp_types ;

extern std::vector<grace::var_amr_interp_t> _edgexz_vars_interp_types ;

extern std::vector<grace::var_amr_interp_t> _edgeyz_vars_interp_types ;

extern std::vector<grace::var_amr_interp_t> _corner_vars_interp_types ;
/****************************************************/
/****************************************************/
 
/****************************************************/
/*              Handling of vector/tensor           */
/*                    components                    */
/****************************************************/

extern std::unordered_map<std::string, variable_properties_t<GRACE_NSPACEDIM>> 
    _varprops; 
extern std::unordered_map<std::string, variable_properties_t<GRACE_NSPACEDIM>> 
    _auxprops; 

} /* namespace grace::variables::detail */


/**
 * @brief Register all variables.
 * \ingroup variables
 * Whenever a new physics module needs to be defined, the indices for 
 * its variables need to be defined as <code>extern int</code>s with 
 * unique uppercase identifiers in this file. These variables are then 
 * filled with values in the correct order within this routine, which 
 * needs to be updated with appropriate calls to <code>register_variable</code>
 * for the new grid functions. 
 */
void register_variables() ; 

} } /* namespace grace::variables */

enum evol_hrsc_var_cc_idx : int {
    DENS_ = 0,
    SX_,
    SY_,
    SZ_,
    TAU_,
    YESTAR_,
    #ifdef GRACE_ENABLE_MUONS
    // Muon fraction, the exact analogue of YESTAR_ (and, like it, registered
    // with hydro_bc rather than m1_bc).  Independent of M1: this slot exists
    // whenever the muon sector is on, including with no radiation transport.
    YMUSTAR_,
    #endif
    ENTROPYSTAR_,
    #ifdef GRACE_ENABLE_M1
    #if GRACE_M1_NU_SPECIES >= 1
    ERAD1_,
    NRAD1_,
    FRADX1_,
    FRADY1_,
    FRADZ1_,
    #endif
    #if GRACE_M1_NU_SPECIES >= 3
    ERAD2_,
    NRAD2_,
    FRADX2_,
    FRADY2_,
    FRADZ2_,
    ERAD3_,
    NRAD3_,
    FRADX3_,
    FRADY3_,
    FRADZ3_,
    #endif 
    #if GRACE_M1_NU_SPECIES >= 5
    ERAD4_,
    NRAD4_,
    FRADX4_,
    FRADY4_,
    FRADZ4_,
    ERAD5_,
    NRAD5_,
    FRADX5_,
    FRADY5_,
    FRADZ5_,
    #endif
    #ifdef GRACE_M1_PHOTONS
    // Photon radiation block: a single species, addressed explicitly
    // (never through the neutrino ispec*GRACE_N_M1_VARS arithmetic).
    ERADPH_,
    NRADPH_,
    FRADXPH_,
    FRADYPH_,
    FRADZPH_,
    #endif
    #ifdef GRACE_M1_OPTICAL_DEPTH
    // Optical depth for the ELECTRON flavours only: OPTD1_ = nue,
    // OPTD2_ = nuebar.  Inert evolved variables (zero flux/source, carried
    // unchanged by the RK and overwritten by the relaxation sweep); registered
    // only so they get ghost exchange + AMR prolongation + BCs.
    //
    // There are deliberately no numu/numubar/nux fields.  tau is consumed at
    // exactly one place -- the (1-exp(-tau)) fugacity suppression in
    // make_fugacity_state -- and that applies to NUE/NUEBAR only; the muon
    // flavours and nux get the dilute-Ymu treatment instead (mu_mu ramp,
    // +/-5 fugacity clamp, muon_rate_gate).  Relaxing tau for them was pure
    // dead work: computed every substep, ghost-exchanged, prolonged, and never
    // read.  m1_optd_idx() static_asserts ispec < 2 so this cannot silently
    // regress.
    #if GRACE_M1_NU_SPECIES >= 1
    OPTD1_,
    #endif
    #if GRACE_M1_NU_SPECIES >= 3
    OPTD2_,
    #endif
    #endif
    #endif
    N_HRSC_CC
} ;

enum evol_var_fc_x_idx : int {
    BSX_=0,
    N_FC_X
} ; 

enum evol_var_fc_y_idx : int {
    BSY_=0,
    N_FC_Y
} ; 

enum evol_var_fc_z_idx : int {
    BSZ_=0,
    N_FC_Z
} ; 

enum evol_var_ec_yz_idx : int {
    N_EC_YZ=0
} ; 

enum evol_var_ec_xz_idx : int {
    N_EC_XZ=0
} ; 

enum evol_var_ec_xy_idx : int {
    N_EC_XY=0
} ; 

enum evol_var_vc_idx : int {
    N_VC=0
} ; 

enum evol_fd_var_cc_idx : int {
    #if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_COWLING
    GXX_=N_HRSC_CC,
    GXY_,
    GXZ_,
    GYY_,
    GYZ_,
    GZZ_,
    ALP_,
    BETAX_,
    BETAY_,
    BETAZ_,
    KXX_,
    KXY_,
    KXZ_,
    KYY_,
    KYZ_,
    KZZ_,
    #endif 
    #if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_Z4
    GTXX_=N_HRSC_CC,
    GTXY_,
    GTXZ_,
    GTYY_,
    GTYZ_,
    GTZZ_,
    CHI_,
    THETA_,
    GAMMATX_,
    GAMMATY_,
    GAMMATZ_,
    ATXX_,
    ATXY_,
    ATXZ_,
    ATYY_,
    ATYZ_,
    ATZZ_,
    KHAT_,
    ALP_,
    BETAX_,
    BETAY_,
    BETAZ_,
    BDRIVERX_,
    BDRIVERY_,
    BDRIVERZ_,
    #endif
    N_EVOL_VARS
} ; 

enum aux_var_idx : int {
    RHO_=0,
    ZVECX_,
    ZVECY_,
    ZVECZ_,
    BX_,
    BY_,
    BZ_,
    YE_,
    #ifdef GRACE_ENABLE_MUONS
    // Muon fraction primitive, the analogue of YE_.  Outside the M1 block:
    // the muon sector is independent of radiation transport.
    YMU_,
    #endif
    TEMP_,
    ENTROPY_,
    EPS_,
    PRESS_,
    BDIV_,
    C2P_DENS_ERR_,
    C2P_ERR_,
    #ifdef GRACE_ENABLE_M1
    #if GRACE_M1_NU_SPECIES >= 1
    // Electron, antielectron and aggregate heavy species, in that order.
    GREY_SCALE_E_, GREY_SCALE_EB_, GREY_SCALE_X_,
    GREY_FACTOR_E_, GREY_FACTOR_EB_, GREY_FACTOR_X_,
    KAPPAA1_,
    KAPPAS1_,
    ETA1_,
    ETAN1_,
    KAPPAAN1_,
    //M1_IMPL_ERR1_,
    #endif
    #if GRACE_M1_NU_SPECIES >= 3
    KAPPAA2_,
    KAPPAS2_,
    ETA2_,
    ETAN2_,
    KAPPAAN2_,
    //M1_IMPL_ERR2_,
    KAPPAA3_,
    KAPPAS3_,
    ETA3_,
    ETAN3_,
    KAPPAAN3_,
    //M1_IMPL_ERR3_,
    #endif
    #if GRACE_M1_NU_SPECIES >= 5
    KAPPAA4_,
    KAPPAS4_,
    ETA4_,
    ETAN4_,
    KAPPAAN4_,
    //M1_IMPL_ERR4_,
    KAPPAA5_,
    KAPPAS5_,
    ETA5_,
    ETAN5_,
    KAPPAAN5_,
    //M1_IMPL_ERR5_,
    #endif
    // Beta-equilibrium solver failure flags, packed as a bitmask (see
    // betaeq_err_enum_t in eas_policies.hh).  Deliberately NOT under
    // GRACE_M1_DIAGNOSTICS: that flag is off by default, i.e. in production,
    // which is exactly where a silently non-converging solver must not hide.
    // Bit indices are build-dependent -- decode against the enum ordinal.
    BETAEQ_ERR_,
    #if GRACE_M1_NU_SPECIES >= 3 && defined(GRACE_M1_PAIR_KERNELS)
    // Pair material snapshot (physical units, no optical-depth fugacity factors); T and n_b come
    // from TEMP_/RHO_.  PAIR_ACTIVE_: thermal channels 1 e+e-, 2 NN brems, 4 plasmon; 8 = muon
    // decay runs in this cell.  Keep PAIR_MUE_ first and PAIR_RES_ last (zeroing loops).
    PAIR_MUE_, PAIR_YN_, PAIR_YP_, PAIR_ACTIVE_, PAIR_MUMU_, PAIR_DECAY_QDEF_, PAIR_DECAY_DQ_,
    PAIR_KAPPA1_, PAIR_KAPPA2_, PAIR_KAPPA3_, PAIR_KAPPA4_, PAIR_KAPPA5_,
    PAIR_RES_,
    #if GRACE_M1_NU_SPECIES == 5
    HARRY_ETA_E_, HARRY_ETA_MU_, HARRY_RHO_, ARS_SECOND_WEIGHT_,
    #endif
    #endif
    #ifdef GRACE_M1_PHOTONS
    // Photon rates (same per-block layout as the neutrino species).
    KAPPAAPH_,
    KAPPASPH_,
    ETAPH_,
    ETANPH_,
    KAPPAANPH_,
    #endif
    #ifdef GRACE_M1_PHYSICS_OUTPUT
    // GRACE_M1_PHYSICS_OUTPUT: what the rates used and the collision step applied (not
    // reproducible from snapshots).  "fugacity" group: eta_nu as the rates used it (nux,
    // identically 0, is a diagnostic) and the chemical potentials [MeV] feeding it.
    ETANU1_,
    #if GRACE_M1_NU_SPECIES >= 3
    ETANU2_,
    #endif
    #if GRACE_M1_NU_SPECIES >= 5
    ETANU3_,
    ETANU4_,
    #endif
    MUE_,
    #ifdef GRACE_ENABLE_MUONS
    MUMU_,
    #endif
    MUP_,
    MUN_,
    //   "backreaction" group, summed over the step's implicit stages: specific energy
    //   dtau/D, dYe, dYmu, and a sticky reject mask (1 = Ye pair, 2 = Ymu pair,
    //   4 = energy; 16 / 8 = Ye / Ymu pair accepted only in part, see
    //   m1.backreaction.*_partial_at_bound).  FIL: m1_heatcool/m1_lepton_source.
    M1_HEATCOOL_,
    M1_LEPTON_SOURCE_,
    #if GRACE_M1_NU_SPECIES >= 5
    M1_MUON_SOURCE_,
    #endif
    M1_BR_REJECT_, // additionally 32: connected decay-network limiting (GRACE_M1_PAIR_KERNELS builds)
    #endif
    #ifdef GRACE_M1_DIAGNOSTICS
    // M1 debugging diagnostics (GRACE_M1_DIAGNOSTICS, implies the physics output),
    // written from the same fugacity_state / solves: no extra EOS lookups.
    //   eta_nu of nux, identically 0 in the standard rates (mu_nux = 0).
    #if GRACE_M1_NU_SPECIES >= 5
    ETANU5_,
    #elif GRACE_M1_NU_SPECIES >= 3
    ETANU3_,
    #endif
    //   Raw beta-equilibrium offsets [MeV], FIL's mu_delta_* (compute_m1_diagnostics.cc).
    //   In GRACE's Qnp convention mu_delta_npe = -mu_nue and mu_delta_npmu = -mu_numu,
    //   but taken straight from the potentials: unlike eta_nu they see neither the
    //   tau suppression nor the +/-5 muonic clamp, so they are the honest "how far
    //   from beta equilibrium is this cell" measure.  Zero at equilibrium; the sign
    //   says which way it drives, which makes mu_delta_npmu a muonization indicator.
    MUDELTA_NPE_,
    #ifdef GRACE_ENABLE_MUONS
    MUDELTA_NPMU_,
    #endif
    //   Nuclear composition, already interpolated by the same EOS call that gives
    //   mu_e/mu_p/mu_n and otherwise discarded: free nucleon / alpha / heavy mass
    //   fractions and the average heavy nucleus.  X_n+X_p+X_a+X_h should be 1.
    XN_,
    XP_,
    XA_,
    XH_,
    ABAR_,
    ZBAR_,
    //   Beta-equilibration timescale ratio tau_beta_min/dt from the "timescale"
    //   betaeq policy (< 1 means the cell equilibrates within the step).  Only the
    //   ratio is stored: the per-species tau_beta = 1/sqrt(ka(ka+ks)) is already
    //   reconstructible offline from the kappa_a*/kappa_s* in the "rates" group,
    //   but dt is not in the output.  Large sentinel when the policy is inactive.
    BETAEQ_TSCALE_,
    //   Target of the "timescale" beta-eq closure this evaluation: the full
    //   equilibrium (T [MeV], Ye, Ymu) the solve returned, before the tscale blend.
    //   -1 where the closure did not apply (inactive, failed, or atmosphere).
    BETAEQ_T_EQ_,
    BETAEQ_YE_EQ_,
    #if GRACE_M1_NU_SPECIES >= 5
    BETAEQ_YMU_EQ_,
    //   dYmu the collision proposed, before the hard stop / partial acceptance.
    M1_MUON_SOURCE_RAW_,
    #endif
    //   Implicit collision solve: sticky per-species mask (m1_implicit_err_bits_t below)
    //   and the largest estimated relative error |dU|/E of the accepted state.
    M1_IMPLICIT_ERR_,
    M1_IMPLICIT_RES_,
    //   Species (bit s) that took the explicit collision step in some stage of this step.
    M1_EXPLICIT_STEP_,
    #endif
    #endif
    #if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_Z4
    PSI4RE_,
    PSI4IM_,
    HAM_,
    MOMX_,
    MOMY_,
    MOMZ_,
    #ifdef GRACE_Z4C_DIAG_SYMMETRY
    // Temporary diagnostic slots for the π_z symmetry audit.  Populated
    // by the Z4c curvature kernels in z4c.hh and consumed by
    // check_symmetry.py / check_tensor_symmetry.py via the standard XDMF
    // aux output.  Remove the GRACE_Z4C_DIAG_SYMMETRY define (and the
    // matching writes in z4c.hh) when the audit is done.
    DBG_RTRACE_,
    DBG_DIDIALP_,
    DBG_RICCI_XX_,
    DBG_RICCI_XY_,
    DBG_RICCI_XZ_,
    DBG_RICCI_YY_,
    DBG_RICCI_YZ_,
    DBG_RICCI_ZZ_,
    #endif
    #endif
    N_AUX_VARS
} ;

#if defined(GRACE_ENABLE_M1) && defined(GRACE_M1_DIAGNOSTICS)
// m1_implicit_err: M1_IMPLICIT_ERR_STRIDE bits per species, species s starts at bit
// M1_IMPLICIT_ERR_STRIDE*s (photons use slot GRACE_M1_NU_SPECIES).  The first three
// are the error of the FIRST Newton attempt; a set retry-bit means it failed too.
enum m1_implicit_err_bits_t : unsigned {
    M1_IMPLICIT_ROUNDOFF    = 1u,   //!< line search: roundoff
    M1_IMPLICIT_SMALLSTEP   = 2u,   //!< line search: step too small, gradient not
    M1_IMPLICIT_MAXITER     = 4u,   //!< no convergence within the iteration limit
    M1_IMPLICIT_LINEAR      = 8u,   //!< thick-closure retry failed: linear step taken
    M1_IMPLICIT_NONPHYSICAL = 16u   //!< accepted state has E <= 0 or |F| > E
} ;
constexpr int M1_IMPLICIT_ERR_STRIDE = 5 ;
#endif

#if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_Z4
// Per-cell scratch produced by the curvature-pre kernel and consumed by the
// curvature-update kernel.  Persisting these intermediates lets the update
// kernel drop the second-derivative loads (ddgtdd_dx2[36], ddchi_dx2[6],
// dGammat_dx[9]) and the Christoffel/Ricci helpers from its live set, which
// is what was forcing register spills.
//   W2Rdd:     6  (xx, xy, xz, yy, yz, zz)
//   Rtrace:    1
//   Gammatudd: 18 (3 upper × 6 lower-symmetric)
//   Matter:    11 (rho, Strace, Si[3], Sij[6]) — written by the pre-kernel
//                 and reused both by the curvature-update kernel and by the
//                 fast constraint pass, avoiding a second matter contraction.
// GammatDu is *not* persisted: it is one cheap contraction of gtuu against
// Gammatudd, recomputed inline in the update kernel.
enum z4c_curv_scratch_idx : int {
    RICCI_XX_=0, RICCI_XY_, RICCI_XZ_, RICCI_YY_, RICCI_YZ_, RICCI_ZZ_,
    RTRACE_,
    GAMMATU_X_XX_, GAMMATU_X_XY_, GAMMATU_X_XZ_,
    GAMMATU_X_YY_, GAMMATU_X_YZ_, GAMMATU_X_ZZ_,
    GAMMATU_Y_XX_, GAMMATU_Y_XY_, GAMMATU_Y_XZ_,
    GAMMATU_Y_YY_, GAMMATU_Y_YZ_, GAMMATU_Y_ZZ_,
    GAMMATU_Z_XX_, GAMMATU_Z_XY_, GAMMATU_Z_XZ_,
    GAMMATU_Z_YY_, GAMMATU_Z_YZ_, GAMMATU_Z_ZZ_,
    SRC_RHO_, SRC_STRACE_,
    SRC_SX_, SRC_SY_, SRC_SZ_,
    SRC_SXX_, SRC_SXY_, SRC_SXZ_, SRC_SYY_, SRC_SYZ_, SRC_SZZ_,
    N_Z4C_CURV_SCRATCH
} ;
#endif

#endif /* INCLUDE_GRACE_DATA_STRUCTURES_VARIABLE_INDICES */
