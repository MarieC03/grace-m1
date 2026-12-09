/**
 * @file eas_policies.hh
 * @author Carlo Musolino (carlo.musolino@aei.mpg.de)
 * @brief Emission/absorption/scattering policy functors (test and photon variants) plugged into the M1 source-term evaluator.
 * @date 2024-05-13
 *
 * @copyright This file is part of of the General Relativistic Astrophysics
 * Code for Exascale.
 * GRACE is an evolution framework that uses Finite Volume
 * methods to simulate relativistic spacetimes and plasmas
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

#ifndef GRACE_PHYSICS_EAS_POLICIES_HH
#define GRACE_PHYSICS_EAS_POLICIES_HH

#include <grace_config.h>

#include <grace/physics/m1_helpers.hh>
#include <grace/physics/m1.hh>
#include <grace/physics/eas_neutrino_rates_analytic.hh>
#include <grace/physics/eas_harry_rates.hh>
#include <grace/physics/m1_trigger.hh>
#include <grace/physics/eas_optical_depth.hh>

#include <grace/utils/device.h>
#include <grace/utils/inline.h>

#include <grace/physics/eos/eos_base.hh>
#include <grace/physics/eos/eos_storage.hh>
#include <grace/physics/eos/physical_constants.hh>
#include <grace/physics/eos/unit_system.hh>

#include <grace/config/config_parser.hh>
#include <grace/physics/eas_kinds.hh>
#ifdef GRACE_M1_PAIR_KERNELS
#include <grace/physics/neutrino_pair_collision.hh>
#include <grace/physics/neutrino_muon_decay.hh>
#endif
#include <grace/system/runtime_functions.hh>

#include <string>

namespace grace {

struct test_eas_op {
    enum test_t  {
        ZERO_EAS=0,
        LARGE_KS,
        EMITTING_SPHERE,
        SHADOW_CAST,
        COUPLING_TEST
    } ;
    test_eas_op(
        grace::var_array_t _aux
    ) : aux(_aux)
    {
        #if GRACE_M1_NU_SPECIES < 1
        ERROR("If you want to use_test_eas_op you have to activate at least one Species \nGRACE_M1_NU_SPECIES={1,3,5} ") ;
        #endif
        auto _which_test = grace::get_param<std::string>(
            "m1", "id_type"
        ) ;
        if (_which_test == "straight_beam" or
            _which_test == "crossed_beams" or
            _which_test == "sphere_wave" or
            _which_test == "plane_wave" or
            _which_test == "curved_beam" or
            _which_test == "zero" )              // schema default; rates stay floored
        {
            which_test = ZERO_EAS ;
        } else if (
            _which_test == "scattering"
            or _which_test == "moving_scattering"
        ) {
            which_test = LARGE_KS ;
            _ks_value = grace::get_param<double>("m1","scattering_test","k_s") ;
        } else if (
            _which_test == "shadow"
        ) {
            which_test = SHADOW_CAST;
        } else if (
            _which_test == "emitting_sphere"
        ) {
            which_test = EMITTING_SPHERE ;
            _emitting_sphere_temperature = grace::get_param<double>("m1","emitting_sphere_test","temperature") ;
            _emitting_sphere_cross_section = grace::get_param<double>("m1","emitting_sphere_test","cross_section") ;
        } else if ( _which_test == "coupling_test") {
            which_test = COUPLING_TEST ;
        } else {
            ERROR("Unknown m1 test '" << _which_test << "' for m1.eas kind 'test'") ;
        }
    }

    void KOKKOS_INLINE_FUNCTION
    operator() (
        VEC(const int i, const int j, const int k), int64_t q
        , double* xyz
    ) const
    {
        #if GRACE_M1_NU_SPECIES >= 1
        auto u = Kokkos::subview(aux,VEC(i,j,k),Kokkos::ALL(),q) ;
        double r=0;
        switch (which_test) {
            case ZERO_EAS:
            u(KAPPAA1_) = u(KAPPAS1_) = u(ETA1_) = u(KAPPAAN1_) = u(ETAN1_) = 0. ;
            break ;
            case LARGE_KS:
            u(KAPPAA1_) = u(ETA1_) = u(KAPPAAN1_) = u(ETAN1_) = 0. ;
            u(KAPPAS1_) = _ks_value ;
            break ;
            case SHADOW_CAST:
            // we assume pcoords is cartesian
            r = sqrt(
                SQR(xyz[0]) + SQR(xyz[1]) + SQR(xyz[2])
            ) ;
            u(KAPPAA1_) = u(KAPPAS1_) = u(ETA1_) = u(KAPPAAN1_) = u(ETAN1_) = 0. ;
            if ( r<0.046875 ) {
                u(KAPPAA1_) = 1e06 ;
                u(KAPPAAN1_) = 1e06 ;
            }
            break ;
            case EMITTING_SPHERE:
            // we assume pcoords is cartesian
            r = sqrt(
                SQR(xyz[0]) + SQR(xyz[1]) + SQR(xyz[2])
            ) ;
            u(KAPPAA1_) = u(KAPPAS1_) = u(ETA1_) = u(KAPPAAN1_) = u(ETAN1_) = 0. ;
            if ( r < 1. ) {
                double T = _emitting_sphere_temperature ;
                double sigma = _emitting_sphere_cross_section ;
                // we set the rates according to LTE,
                // for simplicity the Stefan Boltzmann constant is 1 here
                u(KAPPAA1_) = _emitting_sphere_cross_section ;
                u(ETA1_) = SQR(T)*SQR(T) * _emitting_sphere_cross_section ;

                u(KAPPAAN1_) = _emitting_sphere_cross_section ;
                u(ETAN1_) = SQR(T)*T * _emitting_sphere_cross_section ;
            }
            break;
            case COUPLING_TEST:
            r = sqrt(
                SQR(xyz[0]) + SQR(xyz[1]) + SQR(xyz[2])
            ) ;
            aux(i,j,k,KAPPAS1_,q) = 0.0 ;
            if ( r < 1.0 ) {
                aux(i,j,k,KAPPAA1_,q) = 1.0 ;
                aux(i,j,k,KAPPAAN1_,q) = 1.0;
                if ( r < 0.5 ) {
                    // effectively T = 1
                    aux(i,j,k,ETA1_,q) = 0.01  ;
                    aux(i,j,k,ETAN1_,q) = 0.01 ;
                } else {
                    double T = 1. - (r-0.5)/0.5 ;
                    aux(i,j,k,ETA1_,q) = 0.01  * T * T * T * T;
                    aux(i,j,k,ETAN1_,q) = 0.01  * T * T * T ;
                }
            } else {
                aux(i,j,k,KAPPAA1_,q) = 0.0 ;
                aux(i,j,k,KAPPAAN1_,q) = 0.0;
                aux(i,j,k,ETA1_,q) = 0.0;
                aux(i,j,k,ETAN1_,q) = 0.0;
            }

            break ;
        }
        #if GRACE_M1_NU_SPECIES >= 3
        aux(i,j,k,KAPPAA2_,q) = aux(i,j,k,KAPPAA1_,q);
        aux(i,j,k,KAPPAAN2_,q) = aux(i,j,k,KAPPAA1_,q);
        aux(i,j,k,KAPPAS2_,q) = aux(i,j,k,KAPPAS1_,q);
        aux(i,j,k,ETA2_,q) = aux(i,j,k,ETA1_,q);
        aux(i,j,k,ETAN2_,q) = aux(i,j,k,ETAN1_,q);
        aux(i,j,k,KAPPAA3_,q) = aux(i,j,k,KAPPAA1_,q);
        aux(i,j,k,KAPPAAN3_,q) = aux(i,j,k,KAPPAA1_,q);
        aux(i,j,k,KAPPAS3_,q) = aux(i,j,k,KAPPAS1_,q);
        aux(i,j,k,ETA3_,q) = aux(i,j,k,ETA1_,q);
        aux(i,j,k,ETAN3_,q) = aux(i,j,k,ETAN1_,q);
        #endif
        #if GRACE_M1_NU_SPECIES >= 5
        aux(i,j,k,KAPPAA4_,q) = aux(i,j,k,KAPPAA1_,q);
        aux(i,j,k,KAPPAAN4_,q) = aux(i,j,k,KAPPAA1_,q);
        aux(i,j,k,KAPPAS4_,q) = aux(i,j,k,KAPPAS1_,q);
        aux(i,j,k,ETA4_,q) = aux(i,j,k,ETA1_,q);
        aux(i,j,k,ETAN4_,q) = aux(i,j,k,ETAN1_,q);
        aux(i,j,k,KAPPAA5_,q) = aux(i,j,k,KAPPAA1_,q);
        aux(i,j,k,KAPPAAN5_,q) = aux(i,j,k,KAPPAA1_,q);
        aux(i,j,k,KAPPAS5_,q) = aux(i,j,k,KAPPAS1_,q);
        aux(i,j,k,ETA5_,q) = aux(i,j,k,ETA1_,q);
        aux(i,j,k,ETAN5_,q) = aux(i,j,k,ETAN1_,q);
        #endif
        #endif // GRACE_M1_NU_SPECIES >= 1
    }

    var_array_t aux ;
    test_t which_test;
    double _ks_value ;
    double _emitting_sphere_cross_section, _emitting_sphere_temperature;
} ;


struct photon_eas_op {
    photon_eas_op(
        var_array_t _aux
    )
     : mass_scale(grace::get_param<double>("coordinate_system","mass_scale"))
     , aux(_aux)
    {}

    void KOKKOS_INLINE_FUNCTION
    operator() (
        VEC(const int i, const int j, const int k), int64_t q
        , double* /*xyz*/
    ) const
    {
        #ifdef GRACE_M1_PHOTONS
        // Grey photon rates: thermal bremsstrahlung (free-free, Gaunt
        // factor 1, fully ionised hydrogen-like plasma) + Thomson
        // scattering.  Photons are blackbody radiation with g = 2 and zero
        // chemical potential, so the equilibrium densities and unit
        // conversions are the same primitives used by the neutrino rates.
        using namespace nu_constants ;

        double const T_mev   = safe_pos(aux(VEC(i,j,k),TEMP_,q)) ;
        double const rho_cgs = safe_pos(aux(VEC(i,j,k),RHO_,q)) / RHOGF ;
        double const ye      = Kokkos::fmax(0.0, aux(VEC(i,j,k),YE_,q)) ;
        double const n_e     = ye * rho_cgs * avogadro ;   // cm^-3

        // Free-free emissivity (Rybicki & Lightman 5.15b, gaunt = 1):
        //   eta_ff = 1.4e-27 sqrt(T_K) n_e n_i Z^2   [erg cm^-3 s^-1]
        constexpr double mev_to_K = 1.16045e10 ;
        double const eta_ff_cgs = 1.4e-27 * Kokkos::sqrt(T_mev * mev_to_K)
                                * n_e * n_e ;
        double const Q_mev = eta_ff_cgs * erg_to_mev ;     // MeV cm^-3 s^-1

        // Kirchhoff: photon blackbody (g = 2, eta = 0).
        double const B_E = black_body_energy(2.0, T_mev, 0.0) ;
        double const B_n = black_body_number(2.0, T_mev, 0.0) ;
        double const kappa_a_cgs = Q_mev * safe_inv_pos_finite(B_E) ;
        // Grey approximation: same absorption opacity for the number
        // equation; number emissivity from Kirchhoff so that equilibrium
        // is exactly the blackbody.
        double const kappa_n_cgs = kappa_a_cgs ;
        double const R_cgs       = kappa_n_cgs * B_n ;     // cm^-3 s^-1

        // Thomson scattering.
        constexpr double sigma_T = 6.6524587e-25 ;          // cm^2
        double const kappa_s_cgs = n_e * sigma_T ;

        aux(VEC(i,j,k),ETAPH_,q)     = Q_mev_to_code(Q_mev, mass_scale) ;
        aux(VEC(i,j,k),ETANPH_,q)    = R_to_code(R_cgs, mass_scale) ;
        aux(VEC(i,j,k),KAPPAAPH_,q)  = kappa_to_code(kappa_a_cgs, mass_scale) ;
        aux(VEC(i,j,k),KAPPAANPH_,q) = kappa_to_code(kappa_n_cgs, mass_scale) ;
        aux(VEC(i,j,k),KAPPASPH_,q)  = kappa_to_code(kappa_s_cgs, mass_scale) ;
        #endif
        // Without GRACE_M1_PHOTONS there is no photon variable block:
        // the operator is a no-op (as the disabled stub was before).
    }

    var_array_t aux ;
    double mass_scale;
} ;

//------------------------------------------------------------------------------
// Beta-equilibrium failure flags
//------------------------------------------------------------------------------
// Packed into aux(BETAEQ_ERR_) with sticky-OR semantics, exactly like c2p_err
// (see c2p.hh for the pattern and the decode caveat).  Bit INDICES are
// build-dependent -- BETAEQ_MUON_SECTOR only exists with muons -- so decode
// against the enum ordinal for your build, never a literal.
//
// Every one of these was previously a bare `return false` that the caller
// swallowed with `if (eq_ok) {...}` and no else, making a cell that tried and
// failed indistinguishable in the output from one that succeeded.
//
// At NAMESPACE scope rather than inside neutrinos_eas_op<eos_t>: the ordinals
// depend only on GRACE_ENABLE_MUONS, never on eos_t, and report_betaeq_failures
// (m1.cpp) needs to test a bit without instantiating the operator.
enum betaeq_err_enum_t : uint8_t {
    BETAEQ_NO_DENSITY = 0,     //!< D <= 0: no baryons to equilibrate
    BETAEQ_EPS0_NONFINITE,     //!< energy-target EOS lookup failed
    BETAEQ_RESIDUAL_NONFINITE, //!< a residual evaluation went non-finite
    BETAEQ_JACOBIAN_SINGULAR,  //!< pivot underflow in the FD Jacobian solve
    BETAEQ_NOT_CONVERGED,      //!< exhausted the Newton iteration budget
    BETAEQ_NO_BRACKET,         //!< find_ye_betaeq: no sign change in [ye_lo,ye_hi]
    BETAEQ_BISECT_DIVERGED,    //!< find_ye_betaeq: non-finite residual mid-bisection
    BETAEQ_EOS_ERROR,          //!< beta_eq_residual: EOS reported an error
    //! Qualifier on NOT_CONVERGED: at least one active unknown was sitting on
    //! its own bound when the iteration budget ran out.  This separates "the
    //! equilibrium lies outside the EOS table, and parking on the edge is the
    //! right answer" from "the solve is genuinely wandering" -- indistinguishable
    //! otherwise, because vmax is measured BEFORE the bound clamp, so a
    //! perfectly stationary pinned iterate keeps re-reporting its rejected step.
    BETAEQ_AT_BOUND,
    //! Qualifier on NOT_CONVERGED: the step test passed but the SCALED
    //! RESIDUAL did not.  Only reachable on the bound-contact path, where the
    //! step cap is backtracked -- without this guard a shrinking cap would
    //! manufacture "convergence" at a point that is nowhere near a root, and
    //! the caller would feed that bogus equilibrium to the opacities.
    BETAEQ_RESIDUAL_LARGE,
    #ifdef GRACE_ENABLE_MUONS
    BETAEQ_MUON_SECTOR,        //!< the failing solve included the muon sector
    //! NOT a failure: the joint solve failed and the electron-only retry (Ymu held)
    //! succeeded (m1.eas.betaeq_partial_e_fallback).  Counted separately.
    BETAEQ_PARTIAL_E_FALLBACK,
    //! Qualifier on PARTIAL_E_FALLBACK (m1.eas.betaeq_fallback_ymu_floor): the muon
    //! equilibrium lay below the Ymu table floor, so Ymu was held at the floor.
    BETAEQ_YMU_FLOOR_HOLD,
    #endif
    BETAEQ_N_ERR
} ;
using betaeq_err_t = bitset_t<BETAEQ_N_ERR> ;

//! Closure solve of the "timescale" policy.  solve(electron_only, berr, T, Ye, Ymu)
//! is the joint (Ye, Ymu, T) solve for electron_only = false and the Ymu-held one
//! otherwise.  A joint solve that succeeds is returned exactly as before; only a
//! failed one is retried electron-only, and only when e_fallback is set.  A failed
//! retry leaves berr as the joint solve left it.
template <typename solve_t>
GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE bool
betaeq_solve_with_e_fallback( solve_t const& solve, bool const e_fallback
                            , betaeq_err_t& berr
                            , double& T_eq, double& Ye_eq, double& Ymu_eq )
{
    betaeq_err_t const berr_in = berr ;
    if ( solve(false, berr, T_eq, Ye_eq, Ymu_eq) ) return true ;
    #if defined(GRACE_ENABLE_MUONS) && GRACE_M1_NU_SPECIES >= 5
    if ( e_fallback ) {
        betaeq_err_t berr_e = berr_in ;
        double T_e = T_eq, Ye_e = Ye_eq, Ymu_e = Ymu_eq ;
        if ( solve(true, berr_e, T_e, Ye_e, Ymu_e) ) {
            T_eq = T_e ; Ye_eq = Ye_e ; Ymu_eq = Ymu_e ;
            berr = berr_in ; berr.set(BETAEQ_PARTIAL_E_FALLBACK) ;
            if ( berr_e.test(BETAEQ_YMU_FLOOR_HOLD) ) berr.set(BETAEQ_YMU_FLOOR_HOLD) ;
            return true ;
        }
    }
    #else
    (void)e_fallback ; (void)berr_in ;
    #endif
    return false ;
}

//! Ymu at which the electron-only retry holds the muon sector.  The muon-lepton
//! residual f1 = Ymu + Y_numu,eq - Y_numubar,eq - Y_lmu rises with Ymu, so
//! f1(floor) > 0 means the muon equilibrium lies below the table floor.
GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE double
betaeq_held_ymu( bool const floor_variant, double const Ymu_old
               , double const ymu_floor, bool const f1_ok, double const f1_at_floor )
{
    return ( floor_variant && f1_ok && f1_at_floor > 0.0 ) ? ymu_floor : Ymu_old ;
}


//------------------------------------------------------------------------------
// The EAS fields of a transparent cell: every rate at the 1e-60 floor (log plots work,
// nothing to amplify), no beta-eq failure, placeholder fugacities.  Shared by the
// atmosphere cells and by the idle-M1 pass (set_m1_eas), which runs only this.
//------------------------------------------------------------------------------
GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE
void floor_neutrino_eas(var_array_t const& aux, VEC(int const i, int const j, int const k), int64_t q)
{
    #if GRACE_M1_NU_SPECIES >= 3 && defined(GRACE_M1_PAIR_KERNELS)
    for(int a=PAIR_MUE_; a<=PAIR_RES_; ++a) aux(VEC(i,j,k),a,q)=0;
    #endif
    #if GRACE_M1_NU_SPECIES >= 1
    for(int a=0;a<3;++a) {
        aux(VEC(i,j,k),GREY_SCALE_E_+a,q)=0.;
        aux(VEC(i,j,k),GREY_FACTOR_E_+a,q)=1.;
    }
    #endif
    constexpr double f = weakhub::kappa_floor_code ;
    #if (GRACE_M1_NU_SPECIES >= 1)
    aux(i,j,k,ETA1_,q)=f; aux(i,j,k,KAPPAA1_,q)=f; aux(i,j,k,KAPPAS1_,q)=f; aux(i,j,k,ETAN1_,q)=f; aux(i,j,k,KAPPAAN1_,q)=f;
    #endif
    #if (GRACE_M1_NU_SPECIES >= 3)
    aux(i,j,k,ETA2_,q)=f; aux(i,j,k,KAPPAA2_,q)=f; aux(i,j,k,KAPPAS2_,q)=f; aux(i,j,k,ETAN2_,q)=f; aux(i,j,k,KAPPAAN2_,q)=f;
    aux(i,j,k,ETA3_,q)=f; aux(i,j,k,KAPPAA3_,q)=f; aux(i,j,k,KAPPAS3_,q)=f; aux(i,j,k,ETAN3_,q)=f; aux(i,j,k,KAPPAAN3_,q)=f;
    #endif
    #if (GRACE_M1_NU_SPECIES >= 5)
    aux(i,j,k,ETA4_,q)=f; aux(i,j,k,KAPPAA4_,q)=f; aux(i,j,k,KAPPAS4_,q)=f; aux(i,j,k,ETAN4_,q)=f; aux(i,j,k,KAPPAAN4_,q)=f;
    aux(i,j,k,ETA5_,q)=f; aux(i,j,k,KAPPAA5_,q)=f; aux(i,j,k,KAPPAS5_,q)=f; aux(i,j,k,ETAN5_,q)=f; aux(i,j,k,KAPPAAN5_,q)=f;
    #endif
    // Written (not OR'd) so a stale bit cannot survive here.
    aux(i,j,k,BETAEQ_ERR_,q) = 0.0 ;
    #ifdef GRACE_M1_PHYSICS_OUTPUT
    // No F is built in a transparent cell.  To inspect F in the low-density region,
    // set grmhd.atmosphere.atmo_tol = -1.
    aux(i,j,k,ETANU1_,q)=1.e-30;
    #if (GRACE_M1_NU_SPECIES >= 3)
    aux(i,j,k,ETANU2_,q)=1.e-30;
    #endif
    #if (GRACE_M1_NU_SPECIES >= 5)
    aux(i,j,k,ETANU3_,q)=1.e-30; aux(i,j,k,ETANU4_,q)=1.e-30;
    #endif
    aux(i,j,k,MUE_,q)=1.e-30; aux(i,j,k,MUP_,q)=1.e-30; aux(i,j,k,MUN_,q)=1.e-30;
    #ifdef GRACE_ENABLE_MUONS
    aux(i,j,k,MUMU_,q)=1.e-30;
    #endif
    #endif
    #ifdef GRACE_M1_DIAGNOSTICS
    #if (GRACE_M1_NU_SPECIES >= 5)
    aux(i,j,k,ETANU5_,q)=1.e-30;
    #elif (GRACE_M1_NU_SPECIES >= 3)
    aux(i,j,k,ETANU3_,q)=1.e-30;
    #endif
    aux(i,j,k,MUDELTA_NPE_,q)=1.e-30;
    #ifdef GRACE_ENABLE_MUONS
    aux(i,j,k,MUDELTA_NPMU_,q)=1.e-30;
    #endif
    aux(i,j,k,XN_,q)=1.e-30; aux(i,j,k,XP_,q)=1.e-30; aux(i,j,k,XA_,q)=1.e-30; aux(i,j,k,XH_,q)=1.e-30;
    aux(i,j,k,ABAR_,q)=1.e-30; aux(i,j,k,ZBAR_,q)=1.e-30;
    // Sentinel, not the 1e-30 floor: a transparent cell never equilibrates,
    // and beta_eq_tscale is a ratio where small means "equilibrates fast".
    aux(i,j,k,BETAEQ_TSCALE_,q)=1.e30;
    aux(i,j,k,BETAEQ_T_EQ_,q)=-1.0; aux(i,j,k,BETAEQ_YE_EQ_,q)=-1.0;
    #if GRACE_M1_NU_SPECIES >= 5
    aux(i,j,k,BETAEQ_YMU_EQ_,q)=-1.0;
    #endif
    #endif
}

//------------------------------------------------------------------------------
// Neutrino EAS operator
//------------------------------------------------------------------------------
template <typename eos_t>
struct neutrinos_eas_op
    : public eos_base_t<eos_t>
{
    // All m1.eas string parameters are parsed and validated host-side in
    // eas_kinds.hh; the op carries only the resulting enums (plain ints
    // underneath, safe on device).
    neutrinos_eas_op(var_array_t _state, var_array_t _aux,
                     [[maybe_unused]] bool compute_pair_transport_for_state=true)
      : eos(eos::get().get_eos<eos_t>()),
        state(_state),
        aux(_aux),
        dt(grace::get_timestep()),
        mass_scale(grace::get_param<double>("coordinate_system", "mass_scale")),
        eas_rho_min(grace::get_param<double>("grmhd", "atmosphere", "rho_fl")
                    * (1.0 + grace::get_param<double>("grmhd", "atmosphere", "atmo_tol"))),
        beta_decay(grace::get_param<bool>("m1", "eas", "beta_decay")),
        plasmon_decay(grace::get_param<bool>("m1", "eas", "plasmon_decay")),
        bremsstrahlung(grace::get_param<bool>("m1", "eas", "bremsstrahlung")),
        pair_annihilation(grace::get_param<bool>("m1", "eas", "pair_annihilation")),
        apply_temp_correction(grace::get_param<bool>("m1", "eas", "temperature_correction")),
        temp_correction_emission(grace::get_param<bool>("m1", "eas", "temperature_correction_emission")),
        atmo(get_m1_atmo_params()),
        use_weakhub(grace::weakhub::weakhub_enabled_from_params()),
        betaeq_mode(get_betaeq_mode()),
        pair_treatment(get_pair_treatment()),
        dilute_cc_target(get_param<bool>("m1","eas","dilute_muon_cc_target")),
        muon_decay(get_spectral_muon_decay()),
        vacuum_muon_decay(get_vacuum_muon_decay()),
        #ifdef GRACE_M1_PAIR_KERNELS
        compute_pair_transport(compute_pair_transport_for_state),
        pair_order(get_pair_quadrature_order()),
        decay_order(get_muon_decay_kernel_order()),
        grey_decay(get_grey_muon_decay()),
        decay_cache(get_muon_decay_kernel_cache()),
        thermal_cache(get_thermal_pair_kernel_cache()),
        #endif
        betaeq_e_fallback(grace::get_param<bool>("m1", "eas", "betaeq_partial_e_fallback")),
        betaeq_ymu_floor(grace::get_param<bool>("m1", "eas", "betaeq_fallback_ymu_floor")),
        tau_kind(get_tau_policy_kind()),
        weakhub(grace::weakhub::get_device_handle())
    {
        #ifdef GRACE_M1_PAIR_KERNELS
        // local_kappa also consumes the previous transport opacity during EAS.
        if(tau_kind==tau_policy_kind_t::local_kappa) compute_pair_transport=true;
        if(pair_treatment==pair_treatment_t::equilibrium ||
           (pair_treatment==pair_treatment_t::evolved && compute_pair_transport))
            pair_grid_rule.init(pair_order);
        #endif
        spherical_tau.r_outer_code = grace::get_param<double>("m1", "eas", "tau_outer_radius_code");
        spherical_tau.seed_with_analytic = true;
        if ((tau_kind == tau_policy_kind_t::local_kappa ||
             tau_kind == tau_policy_kind_t::local_spherical)
            && !(spherical_tau.r_outer_code > 0.0)) {
            ERROR("m1.eas.tau_policy = local_kappa/local_spherical requires "
                  "m1.eas.tau_outer_radius_code > 0 (got "
                  << spherical_tau.r_outer_code << ").");
        }
    }

    // --- beta equilibrium: mu_e + mu_p - mu_n - Qnp = 0 ---
    // FIL/Margherita parity: the reference subtracts Qnp in the neutrino
    // chemical potential, so the Ye this drives to matches both
    // make_fugacity_state (mu_nue = mu_e+mu_p-mu_n-Qnp) and the leptonic
    // cold-table beta-eq generator.  Verified against FIL's Ye.
    GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE double beta_eq_residual(double rho, double T, double Ye, double Ymu, bool& ok) const {
        double mu_p=0.0, mu_mu=0.0, mu_n=0.0;
        double Xa=0.0, Xh=0.0, Xn=0.0, Xp=0.0, Abar=1.0, Zbar=1.0;
        eos_err_t err;
        double ye_loc = Ye, T_loc = T, rho_loc = rho;
        double ymu_loc = Ymu;
        const double mu_e = eos.mue_mumu_mup_mun_Xa_Xh_Xn_Xp_Abar_Zbar__temp_rho_ye_ymu(mu_mu, mu_p, mu_n, Xa, Xh, Xn, Xp, Abar, Zbar, T_loc, rho_loc, ye_loc, ymu_loc, err);
        // Signal failure through `ok` rather than returning 0.0 -- 0.0 is
        // EXACTLY the converged-root condition, so a failed lookup used to read
        // as "this cell is perfectly in beta equilibrium" and was accepted as
        // the answer by the bisection below.  That is the bug being fixed here.
        //
        // Deliberately NOT testing `err`: find_ye_betaeq brackets the root over
        // Ye in [1e-6, 0.60], which straddles the table's Ye axis, so limit_ye
        // sets EOS_YE_TOO_LOW/HIGH on essentially every probe.  Rejecting on
        // err.any() disables the whole mode (measured: 1098 of 1098 active
        // cells flagged, across the full density range including the core).
        // The clamped lookups are perfectly usable; only a NON-FINITE potential
        // means the residual is meaningless.  This is why the original
        // `err != eos_err_t{}` line was commented out -- the compile error
        // (bitset_t has no operator!=) was the lesser of its two problems.
        if ( !::isfinite(mu_e) || !::isfinite(mu_p) || !::isfinite(mu_n) ) {
            ok = false ;
            return 0.0 ;
        }
        ok = true ;
        return (mu_e + mu_p - mu_n - nu_constants::Qnp);
    }

    // ------------------------------------------------------------------
    // Radiation-matter beta equilibrium (Perego+ 2019; mirrors the
    // reference compute_T_ye_ymu_betaeq).
    //
    // Conserved during equilibration:
    //   Y_le  = Ye  + (N_nue - N_nuebar) / D            (electron lepton #)
    //   Y_lmu = Ymu + (N_numu - N_numubar) / D          (muon lepton #, 5sp)
    //   u     = sum_s E_s + rho (1 + eps(T, rho, Ye, Ymu))   (total energy)
    // GRACE's evolved N carries the baryon-mass normalisation (backreaction
    // adds dN directly to YESTAR_), so the lepton targets use dN/D with no
    // explicit m_nuc/rho factor.
    //
    // Solved for (Ye, Ymu, T) [5-species] or (Ye, T) [3-species] such that
    // the EQUILIBRIUM trapped-neutrino gas at the trial state reproduces
    // the targets.  Damped Newton with finite-difference Jacobian
    // (device-safe; the reference uses GSL hybrid, host-only).  The
    // optical depths of the CURRENT state are held frozen across trial
    // evaluations, as in the reference.
    // ------------------------------------------------------------------

    // Fluid-frame radiation energy density J of one species block via the
    // M1 closure (reference parity: compute_T_ye_ymu_betaeq receives the
    // closure's J, not the lab-frame E).
    template<int ispec>
    GRACE_HOST_DEVICE double fluid_frame_J(
        VEC(const int i, const int j, const int k), int64_t q,
        metric_array_t const& metric) const
    {
        m1_prims_array_t prims ;
        FILL_M1_PRIMS_ARRAY(prims, state, aux, q, ispec, VEC(i,j,k)) ;
        const double oosg = 1.0 / metric.sqrtg() ;
        prims[ERADL] *= oosg ;
        prims[NRADL] *= oosg ;
        prims[FXL]   *= oosg ;
        prims[FYL]   *= oosg ;
        prims[FZL]   *= oosg ;
        m1_closure_t cl{ prims, metric } ;
        cl.update_closure(0) ;
        return cl.J ;
    }

    // Fluid-frame MEAN neutrino energy [MeV] of one evolved species, from the
    // closure: eps = (J / N) * Gamma * m_nuc.  Used to drive the T_nu spectral
    // correction off the ACTUAL radiation field (FIL parity: temp_nue =
    // neutrino_temperature(eps_nue, eta), eps_nue = avg energy of the radiation,
    // NOT the emission spectrum Q/R).  Returns 0 when there is no radiation
    // (N -> 0, or a floor-reset cell) so the correction stays inert (fact = 1),
    // exactly as in the reference where eps_nue -> 0 gives fact 1.
    template<int ispec>
    GRACE_HOST_DEVICE double fluid_frame_eps_mev(
        VEC(const int i, const int j, const int k), int64_t q,
        metric_array_t const& metric, double const r) const
    {
        m1_prims_array_t prims ;
        FILL_M1_PRIMS_ARRAY(prims, state, aux, q, ispec, VEC(i,j,k)) ;
        const double oosg = 1.0 / metric.sqrtg() ;
        prims[ERADL] *= oosg ;
        prims[NRADL] *= oosg ;
        prims[FXL]   *= oosg ;
        prims[FYL]   *= oosg ;
        prims[FZL]   *= oosg ;
        const double N = prims[NRADL] ;
        if ( !(N > 1.0e-30) ) return 0.0 ;
        // Floor cells (the reset test of m1.hh compute_auxiliaries) hold no radiation: mean energy 0,
        // correction off, as FIL does on its atmosphere reset (driver_M1_conserv_to_prims.cc:262).
        if (   prims[ERADL] < atmo.E_floor(r) * (1. + atmo.atmo_tol)
            || N            < atmo.N_floor(r) * (1. + atmo.atmo_tol) ) return 0.0 ;
        m1_closure_t cl{ prims, metric } ;
        cl.update_closure(0) ;
        if ( !(cl.J > 0.0) ) return 0.0 ;
        // Mean energy in nucleon-mass units.  Above 0.5 (T_nu ~ 150 MeV, beyond any thermal radiation) it is
        // energised or an E ~ N state: correction off.  Uncapped (FIL), the factor hit 1e4..1e10 and wrecked
        // the cells around the forming BH (head-on run, 10 Oct 2026).
        const double eps_code = cl.J / N * cl.Gamma ;
        if ( !(eps_code < 0.5) ) return 0.0 ;
        return eps_code * nu_constants::mp_MeV ;
    }

    // (tau_policy_fixed lives in eas_optical_depth.hh.)

    // Equilibrium trapped-neutrino number fraction (dimensionless, baryon-
    // mass weighted like the evolved N) and energy density (code units) of
    // one species at a trial fugacity state.  No degeneracy factor: NUX
    // multiplicity enters explicitly in the residuals (2x in 5-species,
    // 4x in 3-species), as in the reference get_neutrino_density.  The
    // exp(-rho_lim/rho) factor is the reference's low-density cutoff.
    GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE
    static double eq_nu_number_fraction(fugacity_state const& Ft, int s) {
        using namespace nu_constants ;
        const double n_cm3 =
            4.0*pi/(hc_mevcm*hc_mevcm*hc_mevcm) * ipow<3>(Ft.temp_mev)
            * fermi::FD<2>::get(Ft.eta_nu[s])
            * Kokkos::exp(-1.0e11/Ft.rho_cgs) ;
        return mnuc_cgs * n_cm3 / Ft.rho_cgs ;
    }
    GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE
    static double eq_nu_energy_code(fugacity_state const& Ft, int s) {
        using namespace nu_constants ;
        const double z_mev_cm3 =
            4.0*pi/(hc_mevcm*hc_mevcm*hc_mevcm) * ipow<4>(Ft.temp_mev)
            * fermi::FD<3>::get(Ft.eta_nu[s])
            * Kokkos::exp(-1.0e11/Ft.rho_cgs) ;
        return z_mev_cm3 * mev_to_erg * EPSGF * RHOGF ;
    }

    // Equilibrium-system selector for the per-flavor (Gieg) scheme.
    //   FULL        : both lepton sectors trapped -> solve (Ye,Ymu,T)
    //   PARTIAL_E   : only electrons trapped     -> solve (Ye,T) at fixed Ymu
    //   PARTIAL_MU  : only muons trapped         -> solve (Ymu,T) at fixed Ye
    //   ENERGY_ONLY : T from energy conservation at fixed (Ye,Ymu)
    // The energy residual includes only the participating flavours' neutrino
    // energy (paper Sec. B: "contributions only from flavour l and heavy-lepton
    // neutrinos"); heavy-lepton (NUX) always contributes.
    enum class beq_mode_t : int { FULL, PARTIAL_E, PARTIAL_MU, ENERGY_ONLY } ;

    // Residuals of the equilibrium conditions at trial (Ye_t, Ymu_t, T_t).
    // f[0]: electron lepton number, f[1]: muon lepton number (5sp only),
    // f[2]: energy.  Returns false on EOS failure / non-finite output.
    GRACE_HOST_DEVICE
    bool betaeq_residuals(
        double rho_code, const double* xyz, tau_policy_fixed const& tauf,
        double Ye_t, double Ymu_t, double T_t,
        double Yle, double Ylmu, double u,
        double* f, beq_mode_t mode = beq_mode_t::FULL) const
    {
        return betaeq_residuals(eos, mass_scale, dilute_cc_target, rho_code, xyz, tauf,
                               Ye_t, Ymu_t, T_t, Yle, Ylmu, u, f, mode) ;
    }

    // Pure residual evaluation, also usable without a grid or runtime EOS singleton.
    GRACE_HOST_DEVICE
    static bool betaeq_residuals(
        eos_t const& eos, double mass_scale, bool dilute_cc_target,
        double rho_code, const double* xyz, tau_policy_fixed const& tauf,
        double Ye_t, double Ymu_t, double T_t,
        double Yle, double Ylmu, double u,
        double* f, beq_mode_t mode = beq_mode_t::FULL)
    {
        eos_err_t err{} ;
        double T_loc = T_t, rho_loc = rho_code ;
        double ye_loc = Ye_t, ymu_loc = Ymu_t ;
        const double eps =
            eos.eps__temp_rho_ye_ymu(T_loc, rho_loc, ye_loc, ymu_loc, err) ;
        if (!::isfinite(eps)) return false ;
        const double e = rho_code * (1.0 + eps) ;

        fugacity_state Ft = make_fugacity_state(
            eos, rho_code, T_t, Ye_t, Ymu_t, mass_scale, xyz, tauf) ;
        // Match the UNCLAMPED WeakHub CC emission target. These trapped-gas
        // moments never divide by B; the +/-5 bound is only needed by the
        // standard thermal-rate Kirchhoff inversions, not this closure.
        if constexpr (std::is_same_v<eos_t, leptonic_eos_4d_t>) {
            if ( dilute_cc_target )
                set_dilute_muon_target(Ft, eos.raw_mumu__temp_rho_ye_ymu(T_t, rho_code, Ye_t, Ymu_t), true, true) ;
        }

        f[0] = Ye_t + eq_nu_number_fraction(Ft, NUE)
                    - eq_nu_number_fraction(Ft, NUEBAR) - Yle ;
        #if GRACE_M1_NU_SPECIES >= 5
        f[1] = Ymu_t + eq_nu_number_fraction(Ft, NUMU)
                     - eq_nu_number_fraction(Ft, NUMUBAR) - Ylmu ;
        // energy: heavy-lepton always; electron sector unless PARTIAL_MU;
        // muon sector unless PARTIAL_E.  (FULL/ENERGY_ONLY include both.)
        double E_nu = 2.0 * eq_nu_energy_code(Ft, NUX) ;
        if (mode != beq_mode_t::PARTIAL_MU)
            E_nu += eq_nu_energy_code(Ft, NUE) + eq_nu_energy_code(Ft, NUEBAR) ;
        if (mode != beq_mode_t::PARTIAL_E)
            E_nu += eq_nu_energy_code(Ft, NUMU) + eq_nu_energy_code(Ft, NUMUBAR) ;
        f[2] = e + E_nu - u ;
        #else
        (void)Ylmu ; (void)mode ;
        f[1] = e + eq_nu_energy_code(Ft, NUE) + eq_nu_energy_code(Ft, NUEBAR)
                 + 4.0 * eq_nu_energy_code(Ft, NUX) - u ;
        f[2] = 0.0 ;
        #endif
        return ::isfinite(f[0]) && ::isfinite(f[1]) && ::isfinite(f[2]) ;
    }

    GRACE_HOST_DEVICE
    bool m1_get_beta_equilibrium(
        fugacity_state const& F,
        VEC(const int i, const int j, const int k), int64_t q,
        const double* xyz,
        double T_old, double Ye_old, double Ymu_old,
        double& T_eq, double& Ye_eq, double& Ymu_eq,
        betaeq_err_t& berr,
        beq_mode_t mode = beq_mode_t::FULL) const
    {
        T_eq = T_old ; Ye_eq = Ye_old ; Ymu_eq = Ymu_old ;

        // Record a failure.  The mode qualifier is stamped HERE, not on entry:
        // set at entry it would mark every cell that merely ATTEMPTED a
        // muon-sector solve, so a successful cell would look flagged and the
        // per-step failure count would be badly inflated.
        auto fail = [&](betaeq_err_enum_t bit) {
            berr.set(bit) ;
            #ifdef GRACE_ENABLE_MUONS
            if ( mode != beq_mode_t::PARTIAL_E ) berr.set(BETAEQ_MUON_SECTOR) ;
            #endif
            return false ;
        } ;
        #if GRACE_M1_NU_SPECIES < 3
        // Requires at least nue + nuebar + nux evolved blocks.
        return false ;
        #else
        using namespace grace ;

        // ---- Conserved targets from the current state -------------------
        metric_array_t metric ;
        FILL_METRIC_ARRAY(metric, state, q, VEC(i,j,k)) ;
        const double oosg = 1.0 / metric.sqrtg() ;
        const double D    = state(VEC(i,j,k),DENS_,q) * oosg ;
        if (!(D > 0.0)) return fail(BETAEQ_NO_DENSITY) ;

        const double N_nue    = state(VEC(i,j,k), m1_nrad_idx<0>(), q) * oosg ;
        const double N_nuebar = state(VEC(i,j,k), m1_nrad_idx<1>(), q) * oosg ;
        const double Yle  = Ye_old + (N_nue - N_nuebar) / D ;
        #if GRACE_M1_NU_SPECIES >= 5
        const double N_numu    = state(VEC(i,j,k), m1_nrad_idx<2>(), q) * oosg ;
        const double N_numubar = state(VEC(i,j,k), m1_nrad_idx<3>(), q) * oosg ;
        const double Ylmu = Ymu_old + (N_numu - N_numubar) / D ;
        #else
        const double Ylmu = 0.0 ;
        #endif

        const double rho_code = F.rho_code ;

        // ---- per-mode setup (Gieg two-timescale partial equilibria) -------
        //   uidx : active unknown v-indices (v = {Ye, Ymu, T})
        //   ridx : enforced residual rows of betaeq_residuals (f0=e-lepton,
        //          f1=mu-lepton, f2=energy)
        //   E_rad: radiation energy restricted to the participating flavours
        //   eps_y*: lepton fractions used for the matter-eps baseline
        //   FULL reproduces the original single-timescale solve exactly.
        // VALIDATION POINTS: (i) the eps0 baseline composition for partial
        //   modes, (ii) the ENERGY_ONLY target u (recomputed from the passed-in
        //   fixed Ye/Ymu, not threaded from the full solve).  Reasonable first
        //   cut; check against the reference before trusting quantitatively.
        int uidx[3] = {0,2,2}, ridx[3] = {0,1,2}, n_eq = 2 ;
        double E_rad = 0.0 ;
        double eps_yle = Yle, eps_ylmu = Ylmu ;
        #if GRACE_M1_NU_SPECIES >= 5
        const double Je = fluid_frame_J<0>(VEC(i,j,k),q,metric)
                        + fluid_frame_J<1>(VEC(i,j,k),q,metric) ;
        const double Jm = fluid_frame_J<2>(VEC(i,j,k),q,metric)
                        + fluid_frame_J<3>(VEC(i,j,k),q,metric) ;
        const double Jx = fluid_frame_J<4>(VEC(i,j,k),q,metric) ;
        switch (mode) {
            case beq_mode_t::PARTIAL_E:                 // electrons trapped only
                uidx[0]=0; uidx[1]=2; n_eq=2; ridx[0]=0; ridx[1]=2;
                E_rad = Je + Jx ; eps_ylmu = Ymu_old ; break ;
            case beq_mode_t::PARTIAL_MU:                // muons trapped only
                uidx[0]=1; uidx[1]=2; n_eq=2; ridx[0]=1; ridx[1]=2;
                E_rad = Jm + Jx ; eps_yle = Ye_old ; break ;
            case beq_mode_t::ENERGY_ONLY:              // T from energy at fixed Y
                uidx[0]=2; n_eq=1; ridx[0]=2;
                E_rad = Je + Jm + Jx ; break ;
            case beq_mode_t::FULL: default:            // both trapped
                uidx[0]=0; uidx[1]=1; uidx[2]=2; n_eq=3;
                ridx[0]=0; ridx[1]=1; ridx[2]=2;
                E_rad = Je + Jm + Jx ; break ;
        }
        #else
        (void)mode ;   // 3-species: FULL only -> unknowns (Ye,T), res (f0,f1)
        uidx[0]=0; uidx[1]=2; n_eq=2; ridx[0]=0; ridx[1]=1;
        E_rad = fluid_frame_J<0>(VEC(i,j,k),q,metric)
              + fluid_frame_J<1>(VEC(i,j,k),q,metric)
              + fluid_frame_J<2>(VEC(i,j,k),q,metric) ;
        #endif

        // Total-energy target: eps at the (mode-dependent) baseline composition.
        eos_err_t err0{} ;
        double T0 = T_old, rho0 = rho_code, yle0 = eps_yle, ylmu0 = eps_ylmu ;
        const double eps0 = eos.eps__temp_rho_ye_ymu(T0, rho0, yle0, ylmu0, err0) ;
        if (!::isfinite(eps0)) return fail(BETAEQ_EPS0_NONFINITE) ;
        const double u = E_rad + rho_code * (1.0 + eps0) ;

        // Frozen taus of the current state.
        tau_policy_fixed tauf ;
        tauf.tau = F.tau_n ;

        // ---- Damped Newton with finite-difference Jacobian --------------
        double v[3]  = { Ye_old, Ymu_old, T_old } ;   // (Ye, Ymu, T)
        double fv[3] ;
        if (!betaeq_residuals(rho_code, xyz, tauf,
                              v[0], v[1], v[2], Yle, Ylmu, u, fv, mode))
            return fail(BETAEQ_RESIDUAL_NONFINITE) ;

        const double ye_lo  = eos.get_c2p_ye_min(),  ye_hi  = eos.get_c2p_ye_max() ;
        const double ymu_lo = eos.get_c2p_ymu_min(), ymu_hi = eos.get_c2p_ymu_max() ;
        constexpr double T_lo = 1.0e-3, T_hi = 300.0 ;   // MeV
        constexpr int    max_iter = 50 ;
        constexpr double tol      = 1.0e-10 ;

        bool converged = false ;
        bool touched_bound = false ;

        // Step-cap backtracking on bound contact.  Measured (Aug 2026): every
        // muon-sector failure was a two-cycle against the Ymu axis -- the
        // iterate is clamped onto a bound, its next step is capped at 0.05,
        // and it lands exactly one cap away (exits at ymu_hi-0.05 = 0.15 or
        // ymu_lo+0.05 = 0.0505), forever.  Halving the cap every time the
        // clamp actually bites collapses the cycle onto the bound instead of
        // letting it orbit.  Cells that never touch a bound are untouched by
        // this, so their convergence decision is bit-for-bit as before.
        double cap_scale = 1.0 ;
        constexpr double cap_scale_min = 1.0e-12 ;
        // Convergence needs a small RESIDUAL too, but only on the bound path:
        // shrinking the cap shrinks the step test's own measure, so without
        // this a backtracked cell would declare victory at f1/Ylmu ~ 31.
        constexpr double res_tol = 1.0e-6 ;
        double vmax = 0.0, rmax = 0.0 ;
        for (int it = 0; it < max_iter && !converged; ++it) {
            // FD Jacobian J[r][c] = d f_{ridx[r]} / d v_{uidx[c]}
            double J[3][3] = {} ;
            for (int c = 0; c < n_eq; ++c) {
                double vp[3] = { v[0], v[1], v[2] } ;
                const double h =
                    1.0e-6 * Kokkos::fmax(Kokkos::fabs(v[uidx[c]]), 1.0e-3) ;
                vp[uidx[c]] += h ;
                double fp[3] ;
                if (!betaeq_residuals(rho_code, xyz, tauf,
                                      vp[0], vp[1], vp[2], Yle, Ylmu, u, fp, mode))
                    return fail(BETAEQ_RESIDUAL_NONFINITE) ;
                for (int r = 0; r < n_eq; ++r)
                    J[r][c] = (fp[ridx[r]] - fv[ridx[r]]) / h ;
            }

            // Solve J dx = -f (Gaussian elimination with partial pivoting).
            double A[3][4] ;
            for (int r = 0; r < n_eq; ++r) {
                for (int c = 0; c < n_eq; ++c) A[r][c] = J[r][c] ;
                A[r][n_eq] = -fv[ridx[r]] ;
            }
            for (int c = 0; c < n_eq; ++c) {
                int piv = c ;
                for (int r = c+1; r < n_eq; ++r)
                    if (Kokkos::fabs(A[r][c]) > Kokkos::fabs(A[piv][c])) piv = r ;
                if (Kokkos::fabs(A[piv][c]) < 1.0e-300) return fail(BETAEQ_JACOBIAN_SINGULAR) ;
                if (piv != c)
                    for (int cc = 0; cc <= n_eq; ++cc) {
                        const double tmp = A[c][cc] ;
                        A[c][cc] = A[piv][cc] ; A[piv][cc] = tmp ;
                    }
                for (int r = c+1; r < n_eq; ++r) {
                    const double m = A[r][c]/A[c][c] ;
                    for (int cc = c; cc <= n_eq; ++cc) A[r][cc] -= m*A[c][cc] ;
                }
            }
            double dx[3] = {} ;
            for (int r = n_eq-1; r >= 0; --r) {
                double sum = A[r][n_eq] ;
                for (int c = r+1; c < n_eq; ++c) sum -= A[r][c]*dx[c] ;
                dx[r] = sum / A[r][r] ;
            }

            // Damped, bounded update.
            double scale = 1.0 ;
            for (int c = 0; c < n_eq; ++c) {
                const bool is_T = (uidx[c] == 2) ;
                const double cap = cap_scale * ( is_T
                    ? 0.5*Kokkos::fmax(v[2], 1.0)   // |dT| <= max(T/2, 0.5)
                    : 0.05 ) ;                      // |dY| <= 0.05 per step
                if (Kokkos::fabs(dx[c]) > cap)
                    scale = Kokkos::fmin(scale, cap/Kokkos::fabs(dx[c])) ;
            }
            vmax = 0.0 ;
            for (int c = 0; c < n_eq; ++c) {
                v[uidx[c]] += scale * dx[c] ;
                vmax = Kokkos::fmax(vmax,
                        Kokkos::fabs(scale*dx[c])
                      / Kokkos::fmax(Kokkos::fabs(v[uidx[c]]), 1.0e-3)) ;
            }
            // Sticky, because the failure mode here is a 2-CYCLE against a
            // bound, not a cell that comes to rest on one: the iterate is
            // clamped to the bound, the next step is capped at |dY| <= 0.05,
            // and it lands exactly one cap away.  Sampling only the final
            // iterate sees whichever phase iteration 50 happened to be in and
            // undercounts badly.
            double const v0c = Kokkos::fmax(ye_lo,  Kokkos::fmin(ye_hi,  v[0])) ;
            double const v1c = Kokkos::fmax(ymu_lo, Kokkos::fmin(ymu_hi, v[1])) ;
            double const v2c = Kokkos::fmax(T_lo,   Kokkos::fmin(T_hi,   v[2])) ;
            bool const hit_bound = (v0c != v[0]) || (v1c != v[1]) || (v2c != v[2]) ;
            touched_bound = touched_bound || hit_bound ;
            if (hit_bound)
                cap_scale = Kokkos::fmax(0.5*cap_scale, cap_scale_min) ;
            v[0] = v0c ; v[1] = v1c ; v[2] = v2c ;

            if (!betaeq_residuals(rho_code, xyz, tauf,
                                  v[0], v[1], v[2], Yle, Ylmu, u, fv, mode))
                return fail(BETAEQ_RESIDUAL_NONFINITE) ;

            // Scaled residual norm over the ACTIVE rows.  Row meanings differ
            // by build: 5sp is (e-lepton, mu-lepton, energy), 3sp is
            // (e-lepton, energy) -- see betaeq_residuals.
            rmax = 0.0 ;
            for (int r = 0; r < n_eq; ++r) {
                #if GRACE_M1_NU_SPECIES >= 5
                double const sc = (ridx[r] == 0)
                        ? Kokkos::fmax(Kokkos::fabs(Yle),  1.0e-3)
                    : (ridx[r] == 1)
                        ? Kokkos::fmax(Kokkos::fabs(Ylmu), 1.0e-3)
                        : Kokkos::fmax(Kokkos::fabs(u),    1.0e-30) ;
                #else
                double const sc = (ridx[r] == 0)
                        ? Kokkos::fmax(Kokkos::fabs(Yle),  1.0e-3)
                        : Kokkos::fmax(Kokkos::fabs(u),    1.0e-30) ;
                #endif
                rmax = Kokkos::fmax(rmax, Kokkos::fabs(fv[ridx[r]]) / sc) ;
            }

            converged = (vmax < tol) && (!touched_bound || rmax < res_tol) ;
        }
        if (!converged) {
            // Did the iteration ever run into a variable bound?  Measured
            // (Aug 2026): essentially every muon-sector failure is an
            // amplitude-0.05 two-cycle against ymu_lo or ymu_hi -- Ymu exits
            // at exactly ymu_lo+0.05 or ymu_hi-0.05 -- so this separates
            // "the equilibrium is outside the representable Ymu range" from a
            // genuinely wandering solve.  vmax is measured BEFORE the clamp,
            // which is why such a cell never reports convergence.
            if (touched_bound) berr.set(BETAEQ_AT_BOUND) ;
            // Step settled but residual did not: the cap backtracking worked
            // and the root is still not reachable inside the variable bounds.
            if (vmax < tol && rmax >= res_tol) berr.set(BETAEQ_RESIDUAL_LARGE) ;
            return fail(BETAEQ_NOT_CONVERGED) ;
        }

        Ye_eq  = v[0] ;
        Ymu_eq = v[1] ;
        T_eq   = v[2] ;
        return true ;
        #endif /* GRACE_M1_NU_SPECIES >= 3 */
    }

    #if defined(GRACE_ENABLE_MUONS) && GRACE_M1_NU_SPECIES >= 5
    //! Muon-lepton residual f1 of the joint solve at (Ye_old, Ymu = table floor, T_old),
    //! with the same lepton target as m1_get_beta_equilibrium.  False on EOS failure.
    GRACE_HOST_DEVICE
    bool betaeq_muon_residual_at_floor(
        fugacity_state const& F,
        VEC(const int i, const int j, const int k), int64_t q,
        const double* xyz, double T_old, double Ye_old, double Ymu_old,
        double& f1 ) const
    {
        metric_array_t metric ;
        FILL_METRIC_ARRAY(metric, state, q, VEC(i,j,k)) ;
        const double oosg = 1.0 / metric.sqrtg() ;
        const double D    = state(VEC(i,j,k),DENS_,q) * oosg ;
        if (!(D > 0.0)) return false ;
        const double Ylmu = Ymu_old + ( state(VEC(i,j,k), m1_nrad_idx<2>(), q)
                                      - state(VEC(i,j,k), m1_nrad_idx<3>(), q) ) * oosg / D ;
        tau_policy_fixed tauf ;
        tauf.tau = F.tau_n ;
        double f[3] ;
        if (!betaeq_residuals(F.rho_code, xyz, tauf, Ye_old, eos.get_c2p_ymu_min(), T_old,
                              /*Yle=*/0.0, Ylmu, /*u=*/0.0, f, beq_mode_t::FULL))
            return false ;
        f1 = f[1] ;
        return ::isfinite(f1) ;
    }
    #endif

    // This is only beta eq for ye
    GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE bool find_ye_betaeq(double rho, double T, double& Ye0, double& Ymu0,
                                                              betaeq_err_t& berr) const {
        // Device-friendly bisection.  On ANY failure Ye0 is left untouched --
        // it used to fall through to `Ye0 = mid` even after breaking on a
        // non-finite residual, i.e. a diverged bisection silently returned its
        // current midpoint as if it were the root.
        double a = 1.0e-6, b = 0.60;
        bool ok_a = true, ok_b = true ;
        double fa = beta_eq_residual(rho, T, a, Ymu0, ok_a) ;
        double fb = beta_eq_residual(rho, T, b, Ymu0, ok_b) ;
        if ( !ok_a || !ok_b ) { berr.set(BETAEQ_EOS_ERROR) ; return false ; }
        if (!::isfinite(fa) || !::isfinite(fb) || fa * fb > 0.0) {
            berr.set(BETAEQ_NO_BRACKET) ; return false ;
        }

        double left = a, right = b, fleft = fa, mid = Ye0;
        for (int it = 0; it < 40; ++it) {
            mid = 0.5 * (left + right);
            bool ok_m = true ;
            const double fm = beta_eq_residual(rho, T, mid, Ymu0, ok_m);
            if ( !ok_m ) { berr.set(BETAEQ_EOS_ERROR) ; return false ; }
            if (!::isfinite(fm)) { berr.set(BETAEQ_BISECT_DIVERGED) ; return false ; }
            if (fm == 0.0) break;
            if (fleft * fm <= 0.0) right = mid; else { left = mid; fleft = fm; }
            if ((right - left) < 1.0e-8) break;
        }
        Ye0 = mid;
        return true;
    }

    #ifdef GRACE_M1_PAIR_KERNELS
    // Read physical, individual-species moments for current-state transport
    // damping. This is separate from the ordinary-only collision coefficients.
    template<int sp>
    GRACE_HOST_DEVICE void pair_fluid_moments(VEC(const int i,const int j,const int k),
        int64_t q,double multiplicity,double& n,double& J) const {
        metric_array_t metric; FILL_METRIC_ARRAY(metric,state,q,VEC(i,j,k));
        m1_prims_array_t p; FILL_M1_PRIMS_ARRAY(p,state,aux,q,sp,VEC(i,j,k));
        for(int v: {ERADL,FXL,FYL,FZL,NRADL}) p[v]/=metric.sqrtg();
        m1_closure_t cl{p,metric}; cl.update_closure(0);
        n=p[NRADL]/cl.Gamma/pairs::number_unit/multiplicity;
        J=cl.J/pairs::energy_unit/multiplicity;
    }

    pairs::failure_buffer pair_failures;

    GRACE_HOST_DEVICE void save_pair_transport_failure(pairs::material const& m,
        double mumu, pairs::diagnostic const& diag, int active, double scale,
        int sa, int sb, int multiplicity,
        VEC(const int i,const int j,const int k),int64_t q) const {
        auto r=pairs::make_failure_record(m,diag,q,VEC(i,j,k));
        r.mu_mu=mumu; r.active=active; r.scale=scale; r.order=pair_order;
        r.species_a=sa; r.species_b=sb; r.multiplicity=multiplicity;
        pair_failures.save(r);
    }

    GRACE_HOST_DEVICE void prepare_pair_transport(pairs::material const& m,double mumu,
        int active,VEC(const int i,const int j,const int k),int64_t q) const {
        GRACE_SOURCE_PROFILE(transport);
        #if GRACE_M1_NU_SPECIES >= 3
        if(active==0 && !muon_decay) return;
        #if GRACE_M1_NU_SPECIES >= 5
        double n[4]={},J[4]={},opacity[4];
        pair_fluid_moments<2>(VEC(i,j,k),q,1,n[2],J[2]);
        pair_fluid_moments<3>(VEC(i,j,k),q,1,n[3],J[3]);
        if(muon_decay || harry_table.n_groups) {
            pair_fluid_moments<0>(VEC(i,j,k),q,1,n[0],J[0]);
            pair_fluid_moments<1>(VEC(i,j,k),q,1,n[1],J[1]);
        }
        double scale=muon_decay?Kokkos::fmax(m.T,pairs::muon_mass/3):m.T;
        for(int s=0;s<4;++s) if(n[s]>0)
            scale=Kokkos::fmax(scale,Kokkos::sqrt(m.T*J[s]/n[s]/3));
        // the tau aggregate shares this build (symmetrized below), so its scale enters too
        double n4=0,J4=0;
        if(active!=0) {
            pair_fluid_moments<4>(VEC(i,j,k),q,2,n4,J4);
            if(n4>0) scale=Kokkos::fmax(scale,Kokkos::sqrt(m.T*J4/n4/3));
        }
        pairs::kernel thermal; pairs::decay_kernel decay;
        pairs::diagnostic diag;
        bool ok=(harry_table.n_groups?pairs::init_harry_thermal(thermal,harry_table,harry_guo,m,{pair_annihilation,bremsstrahlung,plasmon_decay},2):pairs::init_thermal_kernel(thermal,m,{pair_annihilation,bremsstrahlung,plasmon_decay},pair_order,scale,false,&diag,&pair_grid_rule,thermal_cache));
        if(ok && muon_decay && !(harry_table.n_groups && !harry_spectral_decay?pairs::init_harry_decay_kernel(decay,harry_table,m.T,m.mu_e,mumu,0.5):pairs::init_decay_kernel(decay,thermal.g,m.T,m.mu_e,mumu,decay_order,decay_cache,grey_decay))) {
            diag.code=pairs::failure_code::decay_kernel;
            ok=false;
        }
        pairs::kernel electron; pairs::kernel const* ep=nullptr;
        if(ok && harry_table.n_groups && active!=0) {
            ok=pairs::init_harry_thermal(electron,harry_table,harry_guo,m,{pair_annihilation,bremsstrahlung,plasmon_decay},0);
            ep=&electron;
        }
        if(ok) ok=pairs::leptonic_transport_opacities(thermal,muon_decay?&decay:nullptr,
                                                     active!=0,n,J,opacity,&diag,ep);
        if(!ok) {
            if(diag.code==pairs::failure_code::none) diag.code=pairs::failure_code::kernel_input;
            int const sa=diag.species>=0?diag.species:2;
            int const sb=muon_decay?(sa==0?3:sa==1?2:sa==2?1:0):(sa==2?3:2);
            save_pair_transport_failure(m,mumu,diag,active,scale,sa,sb,1,VEC(i,j,k),q);
            return;
        }
        for(int s=0;s<4;++s) aux(VEC(i,j,k),PAIR_KAPPA1_+s,q)=opacity[s];
        #endif
        // The aggregate uses its symmetric kernel and per-physical-species
        // moments, exactly as in compute_pair_implicit_update.
        if(active!=0) {
            double f[pairs::max_order];
            pairs::diagnostic aggregate_diag;
            #if GRACE_M1_NU_SPECIES >= 5
            constexpr int sp=4,multiplicity=2;
            double const n=n4,J=J4,kscale=scale;
            if(harry_table.n_groups && !pairs::init_harry_thermal(thermal,harry_table,harry_guo,m,{pair_annihilation,bremsstrahlung,plasmon_decay},4,true)) Kokkos::abort("Invalid Harry tau pair kernel");
            thermal.symmetrize();                    // one build per cell: the pair's grid, symmetrized
            pairs::kernel const& kpair=thermal;
            if(!pairs::reconstruct(kpair.g,n,J,f,&aggregate_diag)) {
            #else
            constexpr int sp=2,multiplicity=4;
            double n,J; pair_fluid_moments<sp>(VEC(i,j,k),q,multiplicity,n,J);
            double const kscale=n>0?Kokkos::fmax(m.T,Kokkos::sqrt(m.T*J/n/3)):m.T;
            pairs::kernel kpair;
            if(!pairs::init_thermal_kernel(kpair,m,{pair_annihilation,bremsstrahlung,plasmon_decay},pair_order,kscale,true,&aggregate_diag,&pair_grid_rule,thermal_cache)
               || !pairs::reconstruct(kpair.g,n,J,f,&aggregate_diag)) {
            #endif
                aggregate_diag.species=sp;
                save_pair_transport_failure(m,mumu,aggregate_diag,active,kscale,sp,sp,multiplicity,VEC(i,j,k),q);
                return;
            }
            auto const src=pairs::evaluate(kpair,f,f);
            aux(VEC(i,j,k),PAIR_KAPPA1_+sp,q)=J>0?src.loss[0]/J/pairs::time_unit:0;
        }
        #endif
    }

    // New pair rates bypass charged-muon gates and ordinary-rate corrections.
    GRACE_HOST_DEVICE void prepare_pairs(fugacity_state const& F, nu_rates_all_out& all,
        VEC(const int i, const int j, const int k), int64_t q) const {
        #if GRACE_M1_NU_SPECIES >= 3
        for(int a=PAIR_MUE_; a<=PAIR_RES_; ++a) aux(VEC(i,j,k),a,q)=0;
        if(pair_treatment==pair_treatment_t::standard) return;
        pairs::material const m{F.temp_mev,F.mu_e,F.nb,F.Xn,F.Xp};   // T, n_b are TEMP_/RHO_ in aux
        aux(VEC(i,j,k),PAIR_MUE_,q)=m.mu_e;
        aux(VEC(i,j,k),PAIR_YN_,q)=m.yn;
        aux(VEC(i,j,k),PAIR_YP_,q)=m.yp;
        double const reaction_mu=F.dilute_cc_target ? F.mu_mu_reaction : F.mu_mu;
        aux(VEC(i,j,k),PAIR_MUMU_,q)=reaction_mu;
        int const active=int(pair_annihilation)+2*int(bremsstrahlung)+4*int(plasmon_decay);
        if(pair_treatment==pair_treatment_t::evolved) {
            #if GRACE_M1_NU_SPECIES == 5
            if(harry_table.n_groups) {
                aux(VEC(i,j,k),HARRY_ETA_E_,q)=harry_cc_eta(F,0);
                aux(VEC(i,j,k),HARRY_ETA_MU_,q)=harry_cc_eta(F,2);
                aux(VEC(i,j,k),HARRY_RHO_,q)=F.rho_code*F.harry_density_factor;
            }
            #endif
            aux(VEC(i,j,k),PAIR_ACTIVE_,q)=active|(muon_decay?8:0);
            if(compute_pair_transport) prepare_pair_transport(m,reaction_mu,active,VEC(i,j,k),q);
            return;
        }
        if(active==0 && !muon_decay) return;
        double const mu=reaction_mu+F.mu_p-F.mu_n-nu_constants::Qnp;
        pairs::kernel kernel;
        double scale=Kokkos::fmax(m.T,Kokkos::fabs(mu)/5);
        if(muon_decay) scale=Kokkos::fmax(scale,Kokkos::fmax(pairs::muon_mass/3,
            Kokkos::fabs(F.eta_nu[NUE])*m.T/5));
        if(!pairs::init_thermal_kernel(kernel,m,{pair_annihilation,bremsstrahlung,plasmon_decay},pair_order,scale,false,nullptr,&pair_grid_rule,thermal_cache))
            Kokkos::abort("Invalid equilibrium pair kernel");
        auto const add=[&](int s, double multiplicity, double eta) {
            // Unclamped eta: cold dilute cells with a muon rest mass in mu_mu reach |eta| ~ 800, where one
            // orientation's FD weights underflow; lte_pair_rates keeps its opacity finite.
            pairs::lte_rates lte;
            if(!pairs::lte_pair_rates(kernel.g,m.T,eta,-eta,
                   [&](double const* f,double const* fb){ return pairs::evaluate(kernel,f,fb); },lte)) {
                pairs::diagnostic diag; diag.code=pairs::failure_code::lte_rates; diag.species=s;
                save_pair_transport_failure(m,F.mu_mu,diag,active,scale,s,s==NUX?s:s+1,int(multiplicity),
                                            VEC(i,j,k),q);
                return;
            }
            for(int a=0;a<2;++a) {
                // The aggregate receives both orientations, each with half
                // its statistical weight. Muonic species stay separate.
                int const dst=s==NUX?NUX:s+a;
                double const g=s==NUX?multiplicity/2:1;
                all.out[dst].eta_E+=g*lte.emission[a]*pairs::energy_unit/pairs::time_unit;
                all.out[dst].eta_N+=g*lte.emission_n[a]*pairs::number_unit/pairs::time_unit;
                double const weight=s==NUX?0.5:1;
                all.out[dst].kappa_a+=weight*lte.kappa_E[a]/pairs::time_unit;
                all.out[dst].kappa_n+=weight*lte.kappa_N[a]/pairs::time_unit;
            }
        };
        #if GRACE_M1_NU_SPECIES >= 5
        add(NUMU,1,mu/m.T);
        add(NUX,2,0);
        if(muon_decay) {
            pairs::decay_kernel decay;
            if(!pairs::init_decay_kernel(decay,kernel.g,m.T,m.mu_e,reaction_mu,decay_order,decay_cache,grey_decay))
                Kokkos::abort("Invalid equilibrium muon decay kernel");
            // Each oriented decay connects a different flavour; NEVER use
            // opposite chemical potentials for these two partners.
            auto const add_decay=[&](auto sp0,auto sp1,int charge) {
                constexpr int a=decltype(sp0)::value,b=decltype(sp1)::value;
                pairs::decay_lte_rates rates;
                if(!pairs::equilibrium_decay_rates(decay,charge,F.eta_nu[a],F.eta_nu[b],rates)) {
                    pairs::diagnostic diag; diag.code=pairs::failure_code::lte_rates; diag.species=a;
                    save_pair_transport_failure(m,F.mu_mu,diag,active,scale,a,b,1,VEC(i,j,k),q);
                    return;
                }
                double source[2];
                auto const put=[&](auto sp,int s) {
                    constexpr int dst=decltype(sp)::value;
                    all.out[dst].eta_E+=rates.eta_E[s]*pairs::energy_unit/pairs::time_unit;
                    all.out[dst].eta_N+=rates.eta_N[s]*pairs::number_unit/pairs::time_unit;
                    all.out[dst].kappa_a+=rates.kappa_E[s]/pairs::time_unit;
                    all.out[dst].kappa_n+=rates.kappa_N[s]/pairs::time_unit;
                    metric_array_t metric; FILL_METRIC_ARRAY(metric,state,q,VEC(i,j,k));
                    m1_prims_array_t p; FILL_M1_PRIMS_ARRAY(p,state,aux,q,dst,VEC(i,j,k));
                    for(int v: {ERADL,FXL,FYL,FZL,NRADL}) p[v]/=metric.sqrtg();
                    m1_closure_t cl{p,metric}; cl.update_closure(0);
                    double const now=p[NRADL]/cl.Gamma/pairs::number_unit;
                    source[s]=(rates.eta_N[s]-rates.kappa_N[s]*now)*pairs::number_unit/pairs::time_unit;
                };
                put(sp0,0); put(sp1,1);
                // Baryon-mass-weighted d(nb*(Ye+Ymu))/dproper_time, code units,
                // from decay only at the pre-update radiation state.
                aux(VEC(i,j,k),PAIR_DECAY_QDEF_,q)+=(charge==0?1:-1)*(source[1]-source[0]);
            };
            add_decay(std::integral_constant<int,NUMU>{},std::integral_constant<int,NUEBAR>{},0);
            add_decay(std::integral_constant<int,NUMUBAR>{},std::integral_constant<int,NUE>{},1);
        }
        #else
        add(NUX,4,0);
        #endif
        #endif
    }
    #endif  // GRACE_M1_PAIR_KERNELS

    // Transparent low-density cell: floor every EAS output without touching the EOS.
    GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE
    void floor_eas(VEC(const int i, const int j, const int k), int64_t q) const {
        floor_neutrino_eas(aux, VEC(i,j,k), q) ;
    }

    //! Closure-target diagnostic (T [MeV], Ye, Ymu); -1 = the closure did not apply.
    GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE
    void write_betaeq_target(VEC(const int i, const int j, const int k), int64_t q,
                             double T_eq, double Ye_eq, double Ymu_eq) const {
        #ifdef GRACE_M1_DIAGNOSTICS
        aux(i,j,k,BETAEQ_T_EQ_,q)  = T_eq ;
        aux(i,j,k,BETAEQ_YE_EQ_,q) = Ye_eq ;
        #if GRACE_M1_NU_SPECIES >= 5
        aux(i,j,k,BETAEQ_YMU_EQ_,q) = Ymu_eq ;
        #endif
        #endif
        (void)T_eq ; (void)Ye_eq ; (void)Ymu_eq ;
    }

    // Physics output: per-species fugacity eta_nu = mu_nu / T as the rates used it
    // (tau-interpolated electron flavours, clamped muon flavours; the kernel modes of
    // GRACE_M1_PAIR_KERNELS builds override both in launch()) and the chemical potentials.
    GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE
    void write_fugacity(VEC(const int i, const int j, const int k), int64_t q,
                        fugacity_state const& F) const {
        #ifdef GRACE_M1_PHYSICS_OUTPUT
        aux(i,j,k,ETANU1_,q) = F.eta_nu[NUE];
        #if (GRACE_M1_NU_SPECIES >= 5)
        aux(i,j,k,ETANU2_,q) = F.eta_nu[NUEBAR];
        aux(i,j,k,ETANU3_,q) = F.eta_nu[NUMU];
        aux(i,j,k,ETANU4_,q) = F.eta_nu[NUMUBAR];
        #elif (GRACE_M1_NU_SPECIES >= 3)
        aux(i,j,k,ETANU2_,q) = F.eta_nu[NUEBAR];
        #endif
        // Matter chemical potentials [MeV] that built eta_nu, straight from the
        // EOS read in make_fugacity_state.  mu_nue = mu_e+mu_p-mu_n-Qnp, so a
        // collapsed mu_n-mu_p shows up directly as mu_n ~ mu_p here.
        aux(i,j,k,MUE_,q)  = F.mu_e;
        #ifdef GRACE_ENABLE_MUONS
        aux(i,j,k,MUMU_,q) = F.mu_mu;
        #endif
        aux(i,j,k,MUP_,q)  = F.mu_p;
        aux(i,j,k,MUN_,q)  = F.mu_n;
        #else
        (void)F ;
        #endif
    }

    // Debugging diagnostics from the same finished fugacity_state: stores and two
    // subtractions, nothing else.  betaeq_tscale is the one value taken from the rates.
    GRACE_HOST_DEVICE GRACE_ALWAYS_INLINE
    void write_diagnostics(VEC(const int i, const int j, const int k), int64_t q,
                           fugacity_state const& F, double betaeq_tscale) const {
        #ifdef GRACE_M1_DIAGNOSTICS
        // nux fugacity, identically 0 in the standard rates (mu_nux = 0).
        #if (GRACE_M1_NU_SPECIES >= 5)
        aux(i,j,k,ETANU5_,q) = F.eta_nu[NUX];
        #elif (GRACE_M1_NU_SPECIES >= 3)
        aux(i,j,k,ETANU3_,q) = F.eta_nu[NUX];
        #endif
        // Raw beta-equilibrium offsets [MeV] (FIL's mu_delta_*).  Identically
        // -mu_nue and -mu_numu in GRACE's Qnp convention, but built from the
        // potentials directly so they carry neither the tau suppression nor the
        // muonic clamp that eta_nu above does.  Zero at beta equilibrium.
        aux(i,j,k,MUDELTA_NPE_,q)  = F.mu_n - F.mu_p - F.mu_e  + nu_constants::Qnp;
        #ifdef GRACE_ENABLE_MUONS
        aux(i,j,k,MUDELTA_NPMU_,q) = F.mu_n - F.mu_p - F.mu_mu + nu_constants::Qnp;
        #endif
        // Nuclear composition -- interpolated by the same EOS call that produced
        // mu_e/mu_p/mu_n above and otherwise thrown away.
        aux(i,j,k,XN_,q)   = F.Xn;
        aux(i,j,k,XP_,q)   = F.Xp;
        aux(i,j,k,XA_,q)   = F.Xa;
        aux(i,j,k,XH_,q)   = F.Xh;
        aux(i,j,k,ABAR_,q) = F.Abar;
        aux(i,j,k,ZBAR_,q) = F.Zbar;
        // tau_beta_min/dt from the "timescale" betaeq policy (< 1 => the cell
        // equilibrates within the step); large sentinel under other policies.
        aux(i,j,k,BETAEQ_TSCALE_,q) = betaeq_tscale;
        #else
        (void)F ; (void)betaeq_tscale ;
        #endif
    }


    // Main Kernel
    void KOKKOS_INLINE_FUNCTION operator()(VEC(const int i, const int j, const int k), int64_t q, double* xyz) const {
       const double rho = aux(VEC(i,j,k),RHO_,q);
       // Transparent atmosphere: floor the rates and skip the EOS / fugacity /
       // rate evaluation entirely.  Most of the grid lives here.
       if (rho < eas_rho_min) { floor_eas(VEC(i,j,k), q); return; }
       double T         = aux(VEC(i,j,k),TEMP_,q);
       double Ye        = aux(VEC(i,j,k),YE_,q);
       double Ymu       = 0.0;
       #ifdef GRACE_ENABLE_MUONS
        Ymu = aux(VEC(i,j,k),YMU_,q);
        #endif
        // Per-cell beta-equilibrium failure flags, sticky-OR'd into
        // aux(BETAEQ_ERR_) at the end of the kernel.  Always on (not gated by
        // GRACE_M1_DIAGNOSTICS): that flag is off in production, which is
        // exactly where a silently non-converging solver must not hide.
        betaeq_err_t berr{} ;
        write_betaeq_target(VEC(i,j,k), q, -1.0, -1.0, -1.0) ;

        if (betaeq_mode == betaeq_mode_t::chemical) find_ye_betaeq(rho, T, Ye, Ymu, berr);

        // Fluid-frame mean neutrino energy per species [MeV], used to drive the
        // T_nu spectral correction off the actual radiation field (FIL parity).
        // Harry tables integrate against the reconstructed radiation spectrum
        // directly, even when the historical temperature correction is off.
        double eps_rad[NUMSPECIES] = {0.0} ;
        if (apply_temp_correction || harry_table.n_groups>0) {
            metric_array_t metric ;
            FILL_METRIC_ARRAY(metric, state, q, VEC(i,j,k)) ;
            const double r = Kokkos::sqrt(SQR(xyz[0]) + SQR(xyz[1]) + SQR(xyz[2])) ;
            #if GRACE_M1_NU_SPECIES >= 1
            eps_rad[0] = fluid_frame_eps_mev<0>(VEC(i,j,k), q, metric, r) ;
            #endif
            // Species index 1 exists only from 3 species on: at 1 species
            // m1_erad_idx<1>() is N_HRSC_CC, i.e. the first metric slot.
            #if GRACE_M1_NU_SPECIES >= 5
            eps_rad[1] = fluid_frame_eps_mev<1>(VEC(i,j,k), q, metric, r) ;
            eps_rad[2] = fluid_frame_eps_mev<2>(VEC(i,j,k), q, metric, r) ;
            eps_rad[3] = fluid_frame_eps_mev<3>(VEC(i,j,k), q, metric, r) ;
            eps_rad[4] = fluid_frame_eps_mev<4>(VEC(i,j,k), q, metric, r) ;
            #elif GRACE_M1_NU_SPECIES >= 3
            eps_rad[1] = fluid_frame_eps_mev<1>(VEC(i,j,k), q, metric, r) ;
            // 3-species: evolved index 2 is NUX -> rates slot NUX (4).
            eps_rad[NUX] = fluid_frame_eps_mev<2>(VEC(i,j,k), q, metric, r) ;
            #endif
        }

        // The rate source (weakhub table vs analytic) and the tau policy are
        // orthogonal choices; dispatch the tau policy once and let the
        // launcher pick the source.  The fugacity state is built here, so
        // the optical depths F.tau_n are available to the caller (e.g. for
        // tau-dependent beta equilibrium) before the rates are evaluated.
        fugacity_state F;
        auto const launch = [&](auto const& tau_policy) {
            F = make_fugacity_state(
                eos, rho, T, Ye, Ymu, mass_scale, xyz, tau_policy);
            // standard is always true without the pair kernels: plain flags, gate on.
            bool const standard=pair_treatment==pair_treatment_t::standard;
            #ifdef GRACE_M1_PAIR_KERNELS
            if(!standard && !vacuum_muon_decay) {
                // Both pair and charged-current fixed points must agree.
                // The optional vacuum sink retains the standard +/-5 clamp.
                F.eta_nu[NUMU]=(F.mu_mu+F.mu_p-F.mu_n-nu_constants::Qnp)/F.temp_mev;
                F.eta_nu[NUMUBAR]=-F.eta_nu[NUMU];
                if(muon_decay) {
                    F.eta_nu[NUE]=(F.mu_e+F.mu_p-F.mu_n-nu_constants::Qnp)/F.temp_mev;
                    F.eta_nu[NUEBAR]=-F.eta_nu[NUE];
                }
            }
            #endif
            if constexpr(std::is_same_v<eos_t,leptonic_eos_4d_t>) {
                if(dilute_cc_target) {
                    // Spectral decay: raw eta.  Standard rates (also under the vacuum sink): clamped eta.
                    // Kernel pairs without decay keep their own eta.
                    set_dilute_muon_target(F, eos.raw_mumu__temp_rho_ye_ymu(T,rho,Ye,Ymu),
                                           muon_decay || standard || vacuum_muon_decay, muon_decay);
                }
            }
            bool const apply_muon_gate=standard || !muon_decay;
            // Vacuum emission stays in ordinary EAS even with spectral thermal pairs.
            // The spectral decay, if selected, belongs to the connected source solve.
            bool const muon_decay_sink=vacuum_muon_decay;
            if(harry_table.n_groups) return compute_all_species_harry(harry_table,F,eps_rad);
            // Retain the actual stage correction, including the floor switch
            // and any local beta-equilibrium adjustment of the rate state.
            if(apply_temp_correction) {
                for(int a=0;a<3;++a) {
                    int const s=a==2?NUX:a;
                    double const fd=fermi::FDR<2,3>::get(F.eta_nu[s]);
                    double const ratio=fd*eps_rad[s]/safe_pos(F.temp_mev);
                    aux(VEC(i,j,k),GREY_SCALE_E_+a,q)=nu_constants::mp_MeV*fd/safe_pos(F.temp_mev);
                    aux(VEC(i,j,k),GREY_FACTOR_E_+a,q)=ratio>1 && Kokkos::isfinite(ratio*ratio)?ratio*ratio:1.;
                }
            }
            return (use_weakhub && weakhub.valid)
                ? compute_all_species_weakhub(weakhub, F, standard && plasmon_decay, standard && bremsstrahlung, standard && pair_annihilation, xyz, tau_policy, apply_temp_correction, eps_rad, temp_correction_emission, apply_muon_gate, muon_decay_sink, dt)
                : compute_all_species(F, beta_decay, standard && plasmon_decay, standard && bremsstrahlung, standard && pair_annihilation, xyz, tau_policy, apply_temp_correction, eps_rad, temp_correction_emission, apply_muon_gate, muon_decay_sink, dt);
        };

        auto const evaluate_rates = [&]() {
            switch (tau_kind) {
            case tau_policy_kind_t::local_spherical:
                return launch(spherical_tau);
            case tau_policy_kind_t::analytic_density:
                return launch(tau_policy_analytic_density{});
            case tau_policy_kind_t::local_kappa:
                // Lagged-kappa per-species path estimate; see
                // make_lagged_kappa_tau in eas_optical_depth.hh.
                return launch(make_lagged_kappa_tau(
                    aux, VEC(i,j,k), q, spherical_tau.r_outer_code, xyz));
            case tau_policy_kind_t::eikonal:
                #ifdef GRACE_M1_OPTICAL_DEPTH
                // Read the OPTD_* fields relaxed by update_m1_optical_depth
                // (run in compute_auxiliary_quantities before this EAS pass).
                return launch(make_eikonal_tau(state, VEC(i,j,k), q));
                #else
                break;  // unreachable: parser rejects 'eikonal' without the flag
                #endif
            case tau_policy_kind_t::none:
                break;
            }
            return launch(tau_policy_none{});
        };

        nu_rates_all_out all = evaluate_rates();
        #ifdef GRACE_M1_PAIR_KERNELS
        prepare_pairs(F,all,VEC(i,j,k),q);
        #endif

        #ifdef GRACE_M1_DIAGNOSTICS
        // Carrier for the beta_eq_tscale diagnostic.  Large sentinel = "never
        // equilibrates", which is the honest answer under every policy that
        // does not compute a timescale at all.
        double betaeq_tscale_diag = 1.0e30 ;
        #endif
        // ------------------------------------------------------------------
        // Timescale-gated beta equilibration (betaeq_policy = "timescale").
        //
        // tau_beta = 1 / sqrt(kappa_a (kappa_a + kappa_s)) is the local
        // equilibration timescale per species (kappa in code units is an
        // inverse length = inverse time with c = 1).  If the fastest
        // species equilibrates within the step (tau_beta_min < dt), relax
        // (T, Ye) toward the radiation-matter equilibrium — fully below
        // tau_beta_min/dt = 0.5, linearly interpolated up to 1 — and
        // re-evaluate the rates at the equilibrated state.
        // ------------------------------------------------------------------
        if (betaeq_mode == betaeq_mode_t::timescale && dt > 0.0) {
            // Only lepton-carrying species open the gate (FIL): a trapped nux
            // alone must not trigger a Ye/Ymu equilibration.
            const double tau_beta_min = betaeq_tau_min(all) ;
            const double beta_equil_tscale = tau_beta_min / dt ;
            #ifdef GRACE_M1_DIAGNOSTICS
            betaeq_tscale_diag = beta_equil_tscale ;
            #endif

            // Radiation number floors (undensitized) for the species whose N
            // enters the lepton targets Yle/Ylmu; nux contributes energy only.
            metric_array_t metric ;
            FILL_METRIC_ARRAY(metric, state, q, VEC(i,j,k)) ;
            const double oosqrtg = 1.0 / metric.sqrtg() ;
            bool N_ok =
                state(VEC(i,j,k), m1_nrad_idx<0>(), q)*oosqrtg > 1.0e-16 ;
            #if GRACE_M1_NU_SPECIES >= 3
            N_ok = N_ok
                && state(VEC(i,j,k), m1_nrad_idx<1>(), q)*oosqrtg > 1.0e-16 ;
            #endif
            #if GRACE_M1_NU_SPECIES >= 5
            N_ok = N_ok
                && state(VEC(i,j,k), m1_nrad_idx<2>(), q)*oosqrtg > 1.0e-16
                && state(VEC(i,j,k), m1_nrad_idx<3>(), q)*oosqrtg > 1.0e-16 ;
            #endif

            if (beta_equil_tscale < 1.0 && N_ok) {
                const double T_old = T, Ye_old = Ye, Ymu_old = Ymu ;
                double T_eq = T_old, Ye_eq = Ye_old, Ymu_eq = Ymu_old ;
                auto const solve = [&](bool const electron_only, betaeq_err_t& be,
                                       double& Te, double& Yee, double& Ymue) {
                    if ( !electron_only )
                        return m1_get_beta_equilibrium(
                            F, VEC(i,j,k), q, xyz, T_old, Ye_old, Ymu_old, Te, Yee, Ymue, be,
                            beq_mode_t::FULL) ;
                    // Retry with Ymu held: at the table floor when the muon equilibrium
                    // lies below it (floor variant), otherwise at its current value.
                    double Ymu_hold = Ymu_old ;
                    #if defined(GRACE_ENABLE_MUONS) && GRACE_M1_NU_SPECIES >= 5
                    bool floor_hold = false ;
                    if ( betaeq_ymu_floor ) {
                        double f1 = 0.0 ;
                        bool const f1_ok = betaeq_muon_residual_at_floor(
                            F, VEC(i,j,k), q, xyz, T_old, Ye_old, Ymu_old, f1) ;
                        Ymu_hold = betaeq_held_ymu(true, Ymu_old, eos.get_c2p_ymu_min(), f1_ok, f1) ;
                        floor_hold = f1_ok && f1 > 0.0 ;
                    }
                    #endif
                    bool const ok = m1_get_beta_equilibrium(
                        F, VEC(i,j,k), q, xyz, T_old, Ye_old, Ymu_hold, Te, Yee, Ymue, be,
                        beq_mode_t::PARTIAL_E) ;
                    #if defined(GRACE_ENABLE_MUONS) && GRACE_M1_NU_SPECIES >= 5
                    if ( ok && floor_hold ) be.set(BETAEQ_YMU_FLOOR_HOLD) ;
                    #endif
                    return ok ;
                } ;
                const bool eq_ok = betaeq_solve_with_e_fallback(
                    solve, betaeq_e_fallback, berr, T_eq, Ye_eq, Ymu_eq) ;

                // On solver failure keep the current state (the reference
                // likewise falls through on GSL non-convergence).  The optional
                // electron-only retry holds Ymu, as FIL's eta_numu = 0 gate does.
                if (eq_ok) {
                    write_betaeq_target(VEC(i,j,k), q, T_eq, Ye_eq, Ymu_eq) ;
                    if (beta_equil_tscale < 0.5) {
                        // Fast equilibration: full equilibrium values.
                        T   = T_eq ;
                        Ye  = Ye_eq ;
                        Ymu = Ymu_eq ;
                    } else {
                        // Intermediate regime: linear interpolation,
                        // tscale in [0.5, 1.0] -> fac in [1.0, 0.0].
                        double fac = 2.0 * (1.0 - beta_equil_tscale) ;
                        fac = Kokkos::fmax(0.0, Kokkos::fmin(1.0, fac)) ;
                        T   = fac * T_eq   + (1.0 - fac) * T_old ;
                        Ye  = fac * Ye_eq  + (1.0 - fac) * Ye_old ;
                        Ymu = fac * Ymu_eq + (1.0 - fac) * Ymu_old ;
                    }

                    // Recompute the rates at the equilibrated state.  The
                    // equilibrated (T, Ye, Ymu) stay LOCAL and are deliberately
                    // NOT written back into aux: beta-equilibration here is a
                    // closure on the OPACITIES, not a fluid state update, which
                    // is exactly what FIL does (driver_get_eas.cc keeps them in
                    // stack locals _T/_ye/_ymu, feeds them to Fugacities +
                    // calc_eas, and writes no grid function -- its schedule
                    // block declares only READS of the hydro variables).
                    //
                    // Writing them to aux would be worse than useless: the next
                    // c2p re-derives T/Ye/Ymu from the untouched conserved
                    // state and erases them one substage later, but in the
                    // meantime TEMP_/YE_/YMU_ are RECONSTRUCTION variables, so
                    // the leak perturbs the hydro fluxes -- and it leaves
                    // EPS_/PRESS_/ENTROPY_ disagreeing with TEMP_.
                    //
                    // The genuine fluid<->radiation exchange is add_backreaction
                    // (m1.hh), which updates the conserveds and pairs both
                    // halves of the exchange.
                    all = evaluate_rates() ;
                }
            }
        }

        #if GRACE_M1_NU_SPECIES >= 5
        // ------------------------------------------------------------------
        // Per-flavor TWO-timescale equilibration (betaeq_policy = "gieg").
        // Gieg+ 2026, Table 3: classify the electron and muon lepton sectors
        // independently via tau_e, tau_mu and equilibrate each ONLY where its
        // own (anti)neutrinos are (partially) trapped — a free-streaming
        // flavour is left to the rates.  Replaces the single-timescale joint
        // equilibrium of the "timescale" mode.
        // ------------------------------------------------------------------
        if (betaeq_mode == betaeq_mode_t::gieg && dt > 0.0) {
            // 1. per-flavour equilibration timescale = min(nu, nubar)
            auto tau_of = [&](int s){
                const double ka = all.out[s].kappa_a, ks = all.out[s].kappa_s ;
                return 1.0 / Kokkos::sqrt(ka*(ka + ks) + 1.0e-45) ;
            } ;
            const double tau_e  = Kokkos::fmin(tau_of(NUE),  tau_of(NUEBAR))  ;
            const double tau_mu = Kokkos::fmin(tau_of(NUMU), tau_of(NUMUBAR)) ;
            // 2. regime per flavour: 0 = free (tau>=dt), 1 = partial, 2 = trapped
            auto regime = [&](double tau){ return tau >= dt ? 0 : (tau > 0.5*dt ? 1 : 2) ; } ;
            const int Re = regime(tau_e), Rmu = regime(tau_mu) ;
            // PT interpolation weight: 0 at tau=dt/2 (full eq) -> 1 at tau=dt (no change)
            auto wfac = [&](double tau){ double w = tau/(0.5*dt) - 1.0 ;
                                         return Kokkos::fmin(1.0, Kokkos::fmax(0.0, w)) ; } ;

            // per-flavour radiation-number floors (mirrors the timescale N_ok)
            metric_array_t metric ;
            FILL_METRIC_ARRAY(metric, state, q, VEC(i,j,k)) ;
            const double oosg = 1.0 / metric.sqrtg() ;
            const bool Ne  = (state(VEC(i,j,k), m1_nrad_idx<0>(), q)*oosg > 1.0e-16)
                          && (state(VEC(i,j,k), m1_nrad_idx<1>(), q)*oosg > 1.0e-16) ;
            const bool Nmu = (state(VEC(i,j,k), m1_nrad_idx<2>(), q)*oosg > 1.0e-16)
                          && (state(VEC(i,j,k), m1_nrad_idx<3>(), q)*oosg > 1.0e-16) ;
            const bool Nx  =  state(VEC(i,j,k), m1_nrad_idx<4>(), q)*oosg > 1.0e-16 ;

            const double T0 = T, Ye0 = Ye, Ymu0 = Ymu ;
            double T_eq=T0, Ye_eq=Ye0, Ymu_eq=Ymu0 ;
            const bool eCoupled  = (Re  >= 1) && Ne  && Nx ;
            const bool muCoupled = (Rmu >= 1) && Nmu && Nx ;
            bool changed = false ;

            if (eCoupled && muCoupled) {                       // both sectors trapped
                if (m1_get_beta_equilibrium(F, VEC(i,j,k), q, xyz, T0,Ye0,Ymu0,
                                            T_eq,Ye_eq,Ymu_eq, berr, beq_mode_t::FULL)) {
                    Ye  = (Re ==2) ? Ye_eq  : Ye0  + (Ye_eq -Ye0 )*wfac(tau_e ) ;
                    Ymu = (Rmu==2) ? Ymu_eq : Ymu0 + (Ymu_eq-Ymu0)*wfac(tau_mu) ;
                    if (Re==2 && Rmu==2) {
                        T = T_eq ;                             // (T,T)
                    } else {
                        // mixed (T/PT): T from energy conservation at final Y's
                        double Te=T0, da=Ye, db=Ymu ;
                        if (m1_get_beta_equilibrium(F, VEC(i,j,k), q, xyz,
                                T0, Ye, Ymu, Te, da, db, berr, beq_mode_t::ENERGY_ONLY))
                            T = Te ;
                        else
                            T = T_eq ;                         // fallback: full-eq T
                    }
                    changed = true ;
                }
            } else if (eCoupled) {                             // electrons only (Ymu fixed)
                if (m1_get_beta_equilibrium(F, VEC(i,j,k), q, xyz, T0,Ye0,Ymu0,
                                            T_eq,Ye_eq,Ymu_eq, berr, beq_mode_t::PARTIAL_E)) {
                    Ye = (Re==2) ? Ye_eq : Ye0 + (Ye_eq-Ye0)*wfac(tau_e) ;
                    T  = (Re==2) ? T_eq  : T0  + (T_eq -T0 )*wfac(tau_e) ;
                    changed = true ;                           // Ymu untouched
                }
            } else if (muCoupled) {                            // muons only (Ye fixed)
                if (m1_get_beta_equilibrium(F, VEC(i,j,k), q, xyz, T0,Ye0,Ymu0,
                                            T_eq,Ye_eq,Ymu_eq, berr, beq_mode_t::PARTIAL_MU)) {
                    Ymu = (Rmu==2) ? Ymu_eq : Ymu0 + (Ymu_eq-Ymu0)*wfac(tau_mu) ;
                    T   = (Rmu==2) ? T_eq   : T0   + (T_eq  -T0  )*wfac(tau_mu) ;
                    changed = true ;                           // Ye untouched
                }
            }
            // (F,F), or all solves failed -> leave (T,Ye,Ymu) as-is.

            if (changed) {
                // Rates only -- the equilibrated state stays local.  See the
                // timescale branch above for why it is not written to aux.
                all = evaluate_rates() ;
            }
        }
        #endif


        #if (GRACE_M1_NU_SPECIES >= 5)
        { const nu_rates_out r = all.out[NUE];     aux(i,j,k,ETA1_,q)=r.eta_E; aux(i,j,k,KAPPAA1_,q)=r.kappa_a; aux(i,j,k,KAPPAS1_,q)=r.kappa_s; aux(i,j,k,ETAN1_,q)=r.eta_N; aux(i,j,k,KAPPAAN1_,q)=r.kappa_n; }
        { const nu_rates_out r = all.out[NUEBAR];  aux(i,j,k,ETA2_,q)=r.eta_E; aux(i,j,k,KAPPAA2_,q)=r.kappa_a; aux(i,j,k,KAPPAS2_,q)=r.kappa_s; aux(i,j,k,ETAN2_,q)=r.eta_N; aux(i,j,k,KAPPAAN2_,q)=r.kappa_n; }
        { const nu_rates_out r = all.out[NUMU];    aux(i,j,k,ETA3_,q)=r.eta_E; aux(i,j,k,KAPPAA3_,q)=r.kappa_a; aux(i,j,k,KAPPAS3_,q)=r.kappa_s; aux(i,j,k,ETAN3_,q)=r.eta_N; aux(i,j,k,KAPPAAN3_,q)=r.kappa_n; }
        { const nu_rates_out r = all.out[NUMUBAR]; aux(i,j,k,ETA4_,q)=r.eta_E; aux(i,j,k,KAPPAA4_,q)=r.kappa_a; aux(i,j,k,KAPPAS4_,q)=r.kappa_s; aux(i,j,k,ETAN4_,q)=r.eta_N; aux(i,j,k,KAPPAAN4_,q)=r.kappa_n; }
        { const nu_rates_out r = all.out[NUX];     aux(i,j,k,ETA5_,q)=r.eta_E; aux(i,j,k,KAPPAA5_,q)=r.kappa_a; aux(i,j,k,KAPPAS5_,q)=r.kappa_s; aux(i,j,k,ETAN5_,q)=r.eta_N; aux(i,j,k,KAPPAAN5_,q)=r.kappa_n; }
        #elif (GRACE_M1_NU_SPECIES >= 3)
        { const nu_rates_out r = all.out[NUE];    aux(i,j,k,ETA1_,q)=r.eta_E; aux(i,j,k,KAPPAA1_,q)=r.kappa_a; aux(i,j,k,KAPPAS1_,q)=r.kappa_s; aux(i,j,k,ETAN1_,q)=r.eta_N; aux(i,j,k,KAPPAAN1_,q)=r.kappa_n; }
        { const nu_rates_out r = all.out[NUEBAR]; aux(i,j,k,ETA2_,q)=r.eta_E; aux(i,j,k,KAPPAA2_,q)=r.kappa_a; aux(i,j,k,KAPPAS2_,q)=r.kappa_s; aux(i,j,k,ETAN2_,q)=r.eta_N; aux(i,j,k,KAPPAAN2_,q)=r.kappa_n; }
        { const nu_rates_out r = all.out[NUX];    aux(i,j,k,ETA3_,q)=r.eta_E; aux(i,j,k,KAPPAA3_,q)=r.kappa_a; aux(i,j,k,KAPPAS3_,q)=r.kappa_s; aux(i,j,k,ETAN3_,q)=r.eta_N; aux(i,j,k,KAPPAAN3_,q)=r.kappa_n; }
        #elif (GRACE_M1_NU_SPECIES >= 1)
        { const nu_rates_out r = all.out[NUE];    aux(i,j,k,ETA1_,q)=r.eta_E; aux(i,j,k,KAPPAA1_,q)=r.kappa_a; aux(i,j,k,KAPPAS1_,q)=r.kappa_s; aux(i,j,k,ETAN1_,q)=r.eta_N; aux(i,j,k,KAPPAAN1_,q)=r.kappa_n; }
        #endif

        // Pack the beta-eq failure bits into aux(BETAEQ_ERR_) with sticky-OR
        // semantics over the timestep, exactly as grmhd.hh does for c2p_err:
        // reset once per step in evolve(), OR-accumulated on every substage so
        // the value at step end is the union of failures seen.  BETAEQ_N_ERR is
        // far below 64, so kWords==1 and words[0] holds the whole pattern -- do
        // NOT read/write only words[0] here if it ever grows past 64.  All
        // values are integers well under 2^53, so the double round-trip is exact.
        {
            uint64_t const prev = static_cast<uint64_t>(aux(VEC(i,j,k),BETAEQ_ERR_,q)) ;
            aux(VEC(i,j,k),BETAEQ_ERR_,q) = static_cast<double>(prev | berr.words[0]) ;
        }

        write_fugacity(VEC(i,j,k), q, F) ;
        #ifdef GRACE_M1_DIAGNOSTICS
        write_diagnostics(VEC(i,j,k), q, F, betaeq_tscale_diag) ;
        #endif
    }

  eos_t eos;
  var_array_t state;
  var_array_t aux;
  double dt;
  double mass_scale;
  double eas_rho_min;   // rho_fl * (1 + atmo_tol) from grmhd.atmosphere
  bool beta_decay, plasmon_decay, bremsstrahlung, pair_annihilation;
  bool apply_temp_correction;
  bool temp_correction_emission;   // also scale nue/nuebar Q,R by the T_nu factor (FIL Weakhub)
  m1_atmo_params_t atmo;           // M1 floors, to recognise floor-reset cells in fluid_frame_eps_mev
  bool use_weakhub;
  harry::device_handle harry_table = get_harry_table_mode()?harry::get_harry_device_handle():harry::device_handle{};
  betaeq_mode_t betaeq_mode;
  pair_treatment_t pair_treatment;   // standard in every build without GRACE_M1_PAIR_KERNELS
  bool dilute_cc_target;
  bool muon_decay;                 // spectral decay only; controls the connected network
  bool vacuum_muon_decay;
  #ifdef GRACE_M1_PAIR_KERNELS
  bool compute_pair_transport;
  int pair_order;
  int decay_order;
  bool grey_decay;
  bool decay_cache;
  bool thermal_cache;
  guo_nnbrem::device_handle harry_guo = get_harry_table_mode()?guo_nnbrem::get_device_handle():guo_nnbrem::device_handle{};
  bool harry_spectral_decay = get_harry_spectral_decay();
  pairs::grid_rule pair_grid_rule{};
  #endif
  bool betaeq_e_fallback;   // timescale policy: retry a failed joint solve with Ymu held
  bool betaeq_ymu_floor;    // ... held at the table floor when the muon equilibrium is below it
  tau_policy_kind_t tau_kind;
  grace::weakhub::device_handle weakhub;
  grace::tau_policy_local_spherical spherical_tau{};
};

} /* namespace grace */

#endif /*GRACE_PHYSICS_EAS_POLICIES_HH*/
