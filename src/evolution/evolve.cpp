/**
 * @file evolve.cpp
 * @author Carlo Musolino (musolino@itp.uni-frankfurt.de)
 * @brief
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

#include <grace_config.h>

#include <limits>

#include <grace/evolution/evolve.hh>
#include <grace/evolution/split_extrapolation.hh>
#include <grace/evolution/ars_exchange.hh>
#include <algorithm>
#include <grace/evolution/refluxing.hh>
#include <grace/evolution/auxiliaries.hh>
#include <grace/evolution/evolution_kernel_tags.hh>
#include <grace/evolution/boundary_outflow.hh>

#include <grace/system/grace_system.hh>

#include <grace/config/config_parser.hh>

#include <grace/amr/boundary_conditions.hh>

#include <grace/data_structures/grace_data_structures.hh>
#include <grace/profiling/profiling.hh>
#include <grace/utils/grace_utils.hh>
#include <grace/parallel/mpi_wrappers.hh>
#include <grace/utils/reconstruction.hh>
#include <grace/utils/weno_reconstruction.hh>
#include <grace/utils/mp5_reconstruction.hh>
#include <grace/utils/riemann_solvers.hh>
#include <grace/utils/tstep_utils.hh>
#include <grace/physics/grmhd.hh>
#include <grace/physics/eos/eos_base.hh>
#include <grace/physics/eos/eos_storage.hh>
#if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_Z4
#include <grace/physics/z4c.hh>
#include <grace/physics/z4c_helpers.hh>
#endif
#include <grace/physics/m1_trigger.hh>   // m1_is_active(): constexpr false without M1
#ifdef GRACE_M1_PAIR_KERNELS
#include <grace/physics/eas_harry_rates.hh>
#endif
#ifdef GRACE_ENABLE_M1
#include <grace/physics/m1_helpers.hh>
#include <grace/physics/m1.hh>
#include <grace/physics/eas_kinds.hh>
#ifdef GRACE_M1_OPTICAL_DEPTH
#include <grace/physics/eas_optical_depth.hh>
#endif
#endif
#include <grace/physics/eos/eos_types.hh>

#include <grace/amr/grace_amr.hh>

#ifdef GRACE_ENABLE_PARTICLES
#include <grace/particles/particles_module.hh>
#endif

#include <string>


#include <fstream>
#include <iomanip>

namespace grace {

// After AMR ghost-zone prolongation, the 5-point Lagrange interpolation of
// the conformal metric / extrinsic curvature leaves an O(dx^5) defect in
// det γ̃ and tr Ã in the ghost cells.  The subsequent 4th-order FD stencils
// would copy those defects into the interior at each substep — exactly the
// kind of AMR-boundary noise that drags BNS convergence below its formal
// rate.  Re-impose the BSSN/Z4c algebraic constraints (det γ̃ = 1, tr Ã = 0,
// χ ≥ χ_safe, α ≥ α_min) on the full extent after every BC fill; interior
// re-imposition is idempotent (rescale factor 1, trace already zero) and
// cheap relative to a single Z4c RHS kernel.  No-op under Cowling.
static inline void enforce_algebraic_constraints_after_bc(
    [[maybe_unused]] grace::var_array_t& state)
{
#if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_Z4
    enforce_algebraic_constraints(state) ;
#endif
}

void evolve() {
    auto const eos_type = grace::get_param<std::string>("eos", "eos_type") ;
    GRACE_VERBOSE("Performing timestep integration at iteration {}", grace::get_iteration()) ;
    if( eos_type == "hybrid" ) {
        auto const cold_eos_type =
            get_param<std::string>("eos","hybrid_eos","cold_eos_type") ;
        if( cold_eos_type == "piecewise_polytrope" ) {
            evolve_impl<grace::hybrid_eos_t<grace::piecewise_polytropic_eos_t>>() ;
        } else if ( cold_eos_type == "tabulated" ) {
            evolve_impl<grace::hybrid_eos_t<grace::tabulated_cold_eos_t>>() ;
        } else {
            ERROR("Unknown cold eos type " << cold_eos_type) ;
        }
    } else if ( eos_type == "tabulated" ) {
        evolve_impl<grace::tabulated_eos_t>() ;
    } else if ( eos_type == "leptonic" ) {
        evolve_impl<grace::leptonic_eos_4d_t>() ;
    } else if  ( eos_type == "ideal_gas") {
        evolve_impl<grace::ideal_gas_eos_t>() ;
    } else {
        ERROR("Unknown EOS " << eos_type) ;
    }
}

template< typename eos_t >
void evolve_impl() {
    using namespace grace ;
    DECLARE_GRID_EXTENTS ;
    auto& parser = grace::config_parser::get() ;

    std::string tstepper =
        parser["evolution"]["time_stepper"].as<std::string>() ;

    double const t  = get_simulation_time() ;
    double const dt = get_timestep()        ;

    auto& state   = grace::variable_list::get().getstate()   ;
    auto& state_p = grace::variable_list::get().getscratch() ;

    auto& sstate = grace::variable_list::get().getstaggeredstate() ;
    auto& sstate_p = grace::variable_list::get().getstaggeredscratch() ;

    auto& aux     = grace::variable_list::get().getaux()     ;

    auto& idx     = grace::variable_list::get().getinvspacings() ;
    auto& dx     = grace::variable_list::get().getspacings() ;
    auto& fluxes  = grace::variable_list::get().getfluxesarray() ;
    auto& emf  = grace::variable_list::get().getemfarray() ;

    auto nvars_face  = sstate.face_staggered_fields_x.extent(GRACE_NSPACEDIM) ;
    auto nvars_cc  = state.extent(GRACE_NSPACEDIM) ;

    /* Copy the current state to scratch memory */
    //amr::apply_boundary_conditions(state) ;
    Kokkos::deep_copy(state_p, state) ;
    grace::deep_copy(sstate_p, sstate) ;
#if defined(GRACE_LEPTON_PROFILE) && GRACE_M1_NU_SPECIES == 5 && !defined(GRACE_FREEZE_HYDRO)
    // Optional CPU validation input for the stationary hot-star reference.
    // Use interior volume and conserved mass on the actual AMR hierarchy.
    if(t==0 && std::getenv("GRACE_WRITE_INITIAL_SHELLS")) {
        Kokkos::fence();
        double bins[385][6]{};
        for(int q=0;q<nq;++q)
        for(int i=ngz;i<nx+ngz;++i)
        for(int j=ngz;j<ny+ngz;++j)
        for(int k=ngz;k<nz+ngz;++k) {
            double const D=state(i,j,k,DENS_,q);
            if(!(D>0)) continue;
            double const mass=D/(idx(0,q)*idx(1,q)*idx(2,q));
            double const rho=aux(i,j,k,RHO_,q)/nu_constants::RHOGF;
            double const T=aux(i,j,k,TEMP_,q);
            int const b=T<19.99 ? 384 : std::clamp(int(96*(std::log10(rho)-11)),0,383);
            metric_array_t metric;
            FILL_METRIC_ARRAY(metric,state,q,i,j,k);
            double const values[]={1.,rho,metric.alp(),state(i,j,k,YESTAR_,q)/D,
                                   state(i,j,k,YMUSTAR_,q)/D,T};
            for(int v=0;v<6;++v) bins[b][v]+=mass*values[v];
        }
        std::ofstream file("initial_shells_rank"+std::to_string(parallel::mpi_comm_rank())+".dat");
        for(auto const& bin:bins) {
            for(double value:bin) file<<std::setprecision(17)<<value<<' ';
            file<<'\n';
        }
    }
#endif
    // Reset per-step c2p diagnostics once per timestep. C2P_DENS_ERR_ is a
    // signed mass-error accumulator; C2P_ERR_ holds a packed bit-pattern of
    // c2p failure modes (sticky-OR'd over the RK substages in grmhd.hh's
    // compute_auxiliaries — see c2p_err_enum_t for the layout).
    #ifndef GRACE_FREEZE_HYDRO
    Kokkos::MDRangePolicy<Kokkos::Rank<GRACE_NSPACEDIM+1>,default_execution_space>
        policy({VEC(0,0,0),0},{VEC(nx+2*ngz,ny+2*ngz,nz+2*ngz),nq}) ;
    parallel_for(GRACE_EXECUTION_TAG("EVOL","reset_c2p_diagnostics"), policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
    {
        aux(i,j,k,C2P_DENS_ERR_,q) = 0.0 ;
        aux(i,j,k,C2P_ERR_,q)      = 0.0 ;
    });
    #endif

    #ifdef GRACE_ENABLE_M1
    // Same sticky-OR reset for the beta-equilibrium failure flags -- but
    // OUTSIDE the FREEZE_HYDRO guard above.  M1 still runs with hydro frozen,
    // so leaving this inside would mean the slot never clears and the OR
    // saturates after the first failing substage.
    {
        Kokkos::MDRangePolicy<Kokkos::Rank<GRACE_NSPACEDIM+1>,default_execution_space>
            be_policy({VEC(0,0,0),0},{VEC(nx+2*ngz,ny+2*ngz,nz+2*ngz),nq}) ;
        parallel_for(GRACE_EXECUTION_TAG("EVOL","reset_betaeq_diagnostics"), be_policy
                    , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
        {
            aux(i,j,k,BETAEQ_ERR_,q) = 0.0 ;
            #ifdef GRACE_M1_PHYSICS_OUTPUT
            // Backreaction output accumulates over the step's implicit stages.
            aux(i,j,k,M1_HEATCOOL_,q)      = 0.0 ;
            aux(i,j,k,M1_LEPTON_SOURCE_,q) = 0.0 ;
            #if GRACE_M1_NU_SPECIES >= 5
            aux(i,j,k,M1_MUON_SOURCE_,q)   = 0.0 ;
            #endif
            aux(i,j,k,M1_BR_REJECT_,q)     = 0.0 ;
            #endif
            #ifdef GRACE_M1_DIAGNOSTICS
            #if GRACE_M1_NU_SPECIES >= 5
            aux(i,j,k,M1_MUON_SOURCE_RAW_,q) = 0.0 ;
            #endif
            aux(i,j,k,M1_IMPLICIT_ERR_,q)  = 0.0 ;
            aux(i,j,k,M1_IMPLICIT_RES_,q)  = 0.0 ;
            aux(i,j,k,M1_EXPLICIT_STEP_,q) = 0.0 ;
            #endif
        });
    }
    #endif

    #ifdef GRACE_ENABLE_PARTICLES
    // Tracer push: sample fluid SRC state (state, aux at t^n) and FE-push
    // by dt. One call per full RK step is sub-CFL safe (|v_fluid| <=
    // |v_signal|, fluid CFL bounds the latter). No-op when the module is
    // disabled or empty. PIC species, when added, will need a per-substage
    // hook with field deposition between substages — not this entry point.
    grace::particles::particles_module_t::get().advance_step(dt);
    #endif

    // Stage helpers for the ARS IMEX steppers: nw += c dt X(od) and ghost zones,
    // then `hook` (accumulations on the RAW stage, so that floors and constraint
    // projections never leak into the stage derivatives), constraints, auxiliaries.
    int explicit_stage=0, implicit_stage=0;
    auto trace_stage = [&] (var_array_t st, char const* label, int stage, double factor) {
        #if defined(GRACE_ENABLE_M1) && defined(GRACE_M1_PAIR_KERNELS)
        trace_pair_moments(st,label,stage,factor);
        #else
        (void)st; (void)label; (void)stage; (void)factor;   // pair tracing compiled out
        #endif
    };
    #ifdef GRACE_ENABLE_M1
    bool const limited_ars=use_ars_limiter(tstepper,resolve_implicit_opacity(tstepper));
    #else
    bool const limited_ars=tstepper=="imex232_limited";
    #endif
    double const ars_g=1.-1./std::sqrt(2.);
    bool const positive_predictor=limited_ars && parser["evolution"]["ars_positive_predictor"].as<bool>();
    double const ars_d=positive_predictor?ars_g:-2.*std::sqrt(2.)/3.;
    auto limit_predictor=[&](var_array_t predictor) {
#if defined(GRACE_M1_PAIR_KERNELS) && GRACE_M1_NU_SPECIES == 5 && !defined(GRACE_FREEZE_HYDRO) && !defined(GRACE_M1_PHOTONS)
        auto const envelope=m1_equations_system_t::initialized_harry_table().envelope;
        auto const beos=eos::get().get_eos<eos_t>();
        double const g=ars_g, c=(1.-g)/g;
        double const k=(1.-g)/(1.-ars_d);
        // state_p stores the raw first exchange. Only that exchange can be
        // shortened. Never scale the intercell transport flux independently.
        Kokkos::parallel_for("limit_ars_exchange",
            Kokkos::MDRangePolicy<Kokkos::Rank<GRACE_NSPACEDIM+1>,default_execution_space>(
                {VEC(ngz,ngz,ngz),0},{VEC(nx+ngz,ny+ngz,nz+ngz),nq}),
            KOKKOS_LAMBDA(VEC(int i,int j,int kcell),int q) {
            // Transparent cells can have a transport-only atmosphere reset.
            // With no collision exchange there is nothing to reweight.
            if(aux(VEC(i,j,kcell),PAIR_ACTIVE_,q)==0.) {
                bool changed=false;
                for(int s=0;s<5;++s) for(int a=0;a<GRACE_N_M1_VARS;++a)
                    changed|=state_p(VEC(i,j,kcell),ERAD1_+s*GRACE_N_M1_VARS+a,q)!=0.;
                if(!changed) {
                    aux(VEC(i,j,kcell),ARS_SECOND_WEIGHT_,q)=g;
                    return;
                }
            }
            metric_array_t metric;
            FILL_METRIC_ARRAY(metric,predictor,q,VEC(i,j,kcell));
            auto const admissible=[&](double w,bool explain=false) {
                auto const value=[&](int v) {
                    return predictor(VEC(i,j,kcell),v,q)+(w-c)*state_p(VEC(i,j,kcell),v,q);
                };
                double const D=value(DENS_);
                if(!(D>0)) {if(explain) Kokkos::printf("ARS density %.17g\n",D);return false;}
                double const ye=value(YESTAR_)/D,ym=value(YMUSTAR_)/D;
                // Only constrain the source increment. Existing atmospheric
                // transport excursions are handled by ordinary C2P recovery.
                double const ye0=ye-w*state_p(VEC(i,j,kcell),YESTAR_,q)/D;
                double const ym0=ym-w*state_p(VEC(i,j,kcell),YMUSTAR_,q)/D;
                auto const inside=[](double x,double x0,double lo,double hi) {
                    return x>=Kokkos::fmin(x0,lo)-2.e-15 && x<=Kokkos::fmax(x0,hi)+2.e-15;
                };
                if(!(inside(ye,ye0,beos.get_c2p_ye_min(),beos.get_c2p_ye_max()) &&
                     inside(ym,ym0,beos.get_c2p_ymu_min(),beos.get_c2p_ymu_max()) &&
                     inside(ye+ym,ye0+ym0,beos.get_c2p_yp_min(),beos.get_c2p_yp_max()))) {
                    if(explain) Kokkos::printf("ARS composition D=%.17g ye=%.17g ym=%.17g\n",D,ye,ym);
                    return false;
                }
                for(int s=0;s<5;++s) {
                    int const off=s*GRACE_N_M1_VARS;
                    m1_prims_array_t p{};
                    p[ERADL]=value(ERAD1_+off)/metric.sqrtg();
                    p[NRADL]=value(NRAD1_+off)/metric.sqrtg();
                    p[FXL]=value(FRADX1_+off)/metric.sqrtg();
                    p[FYL]=value(FRADY1_+off)/metric.sqrtg();
                    p[FZL]=value(FRADZ1_+off)/metric.sqrtg();
                    p[ZXL]=aux(VEC(i,j,kcell),ZVECX_,q);
                    p[ZYL]=aux(VEC(i,j,kcell),ZVECY_,q);
                    p[ZZL]=aux(VEC(i,j,kcell),ZVECZ_,q);
                    // A transport flux can be superluminal even at zero
                    // source weight. In that case test the spectrum using
                    // the very same flux that M1 auxiliary recovery will use.
                    // Never project E or N here or alter a shared face flux.
                    if(p[ERADL]>0) {
                        double const f=Kokkos::sqrt(metric.square_covec({p[FXL],p[FYL],p[FZL]}));
                        if(f>=p[ERADL]) {
                            double const a=.9999*p[ERADL]/f;
                            p[FXL]*=a;p[FYL]*=a;p[FZL]*=a;
                        }
                    }
                    if(!pairs::fermi_moments_admissible(p,metric,s==4?2.:1.,envelope)) {
                        if(explain) Kokkos::printf("ARS spectrum D=%.17g species=%d E=%.17g N=%.17g Fx=%.17g dE=%.17g dN=%.17g\n",
                            D,s,p[ERADL],p[NRADL],p[FXL],state_p(VEC(i,j,kcell),ERAD1_+off,q),state_p(VEC(i,j,kcell),NRAD1_+off,q));
                        return false;
                    }
                }
                return true;
            };
            double const w=ars_exchange_weight(c,admissible);
            if(w<0.) {
                admissible(0.,true);
                Kokkos::printf("ARS predictor outside domain at %d %d %d block %d\n",i,j,kcell,q);
                Kokkos::abort("No admissible sampled ARS source weight. Check transport predictor and timestep");
            }
            if(w!=c) {
                auto const adjust=[&](int v) {
                    double const change=(w-c)*state_p(VEC(i,j,kcell),v,q);
                    predictor(VEC(i,j,kcell),v,q)+=change;
                    // The raw stage hook below will add the remaining k share.
                    state(VEC(i,j,kcell),v,q)+=(1.-k)*change;
                };
                int const matter[]={TAU_,SX_,SY_,SZ_,YESTAR_,YMUSTAR_};
                for(int v:matter) adjust(v);
                for(int s=0;s<5;++s) {
                    int const rad[]={ERAD1_,FRADX1_,FRADY1_,FRADZ1_,NRAD1_};
                    for(int v:rad) adjust(v+s*GRACE_N_M1_VARS);
                }
            }
            aux(VEC(i,j,kcell),ARS_SECOND_WEIGHT_,q)=ars_second_weight(g,w);
#ifdef GRACE_M1_PHYSICS_OUTPUT
            int const diag[]={M1_HEATCOOL_,M1_LEPTON_SOURCE_,M1_MUON_SOURCE_};
            for(int v:diag) aux(VEC(i,j,kcell),v,q)*=w;
#endif
        });
#ifdef GRACE_LEPTON_PROFILE
        source_profile::budget weights;
        Kokkos::parallel_reduce("ars_weight_audit",
            Kokkos::MDRangePolicy<Kokkos::Rank<GRACE_NSPACEDIM+1>,default_execution_space>(
                {VEC(ngz,ngz,ngz),0},{VEC(nx+ngz,ny+ngz,nz+ngz),nq}),
            KOKKOS_LAMBDA(VEC(int i,int j,int k),int q,source_profile::budget& sum) {
                double const mass=predictor(VEC(i,j,k),DENS_,q)/(idx(0,q)*idx(1,q)*idx(2,q));
                bool const limited=aux(VEC(i,j,k),ARS_SECOND_WEIGHT_,q)>g+1.e-12;
                sum.v[0]+=mass;
                sum.v[1]+=limited?mass:0.;
                sum.v[2]+=limited?1.:0.;
            },weights);
        std::ofstream log("ars_weights_rank"+std::to_string(parallel::mpi_comm_rank())+".dat",std::ios::app);
        log<<std::setprecision(17)<<t<<' '<<weights.v[0]<<' '<<weights.v[1]<<' '<<weights.v[2]<<'\n';
#endif
#endif
    };
    auto imex_explicit = [&] ( double c
                             , var_array_t& nw, var_array_t& od
                             , staggered_variable_arrays_t& snw, staggered_variable_arrays_t& sod
                             , bool last, auto&& hook, bool collision_next=false ) {
        ++explicit_stage;
        trace_stage(od,"explicit-input",explicit_stage,c);
        advance_substep<eos_t>(t,dt,c,nw,od,snw,sod) ;
        if(limited_ars && explicit_stage==2 && m1_is_active()) limit_predictor(nw);
        trace_stage(nw,"explicit-raw",explicit_stage,c);
        amr::apply_boundary_conditions(nw,snw,od,sod,dt,c) ;
        trace_stage(nw,"explicit-after-bc",explicit_stage,c);
        hook() ;
        enforce_algebraic_constraints_after_bc(nw) ;
        trace_stage(nw,"explicit-before-aux",explicit_stage,c);
        if ( last ) compute_auxiliary_quantities<eos_t>(nw, snw, aux) ;
        else {
            // A stage feeding only the implicit solve needs ordinary EAS
            // and pair material, but builds its own collision kernels. The next
            // explicit flux and eikonal update use fresh post-implicit opacities.
            compute_auxiliary_quantities<eos_t>(nw, snw, aux, /*clamp_to_atmo=*/false,
                                                 /*compute_pair_transport=*/tstepper!="imex232" && !limited_ars && !collision_next) ;
        }
        trace_stage(nw,"explicit-after-aux",explicit_stage,c);
    } ;
    // nw = od + c dt G(nw), `hook` on the raw solution.  With no implicit physics
    // active nw is a copy of od, whose auxiliaries are current: skip the c2p pass.
    auto imex_implicit = [&] ( double c
                             , var_array_t& nw, var_array_t& od
                             , staggered_variable_arrays_t& snw, staggered_variable_arrays_t& sod
                             , auto&& hook, var_array_t const& leptonic_seed = {} ) {
        ++implicit_stage;
        trace_stage(od,"implicit-input",implicit_stage,c);
        advance_implicit_substep<eos_t>(t,dt,c,nw,od,snw,sod,leptonic_seed) ;
        trace_stage(nw,"implicit-raw",implicit_stage,c);
        hook() ;
        if(limited_ars && implicit_stage==2)
            amr::apply_boundary_conditions(nw,snw,nw,snw,dt,0.);
        trace_stage(nw,"implicit-before-aux",implicit_stage,c);
        if ( m1_is_active() )
            compute_auxiliary_quantities<eos_t>(nw, snw, aux, /*clamp_to_atmo=*/false) ;
        trace_stage(nw,"implicit-after-aux",implicit_stage,c);
    } ;

    if ( tstepper == "euler" ) {
        //compute_auxiliary_quantities<eos_t>(state, aux) ;
        advance_substep<eos_t>(t,dt,1.0,state,state_p,sstate,sstate_p) ;
        amr::apply_boundary_conditions(state, sstate,state_p,sstate_p,dt,1.0) ;
        enforce_algebraic_constraints_after_bc(state) ;
        compute_auxiliary_quantities<eos_t>(state, sstate, aux) ;
    } else if (tstepper == "rk2" ) {
        /* Compute auxiliaries at current timelevel */
        //compute_auxiliary_quantities<eos_t>(state, aux) ;
        advance_substep<eos_t>(t,dt,0.5,state_p,state,sstate_p,sstate) ;
        amr::apply_boundary_conditions(state_p,sstate_p,state,sstate,dt,0.5) ;
        enforce_algebraic_constraints_after_bc(state_p) ;
        compute_auxiliary_quantities<eos_t>(state_p, sstate_p, aux, /*clamp_to_atmo=*/false) ;
        advance_substep<eos_t>(t,dt,1.0,state,state_p,sstate,sstate_p) ;
        amr::apply_boundary_conditions(state,sstate,state_p,sstate_p,dt,1.0) ;
        enforce_algebraic_constraints_after_bc(state) ;
        compute_auxiliary_quantities<eos_t>(state, sstate, aux) ;
    } else if (tstepper == "rk3" || tstepper == "imex_split" || tstepper == "imex_split2") {
        // Bracket SSPRK3 transport with backward Euler collision half steps.
        // Each exchange includes matter feedback exactly once. Symmetric placement
        // still gives first-order source accuracy because each solve freezes matter.
        bool const split = tstepper != "rk3" && m1_is_active();
        bool const extrapolate = tstepper == "imex_split2";
        unsigned const repeats=split ? parser["evolution"]["split_source_substeps"].as<unsigned>() : 1;
        double const h=0.5/repeats;
        auto& second = variable_list::get().getstagingbuffer()[0];
        auto& ssecond = variable_list::get().getstagstagingbuffer()[0];
        auto collision_step = [&] (bool last,bool transport_next) {
            ++implicit_stage;
            trace_stage(state_p,"implicit-input",implicit_stage,h);
            if (!extrapolate) {
                advance_implicit_substep<eos_t>(t,dt,h,state,state_p,sstate,sstate_p);
            } else {
#if defined(GRACE_M1_PAIR_KERNELS) && GRACE_M1_NU_SPECIES == 5 && !defined(GRACE_FREEZE_HYDRO) && !defined(GRACE_M1_PHOTONS)
                // The transport staging buffer is free on both sides of SSPRK3.
                auto& mid = variable_list::get().getstagingbuffer()[1];
                auto& smid = variable_list::get().getstagstagingbuffer()[1];
                auto const cells = Kokkos::MDRangePolicy<Kokkos::Rank<GRACE_NSPACEDIM+1>,default_execution_space>(
                    {VEC(0,0,0),0},{VEC(nx+2*ngz,ny+2*ngz,nz+2*ngz),nq});
#if defined(GRACE_M1_PHYSICS_OUTPUT) || defined(GRACE_LEPTON_PROFILE)
                // Trial sources must not be counted as accepted heating or lepton exchange.
                var_array_t saved("split_source_totals",VEC(nx+2*ngz,ny+2*ngz,nz+2*ngz),4,nq);
#endif
#ifdef GRACE_M1_PHYSICS_OUTPUT
                Kokkos::parallel_for("save_split_totals",cells,KOKKOS_LAMBDA(VEC(int i,int j,int k),int q) {
                    int const diag[]={M1_HEATCOOL_,M1_LEPTON_SOURCE_,M1_MUON_SOURCE_};
                    for(int a=0;a<3;++a) saved(VEC(i,j,k),a,q)=aux(VEC(i,j,k),diag[a],q);
                });
#endif
                // Compare two and four refreshed backward Euler steps. An odd
                // coarse path can reverse a stiff grey mean-energy perturbation
                // while an even fine path preserves its sign. Extrapolating
                // across those signs amplified the perturbation in hot matter.
                // Both first solves use the same incoming auxiliary quantities.
                advance_implicit_substep<eos_t>(t,dt,h/2,second,state_p,ssecond,sstate_p);
                advance_implicit_substep<eos_t>(t,dt,h/4,mid,state_p,smid,sstate_p);
                compute_auxiliary_quantities<eos_t>(second,ssecond,aux,false,false);
                advance_implicit_substep<eos_t>(t,dt,h/2,state,second,sstate,ssecond);
                Kokkos::deep_copy(second,state);
                for(int step=1;step<4;++step) {
                    auto& in=step%2 ? mid : state;
                    auto& sinput=step%2 ? smid : sstate;
                    auto& out=step%2 ? state : mid;
                    auto& sout=step%2 ? sstate : smid;
                    compute_auxiliary_quantities<eos_t>(in,sinput,aux,false,false);
                    advance_implicit_substep<eos_t>(t,dt,h/4,out,in,sout,sinput);
                }
                auto const beos=eos::get().get_eos<eos_t>();
                auto const envelope=m1_equations_system_t::initialized_harry_table().envelope;
                Kokkos::parallel_for("limited_collision_extrapolation",cells,
                    KOKKOS_LAMBDA(VEC(int i,int j,int k),int q) {
                    auto const fine=[&](int v){return state(VEC(i,j,k),v,q);};
                    auto const delta=[&](int v){return fine(v)-second(VEC(i,j,k),v,q);};
                    auto const start=[&](int v){return state_p(VEC(i,j,k),v,q);};
                    double const D=fine(DENS_);
                    metric_array_t metric;
                    FILL_METRIC_ARRAY(metric,state,q,VEC(i,j,k));
                    // The difference of the two first-order maps is O(h^2).
                    // Bound corrections to a quarter of each positive scale.
                    // One common factor preserves both families and four-momentum.
                    double theta=D>0 && Kokkos::fabs(D-start(DENS_))<=1.e-13*D ? 1. : 0.;
                    auto const limit=[&](int v) {
                        theta=limit_split_weight(theta,fine(v),second(VEC(i,j,k),v,q));
                    };
                    limit(TAU_);
                    for(int s=0;s<5;++s) {
                        int const off=s*GRACE_N_M1_VARS;
                        limit(ERAD1_+off);
                        limit(NRAD1_+off);
                    }
                    auto const trial=[&](int v){return fine(v)+theta*delta(v);};
                    if(theta>0) {
                        double const ye=trial(YESTAR_)/D,ym=trial(YMUSTAR_)/D;
                        if(!(ye>=beos.get_c2p_ye_min() && ye<=beos.get_c2p_ye_max() &&
                             ym>=beos.get_c2p_ymu_min() && ym<=beos.get_c2p_ymu_max() &&
                             ye+ym>=beos.get_c2p_yp_min() && ye+ym<=beos.get_c2p_yp_max())) theta=0;
                    }
                    for(int s=0;s<5 && theta>0;++s) {
                        int const off=s*GRACE_N_M1_VARS;
                        m1_prims_array_t p{};
                        p[ERADL]=trial(ERAD1_+off)/metric.sqrtg();
                        p[NRADL]=trial(NRAD1_+off)/metric.sqrtg();
                        p[FXL]=trial(FRADX1_+off)/metric.sqrtg();
                        p[FYL]=trial(FRADY1_+off)/metric.sqrtg();
                        p[FZL]=trial(FRADZ1_+off)/metric.sqrtg();
                        p[ZXL]=aux(VEC(i,j,k),ZVECX_,q);
                        p[ZYL]=aux(VEC(i,j,k),ZVECY_,q);
                        p[ZZL]=aux(VEC(i,j,k),ZVECZ_,q);
                        if(!pairs::fermi_moments_admissible(p,metric,s==4?2.:1.,envelope)) theta=0;
                    }
                    if(theta>0) {
                        int const matter[]={TAU_,SX_,SY_,SZ_,YESTAR_,YMUSTAR_};
                        for(int v:matter) state(VEC(i,j,k),v,q)=trial(v);
                        for(int s=0;s<5;++s) {
                            int const rad[]={ERAD1_,FRADX1_,FRADY1_,FRADZ1_,NRAD1_};
                            for(int a:rad) {
                                int const v=a+s*GRACE_N_M1_VARS;
                                state(VEC(i,j,k),v,q)=trial(v);
                            }
                        }
                    }
#ifdef GRACE_LEPTON_PROFILE
                    saved(VEC(i,j,k),3,q)=theta;
#endif
#ifdef GRACE_M1_PHYSICS_OUTPUT
                    int const diag[]={M1_HEATCOOL_,M1_LEPTON_SOURCE_,M1_MUON_SOURCE_};
                    int const var[]={TAU_,YESTAR_,YMUSTAR_};
                    for(int a=0;a<3;++a) aux(VEC(i,j,k),diag[a],q)=saved(VEC(i,j,k),a,q)
                        +(D>0?(fine(var[a])-start(var[a]))/D:0.);
#endif
                });
#ifdef GRACE_LEPTON_PROFILE
                // The ordinary budget logs all six trial solves. Audit the
                // accepted map separately, including any midpoint recovery.
                source_profile::budget accepted;
                Kokkos::parallel_reduce("accepted_split_exchange",
                    Kokkos::MDRangePolicy<Kokkos::Rank<GRACE_NSPACEDIM+1>,default_execution_space>(
                        {VEC(ngz,ngz,ngz),0},{VEC(nx+ngz,ny+ngz,nz+ngz),nq}),
                    KOKKOS_LAMBDA(VEC(int i,int j,int k),int q,source_profile::budget& sum) {
                        auto const change=[&](int v) {
                            return state(VEC(i,j,k),v,q)-state_p(VEC(i,j,k),v,q);
                        };
                        double const vol=1./(idx(0,q)*idx(1,q)*idx(2,q));
                        double const mass=vol*state_p(VEC(i,j,k),DENS_,q);
                        double energy=change(TAU_),number[5];
                        for(int s=0;s<5;++s) {
                            energy+=change(ERAD1_+s*GRACE_N_M1_VARS);
                            number[s]=change(NRAD1_+s*GRACE_N_M1_VARS);
                        }
                        double const theta=saved(VEC(i,j,k),3,q);
                        sum.v[0]+=mass;
                        sum.v[1]+=vol*Kokkos::fabs(energy);
                        sum.v[2]+=vol*Kokkos::fabs(change(YESTAR_)+number[0]-number[1]);
                        sum.v[3]+=vol*Kokkos::fabs(change(YMUSTAR_)+number[2]-number[3]);
                        sum.v[4]+=theta*mass;
                        sum.v[5]+=theta==0 ? mass : 0.;
                    },accepted);
                char name[80];
                std::snprintf(name,sizeof(name),"accepted_split_rank%d.dat",parallel::mpi_comm_rank());
                std::ofstream log(name,std::ios::app);
                log<<std::setprecision(17)<<t<<' '<<h*dt;
                for(int a=0;a<6;++a) log<<' '<<accepted.v[a];
                log<<'\n';
#endif
#else
                ERROR("imex_split2 requires five neutrino species, pair kernels and evolving matter without photons");
#endif
            }
            trace_stage(state,"implicit-raw",implicit_stage,h);
            // A nonlinear source solve does not commute with AMR interpolation.
            // Refresh ghosts at fixed time before evaluating the next transport flux.
            amr::apply_boundary_conditions(state,sstate,state,sstate,dt,0.0);
            enforce_algebraic_constraints_after_bc(state);
            compute_auxiliary_quantities<eos_t>(state,sstate,aux,last,transport_next);
            trace_stage(state,"implicit-after-aux",implicit_stage,h);
        };
        auto collision_half_step = [&] (bool last) {
            for(unsigned i=0;i<repeats;++i) {
                if(i) {
                    Kokkos::deep_copy(state_p,state);
                    deep_copy(sstate_p,sstate);
                }
                collision_step(last && i+1==repeats,i+1==repeats);
            }
        };
        if (split) {
            collision_half_step(false);
            Kokkos::deep_copy(state_p,state);
            deep_copy(sstate_p,sstate);
        }

        // u1 = u + dt X(u), u2 = 3/4 u + 1/4 (u1 + dt X(u1)).
        imex_explicit(1.0,state_p,state,sstate_p,sstate,false,[] {});
        linop_apply(second,state,state_p,ssecond,sstate,sstate_p,0.75,0.25);
        imex_explicit(0.25,second,state_p,ssecond,sstate_p,false,[] {});

        // Store the last transport stage in the input buffer of the final solve.
        auto& result = split ? state_p : state;
        auto& sresult = split ? sstate_p : sstate;
        linop_apply(result,state,second,sresult,sstate,ssecond,1./3,2./3);
        imex_explicit(2./3,result,second,sresult,ssecond,!split,[] {},split);
        if (split) collision_half_step(true);
    } else if ( tstepper == "rk4" ) {
        // get storage
        auto& s1  = state    ;
        auto& ss1 = sstate   ;
        auto& s2  = state_p  ;
        auto& ss2 = sstate_p ;
        auto s3   = grace::variable_list::get().getstagingbuffer()[0]    ;
        auto ss3  = grace::variable_list::get().getstagstagingbuffer()[0];
        // S2 method of
        // coefficients
        double delta, gamma1, gamma2, beta ;
        // stage 1
        delta = 1.0 ;
        gamma1 = 0.0 ; gamma2 = 1.0;
        beta = 1.193743905974738;
        // s2 = s2 + delta s1
        // we already start with s2 = s1
        // s3 = gamma1 s1 + gamma2 s2
        linop_apply(
            s3,s1,s2,
            ss3,ss1,ss2,
            gamma1,gamma2
        ) ;
        // s3 = s3 + dt F(s1)
        advance_substep<eos_t>(
            t,dt,beta,
            s3,s1,
            ss3,ss1
        ) ;
        // apply bc
        amr::apply_boundary_conditions(s3,ss3,s1,ss1,dt,beta) ;
        enforce_algebraic_constraints_after_bc(s3) ;
        compute_auxiliary_quantities<eos_t>(s3, ss3, aux, /*clamp_to_atmo=*/false) ;
        // stage 2
        delta  = 0.217683334308543;
        gamma1 = 0.121098479554482 ; gamma2 = 0.721781678111411;
        beta = 0.099279895495783;
        // s2 = s2 + delta s3
        linop_apply(
            s2,s2,s3,
            ss2,ss2,ss3,
            1.0,delta
        ) ;
        // s1 = gamma1 s3 + gamma2 s2
        linop_apply(
            s1,s3,s2,
            ss1,ss3,ss2,
            gamma1,gamma2
        ) ;
        // s1 += beta dt F(s3)
        advance_substep<eos_t>(
            t,dt,beta,
            s1,s3,
            ss1,ss3
        ) ;
        // apply bc
        amr::apply_boundary_conditions(s1,ss1,s3,ss3,dt,beta) ;
        enforce_algebraic_constraints_after_bc(s1) ;
        compute_auxiliary_quantities<eos_t>(s1, ss1, aux, /*clamp_to_atmo=*/false) ;
        // stage 3
        delta  = 1.065841341361089;
        gamma1 = -3.843833699660025 ; gamma2 = 2.121209265338722;
        beta = 1.131678018054042;
        // s2 = s2 + delta s1
        linop_apply(
            s2,s2,s1,
            ss2,ss2,ss1,
            1.0,delta
        ) ;
        // s3 = gamma1 s1 + gamma2 s2
        linop_apply(
            s3,s1,s2,
            ss3,ss1,ss2,
            gamma1,gamma2
        ) ;
        // s3 = s3 + dt F(s1)
        advance_substep<eos_t>(
            t,dt,beta,
            s3,s1,
            ss3,ss1
        ) ;
        // apply bc
        amr::apply_boundary_conditions(s3,ss3,s1,ss1,dt,beta) ;
        enforce_algebraic_constraints_after_bc(s3) ;
        compute_auxiliary_quantities<eos_t>(s3, ss3, aux, /*clamp_to_atmo=*/false) ;
        // stage 4
        delta  = 0.000000000000000;
        gamma1 = 0.546370891121863 ; gamma2 = 0.198653035682705;
        beta = 0.310665766509336;
        // s2 = s2 + delta s3 (delta == 0, skip!)
        // --
        // s1 = gamma1 s3 + gamma2 s2
        linop_apply(
            s1,s3,s2,
            ss1,ss3,ss2,
            gamma1,gamma2
        ) ;
        // s1 += beta dt F(s3)
        advance_substep<eos_t>(
            t,dt,beta,
            s1,s3,
            ss1,ss3
        ) ;
        // apply bc
        amr::apply_boundary_conditions(s1,ss1,s3,ss3,dt,beta) ;
        enforce_algebraic_constraints_after_bc(s1) ;
        compute_auxiliary_quantities<eos_t>(s1, ss1, aux) ;
    } else if (tstepper == "imex1") {
        advance_substep<eos_t>(t,dt,1.0,state,state_p,sstate,sstate_p) ;
        amr::apply_boundary_conditions(state,sstate,state_p,sstate_p,dt,1.0) ;
        enforce_algebraic_constraints_after_bc(state) ;
        advance_implicit_substep<eos_t>(t,dt,1.0,state,state_p,sstate,sstate_p) ;
        compute_auxiliary_quantities<eos_t>(state, sstate, aux) ;
    } else if (tstepper == "imex222" ) {

        double const lambda = 1.0 - 1.0/sqrt(2.0);
        // Fetch state_pp and sstate_pp
        auto& stage  = grace::variable_list::get().getstagingbuffer() ;
        auto& sstage = grace::variable_list::get().getstagstagingbuffer();

        // initialize s2 as yˆn
        auto state_pp = stage[0] ;
        auto sstate_pp = sstage[0] ;
        Kokkos::deep_copy(state_pp,state) ;
        deep_copy(sstate_pp,sstate) ;

        // xi1 = yˆn + lambda dt G(xi1)
        // store xi1 in s2
        advance_implicit_substep<eos_t>(
            t,dt,lambda,
            /*new*/state_pp,/*old*/state,
            /*new*/sstate_pp,/*old*/sstate
        ) ;
        // no bc as implicit update acts in the gzs
        compute_auxiliary_quantities<eos_t>(state_pp, sstate_pp, aux) ;
        // set s1 = yˆn + dt X(xi1)
        advance_substep<eos_t>(
            t,dt,1.0,
            /*new*/state_p,/*old*/state_pp,
            /*new*/sstate_p,/*old*/sstate_pp
        ) ;
        amr::apply_boundary_conditions(state_p,sstate_p,state_pp,sstate_pp,dt,1.0) ;
        enforce_algebraic_constraints_after_bc(state_p) ;
        compute_auxiliary_quantities<eos_t>(state_p, sstate_p, aux) ;
        // set s2 = dt G(xi1)
        linop_apply(
            state_pp, state_pp, state,
            sstate_pp, sstate_pp, sstate,
            1/lambda,-1/lambda
        ) ;
        // set s  = y^n + dt/2 F(xi1)
        linop_apply(
            state, state, state_p, state_pp,
            sstate, sstate, sstate_p, sstate_pp,
            0.5,0.5,0.5
        ) ;
        // set s1 = yˆn + dt X(xi1) + (1-2 lambda) dt G(xi1)
        linop_apply(
            state_p, state_p, state_pp,
            sstate_p, sstate_p, sstate_pp,
            1.0, (1.0-2.0*lambda)
        ) ;
        // apply BC
        // For Sommerfeld: here we keep the BC frozen since
        //
        amr::apply_boundary_conditions(state_p,sstate_p,state_p,sstate_p,dt,0.0/*FIXME*/) ;
        enforce_algebraic_constraints_after_bc(state_p) ;
        // reset s2 = xi1
        linop_apply(
            state_pp, state_pp, state_p,
            sstate_pp, sstate_pp, sstate_p,
            (2.0-lambda), -1.0
        ) ;
        // solve xi2 = s1 + lambda dt G(xi2)
        advance_implicit_substep<eos_t>(
            t,dt,lambda,
            /*new*/state_pp,/*old*/state_p,
            /*new*/sstate_pp,/*old*/sstate_p
        );
        // add dt / 2 G(xi2) to s
        linop_apply(
            state, state, state_pp, state_p,
            sstate, sstate, sstate_pp, sstate_p,
            1.0, 1./(2*lambda), -1./(2*lambda)
        ) ;
        compute_auxiliary_quantities<eos_t>(state_pp, sstate_pp, aux) ;
        // set s = yˆn + dt/2 (F(xi1)+F(xi2)) == yˆ{n+1}
        advance_substep<eos_t>(
            t, dt, 0.5,
            /*new*/ state, /*old*/ state_pp,
            /*new*/ sstate, /*old*/ sstate_pp
        ) ;
        amr::apply_boundary_conditions(state,sstate,state_pp,sstate_pp,dt,0.5) ;
        enforce_algebraic_constraints_after_bc(state) ;
        compute_auxiliary_quantities<eos_t>(state, sstate, aux) ;
        /* done */
    } else if (tstepper == "imex232" || limited_ars) {
        if(limited_ars) {
#if defined(GRACE_M1_PAIR_KERNELS) && GRACE_M1_NU_SPECIES == 5 && !defined(GRACE_FREEZE_HYDRO) && !defined(GRACE_M1_PHOTONS)
            if(get_pair_treatment()!=pair_treatment_t::evolved ||
               get_muon_decay_treatment()!=muon_decay_treatment_t::spectral ||
               !get_param<bool>("m1","eas","pair_annihilation"))
                ERROR("The ARS limiter requires evolved pairs, pair annihilation and spectral or table decay");
#else
            ERROR("imex232_limited requires five species, pair kernels and evolving matter without photon transport");
#endif
        }
        // ARS(2,3,2) (Ascher, Ruuth & Spiteri 1997): 2 implicit solves, 3 explicit evaluations,
        // order 2, L-stable; the explicit part has RK3's stability polynomial.  advance_substep ADDS
        // c dt X(old) in place, so stage derivatives are buffer differences taken in the raw-stage hooks.
        double const g = ars_g ;
        // d=g gives a nonnegative transport combination without changing
        // the final weights or the two second-order stage times. Only the
        // original d gives the RK3 stability polynomial.
        double const d = ars_d ;
        double const c = (1.0-g)/g ;
        double const k = (1.0-g)/(1.0-d) ;
        auto& stage  = grace::variable_list::get().getstagingbuffer() ;
        auto& sstage = grace::variable_list::get().getstagstagingbuffer();
        auto s0 = stage[0] ; auto ss0 = sstage[0] ;
        auto r2 = stage[1] ; auto sr2 = sstage[1] ;
        // R1 = y + g dt X(y) (state_p enters as a copy of y);  r2 = y + d dtX(y)
        imex_explicit(g, state_p, state, sstate_p, sstate, false, [&] {
            linop_apply(r2, state, state_p, sr2, sstate, sstate_p, 1.0-d/g, d/g) ;
        }) ;
        // xi1 -> s0;  r2 and the y' accumulator (state) get (1-g) dtG(xi1), and
        // k*r2 is pre-subtracted so that adding k*R2 below leaves (1-g) dtX(xi1).
        imex_implicit(g, s0, state_p, ss0, sstate_p, [&] {
            linop_apply(r2, r2, s0, state_p, sr2, sr2, ss0, sstate_p, 1.0, c, -c) ;
            linop_apply(state, state, s0, state_p, sstate, sstate, ss0, sstate_p, 1.0, c, -c) ;
            linop_apply(state, state, r2, sstate, sstate, sr2, 1.0, -k) ;
#if defined(GRACE_M1_PAIR_KERNELS) && GRACE_M1_NU_SPECIES == 5 && !defined(GRACE_FREEZE_HYDRO) && !defined(GRACE_M1_PHOTONS)
            if(limited_ars && m1_is_active()) {
                // R1 is dead after this hook. Reuse its interior storage for
                // the raw collision exchange before auxiliary recovery of xi1.
                Kokkos::parallel_for("save_ars_exchange",
                    Kokkos::MDRangePolicy<Kokkos::Rank<GRACE_NSPACEDIM+1>,default_execution_space>(
                        {VEC(ngz,ngz,ngz),0},{VEC(nx+ngz,ny+ngz,nz+ngz),nq}),
                    KOKKOS_LAMBDA(VEC(int i,int j,int k),int q) {
                        auto const save=[&](int v) {
                            state_p(VEC(i,j,k),v,q)=s0(VEC(i,j,k),v,q)-state_p(VEC(i,j,k),v,q);
                        };
                        int const matter[]={DENS_,TAU_,SX_,SY_,SZ_,YESTAR_,YMUSTAR_};
                        for(int v:matter) save(v);
                        for(int a=0;a<5*GRACE_N_M1_VARS;++a) save(ERAD1_+a);
                    });
            }
#endif
        }) ;
        // R2 = r2 + (1-d) dt X(xi1)
        imex_explicit(1.0-d, r2, s0, sr2, ss0, false, [&] {
            linop_apply(state, state, r2, sstate, sstate, sr2, 1.0, k) ;
        }) ;
        // xi2 -> state_p;  + g dt G(xi2) = xi2 - R2
        imex_implicit(g, state_p, r2, sstate_p, sr2, [&] {
            linop_apply(state, state, state_p, r2, sstate, sstate, sstate_p, sr2, 1.0, 1.0, -1.0) ;
        }, s0) ;
        imex_explicit(g, state, state_p, sstate, sstate_p, true, [] {}) ;
    } else if (tstepper == "imex333" or tstepper == "imex343" ) {
        // ARS(3,4,3): 3 implicit solves, 4 explicit evaluations, order 3, L-stable, RK4 stability
        // polynomial; coefficients solved to full precision, bookkeeping as in imex232.  NOT SSP
        // (negative weights): overshoots on free-streaming M1 discontinuities -- prefer imex232 there.
        double const g   = 0.435866521508459 ;
        double const b1  = -1.5*g*g + 4.0*g - 0.25 ;
        double const b2  =  1.5*g*g - 5.0*g + 1.25 ;
        double const ai  = 0.5*(1.0-g) ;                 // implicit a32
        double const e32 = 0.39665437472560172 ;
        double const e43 = 0.55292914803593984 ;         // = e42
        double const e31 = 0.5*(1.0+g) - e32 ;
        double const e41 = 1.0 - 2.0*e43 ;
        auto& stage  = grace::variable_list::get().getstagingbuffer() ;
        auto& sstage = grace::variable_list::get().getstagstagingbuffer();
        auto s0 = stage[0] ; auto ss0 = sstage[0] ;
        auto r2 = stage[1] ; auto sr2 = sstage[1] ;
        auto r3 = stage[2] ; auto sr3 = sstage[2] ;
        // R1 = y + g dt X(y);  r2, r3 = y + (e31, e41) dtX(y)
        imex_explicit(g, state_p, state, sstate_p, sstate, false, [&] {
            linop_apply(r2, state, state_p, sr2, sstate, sstate_p, 1.0-e31/g, e31/g) ;
            linop_apply(r3, state, state_p, sr3, sstate, sstate_p, 1.0-e41/g, e41/g) ;
        }) ;
        // xi1 -> s0;  add the G(xi1) shares, pre-subtract the X(xi1) shares
        imex_implicit(g, s0, state_p, ss0, sstate_p, [&] {
            linop_apply(r2, r2, s0, state_p, sr2, sr2, ss0, sstate_p, 1.0, ai/g, -ai/g) ;
            linop_apply(r3, r3, s0, state_p, sr3, sr3, ss0, sstate_p, 1.0, b1/g, -b1/g) ;
            linop_apply(state, state, s0, state_p, sstate, sstate, ss0, sstate_p, 1.0, b1/g, -b1/g) ;
            linop_apply(r3, r3, r2, sr3, sr3, sr2, 1.0, -e43/e32) ;
            linop_apply(state, state, r2, sstate, sstate, sr2, 1.0, -b1/e32) ;
        }) ;
        // R2 = r2 + e32 dt X(xi1)
        imex_explicit(e32, r2, s0, sr2, ss0, false, [&] {
            linop_apply(r3, r3, r2, sr3, sr3, sr2, 1.0, e43/e32) ;
            linop_apply(state, state, r2, sstate, sstate, sr2, 1.0, b1/e32) ;
        }) ;
        // xi2 -> state_p;  add the G(xi2) shares, pre-subtract y's X(xi2) share
        imex_implicit(g, state_p, r2, sstate_p, sr2, [&] {
            linop_apply(r3, r3, state_p, r2, sr3, sr3, sstate_p, sr2, 1.0, b2/g, -b2/g) ;
            linop_apply(state, state, state_p, r2, sstate, sstate, sstate_p, sr2, 1.0, b2/g, -b2/g) ;
            linop_apply(state, state, r3, sstate, sstate, sr3, 1.0, -b2/e43) ;
        }) ;
        // R3 = r3 + e43 dt X(xi2)
        imex_explicit(e43, r3, state_p, sr3, sstate_p, false, [&] {
            linop_apply(state, state, r3, sstate, sstate, sr3, 1.0, b2/e43) ;
        }) ;
        // xi3 -> s0;  + g dt G(xi3) = xi3 - R3
        imex_implicit(g, s0, r3, ss0, sr3, [&] {
            linop_apply(state, state, s0, r3, sstate, sstate, ss0, sr3, 1.0, 1.0, -1.0) ;
        }) ;
        imex_explicit(g, state, s0, sstate, ss0, true, [] {}) ;
    } else {
        ERROR("Unrecognised time-stepper.") ;
    }
    Kokkos::deep_copy(state_p,state) ;
    grace::deep_copy(sstate_p,sstate) ;

    #if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_Z4
    // Fill Hamiltonian and momentum constraints once per full RK step.
    // Reuses Ricci/Γ̃/matter cached in _z4c_curv_scratch by the last set
    // of pre-kernels (matter/wave/conn) of this RK step — much cheaper
    // than rebuilding the whole geometry
    // pass.  Post-regrid / post-initial-data paths call the full
    // compute_constraint_violations() in their own files.
    compute_constraint_violations_fast() ;
    #endif
}

/**
 * @brief FOFC stage 3: tentative-update + bad-cell flag.
 *
 * Builds the hypothetical post-substep cons (new_state base + dt*dtfact*divF,
 * i.e. what add_fluxes_and_source_terms would add next) and dry-runs c2p at
 * every interior cell.  Cells where c2p would have floored / reset to
 * atmosphere are compacted atomically into the singleton's FOFC index lists
 * (q,i,j,k) and the per-substep count.  apply_fofc_correction then iterates
 * [0, count) and re-runs the surrounding fluxes with donor + LLF.
 *
 * Geometric sources are omitted from the tentative — they're tiny relative
 * to the flux artifacts FOFC is designed to catch.  Cell-centered B comes
 * from old_stag_state (CT hasn't run yet); metric from old_state, matching
 * the geometry compute_fluxes used.
 */
#ifdef GRACE_ENABLE_FOFC
// M1 atmosphere skip in flag_fofc_cells: 0 off, 1 neighbour at the floor, 2 whole stencil at the floor.
#ifndef GRACE_FOFC_M1_SKIP
#define GRACE_FOFC_M1_SKIP 2
#endif
template< typename eos_t >
void flag_fofc_cells(
    double const t, double const dt, double const dtfact
    , var_array_t& new_state
    , var_array_t& old_state
    , staggered_variable_arrays_t & new_stag_state
    , staggered_variable_arrays_t & old_stag_state
)
{
    using namespace grace ;
    using namespace Kokkos ;
    DECLARE_GRID_EXTENTS ;
    //**************************************************************************************************/
    // FOFC widens the flag range by one cell into the ghost zone on each axis
    // so that the boundary face between two same-level neighbors is
    // recomputed with donor+LLF from both sides using mirror-consistent
    // primitives (FOFC algorithm: arXiv:2409.10384).  The
    // widest reconstruction stencil for the widened FACE at j=ngz-1 spans
    // cells [j-3, j+2] = [ngz-4, ngz+1]; the leftmost (ngz-4 = 0) is the
    // outermost ghost cell, so we need ngz >= 4 for PPM/WENO5/WENOZ.
    ASSERT(ngz >= 4,
        "FOFC requires ngz >= 4 with PPM/WENO5/WENOZ recon (widened "
        "boundary face at j=ngz-1 reads cell ngz-4). Current ngz = " << ngz) ;
    #if GRACE_EMF_SCHEME == GRACE_EMF_SCHEME_UCT
        ASSERT(0, "FOFC is not supported with UCT due to the stencil involved in EMF evaluation.") ;
    #endif

    auto& idx      = grace::variable_list::get().getinvspacings() ;
    auto& fluxes   = grace::variable_list::get().getfluxesarray() ;
    auto& emf      = grace::variable_list::get().getemfarray() ;
    auto& fofc_faces    = grace::variable_list::get().getfofcfacetags() ;
    auto& fofc_edges    = grace::variable_list::get().getfofcedgetags() ;
    // Diagnostic: record the FOFC trigger per cell into the sticky-OR
    // aux(C2P_ERR_) field (bits C2P_FOFC_FLOORED / C2P_FOFC_DMP), so the
    // FOFC flag — and which path triggered it — is visible in c2p_err output.
    auto& aux           = grace::variable_list::get().getaux() ;

    auto eos      = eos::get().get_eos<eos_t>() ;
    auto atmo     = get_atmo_params() ;
    auto excision = get_excision_params() ;
    auto c2p_pars = get_c2p_params() ;
    auto fofc_pars = get_fofc_params() ;
    #ifdef GRACE_ENABLE_M1
    auto m1_atmo  = get_m1_atmo_params() ;   // radiation floor scale for the FOFC positivity test
    bool const fermi_fofc=get_param<bool>("m1","eas","fermi_fofc");
    #ifdef GRACE_M1_PAIR_KERNELS
    auto const moment_envelope=fermi_fofc && get_harry_table_mode()
        ? harry::get_harry_device_handle().envelope : harry::moment_envelope{};
    #endif
    #endif
    // Force c2p_is_lenient = true everywhere during the dry-run: a
    // Kokkos::abort would defeat FOFC's purpose, which is precisely to
    // catch tentative states the inversion can't handle.  alp_bh_thresh
    // above any realistic lapse triggers the lenient branch unconditionally.
    c2p_pars.alp_bh_thresh = 1e30 ;
    auto dcoords  = grace::coordinate_system::get().get_device_coord_system() ;
    // Density below which c2p resets a cell to atmosphere (same test as conservs_to_prims).
    double const rho_atmo_thr = atmo.rho_fl * (1.0 + atmo.atmo_tol) ;

    // Per-substep reset of the face/edge tag views.
    Kokkos::deep_copy(fofc_faces,    int{0}) ;
    Kokkos::deep_copy(fofc_edges,    int{0}) ;

    auto Bx = old_stag_state.face_staggered_fields_x ;
    auto By = old_stag_state.face_staggered_fields_y ;
    auto Bz = old_stag_state.face_staggered_fields_z ;

    // Widened by one ghost cell on each axis (vs. the original [ngz, nx+ngz)
    // interior-only range) so flagged ghost cells trigger boundary-face
    // recomputation from this rank's side.  The neighbor rank flags the
    // same physical cell as its own interior under deterministic local
    // computation from mirror-consistent ghost primitives, and rewrites
    // the same boundary face from its side with bit-identical LLF.
    // Launch-bounds switch: undefined leaves the policy and tile as-is.
#ifdef GRACE_FOFC_FLAG_LB
    auto fofc_flag_policy = MDRangePolicy<Rank<GRACE_NSPACEDIM+1>,GRACE_FOFC_FLAG_LB>(
          {VEC(ngz-1,ngz-1,ngz-1),0}
        , {VEC(nx+ngz+1,ny+ngz+1,nz+ngz+1),nq}
        , {VEC(16,4,4),1}
    ) ;
#else
    auto fofc_flag_policy = MDRangePolicy<Rank<GRACE_NSPACEDIM+1>>(
          {VEC(ngz-1,ngz-1,ngz-1),0}
        , {VEC(nx+ngz+1,ny+ngz+1,nz+ngz+1),nq}
    ) ;
#endif
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "flag_fofc_cells")
                , fofc_flag_policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        /************************************************************************************/
        grmhd_cons_array_t cons ;
        /************************************************************************************/
        // evol_hrsc_var_cc_idx [0..ENTROPYSTAR_] and GRMHD_CONS_LOC_INDICES
        // [DENSL..ENTSL] share order, so a single linear copy suffices.
        /************************************************************************************/
        for (int ivar = 0; ivar <= static_cast<int>(ENTROPYSTAR_); ++ivar) {
            cons[ivar] = new_state(VEC(i,j,k),ivar,q) + dt * dtfact * (
                EXPR(   ( fluxes(VEC(i,j,k)  ,ivar,0,q) - fluxes(VEC(i+1,j,k),ivar,0,q) ) * idx(0,q)
                    , + ( fluxes(VEC(i,j,k)  ,ivar,1,q) - fluxes(VEC(i,j+1,k),ivar,1,q) ) * idx(1,q)
                    , + ( fluxes(VEC(i,j,k)  ,ivar,2,q) - fluxes(VEC(i,j,k+1),ivar,2,q) ) * idx(2,q))
            ) ;
        }
        /************************************************************************************/

        /************************************************************************************/
        // Tentative post-CT face B values for the c2p dry-run.  Same FD as the
        // production CT update (see ct_update_B*_face in grmhd_helpers.hh);
        // factored to keep this kernel and apply_fofc_correction in sync.
        double const dt_eff = dt * dtfact ;
        double const Bxi  = ct_update_Bx_face(Bx, emf, idx, VEC(i,   j, k), q, dt_eff) ;
        double const Bxip = ct_update_Bx_face(Bx, emf, idx, VEC(i+1, j, k), q, dt_eff) ;
        double const Byj  = ct_update_By_face(By, emf, idx, VEC(i, j,   k), q, dt_eff) ;
        double const Byjp = ct_update_By_face(By, emf, idx, VEC(i, j+1, k), q, dt_eff) ;
        double const Bzk  = ct_update_Bz_face(Bz, emf, idx, VEC(i, j, k  ), q, dt_eff) ;
        double const Bzkp = ct_update_Bz_face(Bz, emf, idx, VEC(i, j, k+1), q, dt_eff) ;
        cons[BSXL] = 0.5 * ( Bxi + Bxip ) ;
        cons[BSYL] = 0.5 * ( Byj + Byjp ) ;
        cons[BSZL] = 0.5 * ( Bzk + Bzkp ) ;
        /************************************************************************************/

        /************************************************************************************/
        // Discrete maximum principle (Jacobs+2025, Zanotti+2015).
        // Flag the cell when the tentative D or E lies outside the 27-cell
        // neighborhood [min/dmp_M, max*dmp_M] window of the base state.
        // Catches "thin air" extrema (e.g. dissipative LLF leakage into
        // atmospheric cells) that satisfy a lenient c2p but are clearly
        // unphysical.
        //
        // The energy variable is the SIGN-DEFINITE total energy E = tau + D,
        // NOT tau. tau = sqrt(g)(rho h W^2 - p) - D is energy-minus-rest-mass
        // and goes NEGATIVE wherever eps < 0 (the entire cold atmosphere). The
        // multiplicative window [min/M, max*M] only widens for positive
        // quantities: for negative tau, M*vmax sits BELOW vmax, inverting the
        // window so every cold-atmosphere cell trivially trips it (blanket
        // false-positive). E = tau + D > 0 always, so the principle is
        // well-posed and reduces to the intended 20% band. D and E share the
        // cons/new_state index order with DENS_/TAU_.
        bool dmp_violated = false ;
        if (fofc_pars.dmp_enable) {
            double const inv_M = 1.0 / fofc_pars.dmp_M ;
            for (int n = 0; n < 2; ++n) {  // n=0: D ; n=1: E = tau + D
                double vmax = -std::numeric_limits<double>::max() ;
                double vmin =  std::numeric_limits<double>::max() ;
                for (int kt = -1; kt <= 1; ++kt) {
                    for (int jt = -1; jt <= 1; ++jt) {
                        for (int it = -1; it <= 1; ++it) {
                            double const Dn =
                                new_state(VEC(i+it, j+jt, k+kt), DENS_, q) ;
                            double const v = (n == 0) ? Dn
                                : Dn + new_state(VEC(i+it, j+jt, k+kt), TAU_, q) ;
                            vmax = Kokkos::fmax(vmax, v) ;
                            vmin = Kokkos::fmin(vmin, v) ;
                        }
                    }
                }
                double const test = (n == 0) ? cons[DENS_]
                                             : cons[DENS_] + cons[TAU_] ;
                if (test > fofc_pars.dmp_M * vmax || test < vmin * inv_M) {
                    dmp_violated = true ;
                    break ;
                }
            }
        }
        /************************************************************************************/

        /************************************************************************************/
        metric_array_t metric ;
        FILL_METRIC_ARRAY(metric, old_state, q, VEC(i,j,k)) ;

        double rtp[3] ;
        dcoords.get_physical_coordinates_sph(i,j,k,q,rtp) ;

        double const D_tent = cons[DENSL] / metric.sqrtg() ;   // the dry run rescales cons in place

        grmhd_prims_array_t prims{} ;
        c2p_err_t c2p_errors ;
        bool const floored = conservs_to_prims<eos_t>(
            cons, prims, metric, eos,
            atmo, excision, c2p_pars, rtp,
            c2p_errors, true /* dry run */) ;
        /************************************************************************************/
        if (floored || dmp_violated) {
            // Diagnostic: stamp the FOFC trigger into the sticky-OR c2p_err
            // field for this cell.  One thread per (i,j,k,q) here, so a plain
            // read-modify-write is race-free (unlike the shared face/edge tags
            // below, which need atomics).  Bits survive to output because the
            // production c2p only OR-accumulates into aux(C2P_ERR_).
            uint64_t fofc_bits =
                  (floored      ? (uint64_t{1} << c2p_err_enum_t::C2P_FOFC_FLOORED) : uint64_t{0})
                | (dmp_violated ? (uint64_t{1} << c2p_err_enum_t::C2P_FOFC_DMP)     : uint64_t{0}) ;
            uint64_t prev_err = static_cast<uint64_t>(aux(VEC(i,j,k), C2P_ERR_, q)) ;
            aux(VEC(i,j,k), C2P_ERR_, q) = static_cast<double>(prev_err | fofc_bits) ;

            // Quiet cell: atmosphere before and after the substep, it is reset whatever its fluxes.
            // It tags only the faces it shares with matter; any other cell tags all 6 faces.
            bool const quiet = !dmp_violated && D_tent < rho_atmo_thr
                && new_state(VEC(i,j,k),DENS_,q) < rho_atmo_thr * metric.sqrtg() ;
            auto const tag = [&] (VEC(int fi,int fj,int fk), int dir, VEC(int ni,int nj,int nk)) {
                if ( !quiet || aux(VEC(ni,nj,nk),RHO_,q) >= rho_atmo_thr )
                    Kokkos::atomic_or(&fofc_faces(VEC(fi,fj,fk), dir, q), int8_t{1}) ;
            } ;
            tag(VEC(i,  j,  k  ), 0, VEC(i-1,j,  k  )) ;  // -x face, neighbour across it
            tag(VEC(i+1,j,  k  ), 0, VEC(i+1,j,  k  )) ;  // +x face
            tag(VEC(i,  j,  k  ), 1, VEC(i,  j-1,k  )) ;  // -y
            tag(VEC(i,  j+1,k  ), 1, VEC(i,  j+1,k  )) ;  // +y
            tag(VEC(i,  j,  k  ), 2, VEC(i,  j,  k-1)) ;  // -z
            tag(VEC(i,  j,  k+1), 2, VEC(i,  j,  k+1)) ;  // +z

#ifdef GRACE_FOFC_CORRECT_EMF
            // 12 edges touching cell (i,j,k):  only flagged when the CT edge-EMF
            // recompute is compiled in (legacy; breaks discrete symmetry).
            // E^x parallel to x-axis at the 4 (j,k) corners of the cell
            Kokkos::atomic_or(&fofc_edges(VEC(i,j,  k  ), 0, q), int8_t{1});
            Kokkos::atomic_or(&fofc_edges(VEC(i,j+1,k  ), 0, q), int8_t{1});
            Kokkos::atomic_or(&fofc_edges(VEC(i,j,  k+1), 0, q), int8_t{1});
            Kokkos::atomic_or(&fofc_edges(VEC(i,j+1,k+1), 0, q), int8_t{1});
            // E^y parallel to y-axis at the 4 (i,k) corners
            Kokkos::atomic_or(&fofc_edges(VEC(i,  j,k  ), 1, q), int8_t{1});
            Kokkos::atomic_or(&fofc_edges(VEC(i+1,j,k  ), 1, q), int8_t{1});
            Kokkos::atomic_or(&fofc_edges(VEC(i,  j,k+1), 1, q), int8_t{1});
            Kokkos::atomic_or(&fofc_edges(VEC(i+1,j,k+1), 1, q), int8_t{1});
            // E^z parallel to z-axis at the 4 (i,j) corners
            Kokkos::atomic_or(&fofc_edges(VEC(i,  j,  k), 2, q), int8_t{1});
            Kokkos::atomic_or(&fofc_edges(VEC(i+1,j,  k), 2, q), int8_t{1});
            Kokkos::atomic_or(&fofc_edges(VEC(i,  j+1,k), 2, q), int8_t{1});
            Kokkos::atomic_or(&fofc_edges(VEC(i+1,j+1,k), 2, q), int8_t{1});
#endif
        }
        /************************************************************************************/

        /************************************************************************************/
        #if defined(GRACE_ENABLE_M1) && GRACE_M1_NU_SPECIES >= 1
        // Radiation positivity (M1-aware FOFC): per species, predict the
        // tentative cell-centre E,N after the full flux divergence (same dt and
        // divF as add_fluxes_and_source_terms) and tag the 6 touching faces with
        // a per-species bit when either would fall below the densitized floor.
        // bit 0 = hydro (set above); bit (s+1) = M1 species s.  No edge tags --
        // M1 has no constrained transport.  Neutrino species only (photon-only builds
        // have no ERAD1_).
        {
            // Match compute_auxiliaries' reset thresholds exactly: it fires at
            // (1+atmo_tol)*floor, so tagging at the bare floor leaves a blind
            // band whose cells get reset without FOFC ever going first-order.
            double const sg_tol = metric.sqrtg() * (1.0 + m1_atmo.atmo_tol) ;
            double const E_atmo_cons = m1_atmo.E_floor(rtp[0]) * sg_tol ;
            double const N_atmo_cons = m1_atmo.N_floor(rtp[0]) * sg_tol ;
            for (int s = 0; s < GRACE_M1_NU_SPECIES; ++s) {
                int const iE = ERAD1_ + s*GRACE_N_M1_VARS ;
                int const iN = NRAD1_ + s*GRACE_N_M1_VARS ;
                double const E_tent = new_state(VEC(i,j,k),iE,q) + dt*dtfact*(
                    EXPR( ( fluxes(VEC(i,j,k),iE,0,q)-fluxes(VEC(i+1,j,k),iE,0,q) )*idx(0,q)
                        , + ( fluxes(VEC(i,j,k),iE,1,q)-fluxes(VEC(i,j+1,k),iE,1,q) )*idx(1,q)
                        , + ( fluxes(VEC(i,j,k),iE,2,q)-fluxes(VEC(i,j,k+1),iE,2,q) )*idx(2,q))) ;
                double const N_tent = new_state(VEC(i,j,k),iN,q) + dt*dtfact*(
                    EXPR( ( fluxes(VEC(i,j,k),iN,0,q)-fluxes(VEC(i+1,j,k),iN,0,q) )*idx(0,q)
                        , + ( fluxes(VEC(i,j,k),iN,1,q)-fluxes(VEC(i,j+1,k),iN,1,q) )*idx(1,q)
                        , + ( fluxes(VEC(i,j,k),iN,2,q)-fluxes(VEC(i,j,k+1),iN,2,q) )*idx(2,q))) ;
                bool const below_floor=E_tent < E_atmo_cons || N_tent < N_atmo_cons;
                bool needs_correction=below_floor;
                #ifdef GRACE_M1_PAIR_KERNELS
                if(fermi_fofc && !needs_correction) {
                    m1_prims_array_t predicted{};
                    predicted[ERADL]=E_tent/metric.sqrtg();
                    predicted[NRADL]=N_tent/metric.sqrtg();
                    predicted[ZXL]=aux(VEC(i,j,k),ZVECX_,q);
                    predicted[ZYL]=aux(VEC(i,j,k),ZVECY_,q);
                    predicted[ZZL]=aux(VEC(i,j,k),ZVECZ_,q);
                    for(int component=0;component<3;++component) {
                        int const field=FRADX1_+s*GRACE_N_M1_VARS+component;
                        double const flux_update=EXPR(
                            (fluxes(VEC(i,j,k),field,0,q)-fluxes(VEC(i+1,j,k),field,0,q))*idx(0,q),
                            +(fluxes(VEC(i,j,k),field,1,q)-fluxes(VEC(i,j+1,k),field,1,q))*idx(1,q),
                            +(fluxes(VEC(i,j,k),field,2,q)-fluxes(VEC(i,j,k+1),field,2,q))*idx(2,q));
                        predicted[FXL+component]=(new_state(VEC(i,j,k),field,q)+dt*dtfact*flux_update)/metric.sqrtg();
                    }
                    double const multiplicity=GRACE_M1_NU_SPECIES==5 ? (s==4?2:1) : (s==2?4:1);
                    needs_correction=!pairs::fermi_moments_admissible(predicted,metric,multiplicity,moment_envelope);
                }
                #endif
                if (needs_correction) {
                    int const bit = 1 << (s + 1) ;
                    // Quiet cell: at the radiation floor before and after, it is reset whatever its fluxes.
                    // It skips a face whose other cells are at the floor too (2x covers the radial floor slope):
                    // the neighbour (GRACE_FOFC_M1_SKIP 1) or all cells the reconstruction reads, 3 a side (2).
                    bool const quiet = (GRACE_FOFC_M1_SKIP > 0) && below_floor
                        && new_state(VEC(i,j,k),iE,q) <= E_atmo_cons && new_state(VEC(i,j,k),iN,q) <= N_atmo_cons ;
                    auto const at_floor = [&] (VEC(int ni,int nj,int nk)) {
                        return new_state(VEC(ni,nj,nk),iE,q) <= 2.0*E_atmo_cons
                            && new_state(VEC(ni,nj,nk),iN,q) <= 2.0*N_atmo_cons ;
                    } ;
                    auto const tag = [&] (VEC(int fi,int fj,int fk), int dir, int sgn) {
                        bool skip = quiet ;
                        for ( int m = (GRACE_FOFC_M1_SKIP == 2 ? -2 : 1); skip && m <= (GRACE_FOFC_M1_SKIP == 2 ? 3 : 1); ++m )
                            if ( m != 0 ) skip = at_floor(VEC( i + sgn*m*utils::delta(0,dir)
                                                             , j + sgn*m*utils::delta(1,dir)
                                                             , k + sgn*m*utils::delta(2,dir) )) ;
                        if ( !skip ) Kokkos::atomic_or(&fofc_faces(VEC(fi,fj,fk), dir, q), bit) ;
                    } ;
                    tag(VEC(i,  j,  k  ), 0, -1) ;   // face on the -x side of the cell
                    tag(VEC(i+1,j,  k  ), 0, +1) ;
                    tag(VEC(i,  j,  k  ), 1, -1) ;
                    tag(VEC(i,  j+1,k  ), 1, +1) ;
                    tag(VEC(i,  j,  k  ), 2, -1) ;
                    tag(VEC(i,  j,  k+1), 2, +1) ;
                }
            }
        }
        #endif
        /************************************************************************************/
    }) ;

}

template< typename eos_t >
void apply_fofc_correction(
    double const t, double const dt, double const dtfact
    , var_array_t& new_state
    , var_array_t& old_state
    , staggered_variable_arrays_t & new_stag_state
    , staggered_variable_arrays_t & old_stag_state
)
{
    using namespace grace ;
    using namespace Kokkos ;
    DECLARE_GRID_EXTENTS ;
    //**************************************************************************************************/
    // fetch some stuff
    auto& idx     = grace::variable_list::get().getinvspacings() ;
    auto& dx      = grace::variable_list::get().getspacings() ;
    auto& fluxes  = grace::variable_list::get().getfluxesarray() ;
    auto& emf     = grace::variable_list::get().getemfarray() ;
    auto& aux     = grace::variable_list::get().getaux()     ;
    #if GRACE_EMF_SCHEME == GRACE_EMF_SCHEME_GS
    auto& Eface  = grace::variable_list::get().getefarray() ;
    auto& Ecenter  = grace::variable_list::get().getecarray() ;
    #else
    ASSERT(0, "Should have been caught earlier, FOFC and UCT are incompatible.") ;
    #endif
    auto& fofc_faces = grace::variable_list::get().getfofcfacetags() ;
#ifdef GRACE_FOFC_CORRECT_EMF
    auto& fofc_edges = grace::variable_list::get().getfofcedgetags() ;
#endif
    //**************************************************************************************************/
    using recon_t   = donor_cell_reconstructor_t ;
    using riemann_t = llf_riemann_tag_t ;
    //**************************************************************************************************/
    auto eos = eos::get().get_eos<eos_t>() ;
    grmhd_equations_system_t<eos_t>
        grmhd_eq_system(eos,old_state,old_stag_state,aux) ;
    #ifdef GRACE_ENABLE_M1
    // M1-aware FOFC: recompute flagged faces' radiation fluxes first-order
    // (donor cell + HLLE) per species, gated by the per-species bits packed
    // into the shared face tag (bit 0 = hydro, bit s+1 = species s).  Eface IS
    // the GS getefarray(). M1 uses its dedicated conserved-input donor path:
    // compute_fluxes has already undone the temporary E, N/E, F/E encoding.
    m1_equations_system_t m1_eq_system(old_state,old_stag_state,aux) ;
    bool const m1_on = m1_is_active() ;   // captured by value into the kernels below
    #endif

    // Hydro and M1 recomputes are SEPARATE launches, mirroring the main flux
    // pass.  Fused into one lambda, the inlined hydro flux (4D EOS with muons)
    // plus every species' M1 flux overran the register budget and spilled past
    // the scratch aperture on MI300A (HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION
    // with muons and >= 3 species).  The hydro launch takes the same
    // LaunchBounds<256,2> as compute_grmhd_*_flux, for the same reason.
    // Tagged sweep: each flagged face is visited exactly once in fixed grid
    // order, so the corrected fluxes do not depend on launch scheduling.
    // Ranges reproduce the old compaction guards; tile product == 256.
    #ifdef GRACE_NO_LB
    using fofc_sweep_policy_t = MDRangePolicy< Rank<GRACE_NSPACEDIM+1> > ;
    #else
    using fofc_sweep_policy_t = MDRangePolicy< Rank<GRACE_NSPACEDIM+1>, Kokkos::LaunchBounds<256, 2> > ;
    #endif
    fofc_sweep_policy_t x_faces( {VEC(ngz,  ngz-1,ngz-1),0}, {VEC(nx+ngz+1,ny+ngz+1,nz+ngz+1),nq}, {VEC(16,4,4),1} ) ;
    fofc_sweep_policy_t y_faces( {VEC(ngz-1,ngz,  ngz-1),0}, {VEC(nx+ngz+1,ny+ngz+1,nz+ngz+1),nq}, {VEC(16,4,4),1} ) ;
    fofc_sweep_policy_t z_faces( {VEC(ngz-1,ngz-1,ngz  ),0}, {VEC(nx+ngz+1,ny+ngz+1,nz+ngz+1),nq}, {VEC(16,4,4),1} ) ;
    // DEBUG: per-direction control of the FOFC flux correction, to isolate
    // which directional loop breaks discrete symmetry.  Select with
    //   cmake -DGRACE_FOFC_CORRECTION_DIRS=xyz  (normal; the default)
    //   cmake -DGRACE_FOFC_CORRECTION_DIRS=y    (only y-faces corrected)
    //   cmake -DGRACE_FOFC_CORRECTION_DIRS=""   (flag, but never correct)
#ifdef GRACE_FOFC_CORRECT_X
    #ifndef GRACE_FREEZE_HYDRO
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "correct_x_fluxes_fofc"), x_faces
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        if ( !(fofc_faces(VEC(i,j,k),0,q) & 1) ) return ;   // bit 0 = hydro
        grmhd_eq_system.template compute_x_flux<recon_t,riemann_t>(q,i,j,k, fluxes, Eface, dx, dt, dtfact) ;
    }) ;
    #endif
    #ifdef GRACE_ENABLE_M1
    if ( m1_on )   // M1 activation trigger: idle M1 recomputes no radiation flux
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "correct_x_M1_fluxes_fofc"), x_faces
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        int const m = fofc_faces(VEC(i,j,k),0,q) ;   // bit s+1 = species s
        if ( !(m >> 1) ) return ;
        if ( m & (1<<1) ) m1_eq_system.template compute_fofc_flux<0,0>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #if GRACE_M1_NU_SPECIES >= 3
        if ( m & (1<<2) ) m1_eq_system.template compute_fofc_flux<0,1>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        if ( m & (1<<3) ) m1_eq_system.template compute_fofc_flux<0,2>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #endif
        #if GRACE_M1_NU_SPECIES >= 5
        if ( m & (1<<4) ) m1_eq_system.template compute_fofc_flux<0,3>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        if ( m & (1<<5) ) m1_eq_system.template compute_fofc_flux<0,4>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #endif
        #ifdef GRACE_M1_PHOTONS
        if ( m & (1<<(M1_PHOTON_SPECIES+1)) ) m1_eq_system.template compute_fofc_flux<0,M1_PHOTON_SPECIES>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #endif
    }) ;
    #endif
#endif // GRACE_FOFC_CORRECT_X
#ifdef GRACE_FOFC_CORRECT_Y
    #ifndef GRACE_FREEZE_HYDRO
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "correct_y_fluxes_fofc"), y_faces
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        if ( !(fofc_faces(VEC(i,j,k),1,q) & 1) ) return ;   // bit 0 = hydro
        grmhd_eq_system.template compute_y_flux<recon_t,riemann_t>(q,i,j,k, fluxes, Eface, dx, dt, dtfact) ;
    }) ;
    #endif
    #ifdef GRACE_ENABLE_M1
    if ( m1_on )   // M1 activation trigger: idle M1 recomputes no radiation flux
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "correct_y_M1_fluxes_fofc"), y_faces
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        int const m = fofc_faces(VEC(i,j,k),1,q) ;   // bit s+1 = species s
        if ( !(m >> 1) ) return ;
        if ( m & (1<<1) ) m1_eq_system.template compute_fofc_flux<1,0>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #if GRACE_M1_NU_SPECIES >= 3
        if ( m & (1<<2) ) m1_eq_system.template compute_fofc_flux<1,1>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        if ( m & (1<<3) ) m1_eq_system.template compute_fofc_flux<1,2>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #endif
        #if GRACE_M1_NU_SPECIES >= 5
        if ( m & (1<<4) ) m1_eq_system.template compute_fofc_flux<1,3>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        if ( m & (1<<5) ) m1_eq_system.template compute_fofc_flux<1,4>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #endif
        #ifdef GRACE_M1_PHOTONS
        if ( m & (1<<(M1_PHOTON_SPECIES+1)) ) m1_eq_system.template compute_fofc_flux<1,M1_PHOTON_SPECIES>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #endif
    }) ;
    #endif
#endif // GRACE_FOFC_CORRECT_Y
#ifdef GRACE_FOFC_CORRECT_Z
    #ifndef GRACE_FREEZE_HYDRO
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "correct_z_fluxes_fofc"), z_faces
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        if ( !(fofc_faces(VEC(i,j,k),2,q) & 1) ) return ;   // bit 0 = hydro
        grmhd_eq_system.template compute_z_flux<recon_t,riemann_t>(q,i,j,k, fluxes, Eface, dx, dt, dtfact) ;
    }) ;
    #endif
    #ifdef GRACE_ENABLE_M1
    if ( m1_on )   // M1 activation trigger: idle M1 recomputes no radiation flux
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "correct_z_M1_fluxes_fofc"), z_faces
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        int const m = fofc_faces(VEC(i,j,k),2,q) ;   // bit s+1 = species s
        if ( !(m >> 1) ) return ;
        if ( m & (1<<1) ) m1_eq_system.template compute_fofc_flux<2,0>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #if GRACE_M1_NU_SPECIES >= 3
        if ( m & (1<<2) ) m1_eq_system.template compute_fofc_flux<2,1>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        if ( m & (1<<3) ) m1_eq_system.template compute_fofc_flux<2,2>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #endif
        #if GRACE_M1_NU_SPECIES >= 5
        if ( m & (1<<4) ) m1_eq_system.template compute_fofc_flux<2,3>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        if ( m & (1<<5) ) m1_eq_system.template compute_fofc_flux<2,4>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #endif
        #ifdef GRACE_M1_PHOTONS
        if ( m & (1<<(M1_PHOTON_SPECIES+1)) ) m1_eq_system.template compute_fofc_flux<2,M1_PHOTON_SPECIES>(q,VEC(i,j,k), fluxes, dx, dt, dtfact) ;
        #endif
    }) ;
    #endif
#endif // GRACE_FOFC_CORRECT_Z

#if defined(GRACE_FOFC_CORRECT_EMF) && (defined(GRACE_FOFC_CORRECT_X) || defined(GRACE_FOFC_CORRECT_Y) || defined(GRACE_FOFC_CORRECT_Z))
    // Recompute the GS edge EMF on every flagged edge using the (partly
    // updated) Eface / Ecenter / fluxes.  Same arithmetic as compute_emfs
    // — see gs_edge_emf_{x,y,z} in grmhd_helpers.hh for the discretization.
    // LEGACY: this partial (flagged-only) recompute breaks bit-exact discrete
    // symmetry; compiled out by default (hydro-only FOFC keeps the main-pass EMF).
    fofc_sweep_policy_t yz_edges( {VEC(ngz,ngz,ngz),0}, {VEC(nx+ngz,  ny+ngz+1,nz+ngz+1),nq}, {VEC(16,4,4),1} ) ;
    fofc_sweep_policy_t xz_edges( {VEC(ngz,ngz,ngz),0}, {VEC(nx+ngz+1,ny+ngz,  nz+ngz+1),nq}, {VEC(16,4,4),1} ) ;
    fofc_sweep_policy_t xy_edges( {VEC(ngz,ngz,ngz),0}, {VEC(nx+ngz+1,ny+ngz+1,nz+ngz  ),nq}, {VEC(16,4,4),1} ) ;
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "correct_yz_edge_fofc"), yz_edges
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        if ( !fofc_edges(i,j,k,0,q) ) return ;
        emf(i,j,k,0,q) = gs_edge_emf_x(Eface, Ecenter, fluxes, VEC(i,j,k), q) ;
    }) ;
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "correct_xz_edge_fofc"), xz_edges
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        if ( !fofc_edges(i,j,k,1,q) ) return ;
        emf(i,j,k,1,q) = gs_edge_emf_y(Eface, Ecenter, fluxes, VEC(i,j,k), q) ;
    }) ;
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "correct_xy_edge_fofc"), xy_edges
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        if ( !fofc_edges(i,j,k,2,q) ) return ;
        emf(i,j,k,2,q) = gs_edge_emf_z(Eface, Ecenter, fluxes, VEC(i,j,k), q) ;
    }) ;
#endif // GRACE_FOFC_CORRECT_EMF
}
#endif // GRACE_ENABLE_FOFC

template< typename eos_t >
void compute_fluxes(
    double const t, double const dt, double const dtfact
    , var_array_t& new_state
    , var_array_t& old_state
    , staggered_variable_arrays_t & new_stag_state
    , staggered_variable_arrays_t & old_stag_state
)
{
    using namespace grace ;
    using namespace Kokkos ;
    DECLARE_GRID_EXTENTS ;
    //**************************************************************************************************/
    // fetch some stuff
    auto& idx     = grace::variable_list::get().getinvspacings() ;
    auto& dx     = grace::variable_list::get().getspacings() ;
    auto& fluxes  = grace::variable_list::get().getfluxesarray() ;
    auto& aux     = grace::variable_list::get().getaux()     ;
    #if GRACE_EMF_SCHEME == GRACE_EMF_SCHEME_GS
    auto& vbar  = grace::variable_list::get().getefarray() ;
    #else
    auto& vbar  = grace::variable_list::get().getvbararray() ;
    #endif
    //**************************************************************************************************/
    // construct grmhd object
    using recon_t = GRACE_RECONSTRUCTION_T ;
    auto eos = eos::get().get_eos<eos_t>() ;
    grmhd_equations_system_t<eos_t>
        grmhd_eq_system(eos,old_state,old_stag_state,aux) ;
    //**************************************************************************************************/
    #ifdef GRACE_ENABLE_M1
    m1_equations_system_t m1_eq_system(old_state,old_stag_state,aux) ;
    // normalize
    auto m1_norm_policy =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(0,0,0),0}
            , {VEC(nx+2*ngz,ny+2*ngz,nz+2*ngz),nq}
        ) ;
    // M1 reconstructor from GRACE_M1_RECONSTRUCTION (MC2 by default, as before; MP5 and WENOZ selectable).
    // MC2 clips the even quantities at reflection planes (mirror plateau) and starves the first cell layer.
    using m1_recon_t = GRACE_M1_RECONSTRUCTION_T ;
    if ( m1_is_active() )   // M1 activation trigger
    parallel_for(
          GRACE_EXECUTION_TAG("evol", "m1_normalize_conservs")
        , m1_norm_policy
        , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
            metric_array_t metric ;
            FILL_METRIC_ARRAY(metric,old_state,q,VEC(i,j,k)) ;
            #if GRACE_M1_NU_SPECIES >= 1
            old_state(VEC(i,j,k),NRAD1_,q)  /=  old_state(VEC(i,j,k),ERAD1_,q);
            old_state(VEC(i,j,k),FRADX1_,q) /=  old_state(VEC(i,j,k),ERAD1_,q);
            old_state(VEC(i,j,k),FRADY1_,q) /=  old_state(VEC(i,j,k),ERAD1_,q);
            old_state(VEC(i,j,k),FRADZ1_,q) /=  old_state(VEC(i,j,k),ERAD1_,q);
            old_state(VEC(i,j,k),ERAD1_,q)  /= metric.sqrtg() ;
            #endif
            #if GRACE_M1_NU_SPECIES >= 3
            old_state(VEC(i,j,k),NRAD2_,q)  /=  old_state(VEC(i,j,k),ERAD2_,q);
            old_state(VEC(i,j,k),FRADX2_,q) /=  old_state(VEC(i,j,k),ERAD2_,q);
            old_state(VEC(i,j,k),FRADY2_,q) /=  old_state(VEC(i,j,k),ERAD2_,q);
            old_state(VEC(i,j,k),FRADZ2_,q) /=  old_state(VEC(i,j,k),ERAD2_,q);
            old_state(VEC(i,j,k),ERAD2_,q)  /= metric.sqrtg() ;

            old_state(VEC(i,j,k),NRAD3_,q)  /=  old_state(VEC(i,j,k),ERAD3_,q);
            old_state(VEC(i,j,k),FRADX3_,q) /=  old_state(VEC(i,j,k),ERAD3_,q);
            old_state(VEC(i,j,k),FRADY3_,q) /=  old_state(VEC(i,j,k),ERAD3_,q);
            old_state(VEC(i,j,k),FRADZ3_,q) /=  old_state(VEC(i,j,k),ERAD3_,q);
            old_state(VEC(i,j,k),ERAD3_,q)  /= metric.sqrtg() ;
            #endif
            #if GRACE_M1_NU_SPECIES >= 5
            old_state(VEC(i,j,k),NRAD4_,q)  /=  old_state(VEC(i,j,k),ERAD4_,q);
            old_state(VEC(i,j,k),FRADX4_,q) /=  old_state(VEC(i,j,k),ERAD4_,q);
            old_state(VEC(i,j,k),FRADY4_,q) /=  old_state(VEC(i,j,k),ERAD4_,q);
            old_state(VEC(i,j,k),FRADZ4_,q) /=  old_state(VEC(i,j,k),ERAD4_,q);
            old_state(VEC(i,j,k),ERAD4_,q)  /= metric.sqrtg() ;

            old_state(VEC(i,j,k),NRAD5_,q)  /=  old_state(VEC(i,j,k),ERAD5_,q);
            old_state(VEC(i,j,k),FRADX5_,q) /=  old_state(VEC(i,j,k),ERAD5_,q);
            old_state(VEC(i,j,k),FRADY5_,q) /=  old_state(VEC(i,j,k),ERAD5_,q);
            old_state(VEC(i,j,k),FRADZ5_,q) /=  old_state(VEC(i,j,k),ERAD5_,q);
            old_state(VEC(i,j,k),ERAD5_,q)  /= metric.sqrtg() ;
            #endif
            //TODO Check if Photons are correctly implemented
            #ifdef GRACE_M1_PHOTONS
            old_state(VEC(i,j,k),NRADPH_,q)  /=  old_state(VEC(i,j,k),ERADPH_,q);
            old_state(VEC(i,j,k),FRADXPH_,q) /=  old_state(VEC(i,j,k),ERADPH_,q);
            old_state(VEC(i,j,k),FRADYPH_,q) /=  old_state(VEC(i,j,k),ERADPH_,q);
            old_state(VEC(i,j,k),FRADZPH_,q) /=  old_state(VEC(i,j,k),ERADPH_,q);
            old_state(VEC(i,j,k),ERADPH_,q)  /= metric.sqrtg() ;
            #endif
        }
    ) ;
    #endif
    //**************************************************************************************************/
    // loop ranges: extended for mhd (need vbar at faces for emf)
    //
    // Launch-bounds note: the WENO5 reconstruction + HLL/LLF flux mix pushes
    // these kernels past 128 VGPR under the default heuristic, so the compiler
    // spills ~1.5-2 KB/thread to scratch.  LaunchBounds<256, 2> lifts the cap
    // to ~256 VGPR (2 waves/EU instead of 4) in exchange for half the latency
    // hiding; worthwhile because the kernels are compute-heavy (WENO smoothness
    // indicators, Riemann branches) rather than bandwidth-bound.  Tile product
    // must match MaxThreadsPerBlock or HIP silently rejects the launch — see
    // z4c_update notes below.
    #ifndef GRACE_FLUX_LB
      #define GRACE_FLUX_LB Kokkos::LaunchBounds<256, 2>
    #endif
    // GRACE_LB_ARG expands to ", <LB>" or to nothing, depending on whether
    // the active perf-tuning header asked us to drop launch_bounds entirely
    // (GRACE_NO_LB).  Letting the policy template omit the LaunchBounds
    // parameter is preferable to passing LaunchBounds<0,0>, whose behaviour
    // is unspecified by NVIDIA's CUDA C++ Programming Guide.
    #ifdef GRACE_NO_LB
      #define GRACE_LB_ARG(LB) /* no launch bounds */
    #else
      #define GRACE_LB_ARG(LB) , LB
    #endif
    using flux_policy_t =
        MDRangePolicy< Rank<GRACE_NSPACEDIM+1> GRACE_LB_ARG(GRACE_FLUX_LB) > ;
    // FOFC widening: compute one extra HO flux on each side of the interior
    // so that the FOFC test at one ghost cell deep on each axis has a valid
    // F(i)/F(i+1) pair.  Requires ngz >= recon_half_width + 1 (4 for
    // WENO5/WENOZ/PPM, runtime-checked in flag_fofc_cells).
    flux_policy_t flux_x_policy_mhd (
              {VEC(ngz-1,0,0),0}
            , {VEC(nx+ngz+2,ny+2*ngz,nz+2*ngz),nq}
            , {VEC(16,4,4),1}
        ) ;
    flux_policy_t flux_y_policy_mhd (
              {VEC(0,ngz-1,0),0}
            , {VEC(nx+2*ngz,ny+ngz+2,nz+2*ngz),nq}
            , {VEC(16,4,4),1}
        ) ;
    flux_policy_t flux_z_policy_mhd (
              {VEC(0,0,ngz-1),0}
            , {VEC(nx+2*ngz,ny+2*ngz,nz+ngz+2),nq}
            , {VEC(16,4,4),1}
        ) ;
    // non-mhd
    #ifdef GRACE_ENABLE_FOFC
    // FOFC needs the M1 flux one ghost deep on every axis: in the normal
    // direction for the widened flag's F(i)/F(i+1) pair, in the transverse
    // directions for the j+-1 / k+-1 divergence reads.  +1 each side matches
    // hydro's NORMAL widening (flux_*_policy_mhd); M1 has no CT, so it does NOT
    // need hydro's full-transverse (EMF-stencil) widening.  Requires ngz>=4
    // (asserted in flag_fofc_cells).
    auto flux_x_policy =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz-1,ngz-1,ngz-1),0}
            , {VEC(nx+ngz+2,ny+ngz+1,nz+ngz+1),nq}
        ) ;
    auto flux_y_policy =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz-1,ngz-1,ngz-1),0}
            , {VEC(nx+ngz+1,ny+ngz+2,nz+ngz+1),nq}
        ) ;
    auto flux_z_policy =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz-1,ngz-1,ngz-1),0}
            , {VEC(nx+ngz+1,ny+ngz+1,nz+ngz+2),nq}
        ) ;
    #else
    auto flux_x_policy =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz+1,ny+ngz,nz+ngz),nq}
        ) ;
    auto flux_y_policy =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz,ny+ngz+1,nz+ngz),nq}
        ) ;
    auto flux_z_policy =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz,ny+ngz,nz+ngz+1),nq}
        ) ;
    #endif
    //**************************************************************************************************/
    //**************************************************************************************************/
    // compute x flux
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "compute_grmhd_x_flux")
                , flux_x_policy_mhd
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        #ifndef GRACE_FREEZE_HYDRO
        grmhd_eq_system.template compute_x_flux<recon_t>(q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact) ;
        #endif
    }) ;
    #ifdef GRACE_ENABLE_M1
    if ( m1_is_active() )   // M1 activation trigger
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "compute_M1_x_flux")
                , flux_x_policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
         m1_eq_system.template compute_x_flux<m1_recon_t,0>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        ) ;
        #if GRACE_M1_NU_SPECIES >= 3
        m1_eq_system.template compute_x_flux<m1_recon_t,1>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        m1_eq_system.template compute_x_flux<m1_recon_t,2>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        #endif
        #if GRACE_M1_NU_SPECIES >= 5
        m1_eq_system.template compute_x_flux<m1_recon_t,3>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        m1_eq_system.template compute_x_flux<m1_recon_t,4>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        #endif
        #ifdef GRACE_M1_PHOTONS
        m1_eq_system.template compute_x_flux<m1_recon_t,M1_PHOTON_SPECIES>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        #endif
    }) ;
    #endif
    //**************************************************************************************************/
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "compute_grmhd_y_flux")
                , flux_y_policy_mhd
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        #ifndef GRACE_FREEZE_HYDRO
        grmhd_eq_system.template compute_y_flux<recon_t>(q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact);
        #endif
    }) ;
    #ifdef GRACE_ENABLE_M1
    if ( m1_is_active() )   // M1 activation trigger
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "compute_M1_y_flux")
                , flux_y_policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
         m1_eq_system.template compute_y_flux<m1_recon_t,0>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        ) ;
        #if GRACE_M1_NU_SPECIES >= 3
        m1_eq_system.template compute_y_flux<m1_recon_t,1>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        m1_eq_system.template compute_y_flux<m1_recon_t,2>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        #endif
        #if GRACE_M1_NU_SPECIES >= 5
        m1_eq_system.template compute_y_flux<m1_recon_t,3>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        m1_eq_system.template compute_y_flux<m1_recon_t,4>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        #endif
        #ifdef GRACE_M1_PHOTONS
        m1_eq_system.template compute_y_flux<m1_recon_t,M1_PHOTON_SPECIES>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        #endif
    }) ;
    #endif
    //**************************************************************************************************/
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "compute_grmhd_z_flux")
                , flux_z_policy_mhd
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        #ifndef GRACE_FREEZE_HYDRO
        grmhd_eq_system.template compute_z_flux<recon_t>(q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact);
        #endif
    }) ;
    #ifdef GRACE_ENABLE_M1
    if ( m1_is_active() )   // M1 activation trigger
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "compute_M1_z_flux")
                , flux_z_policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
         m1_eq_system.template compute_z_flux<m1_recon_t,0>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        ) ;
        #if GRACE_M1_NU_SPECIES >= 3
        m1_eq_system.template compute_z_flux<m1_recon_t,1>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        m1_eq_system.template compute_z_flux<m1_recon_t,2>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        #endif
        #if GRACE_M1_NU_SPECIES >= 5
        m1_eq_system.template compute_z_flux<m1_recon_t,3>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        m1_eq_system.template compute_z_flux<m1_recon_t,4>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        #endif
        #ifdef GRACE_M1_PHOTONS
        m1_eq_system.template compute_z_flux<m1_recon_t,M1_PHOTON_SPECIES>(
            q, VEC(i,j,k), fluxes, vbar, dx, dt, dtfact
        );
        #endif
    }) ;
    #endif
    //**************************************************************************************************/
    // Surface silent launch failures (mismatched LaunchBounds/tile or exceeded
    // occupancy constraints).  Kokkos does not abort on these by default.
    #if defined(KOKKOS_ENABLE_HIP)
    Kokkos::fence("compute_fluxes post-launch error check") ;
    {
        auto _err = hipGetLastError() ;
        if (_err != hipSuccess) {
            ERROR("compute_fluxes kernel launch failed: " << hipGetErrorString(_err)) ;
        }
    }
    #elif defined(KOKKOS_ENABLE_CUDA)
    Kokkos::fence("compute_fluxes post-launch error check") ;
    {
        auto _err = cudaGetLastError() ;
        if (_err != cudaSuccess) {
            ERROR("compute_fluxes kernel launch failed: " << cudaGetErrorString(_err)) ;
        }
    }
    #else
    Kokkos::fence() ;
    #endif
    #ifdef GRACE_ENABLE_M1
    // un-normalize
    if ( m1_is_active() )   // M1 activation trigger
    parallel_for(
          GRACE_EXECUTION_TAG("evol", "m1_unnormalize_conservs")
        , m1_norm_policy
        , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {

            metric_array_t metric ;
            FILL_METRIC_ARRAY(metric,old_state,q,VEC(i,j,k)) ;
            #if GRACE_M1_NU_SPECIES >= 1
            old_state(VEC(i,j,k),ERAD1_,q)  *= metric.sqrtg() ;
            old_state(VEC(i,j,k),NRAD1_,q)  *=  old_state(VEC(i,j,k),ERAD1_,q);
            old_state(VEC(i,j,k),FRADX1_,q) *=  old_state(VEC(i,j,k),ERAD1_,q);
            old_state(VEC(i,j,k),FRADY1_,q) *=  old_state(VEC(i,j,k),ERAD1_,q);
            old_state(VEC(i,j,k),FRADZ1_,q) *=  old_state(VEC(i,j,k),ERAD1_,q);
            #endif
            #if GRACE_M1_NU_SPECIES >= 3
            old_state(VEC(i,j,k),ERAD2_,q)  *= metric.sqrtg() ;
            old_state(VEC(i,j,k),NRAD2_,q)  *=  old_state(VEC(i,j,k),ERAD2_,q);
            old_state(VEC(i,j,k),FRADX2_,q) *=  old_state(VEC(i,j,k),ERAD2_,q);
            old_state(VEC(i,j,k),FRADY2_,q) *=  old_state(VEC(i,j,k),ERAD2_,q);
            old_state(VEC(i,j,k),FRADZ2_,q) *=  old_state(VEC(i,j,k),ERAD2_,q);

            old_state(VEC(i,j,k),ERAD3_,q)  *= metric.sqrtg() ;
            old_state(VEC(i,j,k),NRAD3_,q)  *=  old_state(VEC(i,j,k),ERAD3_,q);
            old_state(VEC(i,j,k),FRADX3_,q) *=  old_state(VEC(i,j,k),ERAD3_,q);
            old_state(VEC(i,j,k),FRADY3_,q) *=  old_state(VEC(i,j,k),ERAD3_,q);
            old_state(VEC(i,j,k),FRADZ3_,q) *=  old_state(VEC(i,j,k),ERAD3_,q);
            #endif
            #if GRACE_M1_NU_SPECIES >= 5
            old_state(VEC(i,j,k),ERAD4_,q)  *= metric.sqrtg() ;
            old_state(VEC(i,j,k),NRAD4_,q)  *=  old_state(VEC(i,j,k),ERAD4_,q);
            old_state(VEC(i,j,k),FRADX4_,q) *=  old_state(VEC(i,j,k),ERAD4_,q);
            old_state(VEC(i,j,k),FRADY4_,q) *=  old_state(VEC(i,j,k),ERAD4_,q);
            old_state(VEC(i,j,k),FRADZ4_,q) *=  old_state(VEC(i,j,k),ERAD4_,q);

            old_state(VEC(i,j,k),ERAD5_,q)  *= metric.sqrtg() ;
            old_state(VEC(i,j,k),NRAD5_,q)  *=  old_state(VEC(i,j,k),ERAD5_,q);
            old_state(VEC(i,j,k),FRADX5_,q) *=  old_state(VEC(i,j,k),ERAD5_,q);
            old_state(VEC(i,j,k),FRADY5_,q) *=  old_state(VEC(i,j,k),ERAD5_,q);
            old_state(VEC(i,j,k),FRADZ5_,q) *=  old_state(VEC(i,j,k),ERAD5_,q);
            #endif
            //TODO Check if photons are correctly implemented
            #ifdef GRACE_M1_PHOTONS
            old_state(VEC(i,j,k),ERADPH_,q)  *= metric.sqrtg() ;
            old_state(VEC(i,j,k),NRADPH_,q)  *=  old_state(VEC(i,j,k),ERADPH_,q);
            old_state(VEC(i,j,k),FRADXPH_,q) *=  old_state(VEC(i,j,k),ERADPH_,q);
            old_state(VEC(i,j,k),FRADYPH_,q) *=  old_state(VEC(i,j,k),ERADPH_,q);
            old_state(VEC(i,j,k),FRADZPH_,q) *=  old_state(VEC(i,j,k),ERADPH_,q);
            #endif
        }
    ) ;
    #endif
}
#if GRACE_EMF_SCHEME == GRACE_EMF_SCHEME_GS
void compute_emfs(
    double const t, double const dt, double const dtfact
    , var_array_t& new_state
    , var_array_t& old_state
    , staggered_variable_arrays_t & new_stag_state
    , staggered_variable_arrays_t & old_stag_state
)
{
    using namespace grace ;
    using namespace Kokkos ;
    DECLARE_GRID_EXTENTS ;
    //**************************************************************************************************/
    // fetch some stuff
    auto& fluxes  = grace::variable_list::get().getfluxesarray() ;
    auto& Eface   = grace::variable_list::get().getefarray() ;
    auto& Ecenter = grace::variable_list::get().getecarray() ;
    auto& emf     = grace::variable_list::get().getemfarray() ;
    //**************************************************************************************************/
    // loop ranges
    auto emf_policy_x =
    MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
            {VEC(ngz,ngz,ngz),0}
        , {VEC(nx+ngz,ny+ngz+1,nz+ngz+1),nq}
    ) ;
    auto emf_policy_y =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz+1,ny+ngz,nz+ngz+1),nq}
    ) ;
    auto emf_policy_z =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz+1,ny+ngz+1,nz+ngz),nq}
    ) ;
    //**************************************************************************************************/
    // The GS edge EMF assembly is identical to apply_fofc_correction's
    // edge-recompute kernels and shares one implementation in
    // gs_edge_emf_{x,y,z} (grmhd_helpers.hh).
    //**************************************************************************************************/
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "EMF_X")
                , emf_policy_x
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
    {
        emf(i,j,k,0,q) = gs_edge_emf_x(Eface, Ecenter, fluxes, VEC(i,j,k), q);
    });
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "EMF_Y")
                , emf_policy_y
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
    {
        emf(i,j,k,1,q) = gs_edge_emf_y(Eface, Ecenter, fluxes, VEC(i,j,k), q);
    });
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "EMF_Z")
                , emf_policy_z
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
    {
        emf(i,j,k,2,q) = gs_edge_emf_z(Eface, Ecenter, fluxes, VEC(i,j,k), q);
    });
    //**************************************************************************************************/
    // all done!
}
#else
void compute_emfs(
    double const t, double const dt, double const dtfact
    , var_array_t& new_state
    , var_array_t& old_state
    , staggered_variable_arrays_t & new_stag_state
    , staggered_variable_arrays_t & old_stag_state
)
{
    using namespace grace ;
    using namespace Kokkos ;
    DECLARE_GRID_EXTENTS ;
    //**************************************************************************************************/
    // fetch some stuff
    using recon_t = GRACE_RECONSTRUCTION_T ;
    auto& idx     = grace::variable_list::get().getinvspacings() ;
    auto& vbar  = grace::variable_list::get().getvbararray() ;
    auto& emf  = grace::variable_list::get().getemfarray() ;
    //**************************************************************************************************/
    // some ugly macros
    #define RECONSTRUCT(vview,vidx,q,i,j,k,uL,uR,dir) \
    do { \
    auto sview = subview(vview, \
                                ALL(), \
                                ALL(), \
                                ALL(), \
                                static_cast<size_t>(vidx), \
                                q     ) ; \
    reconstructor(sview,i,j,k,uL,uR,dir) ; \
    } while(false)
    #define RECONSTRUCT_V(vview,jdir,vidx,q,i,j,k,uL,uR,dir) \
    do { \
    auto sview = subview(vview, \
                                ALL(), \
                                ALL(), \
                                ALL(), \
                                static_cast<size_t>(vidx), \
                                jdir, \
                                q     ) ; \
    reconstructor(sview,i,j,k,uL,uR,dir) ; \
    } while(false)
    //**************************************************************************************************/
    // loop ranges
    auto emf_policy_x =
    MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
            {VEC(ngz,ngz,ngz),0}
        , {VEC(nx+ngz,ny+ngz+1,nz+ngz+1),nq}
    ) ;
    auto emf_policy_y =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz+1,ny+ngz,nz+ngz+1),nq}
    ) ;
    auto emf_policy_z =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz+1,ny+ngz+1,nz+ngz),nq}
    ) ;
    //**************************************************************************************************/
    //**************************************************************************************************/
    // compute EMF -- x (stag yz)
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "EMF_X")
                , emf_policy_x
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
    {
        // i, j-1/2, k-1/2
        // Ex = vz By - vy Bz
        // reconstruct vz and By
        recon_t reconstructor {} ;
        hll_riemann_solver_t solver {} ;
        double ByL,ByR;
        RECONSTRUCT(
            old_stag_state.face_staggered_fields_y, BSY_, q, i,j,k, ByL, ByR, 2 /*recon along z*/
        ) ;
        double vbarL_z,vbarR_z;
        RECONSTRUCT_V(
            vbar, 1 /*y-stagger*/, 1 /*vx,vz so 1*/, q, i,j,k, vbarL_z,vbarR_z, 2 /*recon along z*/
        ) ;
        // reconstruct vy and Bz
        double BzL,BzR;
        RECONSTRUCT(
            old_stag_state.face_staggered_fields_z, BSZ_, q, i,j,k, BzL, BzR, 1 /*recon along y*/
        ) ;
        double vbarL_y,vbarR_y;
        RECONSTRUCT_V(
            vbar, 2 /*z-stagger*/, 1 /*vx,vy so 1*/, q, i,j,k, vbarL_y,vbarR_y, 1 /*recon along y*/
        ) ;

        // now we find the wavespeeds
        // this is min(cmin_y(i,j-1/2,k), cmin_y(i,j-1/2,k-1))
        auto cmin_y = Kokkos::max(vbar(VEC(i,j,k),2,1,q),vbar(VEC(i,j,k-1),2,1,q)) ;
        // this is max(cmax_y(i,j-1/2,k), cmax_y(i,j-1/2,k-1))
        auto cmax_y = Kokkos::max(vbar(VEC(i,j,k),3,1,q),vbar(VEC(i,j,k-1),3,1,q)) ;
        // this is min(cmin_z(i,j,k-1/2), cmin_z(i,j-1,k-1/2))
        auto cmin_z = Kokkos::max(vbar(VEC(i,j,k),2,2,q),vbar(VEC(i,j-1,k),2,2,q)) ;
        // this is max(cmax_z(i,j,k-1/2), cmax_y(i,j-1,k-1/2))
        auto cmax_z = Kokkos::max(vbar(VEC(i,j,k),3,2,q),vbar(VEC(i,j-1,k),3,2,q)) ;

        // now we can finally compute the EMF
        // E^x_{i,j-1/2,k-1/2} = ( cmax_z vbarL_z ByL + cmin_z vbarR_z ByR - cmax_z cmin_z (ByR -ByL) ) / ( cmax_z + cmin_z )
        //                     - ( cmax_y vbarL_y BzL + cmin_y vbarR_y BzR - cmax_y cmin_y (BzR -BzL) ) / ( cmax_y + cmin_y )
        emf(VEC(i,j,k),0,q) = solver(vbarL_z*ByL, vbarR_z*ByR, ByL, ByR, cmin_z, cmax_z)
                            - solver(vbarL_y*BzL, vbarR_y*BzR, BzL, BzR, cmin_y, cmax_y) ;

    } ) ;
    //**************************************************************************************************/
    // compute EMF -- y (stag xz)
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "EMF_Y")
                , emf_policy_y
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
    {
        // i-1/2, j, k-1/2
        // Ex = vx Bz - vz Bx
        // reconstruct vx and Bz
        recon_t reconstructor {} ;
        hll_riemann_solver_t solver {} ;
        // Bz_{i,j,k-1/2} --> Bz_{i-1/2,j,k-1/2}
        double BzL,BzR;
        RECONSTRUCT(
            old_stag_state.face_staggered_fields_z, BSZ_, q, i,j,k, BzL, BzR, 0 /*recon along x*/
        ) ;
        // vx_{i,j,k-1/2} --> vx_{i-1/2,j,k-1/2}
        double vbarL_x,vbarR_x;
        RECONSTRUCT_V(
            vbar, 2 /*z-stagger*/, 0 /*vx,vy so 0*/, q, i,j,k, vbarL_x,vbarR_x, 0 /*recon along x*/
        ) ;
        // reconstruct vz and Bx
        // Bx_{i-1/2,j,k} --> Bx_{i-1/2,j,k-1/2}
        double BxL,BxR;
        RECONSTRUCT(
            old_stag_state.face_staggered_fields_x, BSX_, q, i,j,k, BxL, BxR, 2 /*recon along z*/
        ) ;
        // vz_{i-1/2,j,k} --> vz_{i-1/2,j,k-1/2}
        double vbarL_z,vbarR_z;
        RECONSTRUCT_V(
            vbar, 0 /*x-stagger*/, 1 /*vy,vz so 1*/, q, i,j,k, vbarL_z,vbarR_z, 2 /*recon along z*/
        ) ;

        // now we find the wavespeeds
        // this is min(cmin_z(i,j,k-1/2), cmin_z(i-1,j,k-1/2))
        auto cmin_z = Kokkos::max(vbar(VEC(i,j,k),2,2,q),vbar(VEC(i-1,j,k),2,2,q)) ;
        // this is max(cmax_z(i,j,k-1/2), cmax_z(i-1,j,k-1/2))
        auto cmax_z = Kokkos::max(vbar(VEC(i,j,k),3,2,q),vbar(VEC(i-1,j,k),3,2,q)) ;

        // this is min(cmin_x(i-1/2,j,k), cmin_z(i-1/2,j,k-1))
        auto cmin_x = Kokkos::max(vbar(VEC(i,j,k),2,0,q),vbar(VEC(i,j,k-1),2,0,q)) ;
        // this is max(cmax_x(i-1/2,j,k), cmax_x(i-1/2,j,k-1))
        auto cmax_x = Kokkos::max(vbar(VEC(i,j,k),3,0,q),vbar(VEC(i,j,k-1),3,0,q)) ;

        // now we can finally compute the EMF
        // E^y_{i-1/2,j,k-1/2} = ( cmax_x vbarL_x BzL + cmin_x vbarR_x BzR - cmax_x cmin_x (BzR -BzL) ) / ( cmax_x + cmin_x )
        //                     - ( cmax_z vbarL_z BxL + cmin_z vbarR_z BxR - cmax_z cmin_z (BxR -BxL) ) / ( cmax_z + cmin_z )
        emf(VEC(i,j,k),1,q) = solver(vbarL_x*BzL,vbarR_x*BzR,BzL,BzR,cmin_x,cmax_x)
                            - solver(vbarL_z*BxL,vbarR_z*BxR,BxL,BxR,cmin_z,cmax_z) ;

    } ) ;
    //**************************************************************************************************/
    // compute EMF -- z (stag xy)
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "EMF_Z")
                , emf_policy_z
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
    {
        // i-1/2, j-1/2, k
        // Ez = vy Bx - vx By
        // reconstruct vy and Bx
        recon_t reconstructor {} ;
        hll_riemann_solver_t solver {} ;
        // Bx_{i-1/2,j,k} --> Bx_{i-1/2,j-1/2,k}
        double BxL,BxR;
        RECONSTRUCT(
            old_stag_state.face_staggered_fields_x, BSX_, q, i,j,k, BxL, BxR, 1 /*recon along y*/
        ) ;
        // vy_{i-1/2,j,k} --> vx_{i-1/2,j-1/2,k}
        double vbarL_y,vbarR_y;
        RECONSTRUCT_V(
            vbar, 0 /*x-stagger*/, 0 /*vy,vz so 0*/, q, i,j,k, vbarL_y,vbarR_y, 1 /*recon along y*/
        ) ;
        // reconstruct vx and By
        // By_{i,j-1/2,k} --> Bx_{i-1/2,j-1/2,k}
        double ByL,ByR;
        RECONSTRUCT(
            old_stag_state.face_staggered_fields_y, BSY_, q, i,j,k, ByL, ByR, 0 /*recon along x*/
        ) ;
        // vz_{i,j-1/2,k} --> vz_{i-1/2,j-1/2,k}
        double vbarL_x,vbarR_x;
        RECONSTRUCT_V(
            vbar, 1 /*y-stagger*/, 0 /*vx,vz so 0*/, q, i,j,k, vbarL_x,vbarR_x, 0 /*recon along x*/
        ) ;

        // now we find the wavespeeds
        // this is min(cmin_x(i-1/2,j,k), cmin_x(i-1/2,j-1,k)
        auto cmin_x = Kokkos::max(vbar(VEC(i,j,k),2,0,q),vbar(VEC(i,j-1,k),2,0,q)) ;
        // this is max(cmax_x(i-1/2,j,k), cmax_x(i-1/2,j-1,k)
        auto cmax_x = Kokkos::max(vbar(VEC(i,j,k),3,0,q),vbar(VEC(i,j-1,k),3,0,q)) ;

        // this is min(cmin_y(i,j-1/2,k), cmin_y(i-1,j-1/2,k))
        auto cmin_y = Kokkos::max(vbar(VEC(i,j,k),2,1,q),vbar(VEC(i-1,j,k),2,1,q)) ;
        // this is max(cmax_y(i,j-1/2,k), cmax_y(i-1,j-1/2,k))
        auto cmax_y = Kokkos::max(vbar(VEC(i,j,k),3,1,q),vbar(VEC(i-1,j,k),3,1,q)) ;

        // now we can finally compute the EMF
        // E^z_{i-1/2,j,k-1/2} = ( cmax_y vbarL_y BxL + cmin_y vbarR_y BxR - cmax_y cmin_y (BxR -BxL) ) / ( cmax_y + cmin_y )
        //                     - ( cmax_x vbarL_x ByL + cmin_x vbarR_x ByR - cmax_x cmin_x (ByR -ByL) ) / ( cmax_x + cmin_x )
        emf(VEC(i,j,k),2,q) = solver(vbarL_y*BxL,vbarR_y*BxR,BxL,BxR,cmin_y,cmax_y)
                            - solver(vbarL_x*ByL,vbarR_x*ByR,ByL,ByR,cmin_x,cmax_x) ;

    } ) ;
    //**************************************************************************************************/
    Kokkos::fence() ;
    //**************************************************************************************************/
}
#endif
template< typename eos_t >
void add_fluxes_and_source_terms(
    double const t, double const dt, double const dtfact
    , var_array_t& new_state
    , var_array_t& old_state
    , staggered_variable_arrays_t & new_stag_state
    , staggered_variable_arrays_t & old_stag_state
)
{
    using namespace grace ;
    using namespace Kokkos ;
    DECLARE_GRID_EXTENTS ;
    //**************************************************************************************************/
    // fetch some stuff
    auto& idx     = grace::variable_list::get().getinvspacings() ;
    auto& dx     = grace::variable_list::get().getspacings() ;
    auto& fluxes  = grace::variable_list::get().getfluxesarray() ;
    auto& aux     = grace::variable_list::get().getaux()     ;
    int nvars_hrsc = variables::get_n_hrsc() ;
    //**************************************************************************************************/
    // construct grmhd object
    auto eos = eos::get().get_eos<eos_t>() ;
    grmhd_equations_system_t<eos_t>
        grmhd_eq_system(eos,old_state,old_stag_state,aux) ;
    #ifdef GRACE_ENABLE_M1
    m1_equations_system_t m1_eq_system(old_state,old_stag_state,aux) ;
    #endif
    //**************************************************************************************************/
    // loop range
    auto policy =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz,ny+ngz,nz+ngz),nq}
        ) ;
    //**************************************************************************************************/
    #ifdef GRACE_ENABLE_M1
    // Gated with the M1 fluxes above: applying the geometric sources without
    // them would drift the radiation the trigger is supposed to keep frozen.
    if ( m1_is_active() )   // M1 activation trigger
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "compute_sources_M1")
                , policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {

        m1_eq_system.compute_source_terms<0>(q, VEC(i,j,k), idx, new_state, dt, dtfact );
        #if GRACE_M1_NU_SPECIES >= 3
        m1_eq_system.compute_source_terms<1>(q, VEC(i,j,k), idx, new_state, dt, dtfact );
        m1_eq_system.compute_source_terms<2>(q, VEC(i,j,k), idx, new_state, dt, dtfact );
        #endif
        #if GRACE_M1_NU_SPECIES >= 5
        m1_eq_system.compute_source_terms<3>(q, VEC(i,j,k), idx, new_state, dt, dtfact );
        m1_eq_system.compute_source_terms<4>(q, VEC(i,j,k), idx, new_state, dt, dtfact );
        #endif
        #ifdef GRACE_M1_PHOTONS
        m1_eq_system.compute_source_terms<M1_PHOTON_SPECIES>(q, VEC(i,j,k), idx, new_state, dt, dtfact );
        #endif
    });
    #endif
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "compute_sources")
                , policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        #ifndef GRACE_FREEZE_HYDRO
        grmhd_eq_system(sources_computation_kernel_t{}, q, VEC(i,j,k), idx, new_state, dt, dtfact );
        #endif
        for( int ivar=0; ivar<nvars_hrsc; ++ivar) {
            // this way of writing is explicitly bit-wise equivariant
            double dFx = ( fluxes(VEC(i,j,k)  ,ivar,0,q) - fluxes(VEC(i+1,j,k),ivar,0,q) ) * idx(0,q);
            double dFy = ( fluxes(VEC(i,j,k)  ,ivar,1,q) - fluxes(VEC(i,j+1,k),ivar,1,q) ) * idx(1,q);
            double dFz = ( fluxes(VEC(i,j,k)  ,ivar,2,q) - fluxes(VEC(i,j,k+1),ivar,2,q) ) * idx(2,q);
            new_state(VEC(i,j,k),ivar,q) += dt * dtfact * ( (dFx + dFy) + dFz ) ;
        }

    }) ;
}

void update_CT(
    double const t, double const dt, double const dtfact
    , var_array_t& new_state
    , var_array_t& old_state
    , staggered_variable_arrays_t & new_stag_state
    , staggered_variable_arrays_t & old_stag_state
)
{
    using namespace grace ;
    using namespace Kokkos ;
    DECLARE_GRID_EXTENTS ;
    //**************************************************************************************************/
    // fetch some stuff
    auto& idx     = grace::variable_list::get().getinvspacings() ;
    auto& emf  = grace::variable_list::get().getemfarray() ;
    //**************************************************************************************************/
    // loop ranges
    auto advance_stag_policy_x =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz+1,ny+ngz,nz+ngz),nq}
        ) ;
    auto advance_stag_policy_y =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz,ny+ngz+1,nz+ngz),nq}
        ) ;
    auto advance_stag_policy_z =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz,ny+ngz,nz+ngz+1),nq}
        ) ;
    //**************************************************************************************************/
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "CT_advance_BX")
                , advance_stag_policy_x
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
    {
        // d/dt B^x_i-1/2,j,k = d/dz E^y - d/dy E^z
        //                    = 1/dz (E^y_{i-1/2,j,k+1/2}-E^y_{i-1/2,j,k-1/2})
        //                    + 1/dy (E^z_{i-1/2,j-1/2,k}-E^z_{i-1/2,j+1/2,k})
        new_stag_state.face_staggered_fields_x(VEC(i,j,k),BSX_,q) += dt * dtfact * (
            (emf(VEC(i,j,k+1),1,q)-emf(VEC(i,j,k),1,q)) * idx(2,q)
          + (emf(VEC(i,j,k),2,q)-emf(VEC(i,j+1,k),2,q)) * idx(1,q)
        )  ;
    } ) ;
    //**************************************************************************************************/
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "CT_advance_BY")
                , advance_stag_policy_y
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
    {
        // d/dt B^y_i,j-1/2,k = d/dx E^z - d/dz E^x
        //                    = 1/dx (E^z_{i+1/2,j-1/2,k}-E^z_{i-1/2,j-1/2,k})
        //                    + 1/dz (E^x_{i,j-1/2,k-1/2}-E^x_{i,j-1/2,k+1/2})
        new_stag_state.face_staggered_fields_y(VEC(i,j,k), BSY_, q) += dt * dtfact * (
              (emf(VEC(i+1,j,k),2,q) - emf(VEC(i,j,k),2,q)) * idx(0,q)
            + (emf(VEC(i,j,k),0,q) - emf(VEC(i,j,k+1),0,q)) * idx(2,q)
        );
    } ) ;
    //**************************************************************************************************/
    parallel_for( GRACE_EXECUTION_TAG("EVOL", "CT_advance_BZ")
                , advance_stag_policy_z
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
    {
        // d/dt B^z_i,j,k-1/2 = d/dy E^x - d/dx E^y
        //                    = 1/dy (E^x_{i,j+1/2,k-1/2}-E^x_{i,j-1/2,k-1/2})
        //                    + 1/dx (E^y_{i,j,k-1/2}-E^y_{i+1/2,j,k-1/2})
        new_stag_state.face_staggered_fields_z(VEC(i,j,k), BSZ_, q) += dt * dtfact * (
              (emf(VEC(i,j+1,k),0,q) - emf(VEC(i,j,k),0,q)) * idx(1,q)
            + (emf(VEC(i,j,k),1,q) - emf(VEC(i+1,j,k),1,q)) * idx(0,q)
        );
    } ) ;
    //**************************************************************************************************/
    //**************************************************************************************************/
}

void update_fd(
    double const t, double const dt, double const dtfact
    , var_array_t& new_state
    , var_array_t& old_state
    , staggered_variable_arrays_t & new_stag_state
    , staggered_variable_arrays_t & old_stag_state
)
{
    using namespace grace ;
    using namespace Kokkos ;
    DECLARE_GRID_EXTENTS ;
    //**************************************************************************************************/
    #if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_Z4
    //**************************************************************************************************/
    // fetch some stuff
    auto& idx     = grace::variable_list::get().getinvspacings() ;
    auto& aux     = grace::variable_list::get().getaux()     ;
    auto& curv_scratch = grace::variable_list::get().getz4ccurvscratch() ;
    auto dev_coords = grace::coordinate_system::get().get_device_coord_system() ;
    //**************************************************************************************************/
    z4c_system_t z4c_eq_system(old_state,aux,old_stag_state,curv_scratch) ;
    //**************************************************************************************************/
    // Launch-bounds note: a too-tight LaunchBounds (in particular a
    // MaxThreadsPerBlock smaller than the policy's tile-product) lets hipcc
    // emit a kernel the runtime silently rejects, leaving the kernel a no-op
    // while reporting a tiny runtime in the trace.  Always pair LaunchBounds
    // with an explicit tile whose product equals MaxThreadsPerBlock, and rely
    // on the post-launch hipGetLastError below to surface any mismatch.
    //
    // Defaults below: 256-thread blocks (4 wave64s on MI300A) for all three kernels.
    //   adv:      LaunchBounds<256, 4> — bandwidth-bound, ask for high occupancy
    //             (4 waves/EU min ≈ 128 VGPR/lane cap, fine for the small footprint).
    //   curv_pre: LaunchBounds<256, 1> — second-derivative heavy (ddgtdd_dx2[36],
    //             ddchi_dx2[6], dGammat_dx[9]); needs the full register file.
    //   curv:     LaunchBounds<256, 1> — still register-pressured even after
    //             scratch read, give it the full register file.
    //
    // Override per-architecture via -DGRACE_Z4C_*_LB / -DGRACE_Z4C_*_TILE.
    #ifndef GRACE_Z4C_ADV_LB
      #define GRACE_Z4C_ADV_LB  Kokkos::LaunchBounds<256, 4>
    #endif
    #ifndef GRACE_Z4C_CURV_PRE_LB
      #define GRACE_Z4C_CURV_PRE_LB Kokkos::LaunchBounds<256, 1>
    #endif
    #ifndef GRACE_Z4C_CURV_LB
      #define GRACE_Z4C_CURV_LB Kokkos::LaunchBounds<256, 1>
    #endif
    // GRACE_LB_ARG (defined earlier in this file) expands to ", <LB>" or to
    // nothing when GRACE_NO_LB is set by the active perf-tuning header.
    using adv_policy_t =
        MDRangePolicy< Rank<GRACE_NSPACEDIM+1> GRACE_LB_ARG(GRACE_Z4C_ADV_LB) > ;
    using curv_pre_policy_t =
        MDRangePolicy< Rank<GRACE_NSPACEDIM+1> GRACE_LB_ARG(GRACE_Z4C_CURV_PRE_LB) > ;
    using curv_policy_t =
        MDRangePolicy< Rank<GRACE_NSPACEDIM+1> GRACE_LB_ARG(GRACE_Z4C_CURV_LB) > ;
    // Tile chosen so the product = 256 = MaxThreadsPerBlock above.
    // Shape (16,4,4,1) on LayoutLeft data: one wavefront of 64 lanes covers
    // 16 contiguous i × 4 j × 1 k = four full 128B cache lines.  q=1 so a
    // single block never straddles two patches (patches are tens of MB apart
    // along the last view dim).
    adv_policy_t advective_policy (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz,ny+ngz,nz+ngz),nq}
            , {VEC(16,4,4),1}
        ) ;
    curv_pre_policy_t curvature_pre_policy (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz,ny+ngz,nz+ngz),nq}
            , {VEC(16,4,4),1}
        ) ;
    curv_policy_t curvature_policy (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz,ny+ngz,nz+ngz),nq}
            , {VEC(16,4,4),1}
        ) ;
    //**************************************************************************************************/
    parallel_for( GRACE_EXECUTION_TAG("EVOL","z4c_advective_update")
                , advective_policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
                {
                    z4c_eq_system.compute_advective_update(q,VEC(i,j,k),idx,new_state,new_stag_state,dt,dtfact,dev_coords);
                }) ;
    //**************************************************************************************************/
    // Matter sources — cheap, mostly GRMHD/aux reads; dispatched first so it
    // can overlap with wave on hardware that exposes concurrent kernel
    // execution.  Body is a near-no-op in vacuum runs (branched on is_vacuum
    // inside the functor).
    parallel_for( GRACE_EXECUTION_TAG("EVOL","z4c_matter_sources")
                , curvature_pre_policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
                {
                    z4c_eq_system.compute_matter_sources(q,VEC(i,j,k),idx,new_state,new_stag_state,dt,dtfact,dev_coords);
                }) ;
    //**************************************************************************************************/
    // Ricci wave — writes W2R_ij (wave) into _curv_scratch[RICCI_*].
    parallel_for( GRACE_EXECUTION_TAG("EVOL","z4c_ricci_wave")
                , curvature_pre_policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
                {
                    z4c_eq_system.compute_curvature_wave(q,VEC(i,j,k),idx,new_state,new_stag_state,dt,dtfact,dev_coords);
                }) ;
    //**************************************************************************************************/
    // Ricci connection + conformal — reads wave piece back, accumulates,
    // stores final Ricci + Rtrace + Gammatudd.  Must follow z4c_ricci_wave.
    parallel_for( GRACE_EXECUTION_TAG("EVOL","z4c_ricci_conn")
                , curvature_pre_policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
                {
                    z4c_eq_system.compute_curvature_conn(q,VEC(i,j,k),idx,new_state,new_stag_state,dt,dtfact,dev_coords);
                }) ;
    //**************************************************************************************************/
    parallel_for( GRACE_EXECUTION_TAG("EVOL","z4c_curvature_update")
                , curvature_policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
                {
                    z4c_eq_system.compute_curvature_update(q,VEC(i,j,k),idx,new_state,new_stag_state,dt,dtfact,dev_coords);
                }) ;
    // Surface silent launch failures.  HIP can return e.g. hipErrorInvalidConfiguration
    // for a kernel whose register/scratch footprint is incompatible with the chosen
    // launch geometry, and Kokkos does not abort on it by default.
    #if defined(KOKKOS_ENABLE_HIP)
    Kokkos::fence("z4c_update post-launch error check") ;
    {
        auto _err = hipGetLastError() ;
        if (_err != hipSuccess) {
            ERROR("z4c update kernel launch failed: " << hipGetErrorString(_err)) ;
        }
    }
    #elif defined(KOKKOS_ENABLE_CUDA)
    Kokkos::fence("z4c_update post-launch error check") ;
    {
        auto _err = cudaGetLastError() ;
        if (_err != cudaSuccess) {
            ERROR("z4c update kernel launch failed: " << cudaGetErrorString(_err)) ;
        }
    }
    #endif
    //**************************************************************************************************/
    #endif
}

// new_state = old_state + dt * dtfact * G(new_state)
template< typename eos_t >
void advance_implicit_substep( double const t, double const dt, double const dtfact
                    , var_array_t& new_state
                    , var_array_t& old_state
                    , staggered_variable_arrays_t & new_stag_state
                    , staggered_variable_arrays_t & old_stag_state
                    , var_array_t const& leptonic_seed )
{/*to do*/
    (void)leptonic_seed;
    // Profiling region: the implicit M1 step (collisions, pairs, backreaction); popped at the end.
    Kokkos::Profiling::pushRegion("M1") ;

    DECLARE_GRID_EXTENTS ;

    using namespace grace ;
    using namespace Kokkos ;

    Kokkos::deep_copy(new_state,old_state) ;
    deep_copy(new_stag_state,old_stag_state) ;

    auto& _idx = variable_list::get().getinvspacings() ;
    auto& aux  = variable_list::get().getaux() ;

    #ifdef GRACE_ENABLE_M1

#ifndef GRACE_FREEZE_HYDRO
    auto backreaction_params = get_m1_backreaction_params() ;
    bool const do_backreaction = backreaction_params.do_backreaction
                              && (t >= backreaction_params.t_backreact) ;
    double const backreact_rho_min = backreaction_params.rho_min ;
    bool const backreact_muon_partial = backreaction_params.muon_partial ;
    bool const backreact_electron_partial = backreaction_params.electron_partial ;

    // Loaded EOS (table bounds included), fetched on the host and captured
    // into the kernel for the backreaction composition limiter -- same
    // pattern as the grmhd system's _eos.
    auto const _beos = eos::get().get_eos<eos_t>() ;
#endif

    // Launch-bounds switch: undefined leaves the policy and tile as-is.
#ifdef GRACE_M1_IMPLICIT_LB
    auto policy =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>,GRACE_M1_IMPLICIT_LB> (
              {VEC(0,0,0),0}
            , {VEC(nx+2*ngz,ny+2*ngz,nz+2*ngz),nq}
            , {VEC(16,4,4),1}
        ) ;
#else
    auto policy =
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(0,0,0),0}
            , {VEC(nx+2*ngz,ny+2*ngz,nz+2*ngz),nq}
        ) ;
#endif
    m1_equations_system_t m1_eq_system(old_state,old_stag_state,aux) ;
    auto const stepper=get_param<std::string>("evolution","time_stepper");
    auto const opacity_mode=resolve_implicit_opacity(stepper);
    if(opacity_mode==implicit_opacity_t::grey)
        m1_eq_system.enable_grey_iteration(get_param<bool>("m1","eas","temperature_correction_emission"));
    #ifdef GRACE_M1_PAIR_KERNELS
    bool const evolved_pairs=get_pair_treatment()==pair_treatment_t::evolved;
    bool const coupled_leptons=evolved_pairs && (get_spectral_muon_decay() || get_harry_table_mode());
    bool const lagged_leptons=get_muon_decay_treatment()==muon_decay_treatment_t::lagged;
    bool const singlepass_leptons=get_muon_decay_treatment()==muon_decay_treatment_t::singlepass;
    int const pair_order=get_pair_quadrature_order();
    int const decay_order=get_muon_decay_kernel_order();
    bool const decay_cache=get_muon_decay_kernel_cache();
    bool const thermal_cache=get_thermal_pair_kernel_cache();
    bool const block_jacobian=get_leptonic_block_jacobian();
    bool const grey_decay=get_grey_muon_decay();
    bool const second_ars=use_ars_limiter(stepper,opacity_mode) && leptonic_seed.data()!=nullptr;
    double const rate_mass_scale=get_param<double>("coordinate_system","mass_scale");
    #if GRACE_M1_NU_SPECIES >= 3
    // Separate small-tile launch: do not impose the ordinary 256-thread
    // source kernel's GPU launch bounds on the spectral kernel scratch space.
    if(m1_is_active() && evolved_pairs) {
        Kokkos::Profiling::pushRegion("pair_solve") ;
        m1_eq_system.pair_failures.allocate();
        auto const pair_policy=MDRangePolicy<Rank<GRACE_NSPACEDIM+1>>(
            {VEC(0,0,0),0}, {VEC(nx+2*ngz,ny+2*ngz,nz+2*ngz),nq}, {VEC(4,2,2),1});
        #if GRACE_M1_NU_SPECIES >= 5
        auto const stage_weight=KOKKOS_LAMBDA(int q,VEC(int i,int j,int k)) {
            if(second_ars && i>=ngz && i<nx+ngz && j>=ngz && j<ny+ngz && k>=ngz && k<nz+ngz)
                return double(aux(VEC(i,j,k),ARS_SECOND_WEIGHT_,q));
            return double(dtfact);
        };
        // Harry supplies distinct thermal kernels for e, mu and tau. Separate
        // launches bound per-thread scratch. Both read the same old state.
        // Keep launch order for PAIR_RES and finish both before backreaction.
        if(m1_eq_system.harry_table.n_groups && !m1_eq_system.harry_spectral_decay &&
           coupled_leptons && !lagged_leptons && !singlepass_leptons && !grey_decay) {
            parallel_for(GRACE_EXECUTION_TAG("evol","m1_pair_solve_emu"),pair_policy,
                KOKKOS_LAMBDA(VEC(int const& i,int const& j,int const& k),int const& q) {
                    harry_trial_opacity spectra[4];
                    bool const iterate=opacity_mode==implicit_opacity_t::harry && m1_eq_system.pair_active(q,VEC(i,j,k));
                    if(iterate) integrate_harry_opacity<true,0,4>(m1_eq_system.harry_table,
                        aux(VEC(i,j,k),HARRY_RHO_,q),aux(VEC(i,j,k),TEMP_,q),
                        aux(VEC(i,j,k),YE_,q),aux(VEC(i,j,k),YMU_,q),
                        aux(VEC(i,j,k),HARRY_ETA_E_,q),aux(VEC(i,j,k),HARRY_ETA_MU_,q),
                        rate_mass_scale,nullptr,spectra);
                    #ifdef GRACE_LEPTON_PROFILE
                    source_profile::cell_jacobians=0;
                    #endif
                    m1_eq_system.compute_leptonic_implicit_update<true>(q,VEC(i,j,k),_idx,new_state,
                        dt,stage_weight(q,VEC(i,j,k)),pair_order,decay_order,nullptr,leptonic_seed,
                        false,false,false,false,block_jacobian,false,iterate?spectra:nullptr);
                    #ifdef GRACE_LEPTON_PROFILE
                    if(m1_eq_system.pair_active(q,VEC(i,j,k))&8) {
                        bool const ghost=i<ngz || i>=nx+ngz || j<ngz || j>=ny+ngz || k<ngz || k>=nz+ngz;
                        source_profile::harry_cells[ghost].record(source_profile::cell_jacobians);
                    }
                    #endif
                });
            parallel_for(GRACE_EXECUTION_TAG("evol","m1_pair_solve_tau"),pair_policy,
                KOKKOS_LAMBDA(VEC(int const& i,int const& j,int const& k),int const& q) {
                    harry_trial_opacity tau;
                    bool const iterate=opacity_mode==implicit_opacity_t::harry &&
                                       (m1_eq_system.pair_active(q,VEC(i,j,k))&7);
                    if(iterate) integrate_harry_opacity<true,4,5>(m1_eq_system.harry_table,
                        aux(VEC(i,j,k),HARRY_RHO_,q),aux(VEC(i,j,k),TEMP_,q),
                        aux(VEC(i,j,k),YE_,q),aux(VEC(i,j,k),YMU_,q),0.,0.,
                        rate_mass_scale,nullptr,&tau);
                    m1_eq_system.compute_pair_implicit_update<4,4,2,true>(q,VEC(i,j,k),_idx,new_state,
                        dt,stage_weight(q,VEC(i,j,k)),pair_order,nullptr,false,iterate?&tau:nullptr);
                });
        } else
        #endif
        {
        #if GRACE_M1_NU_SPECIES >= 5
        pairs::grid_rule pair_grid_rule{};
        pair_grid_rule.init(pair_order);
        #endif
        parallel_for(GRACE_EXECUTION_TAG("evol","m1_pair_solve"),pair_policy,
            KOKKOS_LAMBDA(VEC(int const& i,int const& j,int const& k),int const& q) {
                #if GRACE_M1_NU_SPECIES >= 5
                // One kernel per cell and launch: the nu_mu pair (or the four-species network) and the
                // tau aggregate share its quadrature grid; the aggregate takes the symmetrized matrix.
                int const bits=m1_eq_system.pair_active(q,VEC(i,j,k));
                double const weight=stage_weight(q,VEC(i,j,k));
                harry_trial_opacity spectra[5];
                harry_trial_opacity const* opacity=nullptr;
                if(opacity_mode==implicit_opacity_t::grey && bits) {
                    for(int s=0;s<5;++s) spectra[s].grey=m1_eq_system.grey_response(s,q,VEC(i,j,k));
                    // The aggregate pair solver advances one copy of each tau species.
                    spectra[4].grey.floor_E/=2.; spectra[4].grey.floor_N/=2.;
                    opacity=spectra;
                }
                if(opacity_mode==implicit_opacity_t::harry && bits) {
                    integrate_harry_opacity<true>(m1_eq_system.harry_table,
                        aux(VEC(i,j,k),HARRY_RHO_,q),aux(VEC(i,j,k),TEMP_,q),
                        aux(VEC(i,j,k),YE_,q),aux(VEC(i,j,k),YMU_,q),
                        aux(VEC(i,j,k),HARRY_ETA_E_,q),aux(VEC(i,j,k),HARRY_ETA_MU_,q),
                        rate_mass_scale,nullptr,spectra);
                    opacity=spectra;
                }
                pairs::kernel shared; bool have=false;
                if((bits&7) && !m1_eq_system.harry_table.n_groups) {
                    auto const mat=m1_eq_system.pair_material(q,VEC(i,j,k));
                    double const scale=m1_eq_system.pair_scale(q,VEC(i,j,k),mat.T,coupled_leptons&&(bits&8));
                    have=pairs::init_thermal_kernel(shared,mat,{bool(bits&1),bool(bits&2),bool(bits&4)},pair_order,scale,
                                     false,nullptr,&pair_grid_rule,thermal_cache);
                }
                pairs::kernel const* kern=have?&shared:nullptr;
                if(coupled_leptons)
                    m1_eq_system.compute_leptonic_implicit_update(q,VEC(i,j,k),_idx,new_state,dt,weight,
                                                                  pair_order,decay_order,kern,leptonic_seed,lagged_leptons,singlepass_leptons,decay_cache,thermal_cache,block_jacobian,grey_decay,opacity);
                else m1_eq_system.compute_pair_implicit_update<2,3>(q,VEC(i,j,k),_idx,new_state,dt,dtfact,pair_order,kern,thermal_cache);
                if(have) shared.symmetrize();
                m1_eq_system.compute_pair_implicit_update<4,4,2>(q,VEC(i,j,k),_idx,new_state,dt,weight,pair_order,kern,thermal_cache,opacity?opacity+4:nullptr);
                #else
                harry_trial_opacity aggregate;
                aggregate.grey=m1_eq_system.grey_response(2,q,VEC(i,j,k));
                aggregate.grey.floor_E/=4.; aggregate.grey.floor_N/=4.;
                m1_eq_system.compute_pair_implicit_update<2,2,4>(q,VEC(i,j,k),_idx,new_state,dt,dtfact,pair_order,nullptr,thermal_cache,
                    aggregate.grey.scale>0.?&aggregate:nullptr);
                #endif
            });
        }
        check_pair_failures(m1_eq_system.pair_failures,old_state,aux,"implicit",dt*dtfact);
        trace_pair_moments(new_state,"source-after-pairs",0,dtfact);
        Kokkos::Profiling::popRegion() ;   // "pair_solve"
    }
    #endif
    #else
    // No pair kernels: every species goes through the ordinary per-species solve.
    constexpr bool evolved_pairs=false, coupled_leptons=false;
    #endif
    if ( m1_is_active() )   // M1 activation trigger
    parallel_for(
          GRACE_EXECUTION_TAG("evol", "m1_implicit_sources")
        , policy
        , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
            if (!coupled_leptons) m1_eq_system.compute_implicit_update<0>(
                q, VEC(i,j,k), _idx, new_state, dt, dtfact
            );
            #if GRACE_M1_NU_SPECIES >= 3
            if (!coupled_leptons) m1_eq_system.compute_implicit_update<1>(
                q, VEC(i,j,k), _idx, new_state, dt, dtfact
            );
            if (!evolved_pairs) m1_eq_system.compute_implicit_update<2>(
                q, VEC(i,j,k), _idx, new_state, dt, dtfact
            );
            #endif
            #if GRACE_M1_NU_SPECIES >= 5
            if (!evolved_pairs) m1_eq_system.compute_implicit_update<3>(
                q, VEC(i,j,k), _idx, new_state, dt, dtfact
            );
            if (!evolved_pairs) m1_eq_system.compute_implicit_update<4>(
                q, VEC(i,j,k), _idx, new_state, dt, dtfact
            );
            #endif
            #ifdef GRACE_M1_PHOTONS
            m1_eq_system.compute_implicit_update<M1_PHOTON_SPECIES>(
                q, VEC(i,j,k), _idx, new_state, dt, dtfact
            );
            #endif

            // Radiation->fluid coupling is fully disabled under FREEZE_HYDRO:
            // energy, momentum AND composition (YESTAR_/YMUSTAR_) must all stay
            // frozen so M1 transport runs against a fixed background.
            #ifndef GRACE_FREEZE_HYDRO
            #if GRACE_M1_NU_SPECIES >= 3 // 3- and 5-species
            if ( do_backreaction ) {
                m1_eq_system.add_backreaction<eos_t>(
                q, VEC(i,j,k), _idx, new_state, _beos, backreact_rho_min,
                backreact_muon_partial, backreact_electron_partial
                );
            }
            #endif
            #ifdef GRACE_M1_PHOTONS
            // Photons: energy/momentum exchange only, no lepton-number
            // coupling — handled by the dedicated photon backreaction.
            if ( do_backreaction ) {
                m1_eq_system.add_backreaction_photons(
                q, VEC(i,j,k), _idx, new_state
                );
            }
            #endif
            #endif // GRACE_FREEZE_HYDRO
        }
    ) ;
    #endif
    Kokkos::fence() ;
    #if defined(GRACE_LEPTON_PROFILE) && GRACE_M1_NU_SPECIES >= 5
    source_profile::budget audit;
    parallel_reduce("source_conservation_audit",
        MDRangePolicy<Rank<GRACE_NSPACEDIM+1>>({VEC(ngz,ngz,ngz),0},{VEC(nx+ngz,ny+ngz,nz+ngz),nq}),
        KOKKOS_LAMBDA(VEC(int i,int j,int k),int q,source_profile::budget& sum) {
            double const volume=1.0/(_idx(0,q)*_idx(1,q)*_idx(2,q));
            double const dE=new_state(VEC(i,j,k),TAU_,q)-old_state(VEC(i,j,k),TAU_,q);
            double const dye=new_state(VEC(i,j,k),YESTAR_,q)-old_state(VEC(i,j,k),YESTAR_,q);
            double const dym=new_state(VEC(i,j,k),YMUSTAR_,q)-old_state(VEC(i,j,k),YMUSTAR_,q);
            double energy=dE,number[5];
            for(int s=0;s<5;++s) {
                int const e=ERAD1_+s*GRACE_N_M1_VARS,n=NRAD1_+s*GRACE_N_M1_VARS;
                energy+=new_state(VEC(i,j,k),e,q)-old_state(VEC(i,j,k),e,q);
                number[s]=new_state(VEC(i,j,k),n,q)-old_state(VEC(i,j,k),n,q);
            }
            double const defect=coupled_leptons?aux(VEC(i,j,k),PAIR_DECAY_DQ_,q):0;
            sum.v[0]+=volume*old_state(VEC(i,j,k),DENS_,q);
            sum.v[1]+=volume*Kokkos::fabs(energy);
            sum.v[2]+=volume*Kokkos::fabs(dye+number[0]-number[1]);
            sum.v[3]+=volume*Kokkos::fabs(dym+number[2]-number[3]);
            sum.v[4]+=volume*defect; sum.v[5]+=volume*Kokkos::fabs(defect);
            sum.v[6]+=volume*Kokkos::fabs(dE); sum.v[7]+=volume*Kokkos::fabs(dye);
            sum.v[8]+=volume*Kokkos::fabs(dym); sum.v[9]+=volume*(dye+dym);
        },audit);
    source_profile::write_budget(parallel::mpi_comm_rank(),t,dt*dtfact,audit);
    #endif
    Kokkos::Profiling::popRegion() ;   // "M1"
}


template< typename eos_t >
void advance_substep( double const t, double const dt, double const dtfact
                    , var_array_t& new_state
                    , var_array_t& old_state
                    , staggered_variable_arrays_t & new_stag_state
                    , staggered_variable_arrays_t & old_stag_state )
{
    GRACE_PROFILING_PUSH_REGION("evol") ;
    using namespace grace ;
    using namespace Kokkos  ;

    //**************************************************************************************************/
    compute_fluxes<eos_t>(t,dt,dtfact,new_state,old_state,new_stag_state,old_stag_state) ;
    //**************************************************************************************************/
    compute_emfs(t,dt,dtfact,new_state,old_state,new_stag_state,old_stag_state) ;
    //**************************************************************************************************/
#ifdef GRACE_ENABLE_FOFC
    flag_fofc_cells<eos_t>(t,dt,dtfact,new_state,old_state,new_stag_state,old_stag_state) ;
    //**************************************************************************************************/
    apply_fofc_correction<eos_t>(t,dt,dtfact,new_state,old_state,new_stag_state,old_stag_state) ;
    //**************************************************************************************************/
#endif
    auto flux_context = reflux_fill_flux_buffers() ;
    //**************************************************************************************************/
    auto emf_context = reflux_fill_emf_buffers() ;
    //**************************************************************************************************/
    reflux_correct_fluxes(flux_context) ;
    //**************************************************************************************************/
    // Mass-conservation diagnostic: integrate the DENS face flux over the
    // outer (non-periodic) domain boundary using the SAME (corrected) flux
    // about to be applied to the state.  Weighted by dt·dtfact so each RK
    // substage contributes correctly; sticky across substages within an
    // output interval, MPI-reduced and flushed by the diagnostic.
    boundary_outflow_t::get().accumulate(dt, dtfact) ;
    //**************************************************************************************************/
    add_fluxes_and_source_terms<eos_t>(t,dt,dtfact,new_state,old_state,new_stag_state,old_stag_state) ;
    //**************************************************************************************************/
    reflux_correct_emfs(emf_context) ;
    //**************************************************************************************************/
    update_CT(t,dt,dtfact,new_state,old_state,new_stag_state,old_stag_state) ;
    //**************************************************************************************************/
    update_fd(t,dt,dtfact,new_state,old_state,new_stag_state,old_stag_state) ;
    //**************************************************************************************************/
    #ifdef GRACE_M1_OPTICAL_DEPTH
    // Eikonal optical-depth relaxation: read tau/metric from old_state (valid
    // ghosts) + lagged kappa (aux), write the relaxed tau into new_state's
    // interior.  Placed here so the caller's apply_boundary_conditions
    // exchanges the fresh tau before set_m1_eas computes kappa from it
    // (tau -> ghost exchange -> kappa, as in Cactus frankfurt_m1).
    if ( m1_is_active() && get_tau_policy_kind() == tau_policy_kind_t::eikonal ) {
        auto& aux = grace::variable_list::get().getaux() ;
        // Profiling region; the ghost exchange of tau happens later, outside it.
        Kokkos::Profiling::pushRegion("optical_depth") ;
        update_m1_optical_depth(old_state, new_state, aux) ;
        Kokkos::Profiling::popRegion() ;   // "optical_depth"
    }
    #endif
    //**************************************************************************************************/
    parallel::mpi_barrier() ;
    Kokkos::fence() ;
    GRACE_PROFILING_POP_REGION ;
}

#if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_Z4
void compute_constraint_violations() {
    using namespace grace ;
    using namespace Kokkos  ;
    DECLARE_GRID_EXTENTS ;
    //**************************************************************************************************/
    // fetch some stuff
    auto& idx     = grace::variable_list::get().getinvspacings() ;
    auto& aux     = grace::variable_list::get().getaux()     ;
    auto& state   = grace::variable_list::get().getstate()   ;
    auto& curv_scratch = grace::variable_list::get().getz4ccurvscratch() ;
    auto dev_coords = grace::coordinate_system::get().get_device_coord_system() ;
    auto dummy = grace::variable_list::get().getstaggeredstate() ;
    //**************************************************************************************************/
    z4c_system_t z4c_eq_system(state,aux,dummy,curv_scratch) ;
    //**************************************************************************************************/
    auto policy =
    MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz,ny+ngz,nz+ngz),nq}
        ) ;
    parallel_for( GRACE_EXECUTION_TAG("EVOL","z4c_compute_constraint_violations")
                , policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
                {
                    z4c_eq_system(auxiliaries_computation_kernel_t{}, VEC(i,j,k), q, idx, dev_coords);
                }) ;
    //**************************************************************************************************/
}

// Fast variant: requires _z4c_curv_scratch to hold Ricci + Gammatudd + matter
// sources consistent with the current state (true immediately after the last
// matter/wave/conn dispatch of an RK step, invalid after regrid or fresh
// initial data).
// Avoids rebuilding Christoffel / Ricci / matter from scratch; only recomputes
// gtuu/Atuu/AA, GammatDu and 5 centered first-deriv stencils before calling
// z4c_get_constraints.
void compute_constraint_violations_fast() {
    using namespace grace ;
    using namespace Kokkos ;
    DECLARE_GRID_EXTENTS ;
    auto& idx          = grace::variable_list::get().getinvspacings() ;
    auto& aux          = grace::variable_list::get().getaux() ;
    auto& state        = grace::variable_list::get().getstate() ;
    auto& curv_scratch = grace::variable_list::get().getz4ccurvscratch() ;
    auto dummy         = grace::variable_list::get().getstaggeredstate() ;
    z4c_system_t z4c_eq_system(state,aux,dummy,curv_scratch) ;
    auto policy =
    MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(ngz,ngz,ngz),0}
            , {VEC(nx+ngz,ny+ngz,nz+ngz),nq}
        ) ;
    parallel_for( GRACE_EXECUTION_TAG("EVOL","z4c_compute_constraint_violations_fast")
                , policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
                {
                    z4c_eq_system.compute_constraints_fast(VEC(i,j,k), q, idx) ;
                }) ;
}

void enforce_algebraic_constraints(grace::var_array_t& state) {
    using namespace grace ;
    using namespace Kokkos ;
    DECLARE_GRID_EXTENTS ;
    //**************************************************************************************************/
    // fetch some stuff
    auto& idx     = grace::variable_list::get().getinvspacings() ;
    auto& aux     = grace::variable_list::get().getaux()     ;
    auto& curv_scratch = grace::variable_list::get().getz4ccurvscratch() ;
    auto dev_coords = grace::coordinate_system::get().get_device_coord_system() ;
    auto dummy = grace::variable_list::get().getstaggeredstate() ;
    //**************************************************************************************************/
    z4c_system_t z4c_eq_system(state,aux,dummy,curv_scratch) ;
    //**************************************************************************************************/
    auto policy =
    MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
              {VEC(0,0,0),0}
            , {VEC(nx+2*ngz,ny+2*ngz,nz+2*ngz),nq}
        ) ;
    //**************************************************************************************************/
    parallel_for( GRACE_EXECUTION_TAG("EVOL","z4c_update")
                , policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q)
                {
                    z4c_eq_system.impose_algebraic_constraints(state,i,j,k,q) ;
                }) ;
    //**************************************************************************************************/
};
#endif


// Explicit template instantiation
#define INSTANTIATE_TEMPLATE(EOS)                                     \
template                                                              \
void advance_substep<EOS>( double const , double const , double const \
                         , grace::var_array_t&                        \
                         , grace::var_array_t&                        \
                         , grace::staggered_variable_arrays_t &       \
                         , grace::staggered_variable_arrays_t &       \
                        ) ;                                           \
template                                                              \
void advance_implicit_substep<EOS>(                                   \
                           double const , double const , double const \
                         , grace::var_array_t&                        \
                         , grace::var_array_t&                        \
                         , grace::staggered_variable_arrays_t &       \
                         , grace::staggered_variable_arrays_t &       \
                         , grace::var_array_t const&                   \
                        ) ;                                           \
template                                                              \
void compute_fluxes<EOS>( double const , double const , double const \
                        , grace::var_array_t&                        \
                        , grace::var_array_t&                        \
                        , grace::staggered_variable_arrays_t &       \
                        , grace::staggered_variable_arrays_t &       \
                        ) ;                                          \
template                                                             \
void add_fluxes_and_source_terms<EOS>( double const , double const , double const \
                        , grace::var_array_t&                        \
                        , grace::var_array_t&                        \
                        , grace::staggered_variable_arrays_t &       \
                        , grace::staggered_variable_arrays_t &       \
                        ) ;                                          \
template                                                              \
void evolve_impl<EOS>()

INSTANTIATE_TEMPLATE(grace::hybrid_eos_t<grace::piecewise_polytropic_eos_t>) ;
INSTANTIATE_TEMPLATE(grace::hybrid_eos_t<grace::tabulated_cold_eos_t>) ;
INSTANTIATE_TEMPLATE(grace::tabulated_eos_t) ;
INSTANTIATE_TEMPLATE(grace::leptonic_eos_4d_t) ;
INSTANTIATE_TEMPLATE(grace::ideal_gas_eos_t) ;
#undef INSTANTIATE_TEMPLATE


// flag_fofc_cells / apply_fofc_correction exist only under the FOFC gate, so
// their explicit instantiations are gated too (moved out of INSTANTIATE_TEMPLATE).
#ifdef GRACE_ENABLE_FOFC
#define INSTANTIATE_FOFC_TEMPLATE(EOS)                                       \
template                                                                     \
void flag_fofc_cells<EOS>( double const , double const , double const        \
                         , grace::var_array_t&                               \
                         , grace::var_array_t&                               \
                         , grace::staggered_variable_arrays_t &              \
                         , grace::staggered_variable_arrays_t &              \
                         ) ;                                                  \
template                                                                     \
void apply_fofc_correction<EOS>( double const , double const , double const  \
                         , grace::var_array_t&                               \
                         , grace::var_array_t&                               \
                         , grace::staggered_variable_arrays_t &              \
                         , grace::staggered_variable_arrays_t &              \
                         )
INSTANTIATE_FOFC_TEMPLATE(grace::hybrid_eos_t<grace::piecewise_polytropic_eos_t>) ;
INSTANTIATE_FOFC_TEMPLATE(grace::hybrid_eos_t<grace::tabulated_cold_eos_t>) ;
INSTANTIATE_FOFC_TEMPLATE(grace::tabulated_eos_t) ;
INSTANTIATE_FOFC_TEMPLATE(grace::leptonic_eos_4d_t) ;
INSTANTIATE_FOFC_TEMPLATE(grace::ideal_gas_eos_t) ;
#undef INSTANTIATE_FOFC_TEMPLATE
#endif
}
