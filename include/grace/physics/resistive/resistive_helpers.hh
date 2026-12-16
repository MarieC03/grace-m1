/**
 * @file resistive_helpers.hh
 * @author Marcel Ruff (ruff@itp.uni-frankfurt.de)
 * @brief Helpers for resistive.
 * @date 2026-11-10
 *
 * @copyright This file is part of the General Relativistic Astrophysics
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
#ifndef GRACE_PHYSICS_RES_HELPERS_HH
#define GRACE_PHYSICS_RES_HELPERS_HH

#include "Kokkos_MathematicalFunctions.hpp"
#include "grace/data_structures/memory_defaults.hh"
#include "grace/data_structures/variable_indices.hh"
#include "grace/data_structures/variable_properties.hh"
#include "grace/physics/fd_subexpressions.hh"
#include "grace/utils/grace_utils.hh"
#include "grace/utils/inline.h"
#include "grace/utils/math.hh"
#include "grace/utils/metric_utils.hh"
#include <array>
#include <grace_config.h>
#include <grace/config/config_parser.hh>
#include <grace/physics/resistive/resistive_regime_subexpressions.hh>
/**
 * @brief Resistive parameters
 *
 * Follows Tenes2026 v2.
 * */
struct resistive_params_t {
    double res_0;     //!< Peak Resistivity
    double res_f;    //!< Lowest resistivity value
    double rho_th;   //!< Critical transition density (see Tenet2026 v2 fig. 4)
    double lambda;   //!< Logarithmic width for the resistivity profile
} ;

namespace grace {

/** @brief Get resistive parameters from the parameter store.
 */
GRACE_ALWAYS_INLINE
resistive_params_t get_resistive_params()
{
    resistive_params_t resistive_params;

    resistive_params.res_0  = grace::get_param<double>("resistive", "res_0");
    resistive_params.res_f  = grace::get_param<double>("resistive", "res_f");
    resistive_params.rho_th = grace::get_param<double>("resistive", "rho_th");
    resistive_params.lambda = grace::get_param<double>("resistive", "lambda");

    return resistive_params;
}

/**
 * @brief Device function for resistivity res following Tenes2026 v2 eq. 46.
 * */
GRACE_ALWAYS_INLINE GRACE_HOST_DEVICE double
compute_res(double const& rho, resistive_params_t const& resistive_params){
    double const res_0  = resistive_params.res_0;
    double const res_f  = resistive_params.res_f;
    double const rho_th = resistive_params.rho_th;
    double const lambda = resistive_params.lambda;

    double const res    = ((res_0 - res_f) / 2) * (1 + Kokkos::tanh(Kokkos::log10(rho / rho_th) / lambda));

    return res;
}

/**
 * @brief Device function for second oder averaging onto edges 
 * using 4 cell centred values along direction idir. 
 * Use the enums X_EDGE_INTERP_ etc. for idir.
 * */
template <typename View>
GRACE_ALWAYS_INLINE GRACE_HOST_DEVICE double
edge_interp_2(View const& view,
                VEC(int const& i, int const& j, int const& k),
                int const& ivar, int const& q, int const& idir) {
    int const di = utils::delta(0, idir);
    int const dj = utils::delta(1, idir);
#ifdef GRACE_3D
    int const dk = utils::delta(2, idir);
#else 
    int constexpr dk = 0;
#endif

    double const view_1 = view(VEC(i , j, k), ivar, q);
    double const view_2 = view(VEC(i - di, j - dj, k - dk), ivar, q);
    double const view_3 = view(VEC(i - di - dj, j - dj - dk, k - dk - di), ivar, q);
    double const view_4 = view(VEC(i - dj, j - dk, k - di), ivar, q);

    return 0.25 * (view_1 + view_2 + view_3 + view_4);
}

/**
 * @brief Interp three metric onto edges.
 * */
template<typename View>
GRACE_ALWAYS_INLINE GRACE_HOST_DEVICE grace::metric_array_t
compute_edge_metric(View const& state,
                VEC(int const& i, int const& j, int const& k),
                int const& q, int const& idir) {
    auto interp = [&](int const ivar) {
        return edge_interp_2(state, VEC(i, j, k), ivar, q, idir);
    };

#if GRACE_METRIC_EVOL == GRACE_METRIC_EVOL_COWLING
    return grace::metric_array_t(
            {interp(GXX_), interp(GXY_), interp(GXZ_), interp(GYY_), interp(GYZ_), interp(GZZ_)}, 
            {interp(BETAX_), interp(BETAY_), interp(BETAZ_)}, 
            interp(ALP_));
#else
    return grace::metric_array_t(
            {interp(GTXX_), interp(GTXY_), interp(GTXZ_), interp(GTYY_), interp(GTYZ_), interp(GTZZ_)}, 
            interp(CHI_),
            {interp(BETAX_), interp(BETAY_), interp(BETAZ_)}, 
            interp(ALP_));
#endif
}

/** 
 * @brief Wrapper to interp spatial four vectors onto face edges.
 * */
template<typename View>
GRACE_ALWAYS_INLINE GRACE_HOST_DEVICE std::array<double, 4>
get_face_edge_4vec(View const& view,
                VEC(int const& i, int const& j, int const& k),
                int const& ivar_x, int const& ivar_y, int const& ivar_z,
                int const& q, int const& idir) {
    return std::array<double, 4>{0.0,
                                edge_interp_2(view, VEC(i,j,k), ivar_x, q, idir),
                                edge_interp_2(view, VEC(i,j,k), ivar_y, q, idir),
                                edge_interp_2(view, VEC(i,j,k), ivar_z, q, idir)};
}

/** 
 * @brief Wrapper to interp spatial three vectors onto face edges.
 * */
template<typename View>
GRACE_ALWAYS_INLINE GRACE_HOST_DEVICE std::array<double, 3>
get_face_edge_3vec(View const& view,
                VEC(int const& i, int const& j, int const& k),
                int const& ivar_x, int const& ivar_y, int const& ivar_z,
                int const& q, int const& idir) {
    return std::array<double, 3>{
                                edge_interp_2(view, VEC(i,j,k), ivar_x, q, idir),
                                edge_interp_2(view, VEC(i,j,k), ivar_y, q, idir),
                                edge_interp_2(view, VEC(i,j,k), ivar_z, q, idir)};
}

/**
 * @brief Helper to get sqrtgF from state and aux provided quantities.
 * */
GRACE_ALWAYS_INLINE GRACE_HOST_DEVICE void
compute_sqrtgF_from_aux(const metric_array_t& gdd, const std::array<double, 4>& Bu, const std::array<double, 3>& zvec_u, double (*sqrtgF)[6]) {
    const std::array<double, 4> Bd = gdd.lower_4vec(Bu);

    const std::array<double, 3> zvec_d = gdd.lower(zvec_u);

    const double W = Kokkos::sqrt(gdd.square_vec(zvec_u) + 1);

    const std::array<double, 3> vu = {zvec_u[0] / W, zvec_u[1] / W, zvec_u[2] / W};

    const std::array<double, 3> beta_u = {gdd.beta(0), gdd.beta(1), gdd.beta(2)};
    const std::array<double, 3> beta_d = gdd.lower(beta_u);

    const double vd_0 = gdd.contract_vec_covec(vu, beta_d);

    const double wd[4] = {-gdd.alp() + vd_0, zvec_d[0] / W, zvec_d[1] / W, zvec_d[2] / W};

    resistive_get_sqrtgF(gdd.alp(), Bd.data(), wd, sqrtgF);
}

/**
 * @brief Helper to get dsqrtgF in idir-direction from sqrtgF
 * */
template<typename View>
GRACE_ALWAYS_INLINE GRACE_HOST_DEVICE std::array<double, 18>
compute_dsqrtgF_dx(const View& sqrtgF, VEC(const int& i, const int& j, const int& k), const int& q, const double& invh, const int& idir) {
    double dsqrtgF_dx[18];
    for (int c = 0; c < 6; c++) {
        const auto sqrtgF_sv = Kokkos::subview(sqrtgF, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL(), c + 6 * idir, q);
        fd_der_x<2>(sqrtgF_sv, VEC(i,j,k), invh, &dsqrtgF_dx[c]);
        fd_der_y<2>(sqrtgF_sv, VEC(i,j,k), invh, &dsqrtgF_dx[c+6]);
        fd_der_z<2>(sqrtgF_sv, VEC(i,j,k), invh, &dsqrtgF_dx[c+12]);
    }
    return std::to_array(dsqrtgF_dx);
}

/**
 * @brief Helper for apply_resistive_emf_correction
 * */
template<typename View>
GRACE_ALWAYS_INLINE GRACE_HOST_DEVICE double
compute_emf_correction_term(const var_array_t& state, const var_array_t& aux, 
            const View& sqrtgF, const resistive_params_t& res_params,
            const scalar_array_t<GRACE_NSPACEDIM>& idx,
            VEC(const int& i, const int& j, const int& k),
            const int& q, const int& idir) {
    // Use d instead of idir when working with edge_interp_2
    constexpr int d[3] = {X_EDGE_INTERP_, Y_EDGE_INTERP_, Z_EDGE_INTERP_};

    auto assign_divF = [](const double& sqrtg, const std::array<double, 18>& dsqrtgF_dx) {
        double divF[4];
        resistive_get_divF(sqrtg, dsqrtgF_dx.data(), &divF);
        return std::to_array(divF);
    };

    auto assign_E1 = [](
            const double& alp, 
            const std::array<double, 4>& uu,
            const std::array<double, 4>& ud,
            const std::array<double, 4>& nd,
            const std::array<double, 4>& divF) {
        double E1u[4];
        resistive_get_E1(alp, uu.data(), ud.data(), nd.data(), divF.data(), &E1u);
        return std::to_array(E1u);
    };

    const metric_array_t gdd = compute_edge_metric(state, VEC(i,j,k), q, d[idir]);

    const std::array<double, 18> dsqrtgF_dx = compute_dsqrtgF_dx(sqrtgF, VEC(i,j,k), q, idx(idir, q), idir);

    const std::array<double, 4> divF = assign_divF(gdd.sqrtg(), dsqrtgF_dx);

    const std::array<double, 3> zvec_u = get_face_edge_3vec(aux, VEC(i, j, k), ZVECX_, ZVECY_, ZVECZ_, q, d[idir]);
    const double W = Kokkos::sqrt(gdd.square_vec(zvec_u) + 1);
    const double alp = gdd.alp();
    const std::array<double, 3> beta = {gdd.beta(0), gdd.beta(1), gdd.beta(2)};
    const std::array<double, 4> uu = {
        W / alp, 
        -beta[0] * W / alp + zvec_u[0], 
        -beta[1] * W / alp + zvec_u[1], 
        -beta[2] * W / alp + zvec_u[2]};
    const std::array<double, 4> ud = gdd.lower_4vec(uu);
    const std::array<double, 4> nd = {-alp, 0, 0, 0};

    const std::array<double, 4> E1u = assign_E1(alp, uu, ud, nd, divF);

    const double rho = edge_interp_2(aux, VEC(i,j,k), RHO_, q, d[idir]);
    const double res = compute_res(rho, res_params);
    const double c = res * alp;

    const std::array<double, 3> corr_d = gdd.lower({E1u[1] * c, E1u[2] * c, E1u[3] * c});

    // emf correction only needs the idir component of corr_d so no need to return everything
    return corr_d[idir];
}

}
#endif // GRACE_PHYSICS_RES_HELPERS_HH
