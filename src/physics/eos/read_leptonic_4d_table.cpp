/**
 * @file read_leptonic_4d_table.cpp
 * @author Marie Cassing (mcassing@itp.uni-frankfurt.de)
 * @author Keneth Miler (miler@itp.uni-frankfurt.de)
 * @brief  Reader for the Margherita-style leptonic EOS HDF5, combined
 *         with a GRACE-native baryon table.
 *
 *         The baryon side is loaded via the existing read_eos_table()
 *         pipeline (so it honours [eos.tabulated_eos.table_format] =
 *         "stellarcollapse" or "compose").  The leptonic side is read
 *         here: the electronic and muonic 9-variable tables are
 *         layered on top of the same (rho, T, Y_e) grid as the baryon
 *         table.
 *
 *         Lepton-table conventions:
 *           - Pressures, epsilons, entropies, chemical potentials are
 *             stored in their final units (geometric pressure / eps,
 *             k_B/baryon for s, MeV for mu).  No unit conversion is
 *             applied here.
 *           - The (rho, T) axes from the leptonic file are not used:
 *             we reuse the baryon table's natural-log (rho, T) axes.
 *           - yle_table stores linear Y_le values; ymu_table stores
 *             log(Ymu) values (Margherita convention).
 *           - eos_ylemin/max should equal eos_yemin/max of the baryon
 *             table (Margherita convention; a warning is issued if not).
 *
 *         File layout (h5ls -r):
 *             /nrho /ntemp /nyle /nymu             int
 *             /logrho_table /logtemp_table          double  -- unused
 *             /yle_table  /ymu_table                double[nyle], double[nymu]
 *             /eos_ylemin /eos_ylemax /eos_ymumin /eos_ymumax  double
 *             /electronic_eos_tables   double[9, nyle, nT, nrho]
 *             /muonic_eos_tables       double[9, nymu, nT, nrho]
 *
 * @date   2026-05-15
 *
 * @copyright This file is part of the General Relativistic Astrophysics
 * Code for Exascale (GRACE).
 * GRACE is an evolution framework that uses Finite Volume
 * methods to simulate relativistic spacetimes and plasmas.
 * Copyright (C) 2026 Marie Cassing, Keneth Miler
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include <grace/physics/eos/leptonic_eos_4d.hh>
#include <grace/physics/eos/read_leptonic_4d_table.hh>
#include <grace/physics/eos/read_eos_table.hh>
#include <grace/physics/eos/tabulated_eos.hh>
#include <grace/parallel/mpi_wrappers.hh>
#include <grace/physics/eos/unit_system.hh>
#include <grace/physics/eos/physical_constants.hh>
#include <grace/utils/grace_utils.hh>
#include <grace/system/grace_system.hh>
#include <grace/config/config_parser.hh>
#include <grace/errors/error.hh>

#include <hdf5.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <utility>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace grace {

// ============================================================
//  Small HDF5 helper.
// ============================================================
namespace {

template <typename T>
inline void h5_read(hid_t file, const char* name, T* out, hid_t type,
                    std::vector<hsize_t> const& shape={})
{
    hid_t ds = H5Dopen(file, name, H5P_DEFAULT) ;
    if(ds<0) ERROR("Could not open HDF5 dataset '" << name << "'");
    hid_t space=H5Dget_space(ds);
    if(space<0) { H5Dclose(ds); ERROR("Could not inspect leptonic HDF5 dataset " << name); }
    int const rank=H5Sget_simple_extent_ndims(space);
    if(rank<0) { H5Sclose(space); H5Dclose(ds); ERROR("Could not read HDF5 rank for " << name); }
    std::vector<hsize_t> dims(rank);
    H5Sget_simple_extent_dims(space,dims.data(),nullptr);
    bool const matches=shape.empty()?H5Sget_simple_extent_npoints(space)==1:dims==shape;
    H5Sclose(space);
    if(!matches) { H5Dclose(ds); ERROR("Leptonic HDF5 dimensions disagree with EOS metadata for " << name); }
    herr_t e = H5Dread(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out) ;
    H5Dclose(ds) ;
    if(e<0) ERROR("Failed to read HDF5 dataset '" << name << "'");
}

} // anonymous

// ============================================================
//  Constants
// ============================================================
namespace {
    // Muon rest mass [MeV] — same value used in leptonic_eos_4d.hh
    constexpr double MU_MASS_MEV = 105.6583755 ;
    // Neutron-proton mass difference [MeV].  FIL/Margherita PARITY: the
    // reference subtracts Qnp in the neutrino chemical potentials and the
    // beta-equilibrium conditions, so we must do the same to reproduce its
    // Ye/Ymu (empirically verified against FIL: Ye 0.0595->0.0601 at the
    // central point matches FIL's 0.06014 only with this Qnp).
    constexpr double Qnp = 1.29333236 ;
} // anonymous namespace


// ============================================================
//  npe beta equilibrium (Y_mu fixed)
//
//  Solves  mu_e(Y_e) + mu_p(Y_e + Y_mu) - mu_n(Y_e + Y_mu) - Qnp = 0
//  for Y_e, with Y_mu held constant.  Used both as the pure-npe
//  fallback and as the inner solve inside solve_muon_beta_eq.
//  NB: FIL/Margherita parity — the reference subtracts Qnp in the
//  electron-neutrino chemical potential, so we do too (see Qnp above).
//  Device-callable: the cold table is generated in a kernel, one row per thread.
// ============================================================
static KOKKOS_INLINE_FUNCTION double
solve_npe_beta_eq(
    const leptonic_eos_4d_t& eos,
    double lrho, double ltemp,
    double ymu,          ///< fixed muon fraction for this solve
    double ye_guess,
    double tol = 1e-14)
{
    using E = leptonic_eos_4d_t ;

    double const ye_lo = eos.ele_table._ye(0) ;
    double const ye_hi = eos.ele_table._ye(eos.nye - 1) ;

    auto residual = [&](double ye) -> double {
        double const yp  = Kokkos::fmin(eos.get_c2p_ye_max(),
                           Kokkos::fmax(eos.get_c2p_ye_min(), ye + ymu)) ;
        double const mue = eos.ele_table   .interp(lrho, ltemp, ye, E::TABMUELE) ;
        double const mup = eos.baryon_table.interp(lrho, ltemp, yp, E::TABMUP)   ;
        double const mun = eos.baryon_table.interp(lrho, ltemp, yp, E::TABMUN)   ;
        return mue + mup - mun - Qnp ;
    } ;

    // Try a narrow bracket around the guess first; widen to full range
    // if there is no sign change.
    double a = Kokkos::fmax(ye_lo, ye_guess - 0.05) ;
    double b = Kokkos::fmin(ye_hi, ye_guess + 0.05) ;
    if (residual(a) * residual(b) > 0.) {
        a = ye_lo ;
        b = ye_hi ;
    }

    auto f_npe = [&](double ye){ return residual(ye) ; } ;
    return utils::brent(f_npe, a, b, tol) ;
}


//! One cold-table row's beta equilibrium, plus the diagnostics the host logs afterwards.
struct cold_row_beta_eq_t {
    double ye, ymu ;
    bool   muons_present ;
    double mu_mu_at_min, f_lo, f_hi ;
} ;

// ============================================================
//  Full npe-mu beta equilibrium
//
//  Two coupled conditions (FIL/Margherita parity, Qnp subtracted):
//      (1)  mu_e(Y_e) = mu_mu(Y_mu)        => Y_e = f(Y_mu)   [Qnp cancels]
//      (2)  mu_n - mu_p - mu_mu + Qnp = 0  => outer Brent on log(Y_mu)
//
//  Algorithm (mirrors Margherita / leptonic_eos_impl.hh):
//    Outer Brent over log(Y_mu) in [log(ymu_min), log(ymu_max)]:
//      a. Evaluate mu_mu from the muon table at the trial log(Y_mu).
//      b. Find Y_e such that mu_e(Y_e) = mu_mu  [inner Brent on Y_e].
//      c. yp = clamp(Y_e + Y_mu, yemin, yemax)  (charge neutrality).
//      d. Residual = mu_n(yp) - mu_p(yp) - mu_mu.
//
//  If the residual has no sign change over the Y_mu range, muons are
//  absent at this (rho, T): fall back to a pure npe solve with
//  Y_mu = ymu_min.
//
//  Returns {Y_e, Y_mu, muons_present} and the diagnostics.  The brackets span the
//  full ranges, so a row does not depend on its neighbours (ye_guess is overwritten
//  before it is used).
// ============================================================
static KOKKOS_INLINE_FUNCTION cold_row_beta_eq_t
solve_muon_beta_eq(
    const leptonic_eos_4d_t& eos,
    double lrho, double ltemp,
    double ye_guess,
    double tol = 1e-14)
{
    using E = leptonic_eos_4d_t ;

    double const lymu_lo = Kokkos::log(eos.get_c2p_ymu_min()) ;
    double const lymu_hi = Kokkos::log(eos.get_c2p_ymu_max()) ;
    double const ye_lo   = eos.ele_table._ye(0) ;
    double const ye_hi   = eos.ele_table._ye(eos.nye - 1) ;

    // ---- Inner solve: Y_e such that mu_e(Y_e) = mu_mu_target ----
    auto find_ye_for_mue = [&](double mu_mu_target) -> double {
        double const mue_lo = eos.ele_table.interp(lrho, ltemp, ye_lo, E::TABMUELE) ;
        double const mue_hi = eos.ele_table.interp(lrho, ltemp, ye_hi, E::TABMUELE) ;
        // Clamp if the target lies outside the table's mu_e range.
        if (mu_mu_target <= Kokkos::fmin(mue_lo, mue_hi)) return ye_lo ;
        if (mu_mu_target >= Kokkos::fmax(mue_lo, mue_hi)) return ye_hi ;
        auto f_inner = [&](double ye){
            return eos.ele_table.interp(lrho, ltemp, ye, E::TABMUELE)
                   - mu_mu_target ;
        } ;
        return utils::brent(f_inner, ye_lo, ye_hi, tol) ;
    } ;

    // ---- Diagnostic only: mu_mu at the bottom of the Y_mu range ----
    // NB: do NOT gate the solve on mu_mu(Ymu_min) vs m_mu.  At Ymu_min the
    // muon gas is dilute at EVERY density, so its full chemical potential
    // sits below the rest mass everywhere and such a check would switch
    // muons off globally.  Muon presence is decided by the sign-change
    // check on the outer residual below (the reference EOS_Leptonic
    // implementation likewise detects the no-muon case after the solve).
    double const mu_mu_at_min = eos.muon_table.interp(
        lrho, ltemp, lymu_lo, E::TABMUMU) ;

    // ---- Outer Brent over log(Y_mu) ----
    // ye_running is updated as a side-effect so the converged Y_e is
    // available without an extra table call after the root is found.
    double ye_running = ye_guess ;

    auto outer_residual = [&](double lymu) -> double {
        double const ymu_loc = Kokkos::exp(lymu) ;
        double const mu_mu   = eos.muon_table.interp(
            lrho, ltemp, lymu, E::TABMUMU) ;
        ye_running           = find_ye_for_mue(mu_mu) ;
        double const yp      = Kokkos::fmin(eos.get_c2p_ye_max(),
                               Kokkos::fmax(eos.get_c2p_ye_min(),
                                            ye_running + ymu_loc)) ;
        double const mu_p    = eos.baryon_table.interp(lrho, ltemp, yp, E::TABMUP) ;
        double const mu_n    = eos.baryon_table.interp(lrho, ltemp, yp, E::TABMUN) ;
        // = 0 at equilibrium: mu_mu = mu_n - mu_p + Qnp.  FIL/Margherita
        // parity: the muon-neutrino chemical potential subtracts Qnp
        // (mu_numu = mu_mu + mu_p - mu_n - Qnp = 0), which rearranges to
        // mu_n - mu_p - mu_mu + Qnp = 0 here.
        return mu_n - mu_p - mu_mu + Qnp ;
    } ;

    // If no sign change across the full Y_mu range, muons are
    // suppressed at this thermodynamic point: fall back to npe.
    double const f_lo = outer_residual(lymu_lo) ;
    double const f_hi = outer_residual(lymu_hi) ;
    if (f_lo * f_hi > 0.) {
        double const ye = solve_npe_beta_eq(
            eos, lrho, ltemp, eos.get_c2p_ymu_min(), ye_running, tol) ;
        return { ye, eos.get_c2p_ymu_min(), false, mu_mu_at_min, f_lo, f_hi } ;
    }

    auto f_outer = [&](double lymu){ return outer_residual(lymu) ; } ;
    double const lymu_eq = utils::brent(f_outer, lymu_lo, lymu_hi, tol) ;

    // One final evaluation at the converged log(Y_mu) to get the
    // consistent Y_e (outer_residual updates ye_running each call,
    // but the last internal call in brent may not be at the root).
    double const ymu_eq = Kokkos::exp(lymu_eq) ;
    double const mu_mu  = eos.muon_table.interp(
        lrho, ltemp, lymu_eq, E::TABMUMU) ;
    double const ye_eq  = find_ye_for_mue(mu_mu) ;

    // If Ye is pinned to the ceiling, the solution is unphysical
    // — fall back to npe
    if (ye_eq >= ye_hi * 0.9999) {
        double const ye = solve_npe_beta_eq(
            eos, lrho, ltemp, eos.get_c2p_ymu_min(), ye_running, tol) ;
        return { ye, eos.get_c2p_ymu_min(), false, mu_mu_at_min, f_lo, f_hi } ;
    }

    return { ye_eq, ymu_eq, true, mu_mu_at_min, f_lo, f_hi } ;
}


// ============================================================
//  .grace file writer
//
//  Format (mirrors read_leptonic_cold_table):
//    Line 1 : description comment
//    Line 2 : nrows
//    Lines 3+: log(rho)  col0  col1 ... col(NCOLS-1)
// ============================================================
template < typename HData, typename HRho >   // host mirrors of the device views, any layout
static void
write_leptonic_cold_table(
    const std::string& filename,
    const HData& h_data,
    const HRho&  h_rho,
    double T_cold, double energy_shift, double baryon_mass)
{
    int const nrho  = static_cast<int>(h_rho .extent(0)) ;
    int const ncols = static_cast<int>(h_data.extent(1)) ;

    std::ofstream out(filename) ;
    if (!out.is_open()) {
        GRACE_WARN("Cold table writer: could not open '{}' for writing — skipping.",
                   filename) ;
        return ;
    }

    // Line 1: description
    out << "# GRACE leptonic cold table  T=" << std::fixed << std::setprecision(4)
        << T_cold << " MeV  nrho=" << nrho
        << "  ncols=" << ncols + 1   // +1 because reader expects rho prepended
        << "  col0=log(rho)  col1=log(T)  col2=Ye  col3=Ymu"
           "  col4=log(P)  col5=log(eps+shift)  col6=cs2  col7=entropy\n" ;

    // Metadata in the reader's "key = value" form (read_eos_table.cpp), so the
    // table is self-describing: col5 is log(eps + energy_shift), and rho is a
    // rest-mass density built with THIS baryon mass -- both are needed to
    // recover a physical eps, and to convert n_B <-> rho consistently.
    out << std::scientific << std::setprecision(17)
        << "# energy_shift = " << energy_shift << "\n"
        << "# baryon_mass = "  << baryon_mass  << "\n"
        << "# npoints = "      << nrho         << "\n" ;
    out << std::defaultfloat ;

    // Line 2: number of rows
    out << nrho << "\n" ;

    // Data rows: log(rho) then the NCOLS columns
    out << std::scientific << std::setprecision(15) ;
    for (int i = 0; i < nrho; ++i) {
        out << h_rho(i) ;
        for (int j = 0; j < ncols; ++j) {
            out << "  " << h_data(i, j) ;
        }
        out << "\n" ;
    }

    GRACE_INFO("Cold table written to '{}'  ({} rows, {} data cols).",
               filename, nrho, ncols) ;
}


// ============================================================
//  Public entry point
// ============================================================
void generate_leptonic_cold_table(
    const leptonic_eos_4d_t& eos,
    double T_cold,
    Kokkos::View<double**, grace::default_execution_space>& d_data,
    Kokkos::View<double*,  grace::default_execution_space>& d_rho,
    const std::string& output_filename)
{
    using E = leptonic_eos_4d_t ;
    constexpr int NCOLS = E::COLD_VIDX::N_CTAB_VARS ;

    auto const h_logrho = Kokkos::create_mirror_view_and_copy(
                              Kokkos::HostSpace(), eos.baryon_table._logrho) ;
    int const nrho = static_cast<int>(h_logrho.extent(0)) ;
    double const lT = std::log(T_cold) ;

    GRACE_INFO("Generating leptonic cold table at T = {:.4f} MeV "
               "over {} rho points.  "
               "rho range [{:.3e}, {:.3e}]  "
               "Ymu range [{:.3e}, {:.3e}]  "
               "Ye  range [{:.3f}, {:.3f}]",
               T_cold, nrho,
               std::exp(h_logrho(0)), std::exp(h_logrho(nrho-1)),
               eos.get_c2p_ymu_min(), eos.get_c2p_ymu_max(),
               eos.get_c2p_ye_min(),  eos.get_c2p_ye_max()) ;

    // One device thread per row (rows are independent); the host gets back only a small
    // per-row summary for the log.  Columns of that summary:
    enum ROW_VIDX : int { R_YE, R_YMU, R_MUONS, R_ERR, R_RHO, R_PRESS, R_EPS,
                          R_MUMU0, R_FLO, R_FHI, N_ROW_VARS } ;
    Kokkos::realloc(d_data, nrho, NCOLS) ;
    Kokkos::realloc(d_rho,  nrho)        ;
    Kokkos::View<double**, grace::default_execution_space> d_row("cold_rows", nrho, int(N_ROW_VARS)) ;
    auto const data  = d_data ;
    auto const rho   = d_rho  ;
    auto const lr    = eos.baryon_table._logrho ;
    double const shift = eos.energy_shift ;

    Kokkos::parallel_for("leptonic_cold_table",
        Kokkos::RangePolicy<grace::default_execution_space>(0, nrho),
        KOKKOS_LAMBDA (int const i) {
        double const lrho = lr(i) ;

        // ---- Beta equilibrium ----
        auto const be = solve_muon_beta_eq(eos, lrho, lT, 0.10) ;

        // ---- EOS evaluation ----
        double rho_q  = Kokkos::exp(lrho) ;
        double temp_q = T_cold ;
        double ye_q   = be.ye  ;
        double ymu_q  = be.ymu ;
        eos_err_t err{} ;

        double eps_q{}, csnd2_q{}, entropy_q{} ;
        double const press_q =
            eos.press_eps_csnd2_entropy__temp_rho_ye_ymu_impl(
                eps_q, csnd2_q, entropy_q,
                temp_q, rho_q, ye_q, ymu_q, err) ;

        bool const clamped =
               err.test(EOS_RHO_TOO_LOW)        || err.test(EOS_RHO_TOO_HIGH)
            || err.test(EOS_EPS_TOO_LOW)        || err.test(EOS_EPS_TOO_HIGH)
            || err.test(EOS_YE_TOO_LOW)         || err.test(EOS_YE_TOO_HIGH)
            #ifdef GRACE_ENABLE_MUONS
            || err.test(EOS_YMU_TOO_LOW)        || err.test(EOS_YMU_TOO_HIGH)
            #endif
            || err.test(EOS_TEMPERATURE_TOO_LOW)|| err.test(EOS_TEMPERATURE_TOO_HIGH)
            || err.test(EOS_ENTROPY_TOO_LOW)    || err.test(EOS_ENTROPY_TOO_HIGH) ;

        // ---- Store (COLD_VIDX order) ----
        rho(i) = lrho ;
        data(i, E::CTABTEMP)    = lT ;
        data(i, E::CTABYE)      = ye_q ;
        data(i, E::CTABYMU)     = ymu_q ;         // plain fraction
        data(i, E::CTABPRESS)   = Kokkos::log(press_q) ;
        data(i, E::CTABEPS)     = Kokkos::log(eps_q + shift) ;
        data(i, E::CTABCSND2)   = csnd2_q ;
        data(i, E::CTABENTROPY) = entropy_q ;

        d_row(i, R_YE)    = be.ye ;
        d_row(i, R_YMU)   = be.ymu ;
        d_row(i, R_MUONS) = be.muons_present ? 1.0 : 0.0 ;
        d_row(i, R_ERR)   = clamped ? 1.0 : 0.0 ;
        d_row(i, R_RHO)   = rho_q ;
        d_row(i, R_PRESS) = press_q ;
        d_row(i, R_EPS)   = eps_q ;
        d_row(i, R_MUMU0) = be.mu_mu_at_min ;
        d_row(i, R_FLO)   = be.f_lo ;
        d_row(i, R_FHI)   = be.f_hi ;
    }) ;

    // ---- Log on the host, from the summary ----
    auto const h_row = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_row) ;

    int    n_muon_rows  = 0 ;
    int    n_npe_rows   = 0 ;
    int    n_eos_errors = 0 ;
    double ye_min_seen  =  1e99, ye_max_seen  = -1e99 ;
    double ymu_min_seen =  1e99, ymu_max_seen = -1e99 ;
    int    muon_onset_row = -1 ;

    // Print a progress line every ~5% of the table
    int const dbg_stride = std::max(1, nrho / 20) ;

    for (int i = 0; i < nrho; ++i) {
        double const lrho   = h_logrho(i) ;
        double const ye_eq  = h_row(i, R_YE) ;
        double const ymu_eq = h_row(i, R_YMU) ;
        bool   const muons_present = h_row(i, R_MUONS) != 0.0 ;

        GRACE_TRACE("Cold table solve: lrho={:.3f} (rho={:.3e})  "
                    "mu_mu(Ymu_min)={:.3f} MeV  (m_mu={:.3f})",
                    lrho, std::exp(lrho), h_row(i, R_MUMU0), MU_MASS_MEV) ;
        if (!muons_present && h_row(i, R_FLO) * h_row(i, R_FHI) > 0.) {
            GRACE_TRACE("Cold table: no sign change in outer Brent at "
                        "lrho={:.4f} (rho={:.3e})  f_lo={:.4e}  f_hi={:.4e} "
                        "-> npe fallback",
                        lrho, std::exp(lrho), h_row(i, R_FLO), h_row(i, R_FHI)) ;
        }

        if (muons_present) {
            ++n_muon_rows ;
            if (muon_onset_row < 0) {
                muon_onset_row = i ;
                GRACE_INFO("Cold table: muon onset at row {}/{}  "
                           "rho={:.3e}  Ye={:.4f}  Ymu={:.4e}",
                           i, nrho-1, std::exp(lrho), ye_eq, ymu_eq) ;
            }
        } else {
            ++n_npe_rows ;
        }

        if (i % dbg_stride == 0) {
            GRACE_TRACE("Cold table row {:4d}/{}: "
                        "rho={:.3e}  Ye={:.4f}  Ymu={:.4e}  muons={}",
                        i, nrho-1, std::exp(lrho), ye_eq, ymu_eq,
                        muons_present ? "yes" : "no") ;
        }

        ye_min_seen  = std::min(ye_min_seen,  ye_eq)  ;
        ye_max_seen  = std::max(ye_max_seen,  ye_eq)  ;
        ymu_min_seen = std::min(ymu_min_seen, ymu_eq) ;
        ymu_max_seen = std::max(ymu_max_seen, ymu_eq) ;

        if (h_row(i, R_ERR) != 0.0) {
            ++n_eos_errors ;
            GRACE_WARN("Cold table row {}/{}: EOS clamping at "
                       "lrho={:.4f} (rho={:.3e})  Ye={:.4f}  Ymu={:.4e}  "
                       "press={:.3e}  eps={:.3e}",
                       i, nrho-1, lrho, h_row(i, R_RHO), ye_eq, ymu_eq,
                       h_row(i, R_PRESS), h_row(i, R_EPS)) ;
        }
    }

    GRACE_INFO("Leptonic cold table done: {} rows x {} cols  "
               "({} muon rows, {} npe-only rows, {} EOS errors)  "
               "Ye [{:.4f}, {:.4f}]  Ymu [{:.4e}, {:.4e}]  "
               "muon onset row: {}",
               nrho, NCOLS,
               n_muon_rows, n_npe_rows, n_eos_errors,
               ye_min_seen,  ye_max_seen,
               ymu_min_seen, ymu_max_seen,
               muon_onset_row >= 0 ? std::to_string(muon_onset_row) : "none") ;

    // ---- Optional .grace dump ----
    if (!output_filename.empty() && parallel::mpi_comm_rank() == 0) {
        auto const h_data = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_data) ;
        auto const h_rho  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_rho) ;
        write_leptonic_cold_table(output_filename, h_data, h_rho, T_cold,
                                  eos.energy_shift, eos.get_baryon_mass()) ;
    }
}

// ============================================================
//  Cold-table reader (8 cols).
// ============================================================
static void
read_leptonic_cold_table(
    const std::string& filename,
    Kokkos::View<double**, grace::default_execution_space>& d_data,
    Kokkos::View<double* , grace::default_execution_space>& d_rho,
    int expected_cols = -1)
{

    std::ifstream file(filename);

    ASSERT(file.is_open(),"Can't open leptonic cold table file") ;

    std::string line;

    // ---- 1. Skip description line
    std::getline(file, line);

    // ---- 2. Read number of rows
    std::getline(file, line);
    std::istringstream iss_n(line);

    size_t nrows;
    iss_n >> nrows;
    ASSERT(iss_n, "Failed to read number of rows in leptonic cold eos table") ;


    // ---- 3. Peek first data line to determine columns
    std::streampos data_start = file.tellg();

    if (!std::getline(file, line)) {
        ERROR("Unexpected EOF when reading leptonic cold eos table");
    }

    std::istringstream iss_first(line);
    std::vector<double> first_row;
    double val;

    while (iss_first >> val) {
        first_row.push_back(val);
    }
    ASSERT(!first_row.empty(), "Invalid leptonic cold eos table format, first line is empty.") ;

    size_t ncols = first_row.size();

    if (expected_cols > 0 && ncols != static_cast<size_t>(expected_cols)) {
        ERROR("Column count mismatch in leptonic cold eos table");
    }

    // ---- 4. Allocate view
    Kokkos::realloc(d_data, nrows, ncols-1) ;
    Kokkos::realloc(d_rho, nrows) ;
    // ----- Create mirrors
    auto data = Kokkos::create_mirror_view(d_data) ;
    auto rho  = Kokkos::create_mirror_view(d_rho)  ;

    // ---- 5. Fill first row
    rho(0) = first_row[0] ;
    for (size_t j = 1; j < ncols; ++j) {
        data(0, j-1) = first_row[j];
    }

    // ---- 6. Read remaining rows
    size_t i = 1;
    std::vector<double> row ;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        row.clear() ;

        std::istringstream iss(line);
        while (iss >> val) {
            row.push_back(val);
        }
        ASSERT(row.size() == ncols, "Malformed eos file at line " << i + 2 ) ;

        rho(i) = row[0] ;
        for( int j=1; j<ncols; ++j) {
            data(i,j-1) = row[j] ;
        }

        ++i;
    }

    if (i != nrows) {
        ERROR("Row count mismatch: expected " +
                std::to_string(nrows) + ", got " +
                std::to_string(i));
    }


    Kokkos::deep_copy(d_data, data) ;
    Kokkos::deep_copy(d_rho, rho)   ;
}

// ============================================================
//  Reshape a flat (NVAR, ny, nT, nrho) HDF5 buffer into a
//  Kokkos View [irho, iT, iy, ivar] (tabeos_linterp_t layout).
//
//  HDF5 is row-major, slowest = variable, fastest = rho:
//      flat = iv*ny*nT*nrho + iy*nT*nrho + it*nrho + ir
// ============================================================
template <typename HostView4d>
static void deal_species_into_view(
    const std::vector<double>& buf,
    int nrho, int ntemp, int ny, int nvar,
    HostView4d& hv)
{
    for (int iv=0; iv<nvar; ++iv)
    for (int iy=0; iy<ny;   ++iy)
    for (int it=0; it<ntemp;++it)
    for (int ir=0; ir<nrho; ++ir) {
        size_t flat = static_cast<size_t>(iv)*ny*ntemp*nrho
                    + static_cast<size_t>(iy)*ntemp*nrho
                    + static_cast<size_t>(it)*nrho
                    + static_cast<size_t>(ir) ;
        hv(ir, it, iy, iv) = buf[flat] ;
    }
}

// ============================================================
//  Main reader
// ============================================================
grace::leptonic_eos_4d_t read_leptonic_4d_table()
{
    // -------------------------------------------------------
    //  1) Load the baryon EOS via the existing GRACE pipeline.
    //     Honours [eos.tabulated_eos.*] settings in the parfile.
    //     Always read with the SIGNED pressure: the electron-free table is
    //     negative in the nuclear spinodal.  eos.tabulated_eos.linear_pressure
    //     then picks the interpolation (step 7b): false = ln(P_b + P_e).
    // -------------------------------------------------------
    GRACE_INFO("Reading baryon EOS for leptonic_4d setup...") ;
    tabulated_eos_t baryon_eos = read_eos_table(/*linear_pressure=*/true) ;
    auto const& bt = baryon_eos.tables ;

    int const nrho_b  = baryon_eos.nrho ;
    int const ntemp_b = baryon_eos.nT   ;

    // -------------------------------------------------------
    //  2) Open the leptonic HDF5 file.
    // -------------------------------------------------------
    auto const fname      = grace::get_param<std::string>("eos","leptonic","table_filename") ;
    auto const cold_fname = grace::get_param<std::string>("eos","leptonic","cold_table_filename") ;

    GRACE_INFO("Reading 4D leptonic EOS table: {}", fname) ;
    // NB eos.leptonic.cold_table_filename is NOT read: the cold slice is
    // regenerated from the 4D tables at the temperature floor in step 8 and
    // replaces whatever a file would have supplied.  Saying so beats parsing
    // a file and silently discarding it, which is what this used to do.
    if ( !cold_fname.empty() ) {
        GRACE_INFO("Leptonic cold table:           generated at the temperature "
                   "floor; '{}' is ignored.", cold_fname) ;
    }

    hid_t file = H5Fopen(fname.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT) ;
    ASSERT(file >= 0, "Could not open leptonic HDF5: " << fname) ;

    // Grid sizes
    int nrho, ntemp, nyle, nymu ;
    h5_read(file, "nrho",  &nrho,  H5T_NATIVE_INT) ;
    h5_read(file, "ntemp", &ntemp, H5T_NATIVE_INT) ;
    h5_read(file, "nyle",  &nyle,  H5T_NATIVE_INT) ;
    h5_read(file, "nymu",  &nymu,  H5T_NATIVE_INT) ;

    GRACE_INFO("Leptonic file: nrho={} nT={} nyle={} nymu={}",
               nrho, ntemp, nyle, nymu) ;

    if (nrho<2 || ntemp<2 || nyle<2 || nymu<2)
        ERROR("The leptonic EOS needs at least two samples on each axis.");
    bool const native_lepton_grid = nrho!=nrho_b || ntemp!=ntemp_b;

    // The lepton file has its own linear electron fraction and logarithmic
    // muon fraction. Convert its rho/T labels to the baryon unit system below.
    std::vector<double> yle(nyle), ymu(nymu) ;
    std::vector<double> logrho10(nrho), logtemp10(ntemp) ;
    double ylemin_f, ylemax_f, ymumin_f, ymumax_f ;
    h5_read(file, "logrho_table",  logrho10 .data(), H5T_NATIVE_DOUBLE,{hsize_t(nrho)}) ;
    h5_read(file, "logtemp_table", logtemp10.data(), H5T_NATIVE_DOUBLE,{hsize_t(ntemp)}) ;
    h5_read(file, "yle_table",     yle      .data(), H5T_NATIVE_DOUBLE,{hsize_t(nyle)}) ;
    h5_read(file, "ymu_table",     ymu      .data(), H5T_NATIVE_DOUBLE,{hsize_t(nymu)}) ;
    h5_read(file, "eos_ylemin",    &ylemin_f,        H5T_NATIVE_DOUBLE) ;
    h5_read(file, "eos_ylemax",    &ylemax_f,        H5T_NATIVE_DOUBLE) ;
    h5_read(file, "eos_ymumin",    &ymumin_f,        H5T_NATIVE_DOUBLE) ;
    h5_read(file, "eos_ymumax",    &ymumax_f,        H5T_NATIVE_DOUBLE) ;

    // -------------------------------------------------------
    //  Verify the leptonic file's (rho, T) grid against the baryon
    //  table's.  The lepton data are used ROW-ALIGNED with the baryon
    //  table (the interpolators reuse the baryon axes); these axes are
    //  read only to check that alignment.  Two label conventions exist:
    //    log10 of CGS   (the regenerated ken tables)
    //        bt._logrho[i] = log(10) * logrho10[i] + log(RHOGF)
    //        bt._logT  [i] = log(10) * logtemp10[i]
    //    natural log in GEOMETRIC units (the Bollig tables)
    //        bt._logrho[i] = logrho10[i] ,  bt._logT[i] = logtemp10[i]
    //  In the right convention the difference is a CONSTANT: the same
    //  n_b rows labelled with another n_b -> rho constant (baryon mass,
    //  unit system), harmless for row alignment.  Only a difference that
    //  VARIES along the axis means the grids really differ.
    // -------------------------------------------------------
    using axis_view = Kokkos::View<double*, grace::default_space>;
    axis_view native_rho, native_T;
    if (native_lepton_grid) {
        // Preserve the actual HDF5 knots. Only accept a unit convention
        // that covers the full baryonic domain in both physical coordinates.
        auto grid_covers = [](std::vector<double> const& grid, auto const& baryon) {
            double const step=(grid.back()-grid.front())/(grid.size()-1);
            if (!(step>0)) return false;
            for (std::size_t i=0;i<grid.size();++i)
                if (!std::isfinite(grid[i]) || std::abs(grid[i]-(grid.front()+i*step))>1e-8)
                    return false;
            return grid.front()<=detail::host_read(baryon,0)+1e-8 &&
                grid.back()>=detail::host_read(baryon,baryon.extent(0)-1)-1e-8;
        };
        auto converted_rho=logrho10, converted_T=logtemp10;
        auto const units=CGS_units / GEOM_units;
        for(auto& x:converted_rho) x=std::log(10.)*x+std::log(units.mass_density);
        for(auto& x:converted_T) x*=std::log(10.);
        if(nrho==nrho_b) {
            // The older lepton generators label the same n_b rows with a
            // different baryon mass. Preserve their pointwise registration
            // when only the temperature resolution differs.
            auto baryon=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),bt._logrho);
            auto align=[&](std::vector<double>& axis) {
                double const offset=axis.front()-baryon(0);
                for(int i=0;i<nrho;++i)
                    if(std::abs(axis[i]-baryon(i)-offset)>1e-8 || !std::isfinite(axis[i]))
                        return;
                for(int i=0;i<nrho;++i) axis[i]=baryon(i);
            };
            align(logrho10);
            align(converted_rho);
        }
        bool const natural=grid_covers(logrho10,bt._logrho) && grid_covers(logtemp10,bt._logT);
        bool const decimal=grid_covers(converted_rho,bt._logrho) && grid_covers(converted_T,bt._logT);
        if(natural==decimal)
            ERROR("Cannot identify unique regular leptonic rho/T axes covering the baryon EOS in geometric or CGS units.");
        if(decimal) {
            logrho10.swap(converted_rho);
            logtemp10.swap(converted_T);
        }
        auto copy_axis=[](char const* label,std::vector<double> const& values) {
            axis_view v(std::string(label),values.size());
            auto host=Kokkos::create_mirror_view(v);
            for(std::size_t i=0;i<values.size();++i) host(i)=values[i];
            Kokkos::deep_copy(v,host);
            return v;
        };
        native_rho=copy_axis("eos4d_lepton_logrho",logrho10);
        native_T=copy_axis("eos4d_lepton_logT",logtemp10);
        GRACE_INFO("Leptonic EOS uses its native {} by {} density/temperature grid, baryon grid {} by {}.",
                   nrho,ntemp,nrho_b,ntemp_b);
    } else {
        auto const uconv = CGS_units / GEOM_units ;  // for log(RHOGF) == log(uconv.mass_density)
        double const lnRHOGF = std::log(uconv.mass_density) ;
        double const ln10    = std::log(10.) ;

        auto h_bar_lr = Kokkos::create_mirror_view_and_copy(
                            Kokkos::HostSpace(), bt._logrho) ;
        auto h_bar_lT = Kokkos::create_mirror_view_and_copy(
                            Kokkos::HostSpace(), bt._logT) ;

        // Signed range [lo, hi] of (file label - baryon axis) along one axis.
        struct axis_fit { double lo, hi ; } ;
        auto fit = [&](bool const log10_cgs, bool const rho_axis) {
            axis_fit f{ std::numeric_limits<double>::max(),
                       -std::numeric_limits<double>::max() } ;
            int const n = rho_axis ? nrho : ntemp ;
            for (int i=0; i<n; ++i) {
                double const raw = rho_axis ? logrho10[i] : logtemp10[i] ;
                double const expected = log10_cgs
                    ? ln10 * raw + (rho_axis ? lnRHOGF : 0.)
                    : raw ;
                double const observed = rho_axis ? h_bar_lr(i) : h_bar_lT(i) ;
                f.lo = std::min(f.lo, expected - observed) ;
                f.hi = std::max(f.hi, expected - observed) ;
            }
            return f ;
        } ;
        auto spread = [](axis_fit const& f) { return f.hi - f.lo ; } ;

        // The right convention is the one whose difference is closest to constant.
        axis_fit const cr = fit(true,  true), cT = fit(true,  false) ;
        axis_fit const gr = fit(false, true), gT = fit(false, false) ;
        bool const is_log10_cgs = spread(cr) + spread(cT) <= spread(gr) + spread(gT) ;
        axis_fit const fr = is_log10_cgs ? cr : gr ;
        axis_fit const fT = is_log10_cgs ? cT : gT ;
        char const* const conv = is_log10_cgs ? "log10 of CGS values"
                                              : "natural log in geometric units" ;

        double const dlrho = (nrho  > 1) ? std::abs(h_bar_lr(1) - h_bar_lr(0)) : 1. ;
        double const dlT   = (ntemp > 1) ? std::abs(h_bar_lT(1) - h_bar_lT(0)) : 1. ;
        double const off_r = 0.5 * (fr.lo + fr.hi) ;
        double const off_T = 0.5 * (fT.lo + fT.hi) ;

        constexpr double axis_tol = 1e-8 ;  // log-axis spacing is typically ~1e-2
        if (std::abs(off_T) > axis_tol) {
            ERROR("Leptonic temperature axis differs from the baryonic MeV axis by log offset "
                  << off_T << ". A density-unit relabel cannot change temperature; "
                  "supply matched tables or explicitly convert their temperature units.") ;
        }
        if (spread(fr) > axis_tol || spread(fT) > axis_tol) {
            ERROR("Leptonic rho/T axes do not match the baryon grid ("
                  << conv << "; varying offsets " << spread(fr)/dlrho
                  << " rho cells, " << spread(fT)/dlT << " T cells). "
                  "Row-aligned interpolation would evaluate the wrong states. "
                  "Supply matched tables; implicit regridding is not supported.") ;
        } else if (std::abs(off_r) > axis_tol || std::abs(off_T) > axis_tol) {
            GRACE_INFO("Leptonic axes read as {}; they label the baryon rows with a "
                       "constant factor of {:.7f} in rho and {:.7f} in T (a different "
                       "n_b -> rho constant).  The data are row-aligned, so this does "
                       "not shift the states they are used at.",
                       conv, std::exp(off_r), std::exp(off_T)) ;
        } else {
            GRACE_INFO("Leptonic axes read as {}; (rho, T) grids agree with the "
                       "baryon table pointwise (max |dlogrho| = {:.3e}, "
                       "max |dlogT| = {:.3e}).", conv,
                       std::max(std::abs(fr.lo), std::abs(fr.hi)),
                       std::max(std::abs(fT.lo), std::abs(fT.hi))) ;
        }
    }

    // Electron and baryonic charge coordinates need not have identical axes.
    {
        double const baryon_yemax = baryon_eos.get_c2p_ye_max() ;
        double const baryon_yemin = baryon_eos.get_c2p_ye_min() ;
        if (std::abs(ylemax_f - baryon_yemax) > 1e-10 ||
            std::abs(ylemin_f - baryon_yemin) > 1e-10) {
            GRACE_INFO("Electron Ye bounds [{}, {}] and baryonic Yp bounds "
                       "[{}, {}] differ; enforce both with Yp = Ye + Ymu.",
                       ylemin_f, ylemax_f, baryon_yemin, baryon_yemax) ;
        }
    }

    // -------------------------------------------------------
    //  3) Read both 9-variable lepton datasets.
    // -------------------------------------------------------
    constexpr int NVAR_ELE  = leptonic_eos_4d_t::ELE_VIDX::N_TAB_VARS_ELE  ;
    constexpr int NVAR_MUON = leptonic_eos_4d_t::MUON_VIDX::N_TAB_VARS_MUON ;

    std::vector<double> buf_ele (static_cast<size_t>(NVAR_ELE)*nyle*ntemp*nrho) ;
    std::vector<double> buf_muon(static_cast<size_t>(NVAR_MUON)*nymu*ntemp*nrho) ;

    h5_read(file, "electronic_eos_tables", buf_ele .data(), H5T_NATIVE_DOUBLE,
            {NVAR_ELE,hsize_t(nyle),hsize_t(ntemp),hsize_t(nrho)}) ;
    h5_read(file, "muonic_eos_tables",     buf_muon.data(), H5T_NATIVE_DOUBLE,
            {NVAR_MUON,hsize_t(nymu),hsize_t(ntemp),hsize_t(nrho)}) ;

    H5Fclose(file) ;

    using view4d = Kokkos::View<double****, grace::default_space> ;
    view4d v_ele ("eos4d_ele",  nrho, ntemp, nyle, NVAR_ELE)  ;
    view4d v_muon("eos4d_muon", nrho, ntemp, nymu, NVAR_MUON) ;
    auto h_ele  = Kokkos::create_mirror_view(v_ele)  ;
    auto h_muon = Kokkos::create_mirror_view(v_muon) ;

    deal_species_into_view(buf_ele,  nrho, ntemp, nyle, NVAR_ELE,  h_ele)  ;
    deal_species_into_view(buf_muon, nrho, ntemp, nymu, NVAR_MUON, h_muon) ;

    Kokkos::deep_copy(v_ele,  h_ele)  ;
    Kokkos::deep_copy(v_muon, h_muon) ;

    // -------------------------------------------------------
    //  4) Axis Kokkos views for the independent electronic and muonic fractions.
    //     yle stores linear Y_le values (Margherita convention).
    //     ymu stores log(Y_mu) values — the HDF5 ymu_table is
    //     log-spaced; queries must pass log(ymu) to muon_table.
    // -------------------------------------------------------
    using view1d = Kokkos::View<double*, grace::default_space> ;
    view1d v_yle("eos4d_yle", nyle) ;
    view1d v_ymu("eos4d_ymu", nymu) ;
    auto h_yle = Kokkos::create_mirror_view(v_yle) ;
    auto h_ymu = Kokkos::create_mirror_view(v_ymu) ;
    for (int i=0; i<nyle; ++i) h_yle(i) = yle[i] ;
    for (int i=0; i<nymu; ++i) h_ymu(i) = ymu[i] ;
    Kokkos::deep_copy(v_yle, h_yle) ;
    Kokkos::deep_copy(v_ymu, h_ymu) ;

    // -------------------------------------------------------
    //  5) Cold slice placeholder.  The real slice is generated in step 8
    //     at the temperature floor; the ctor just needs well-formed views.
    // -------------------------------------------------------
    Kokkos::View<double**, grace::default_execution_space> cold_tabs("cold_tabs_placeholder", 0, 0) ;
    Kokkos::View<double*,  grace::default_execution_space> cold_lrho("cold_lrho_placeholder", 0) ;

    // -------------------------------------------------------
    //  6) Limits.  rho/T/Y_e/eps/h/atmosphere come from the
    //     baryon table; Y_mu from the leptonic file.
    // -------------------------------------------------------
    double const rhomax  = baryon_eos.density_maximum() ;
    double const rhomin  = baryon_eos.density_minimum() ;
    double const tempmax = baryon_eos.temperature_maximum() ;
    double const tempmin = baryon_eos.temperature_minimum() ;
    double const yemax   = std::min(ylemax_f, yle.back()) ;
    double const yemin   = std::max(ylemin_f, yle.front()) ;

    // ymu_table stores log(Ymu) (Margherita convention: "Ymu is in log
    // scale just like rho, temp").  eos_ymumin/max are the linear Ymu
    // bounds.  Convert axis endpoints before comparing.
    double const ymumin = std::max(ymumin_f, std::exp(ymu.front())) ;
    double const ymumax = std::min(ymumax_f, std::exp(ymu.back()))  ;

    double const epsmin = baryon_eos.get_c2p_eps_min() ;
    bool const add_photons = grace::get_param<bool>("eos","leptonic","add_photon_gas");
    // The local temperature bracket already bounds the total EOS energy.
    // A baryons-only maximum would clip physical radiation-dominated states.
    double const epsmax = add_photons ? grace::get_param<double>("eos","eps_maximum")
                                      : baryon_eos.get_c2p_eps_max() ;
    double const hmin   = baryon_eos.enthalpy_minimum() ;
    double const hmax   = baryon_eos.get_c2p_h_max() ;

    double const temp_atm = baryon_eos.temp_atmosphere() ;
    double const ye_atm   = baryon_eos.ye_atmosphere() ;
    double const ymu_atm  = ymumin ;

    bool const atm_beta_eq =
        grace::get_param<bool>("grmhd","atmosphere","atmosphere_is_beta_eq") ;

    // add_ele_contribution: set true only if the baryon table was
    // generated *without* electrons (uncommon).  For standard SFHo /
    // DD2 / BHBlp tables the baryon table already includes electrons,
    // so this must stay false to avoid double-counting.
    bool const add_ele = grace::get_param<bool>("eos","leptonic","add_ele_contribution") ;
    if (add_photons && add_ele) {
        // In dilute, nondegenerate matter at T >> m_e the electron-positron
        // pressure is 7/4 P_gamma. A photon-inclusive column gives 11/4.
        auto const lt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bt._logT);
        double const pg1 = (COMPOSE_units/GEOM_units).pressure * std::pow(std::acos(-1.),2)
                         / (45*std::pow(197.3269804,3));
        int photon_nodes = 0;
        for (int j=0; j<ntemp; ++j) {
            double const T = std::exp(native_lepton_grid ? logtemp10[j] : lt(j));
            if (T < 5 || T > 15 || std::abs(h_ele(0,j,0,0)) > .1*T) continue;
            double const pe = h_ele(0,j,0,leptonic_eos_4d_t::TABPRESS_E_MINUS)
                            + h_ele(0,j,0,leptonic_eos_4d_t::TABPRESS_E_PLUS);
            if (std::abs(pe/(pg1*std::pow(T,4)) - 2.75) < .05) ++photon_nodes;
        }
        if (photon_nodes >= 2)
            ERROR("Electron table already includes photon pressure at dilute relativistic nodes. Set eos.leptonic.add_photon_gas to false.");
    }
    // The table is read signed either way (step 1); false = interpolate in log (step 7b).
    bool const log_press = !grace::get_param<bool>("eos","tabulated_eos","linear_pressure") ;

    GRACE_INFO("4D leptonic EOS rho [{:.4e}, {:.4e}]  T [{:.4e}, {:.4e}]  "
               "Ye [{:.3f}, {:.3f}]  Ymu [{:.3e}, {:.3e}]  add_ele={}",
               rhomin, rhomax, tempmin, tempmax, yemin, yemax, ymumin, ymumax, add_ele) ;

    // Copy the baryon rho/T/ye axes into fresh managed views so the
    // leptonic_eos_4d_t constructor receives View<double*> (not the
    // readonly_view_t that tabeos_linterp_t stores internally).
    view1d bar_logrho("eos4d_bar_logrho", bt._logrho.extent(0)) ;
    view1d bar_logT  ("eos4d_bar_logT",   bt._logT  .extent(0)) ;
    view1d bar_ye    ("eos4d_bar_ye",     bt._ye    .extent(0)) ;
    Kokkos::deep_copy(bar_logrho, bt._logrho) ;
    Kokkos::deep_copy(bar_logT,   bt._logT)   ;
    Kokkos::deep_copy(bar_ye,     bt._ye)     ;

    //// -------------------------------------------------------
    ////  7) Construct.
    //// -------------------------------------------------------
    //return leptonic_eos_4d_t(
    //    bt._tables,
    //    bar_logrho, bar_logT, bar_ye,
    //    v_ele,  v_yle,
    //    v_muon, v_ymu,
    //    cold_tabs, cold_lrho,
    //    rhomax, rhomin,
    //    tempmax, tempmin,
    //    yemax,  yemin,
    //    ymumax, ymumin,
    //    baryon_eos.get_baryon_mass(),
    //    baryon_eos.energy_shift,
    //    epsmin, epsmax,
    //    hmin,   hmax,
    //    temp_atm,
    //    ye_atm, ymu_atm,
    //    atm_beta_eq,
    //    add_ele
    //) ;
    // -------------------------------------------------------
    //  7) Construct with the file-read cold table as a placeholder,
    //     then overwrite it with the generated beta-eq slice.
    // -------------------------------------------------------
    leptonic_eos_4d_t eos(
        bt._tables,
        bar_logrho, bar_logT, bar_ye,
        v_ele,  v_yle,
        v_muon, v_ymu,
        cold_tabs, cold_lrho,
        rhomax, rhomin,
        tempmax, tempmin,
        yemax,  yemin,
        ymumax, ymumin,
        baryon_eos.get_baryon_mass(),
        baryon_eos.energy_shift,
        epsmin, epsmax,
        hmin,   hmax,
        temp_atm,
        ye_atm, ymu_atm,
        atm_beta_eq,
        add_ele,
        log_press, native_rho, native_T
    ) ;

    // -------------------------------------------------------
    //  7a) eos.tabulated_eos.interpolation = "hermite_free_energy": one free-energy
    //      table per component, from the signed baryon P (so before 7b) and the
    //      e-/e+ and mu-/mu+ sums of the lepton tables.
    // -------------------------------------------------------
    if ( grace::get_param<std::string>("eos","tabulated_eos","interpolation") == "hermite_free_energy" ) {
        using LV = leptonic_eos_4d_t ;
        double const mb_MeV =
            grace::get_param<std::string>("eos","tabulated_eos","baryon_mass") == "m_u"
            ? grace::physical_constants::mu_MeV : grace::physical_constants::mn_MeV ;
        auto const hb  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bt._tables) ;
        auto const hlr = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bt._logrho) ;
        auto const hlt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bt._logT) ;
        auto const hyb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bt._ye) ;
        std::vector<double> lr(hlr.extent(0)), lt(hlt.extent(0)), yb(hyb.extent(0)) ;
        for (size_t i=0; i<lr.size(); ++i) lr[i] = hlr(i) ;
        for (size_t i=0; i<lt.size(); ++i) lt[i] = hlt(i) ;
        for (size_t i=0; i<yb.size(); ++i) yb[i] = hyb(i) ;
        double const shift = baryon_eos.energy_shift ;
        auto const fe_b = build_free_energy_table("eos4d_fe_baryon", lr, lt, yb, mb_MeV,
            [&] (int i, int j, int k) { return std::exp(hb(i,j,k,LV::TABEPS)) - shift ; },
            [&] (int i, int j, int k) { return hb(i,j,k,LV::TABPRESS) / std::exp(lr[i]) ; },
            [&] (int i, int j, int k) { return hb(i,j,k,LV::TABENTROPY) ; }) ;
        // lepton tables: (minus + plus) sums; the electron table is only used with add_ele
        auto const lepton_fe = [&] (std::string const& label, auto const& hv,
                                    std::vector<double> const& axis, int P0, int E0, int S0) {
            auto const& lepton_lr=native_lepton_grid?logrho10:lr;
            auto const& lepton_lt=native_lepton_grid?logtemp10:lt;
            return build_free_energy_table(label, lepton_lr, lepton_lt, axis, mb_MeV,
                [&] (int i, int j, int k) { return hv(i,j,k,E0) + hv(i,j,k,E0+1) ; },
                [&] (int i, int j, int k) { return (hv(i,j,k,P0) + hv(i,j,k,P0+1)) / std::exp(lepton_lr[i]) ; },
                [&] (int i, int j, int k) { return hv(i,j,k,S0) + hv(i,j,k,S0+1) ; }) ;
        } ;
        tabeos_free_energy_t fe_e ;
        if ( add_ele )
            fe_e = lepton_fe("eos4d_fe_ele", h_ele, yle, LV::TABPRESS_E_MINUS,
                             LV::TABEPS_E_MINUS, LV::TABS_E_MINUS) ;
        auto const fe_m = lepton_fe("eos4d_fe_muon", h_muon, ymu, LV::TABPRESS_MU_MINUS,
                                    LV::TABEPS_MU_MINUS, LV::TABS_MU_MINUS) ;
        eos.set_free_energy_interpolation(fe_b, fe_e, fe_m) ;
        GRACE_INFO("Leptonic EOS: thermodynamics from the sum of Hermite free-energy "
                   "interpolants (baryons{}, muons); chemical potentials stay trilinear.",
                   add_ele ? ", electrons" : "") ;
    }

    // -------------------------------------------------------
    //  7b) Baryon pressure interpolation.  log_press: TABPRESS becomes
    //      ln(P_b + P_e(Y_e=Y_q)), positive everywhere and exact for power
    //      laws; must happen before anything evaluates the EOS (step 8).
    // -------------------------------------------------------
    if ( log_press ) {
        auto const rep = convert_baryon_press_to_log(eos.baryon_table, eos.ele_table, add_ele) ;
        if ( rep.n_bad > 0 ) {
            ERROR("Cannot interpolate the baryon pressure in log: P_b"
                  << (add_ele ? " + P_e(Y_e=Y_q)" : "") << " <= 0 or not finite at "
                  << rep.n_bad << " table nodes, the first at (i,j,k) = (" << rep.i << ","
                  << rep.j << "," << rep.k << "): rho = " << std::exp(rep.lrho)
                  << ", T = " << std::exp(rep.ltemp) << " MeV, Y_q = " << rep.yq
                  << ", P_b = " << rep.p_baryon << ", P_e = " << rep.p_ele
                  << " (code units).  Set eos.tabulated_eos.linear_pressure=true.") ;
        }
        GRACE_INFO("Leptonic EOS: baryon pressure interpolated as ln({}) "
                   "(eos.tabulated_eos.linear_pressure=false).",
                   add_ele ? "P_b + P_e(Y_e=Y_q)" : "P_b") ;
    } else {
        GRACE_INFO("Leptonic EOS: baryon pressure interpolated linearly, signed "
                   "(eos.tabulated_eos.linear_pressure=true).") ;
    }

    eos.dilute_muon_suppression = grace::get_param<bool>(
        "eos","leptonic","dilute_muon_suppression");
    if (add_photons) {
        constexpr double hbarc_MeV_fm = 197.3269804;
        double const pi = std::acos(-1.);
        auto const units = COMPOSE_units / GEOM_units;
        eos.photon_pressure_at_1MeV = units.pressure*pi*pi/(45*std::pow(hbarc_MeV_fm,3));
        eos.photon_mb_MeV = baryon_eos.get_baryon_mass()/units.mass;
        GRACE_INFO("Including equilibrium photons in leptonic EOS pressure, energy and entropy.");
    }

    // -------------------------------------------------------
    //  8) Resolve the working temperature floor, then generate the cold
    //     slice AT THAT SAME TEMPERATURE.
    //
    //     One number drives three things that must agree: the EOS clamp
    //     (limit_temp), the cold slice the FUKA/TOV importers invert
    //     against, and the temperature those importers write into the ID.
    //     They used to be set independently -- cold_table_temperature for
    //     the slice, the raw table boundary for the clamp -- which let a
    //     cold star be initialised exactly on ltempmin, where eps equals
    //     the table's own minimum and every c2p call raises
    //     EOS_EPS_TOO_LOW -> C2P_RESET_TAU/STILDE.
    //
    //     Unset (<= 0) means "use the table minimum" (FIL parity).
    // -------------------------------------------------------
    double const T_requested =
        grace::get_param<double>("eos","leptonic","cold_table_temperature") ;
    double const T_cold = eos.set_temperature_floor(T_requested) ;
    double const T_tab_min = std::exp(eos.ltempmin) ;

    if ( T_requested > 0. && T_requested <= T_tab_min ) {
        GRACE_WARN("eos.leptonic.cold_table_temperature = {} is below the table "
                   "minimum {}; the interpolator has nothing there.  Using {}.",
                   T_requested, T_tab_min, T_cold) ;
    } else if ( T_requested <= 0. ) {
        GRACE_INFO("Temperature floor = the table minimum, {:.6g} MeV (FIL "
                   "parity).  Set eos.leptonic.cold_table_temperature to raise "
                   "it.", T_cold) ;
    } else {
        GRACE_INFO("Temperature floor set to {:.6g} MeV (table minimum {:.6g}); "
                   "used for the EOS clamp and the cold slice alike.",
                   T_cold, T_tab_min) ;
    }
    // Relative tolerance: T_cold is exp(log(T_min)) and comes back as
    // 0.10000000000000002 for a table whose first point is 0.1, so an exact
    // compare against a parfile temp_fl of 0.1 warns about a 2e-17 gap.
    if ( temp_atm < T_cold * (1. - 1e-12) ) {
        GRACE_WARN("grmhd.atmosphere.temp_fl = {} is below the EOS temperature "
                   "floor {}; EOS lookups clamp up to the floor, so the "
                   "atmosphere and any ID written at temp_fl will not be "
                   "thermodynamically consistent with it.  Set temp_fl >= {}.",
                   temp_atm, T_cold, T_cold) ;
    }

    std::string cold_out_fname = "" ;
    try {
        cold_out_fname = grace::get_param<std::string>(
            "eos","leptonic","cold_table_output_filename") ;
    } catch (...) { /* optional param — silence if absent */ }

    Kokkos::View<double**, grace::default_execution_space> gen_cold_tabs ;
    Kokkos::View<double*,  grace::default_execution_space> gen_cold_lrho ;
    generate_leptonic_cold_table(eos, T_cold, gen_cold_tabs, gen_cold_lrho,
                                 cold_out_fname) ;

    eos.cold_table = cold_eos_linterp_t(gen_cold_tabs, gen_cold_lrho) ;

    return eos ;
}

} /* namespace grace */
