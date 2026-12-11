/**
 * @file grace_weakhub_setp.cpp
 * @author Marie Cassing (mcassing@itp.uni-frankfurt.de)
 * @brief Weakhub library setup for rates
 * @date 2026-03-02
 *
 * @copyright This file is part of of the General Relativistic Astrophysics
 * Code for Exascale.
 * GRACE is an evolution framework that uses Finite Volume
 * methods to simulate relativistic spacetimes and plasmas
 * Copyright (C) 2023 Carlo Musolino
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

#include "grace/physics/grace_weakhub_table.hh"
#include <grace/physics/harry_spectral_table.hh>
#include <grace/physics/guo_nnbrem.hh>

#include <stdexcept>
#include <optional>
#include <string>
#include <vector>
#include <grace/config/config_parser.hh>
#include <grace/physics/eas_kinds.hh>


// h5 api?
#define H5_USE_16_API 1
#include <hdf5.h>

namespace grace {
namespace {
// Configured on the host before launching the radiation kernels, and reset
// with the tables. Once loaded, every dispatcher sees the same provider.
std::optional<bool> loaded_harry_mode;
std::string probed_path;
bool probed_harry_mode=false;
}
bool get_harry_table_mode() {
    if(loaded_harry_mode.has_value()) return *loaded_harry_mode;
    if(!get_eas_selection().contains(eas_kind_t::neutrino_weakhub)) return false;
    auto const format=detail::get_eas_param_or("auto","weakhub_format");
    if(format=="grey") return false;
    if(format=="harry") return true;
    if(format!="auto") ERROR("weakhub_format must be auto, grey or harry");
    auto const path=detail::get_eas_param_or("","weakhub_table");
    if(path.empty()) throw std::runtime_error("Automatic WeakHub selection requires a table path");
    if(probed_path!=path) {
        probed_harry_mode=harry::is_harry_table(path);
        probed_path=path;
    }
    return probed_harry_mode;
}
namespace weakhub {
namespace {
    device_handle g_handle;
    bool g_initialized = false;

    template <typename T>
    void read_dataset(hid_t file, const char* name, hid_t type, T* data) {
        hid_t dset = H5Dopen(file, name);
        if (dset < 0) throw std::runtime_error(std::string("Failed to open HDF5 dataset: ") + name);
        const herr_t ierr = H5Dread(dset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
        H5Dclose(dset);
        if (ierr < 0) throw std::runtime_error(std::string("Failed to read HDF5 dataset: ") + name);
    }
}

bool weakhub_enabled_from_params() {
    // Single validated parse shared with the set_m1_eas dispatch: a typo in
    // the parfile errors out instead of silently disabling weakhub (the old
    // string comparison defaulted to false for any unrecognised value).
    return get_eas_selection().contains(eas_kind_t::neutrino_weakhub);
}

void initialize_weakhub_from_params() {
    if (g_initialized || !weakhub_enabled_from_params()) return;
    const auto path = get_param<std::string>("m1","eas","weakhub_table");

    if(get_harry_table_mode()) {
        Kokkos::push_finalize_hook([](){ finalize_weakhub(); });
        harry::initialize_harry_table(path,get_spectral_muon_decay()
            && detail::get_eas_param_or("table","harry_decay_source")=="table");
        if(harry::get_harry_device_handle().n_groups>GRACE_PAIR_MAX_ORDER)
            throw std::runtime_error("Harry energy grid exceeds GRACE_PAIR_MAX_ORDER. Use a larger pair build or a compatible table.");
        GRACE_WARN("Harry e+e- kernels hold out-of-range nonnegative eta_e at the nearest table boundary: detailed balance uses the actual temperature and preserves the LTE fixed point, but the rate magnitude is a boundary approximation.");
        if(get_param<bool>("m1","eas","bremsstrahlung"))
            guo_nnbrem::initialize(get_param<std::string>("m1","eas","guo_response_table"));
        g_initialized=true;
        loaded_harry_mode=true;
        return;
    }

    GRACE_INFO("Reading Weakhub opacity table {}", path);

    hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0) throw std::runtime_error("Failed to open Weakhub HDF5 table: " + path);

    int n_species = 0;
    int IVrho = 0, IVtemp = 0, IVye = 0, IVymu = 0;
    read_dataset(file, "n_species", H5T_NATIVE_INT, &n_species);
    read_dataset(file, "IVrho", H5T_NATIVE_INT, &IVrho);
    read_dataset(file, "IVtemp", H5T_NATIVE_INT, &IVtemp);
    read_dataset(file, "IVye", H5T_NATIVE_INT, &IVye);
    read_dataset(file, "IVymu", H5T_NATIVE_INT, &IVymu);

    GRACE_INFO("Weakhub table shape: n_species={}, nrho={}, ntemp={}, nye={}, nymu={}",
               n_species, IVrho, IVtemp, IVye, IVymu);

    std::vector<double> logrho(IVrho);
    std::vector<double> logtemp(IVtemp);
    std::vector<double> ye(IVye);
    std::vector<double> logymu(Kokkos::fmax(IVymu, size_t{1}));

    read_dataset(file, "logrho_IVtable", H5T_NATIVE_DOUBLE, logrho.data());
    read_dataset(file, "logtemp_IVtable", H5T_NATIVE_DOUBLE, logtemp.data());
    read_dataset(file, "ye_IVtable", H5T_NATIVE_DOUBLE, ye.data());
    if (IVymu > 0) read_dataset(file, "logymu_IVtable", H5T_NATIVE_DOUBLE, logymu.data());

    const size_t table_size = static_cast<size_t>(IVrho) * IVtemp * IVye * std::max(IVymu,1) * n_species;
    std::vector<double> raw_ae(table_size), raw_an(table_size), raw_s(table_size);
    read_dataset(file, "kappa_a_en_grey_table", H5T_NATIVE_DOUBLE, raw_ae.data());
    read_dataset(file, "kappa_a_num_grey_table", H5T_NATIVE_DOUBLE, raw_an.data());
    read_dataset(file, "kappa_s_grey_table", H5T_NATIVE_DOUBLE, raw_s.data());
    H5Fclose(file);

    std::vector<double> ord_ae(table_size), ord_an(table_size), ord_s(table_size);
    for (int iv = 0; iv < n_species; ++iv)
        for (int l = 0; l < std::max(IVymu,1); ++l)
            for (int k = 0; k < IVye; ++k)
                for (int j = 0; j < IVtemp; ++j)
                    for (int i = 0; i < IVrho; ++i) {
                        const size_t indold = i + IVrho * (j + IVtemp * (k + IVye * (l + std::max(IVymu,1) * iv)));
                        const size_t indnew = iv + n_species * (i + IVrho * (j + IVtemp * (k + IVye * l)));
                        ord_ae[indnew] = raw_ae[indold];
                        ord_an[indnew] = raw_an[indold];
                        ord_s[indnew]  = raw_s[indold];
                    }

    GRACE_INFO("Weakhub rho  range: [{}, {}] (log, code units)", logrho.front(), logrho.back());
    GRACE_INFO("Weakhub temp range: [{}, {}] MeV",
               std::exp(logtemp.front()), std::exp(logtemp.back()));
    GRACE_INFO("Weakhub Ye   range: [{}, {}]", ye.front(), ye.back());
    if (IVymu > 1)
        GRACE_INFO("Weakhub Ymu  range: [{}, {}] (log)", logymu.front(), logymu.back());
    else
        GRACE_INFO("Weakhub table is 3D (no muon fraction axis)");

    GRACE_INFO("Weakhub total table size: {} doubles ({} MB)",
               table_size, table_size * 3 * sizeof(double) / (1024*1024));


    g_handle.n_species_table = n_species;
    g_handle.nrho = IVrho; g_handle.ntemp = IVtemp; g_handle.nye = IVye; g_handle.nymu = std::max(IVymu,1);
    g_handle.logrho_min = logrho.front(); g_handle.logrho_max = logrho.back();
    g_handle.logtemp_min = logtemp.front(); g_handle.logtemp_max = logtemp.back();
    g_handle.ye_min = ye.front(); g_handle.ye_max = ye.back();
    if (IVymu > 1) {
        g_handle.logymu_min = logymu.front();
        g_handle.logymu_max = logymu.back();
    } else {
        g_handle.logymu_min = 0.0;
        g_handle.logymu_max = 0.0;
    }
    g_handle.logrho_axis = Kokkos::View<double*>("weakhub_logrho", IVrho);
    g_handle.logtemp_axis = Kokkos::View<double*>("weakhub_logtemp", IVtemp);
    g_handle.ye_axis = Kokkos::View<double*>("weakhub_ye", IVye);
    g_handle.logymu_axis = Kokkos::View<double*>("weakhub_logymu", std::max(IVymu,1));
    g_handle.kappa_a_en_table = Kokkos::View<double*>("weakhub_ae", table_size);
    g_handle.kappa_a_num_table = Kokkos::View<double*>("weakhub_an", table_size);
    g_handle.kappa_s_table = Kokkos::View<double*>("weakhub_s", table_size);

    auto h_rho = Kokkos::create_mirror_view(g_handle.logrho_axis);
    auto h_temp = Kokkos::create_mirror_view(g_handle.logtemp_axis);
    auto h_ye = Kokkos::create_mirror_view(g_handle.ye_axis);
    auto h_ymu = Kokkos::create_mirror_view(g_handle.logymu_axis);
    auto h_ae = Kokkos::create_mirror_view(g_handle.kappa_a_en_table);
    auto h_an = Kokkos::create_mirror_view(g_handle.kappa_a_num_table);
    auto h_s = Kokkos::create_mirror_view(g_handle.kappa_s_table);
    for (int i = 0; i < IVrho; ++i) h_rho(i) = logrho[i];
    for (int i = 0; i < IVtemp; ++i) h_temp(i) = logtemp[i];
    for (int i = 0; i < IVye; ++i) h_ye(i) = ye[i];
    for (int i = 0; i < std::max(IVymu,1); ++i) h_ymu(i) = logymu[i];
    for (size_t i = 0; i < table_size; ++i) { h_ae(i) = ord_ae[i]; h_an(i) = ord_an[i]; h_s(i) = ord_s[i]; }
    Kokkos::deep_copy(g_handle.logrho_axis, h_rho);
    Kokkos::deep_copy(g_handle.logtemp_axis, h_temp);
    Kokkos::deep_copy(g_handle.ye_axis, h_ye);
    Kokkos::deep_copy(g_handle.logymu_axis, h_ymu);
    Kokkos::deep_copy(g_handle.kappa_a_en_table, h_ae);
    Kokkos::deep_copy(g_handle.kappa_a_num_table, h_an);
    Kokkos::deep_copy(g_handle.kappa_s_table, h_s);

    GRACE_INFO("Weakhub table loaded successfully");
    g_handle.valid = true;
    g_initialized = true;
    loaded_harry_mode=false;
    // The table Views live in namespace-scope statics; their destructors run
    // at program exit, after Kokkos::finalize, which aborts.  Release them
    // from a finalize hook instead — safe to double-call (finalize_weakhub
    // is guarded) if shutdown code also calls it explicitly.
    Kokkos::push_finalize_hook(finalize_weakhub);
}

const device_handle& get_device_handle() { return g_handle; }
bool is_initialized() { return g_initialized && g_handle.valid; }

void finalize_weakhub() {
    loaded_harry_mode.reset();
    probed_path.clear();
    harry::finalize_harry_table();
    guo_nnbrem::finalize();
    if (!g_initialized) return;
    g_handle.kappa_a_en_table  = Kokkos::View<double*>();
    g_handle.kappa_a_num_table = Kokkos::View<double*>();
    g_handle.kappa_s_table     = Kokkos::View<double*>();
    g_handle.logrho_axis       = Kokkos::View<double*>();
    g_handle.logtemp_axis      = Kokkos::View<double*>();
    g_handle.ye_axis           = Kokkos::View<double*>();
    g_handle.logymu_axis       = Kokkos::View<double*>();
    g_handle.valid             = false;
    g_initialized              = false;
}


}} // namespace grace::weakhub
