#pragma once
#include <grace_config.h>
#include <Kokkos_Core.hpp>
#include <grace/physics/harry_fd_moments.hh>

namespace grace {
// The historical correction multiplies stage rates by max(1,(Tnu/T)^2).
// Divide out the incoming factor exactly once. An inactive species has scale=0.
struct grey_temperature_response {
    double scale=0., incoming=1.;
    bool scatter_only=false, emission=false;
    double floor_E=0.,floor_N=0.;

    KOKKOS_INLINE_FUNCTION bool populated(double E,double N) const {
        return E>=floor_E && N>=floor_N && N>1.e-30;
    }

    KOKKOS_INLINE_FUNCTION double factor(double mean) const {
        if(!(mean>0. && mean<.5)) return 1.;
        double const x=mean*scale;
        return x>1. && Kokkos::isfinite(x*x) ? x*x : 1.;
    }
    KOKKOS_INLINE_FUNCTION void apply(double f,double& ka,double& kn,double& ks,
                                       double& je,double& jn) const {
        double const ratio=f/incoming;
        ks*=ratio;
        if(!scatter_only) {
            ka*=ratio; kn*=ratio;
            if(emission) {je*=ratio; jn*=ratio;}
        }
    }
};

// One species at fixed matter. Interpolation, detailed balance and conversion
// to code units are independent of the radiation iterate.
struct harry_trial_opacity {
    static constexpr int capacity=GRACE_PAIR_MAX_ORDER;
    int count=0; // zero selects the historical correction or an unchanged species
    grey_temperature_response grey;

    // Derivative of n*kappa_n - j_n at fixed comoving energy, including
    // the optional historical emission correction. Inputs are fresh stage rates.
    KOKKOS_INLINE_FUNCTION bool refresh(double J,double n,double& ka,double& kn,double& ks,
                                          double& je,double& jn,double* slope=nullptr,
                                          double E=1.,double N=1.) const {
        double const mean=n>0?J/n:0.;
        if(count) return average(mean*mean_unit,ka,kn,ks,slope);
        double const f=grey.populated(E,N)?grey.factor(mean):1.;
        grey.apply(f,ka,kn,ks,je,jn);
        if(slope) {
            *slope=kn;
            if(f>1. && !grey.scatter_only)
                *slope=-kn+(grey.emission?2.*jn/n:0.);
        }
        return Kokkos::isfinite(ka+kn+ks+je+jn);
    }
    double eta,T,mean_unit;
    harry_fd_pair fd;
    double energy[capacity],absorption[capacity],scattering[capacity];

    KOKKOS_INLINE_FUNCTION bool average(double mean,double& ka,double& kn,double& ks,
                                        double* number_slope=nullptr) const {
        double const t=mean>0 ? mean*fd.f2/fd.f3 : T;
        if(!(t>0 && Kokkos::isfinite(t))) return false;
        double a=0,n=0,s=0,slope=0;
        for(int i=0;i<count;++i) {
            double const e=energy[i];
            double const x=e/t;
            // For eta <= 0 the FD moments have exp(eta) factored out.
            double const z=Kokkos::exp(-Kokkos::fabs(x-eta));
            double const occ=x>=eta?z/(1+z):1/(1+z);
            double const f=eta<=0 ? Kokkos::exp(-x)/(1+z) : occ;
            n+=absorption[i]*f;
            if(number_slope) slope+=absorption[i]*f*(4.-x*(1.-occ));
            a+=absorption[i]*e*f;
            s+=scattering[i]*e*f;
        }
        kn=n/(t*t*t*fd.f2);
        // d(n*kappa_n)/dn at fixed comoving J, including Tnu proportional to J/n.
        if(number_slope) *number_slope=mean>0?slope/(t*t*t*fd.f2):kn;
        ka=a/(t*t*t*t*fd.f3);
        ks=s/(t*t*t*t*fd.f3);
        return Kokkos::isfinite(kn+ka+ks);
    }
};
}
