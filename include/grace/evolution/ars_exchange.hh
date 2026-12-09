#pragma once
#include <Kokkos_Core.hpp>

namespace grace {
// The raw first exchange already includes g*dt. A weight w multiplies that
// entire vector in both the second predictor and the final combination.
// Giving the second solve (1-g*w)*dt preserves the total collision time.
template<class Admissible>
KOKKOS_INLINE_FUNCTION double ars_exchange_weight(double c,Admissible const& admissible) {
    if(admissible(c)) return c;
    if(admissible(1.)) return 1.;
    // A transport loss can require a positive source. Do not assume that
    // zero is admissible or bisect toward a spectral boundary.
    for(int n=1;n<32;++n) {
        double const w=c*(1.-n/32.);
        if(admissible(w)) return w;
    }
    return admissible(0.)?0.:-1.;
}
KOKKOS_INLINE_FUNCTION double ars_second_weight(double g,double w) {
    return 1.-g*w;
}
}
