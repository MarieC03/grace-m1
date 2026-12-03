#pragma once
#include <Kokkos_Core.hpp>

namespace grace {
// For a smooth first-order source map B, 2 B(h/4)^4 - B(h/2)^2 cancels
// its leading local error, including lagged coefficients. Use one weight
// for the entire exchange. At a bound prefer the four-step path.
KOKKOS_INLINE_FUNCTION double limit_split_weight(double weight,double fine,double coarse) {
    double const gap=Kokkos::fabs(fine-coarse);
    return gap>0 ? Kokkos::fmin(weight,0.25*Kokkos::fmax(0.,fine)/gap) : weight;
}
}
