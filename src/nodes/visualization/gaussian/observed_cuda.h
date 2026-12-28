#pragma once
#include <cstdint>

namespace lidar_core::nodes::view {

struct ObservedCounts {
    unsigned live, filled, temporal, corrected;
};

// Contiguous camera grids. Neither output is touched on failure. The mask
// includes the precomputed sky exclusion and tracked silhouettes.
bool observedCuda(int w,int h,float* inverse,const float* anchors,const unsigned char* live,
                  const unsigned char* rgb,const unsigned char* blocked,float* trust,
                  ObservedCounts& counts);
std::uint64_t observedCudaCount();

} // namespace lidar_core::nodes::view
