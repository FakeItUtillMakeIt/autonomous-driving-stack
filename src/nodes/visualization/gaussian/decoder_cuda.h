#pragma once
#include <memory>
#include <cstddef>
#include <array>

namespace lidar_core::nodes::view {
struct SceneWeights {
    float embed[12][12], eb[12], fuse[40][32], fb[32], out[32][11], ob[11];
};
struct DecoderBatch {
    using Row=std::array<float,72>;
    using Result=std::array<float,11>;
    const Row* inputs;
    Result* outputs;
    size_t count;
};
class DeviceDecoder {
public:
    virtual ~DeviceDecoder()=default;
    virtual float infer(const DecoderBatch* batches,size_t count)=0;
};
std::shared_ptr<DeviceDecoder> makeDeviceDecoder(const SceneWeights&);
} // namespace lidar_core::nodes::view
