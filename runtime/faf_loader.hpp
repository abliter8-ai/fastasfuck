#pragma once

// faf weights resident on the device (formats/faf.hpp): the file's whole data region is one device
// allocation, filled by concurrent pread() into two pinned staging buffers and async copies, each staging
// buffer reused only after an event says its previous copy finished (the gfx1151 host-buffer hazard:
// reusing a pinned buffer for the next async copy without a gate corrupts data). Tensors keep their file
// offsets, so a component's device pointer is base + (offset - data offset) - alignment carries over (4096
// per tensor, 256 per component). On gfx1151 hipMalloc comes out of GTT (system RAM: 124 GiB of a 128 GB machine).

#include "formats/faf.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q5_device.hpp"
#include "runtime/q6_device.hpp"
#include "runtime/q8_device.hpp"
#include "runtime/qweight.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace faf {

class FafDevice {
public:
    // Loads path. Throws on any header/index problem (FafFile validates) or I/O / HIP failure. Component
    // hashes aren't re-checked (inspect_faf --verify does that); the header and index hashes are.
    explicit FafDevice(const std::string &path, int read_threads = 8);
    FafDevice(const FafDevice &) = delete;
    FafDevice &operator=(const FafDevice &) = delete;

    const FafFile &file() const { return *file_; }
    double load_seconds() const { return load_seconds_; }
    uint64_t data_bytes() const { return device_bytes_; }
    uint64_t device_bytes() const { return device_bytes_; }  // the device buffer (region sizes, padding included)

    // Device pointers, checked: the tensor must exist with the expected encoding and shape.
    const FafTensor &tensor(const std::string &name, FafEncoding enc, const std::vector<int64_t> &shape) const;
    const void *ptr(const FafTensor &t, FafRole role) const;
    Q4DeviceView q4(const std::string &name, const std::vector<int64_t> &shape) const;
    Q8DeviceView q8(const std::string &name, const std::vector<int64_t> &shape) const;
    Q6DeviceView q6(const std::string &name, const std::vector<int64_t> &shape) const;
    Q5DeviceView q5(const std::string &name, const std::vector<int64_t> &shape) const;
    kernels::Ht4DeviceView ht4(const std::string &name, const std::vector<int64_t> &shape) const;
    Mxfp4DeviceView mxfp4(const std::string &name, const std::vector<int64_t> &shape) const;
    Fitq2DeviceView fitq2(const std::string &name, const std::vector<int64_t> &shape) const;
    // A dense projection stored as Q4, Q5, Q6, Q8 row-major, HT4, or MXFP4, whichever the file has.
    QWeightView qw(const std::string &name, const std::vector<int64_t> &shape) const;
    Q4ChunkMajorView q4_chunk_major(const std::string &name, const std::vector<int64_t> &shape) const;
    Q8ChunkMajorView q8_chunk_major(const std::string &name, const std::vector<int64_t> &shape) const;
    // A chunk-major weight stored as Q4 or Q8, whichever the file has (anything else throws).
    QChunkMajorView qw_chunk_major(const std::string &name, const std::vector<int64_t> &shape) const;
    const float *f32(const std::string &name, const std::vector<int64_t> &shape) const;
    const uint16_t *bf16(const std::string &name, const std::vector<int64_t> &shape) const;

private:
    std::unique_ptr<FafFile> file_;
    DeviceBuffer<uint8_t> data_;
    uint64_t data_offset_ = 0;
    uint64_t device_bytes_ = 0;
    double load_seconds_ = 0;
};

}  // namespace faf
