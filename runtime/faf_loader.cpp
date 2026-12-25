#include "runtime/faf_loader.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace faf {

namespace {

constexpr size_t kStageBytes = 256ull << 20;

// n bytes at file offset off into dst, split over `threads` concurrent preads (NVMe queue depth).
void pread_parallel(int fd, void *dst, size_t n, uint64_t off, int threads, const std::string &path) {
    std::vector<std::thread> pool;
    std::vector<std::string> errs((size_t)threads);
    const size_t per = (n + (size_t)threads - 1) / (size_t)threads;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            size_t a = std::min(n, (size_t)t * per), b = std::min(n, a + per);
            auto *p = static_cast<uint8_t *>(dst) + a;
            while (a < b) {
                const ssize_t r = ::pread(fd, p, b - a, (off_t)(off + a));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) {
                    errs[(size_t)t] = r < 0 ? std::strerror(errno) : "unexpected end of file";
                    return;
                }
                a += (size_t)r, p += r;
            }
        });
    for (std::thread &th : pool) th.join();
    for (const std::string &e : errs)
        FAF_CHECK(e.empty(), "FafDevice: reading '", path, "' at ", off, " (", n, " bytes) failed: ", e);
}

}  // namespace

FafDevice::FafDevice(const std::string &path, int read_threads) {
    FAF_CHECK(read_threads >= 1 && read_threads <= 64, "FafDevice: read_threads = ", read_threads);
    const auto t0 = std::chrono::steady_clock::now();
    file_ = std::make_unique<FafFile>(path);
    const uint64_t off = file_->data_offset(), n = file_->file_bytes() - off;
    FAF_CHECK(n > 0, "FafDevice: '", path, "' has an empty data region");
    data_offset_ = off;
    device_bytes_ = n;
    data_ = DeviceBuffer<uint8_t>((size_t)device_bytes_, "faf data region of '" + path + "'");

    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    FAF_CHECK(fd >= 0, "FafDevice: open '", path, "' failed: ", std::strerror(errno));
    void *stage[2] = {nullptr, nullptr};
    hipEvent_t done[2] = {nullptr, nullptr};
    hipStream_t stream = nullptr;
    try {
        FAF_HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "FafDevice: stream");
        for (int i = 0; i < 2; ++i) {
            FAF_HIP_CHECK(hipHostMalloc(&stage[i], kStageBytes, hipHostMallocDefault), "FafDevice: staging ", i);
            FAF_HIP_CHECK(hipEventCreateWithFlags(&done[i], hipEventDisableTiming), "FafDevice: event ", i);
        }
        bool pending[2] = {false, false};
        int cur = 0;
        for (uint64_t at = 0; at < n; at += kStageBytes, cur ^= 1) {
            const size_t len = (size_t)std::min<uint64_t>(kStageBytes, n - at);
            // Gate: this staging buffer's previous copy must be complete before it's overwritten.
            if (pending[cur]) FAF_HIP_CHECK(hipEventSynchronize(done[cur]), "FafDevice: staging gate");
            pread_parallel(fd, stage[cur], len, off + at, read_threads, path);
            FAF_HIP_CHECK(hipMemcpyAsync(data_.get() + at, stage[cur], len, hipMemcpyHostToDevice, stream),
                            "FafDevice: copy at ", off + at, " (", len, " bytes)");
            FAF_HIP_CHECK(hipEventRecord(done[cur], stream), "FafDevice: event record");
            pending[cur] = true;
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "FafDevice: final sync");
    } catch (...) {
        for (int i = 0; i < 2; ++i) {
            if (done[i]) (void)hipEventDestroy(done[i]);
            if (stage[i]) (void)hipHostFree(stage[i]);
        }
        if (stream) (void)hipStreamDestroy(stream);
        ::close(fd);
        throw;
    }
    for (int i = 0; i < 2; ++i) (void)hipEventDestroy(done[i]), (void)hipHostFree(stage[i]);
    (void)hipStreamDestroy(stream);
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);  // the device copy is the one kept
    ::close(fd);
    load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const FafTensor &FafDevice::tensor(const std::string &name, FafEncoding enc,
                                         const std::vector<int64_t> &shape) const {
    const FafTensor &t = file_->get(name);
    FAF_CHECK(t.encoding == enc && t.shape == shape, "FafDevice: '", name, "' in '", file_->path(), "' is ",
                faf_encoding_name(t.encoding), " ", list_str(t.shape), ", expected ", faf_encoding_name(enc),
                " ", list_str(shape));
    return t;
}

const void *FafDevice::ptr(const FafTensor &t, FafRole role) const {
    for (const FafComponent &c : t.components)
        if (c.role == role) {
            FAF_CHECK(c.offset >= data_offset_, "FafDevice: '", t.name, "' ", faf_role_name(role), " at ",
                        c.offset, " is before the data region (", data_offset_, ")");
            FAF_CHECK(c.offset + c.bytes <= data_offset_ + device_bytes_, "FafDevice: '", t.name, "' ",
                        faf_role_name(role), " [", c.offset, ", ", c.offset + c.bytes, ") crosses the data region end ",
                        data_offset_ + device_bytes_);
            return data_.get() + (c.offset - data_offset_);
        }
    FAF_CHECK(false, "FafDevice: '", t.name, "' has no ", faf_role_name(role), " component");
    return nullptr;
}

template <typename View, FafEncoding Enc>
View faf_qview(const FafDevice &d, const std::string &name, const std::vector<int64_t> &shape) {
    const FafTensor &t = d.tensor(name, Enc, shape);
    return {static_cast<const uint8_t *>(d.ptr(t, FafRole::Q)),
            static_cast<const uint16_t *>(d.ptr(t, FafRole::Scale)),
            static_cast<const uint16_t *>(d.ptr(t, FafRole::Min)), shape[0], shape[1], t.group_size};
}

Q4DeviceView FafDevice::q4(const std::string &name, const std::vector<int64_t> &shape) const {
    return faf_qview<Q4DeviceView, FafEncoding::Q4RowMajor>(*this, name, shape);
}
Q8DeviceView FafDevice::q8(const std::string &name, const std::vector<int64_t> &shape) const {
    return faf_qview<Q8DeviceView, FafEncoding::Q8RowMajor>(*this, name, shape);
}
Q6DeviceView FafDevice::q6(const std::string &name, const std::vector<int64_t> &shape) const {
    return faf_qview<Q6DeviceView, FafEncoding::Q6RowMajor>(*this, name, shape);
}
Q5DeviceView FafDevice::q5(const std::string &name, const std::vector<int64_t> &shape) const {
    return faf_qview<Q5DeviceView, FafEncoding::Q5RowMajor>(*this, name, shape);
}

kernels::Ht4DeviceView FafDevice::ht4(const std::string &name, const std::vector<int64_t> &shape) const {
    const FafTensor &t = tensor(name, FafEncoding::HT4, shape);
    return {static_cast<const uint8_t *>(ptr(t, FafRole::Q)), static_cast<const float *>(ptr(t, FafRole::Su)),
            static_cast<const float *>(ptr(t, FafRole::Sv)), shape[0], shape[1]};
}

Mxfp4DeviceView FafDevice::mxfp4(const std::string &name, const std::vector<int64_t> &shape) const {
    const FafTensor &t = tensor(name, FafEncoding::MXFP4, shape);
    return {static_cast<const uint8_t *>(ptr(t, FafRole::Q)),
            static_cast<const uint8_t *>(ptr(t, FafRole::Scale)), shape[0], shape[1], t.group_size};
}

Fitq2DeviceView FafDevice::fitq2(const std::string &name, const std::vector<int64_t> &shape) const {
    const FafTensor &t = tensor(name, FafEncoding::FITQ2, shape);
    const int32_t n_parts =
        static_cast<int32_t>(t.experts > 0 ? t.experts : std::max<int64_t>(1, static_cast<int64_t>(t.parts.size())));
    Fitq2DeviceView v;
    v.q = static_cast<const uint8_t *>(ptr(t, FafRole::Q));
    v.su = static_cast<const float *>(ptr(t, FafRole::Su));
    v.sv = static_cast<const float *>(ptr(t, FafRole::Sv));
    v.srow = static_cast<const float *>(ptr(t, FafRole::Scale));
    v.parts = static_cast<const Fitq2PartDesc *>(ptr(t, FafRole::Min));
    v.N = shape[0];
    v.K = shape[1];
    v.n_parts = n_parts;
    v.experts = static_cast<int32_t>(t.experts);
    const auto *host_p = static_cast<const Fitq2PartDesc *>(file_->data(t, FafRole::Min));
    if (n_parts <= 4) {
        for (int32_t i = 0; i < n_parts; ++i) v.host_parts[static_cast<size_t>(i)] = host_p[i];
    }
    bool fast4 = (n_parts > 0);
    for (int32_t i = 0; i < n_parts && fast4; ++i) {
        const int32_t cid = host_p[i].code_id;
        fast4 = (cid == 10325 || cid == 2030 || cid == 10235 || cid == 4);
    }
    v.fast_moe_codes = fast4;
    return v;
}

QWeightView FafDevice::qw(const std::string &name, const std::vector<int64_t> &shape) const {
    const FafTensor &t = file_->get(name);
    switch (t.encoding) {
        case FafEncoding::Q4RowMajor: return qweight(q4(name, shape));
        case FafEncoding::Q8RowMajor: return qweight(q8(name, shape));
        case FafEncoding::Q6RowMajor: return qweight(q6(name, shape));
        case FafEncoding::Q5RowMajor: return qweight(q5(name, shape));
        case FafEncoding::HT4: return qweight(ht4(name, shape));
        case FafEncoding::MXFP4: return qweight(mxfp4(name, shape));
        case FafEncoding::FITQ2: return qweight(fitq2(name, shape));
        default:
            FAF_FAIL("FafDevice: '", name, "' in '", file_->path(), "' is ", faf_encoding_name(t.encoding), " ",
                       list_str(t.shape),
                       ", expected a dense projection: q4, q5, q6, q8 row-major, ht4, or mxfp4 ", list_str(shape));
    }
}

Q4ChunkMajorView FafDevice::q4_chunk_major(const std::string &name, const std::vector<int64_t> &shape) const {
    return faf_qview<Q4ChunkMajorView, FafEncoding::Q4ChunkMajor>(*this, name, shape);
}
Q8ChunkMajorView FafDevice::q8_chunk_major(const std::string &name, const std::vector<int64_t> &shape) const {
    return faf_qview<Q8ChunkMajorView, FafEncoding::Q8ChunkMajor>(*this, name, shape);
}

QChunkMajorView FafDevice::qw_chunk_major(const std::string &name, const std::vector<int64_t> &shape) const {
    const FafTensor &t = file_->get(name);
    switch (t.encoding) {
        case FafEncoding::Q4ChunkMajor: return qweight(q4_chunk_major(name, shape));
        case FafEncoding::Q8ChunkMajor: return qweight(q8_chunk_major(name, shape));
        default:
            FAF_FAIL("FafDevice: '", name, "' in '", file_->path(), "' is ", faf_encoding_name(t.encoding), " ",
                       list_str(t.shape), ", expected q4 or q8 chunk-major ", list_str(shape));
    }
}

const float *FafDevice::f32(const std::string &name, const std::vector<int64_t> &shape) const {
    return static_cast<const float *>(ptr(tensor(name, FafEncoding::F32, shape), FafRole::Data));
}

const uint16_t *FafDevice::bf16(const std::string &name, const std::vector<int64_t> &shape) const {
    return static_cast<const uint16_t *>(ptr(tensor(name, FafEncoding::BF16, shape), FafRole::Data));
}

}  // namespace faf
