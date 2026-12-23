// ROCm implementation of the NVSHMEM symmetric memory extension ops.
//
// This is a separate file from nvshmem_extension.cu (rather than a hipified
// copy) for the following reasons:
//
// 1. API differences: NVSHMEM and rocSHMEM device APIs diverge enough that
//    #ifdef'ing would be more noise than signal. Key differences include:
//    - nvshmemx_collective_launch (grid-wide sync) has no rocSHMEM equivalent;
//      ROCm uses regular hip kernel launches with host-side barriers instead.
//    - nvshmemx_getmem_nbi_block → rocshmem_getmem_nbi_wg (workgroup scope).
//
// 2. Missing features: rocSHMEM does not yet support tiled communication
//    (nvshmemx::Tensor, nvshmemx::tile_sum_reduce_block, etc.), so the
//    tile_reduce and multi_root_tile_reduce ops are not included here.
//
// 3. Offset writeback: without grid-wide sync, multi-block kernels cannot
//    safely write output offsets in-kernel (race with blocks still reading
//    source_offsets). A separate writeOutputOffsets kernel runs after the data
//    exchange completes.

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <string>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>
#include <ATen/ceil_div.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/ops/empty_like.h>
#include <c10/hip/HIPGuard.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/env.h>

#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/GroupStreamGuard.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemoryKernels.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/env.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nvshmem_team_manager.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemory-inl.cuh>
#include <torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryUtils.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>

#include <ATen/hip/cub.cuh>

#include <c10/hip/HIPException.h>
#include <rocshmem/rocshmem.hpp>

using namespace rocshmem;
namespace c10d::nvshmem_extension {

#define THREADS_PER_BLOCK 512
// Device code only: 64 on gfx9 and 32 on other targets. Host code must use
// a2av_tile_size() instead. It must be a compile-time constant (array sizes,
// WarpScan width). amdgcnspirv is not supported because rocSHMEM has no
// SPIR-V device code.
#define WARP_SIZE C10_WARP_SIZE

namespace {

bool parse_rocshmem_version_ge(
    const char* version,
    unsigned min_major,
    unsigned min_minor,
    unsigned min_patch) {
  if (version == nullptr) {
    return false;
  }
  char* end = nullptr;
  unsigned long major = std::strtoul(version, &end, 10);
  if (end == version || *end != '.') {
    return false;
  }
  version = end + 1;
  unsigned long minor = std::strtoul(version, &end, 10);
  if (end == version || *end != '.') {
    return false;
  }
  version = end + 1;
  unsigned long patch = std::strtoul(version, &end, 10);
  if (end == version) {
    return false;
  }
  if (major > min_major) {
    return true;
  }
  if (major < min_major) {
    return false;
  }
  if (minor > min_minor) {
    return true;
  }
  if (minor < min_minor) {
    return false;
  }
  return patch >= min_patch;
}

// Host-side value of A2AV_TILE_SIZE: the warp size of the device.
int a2av_tile_size(c10::DeviceIndex device_index) {
  return at::cuda::getDeviceProperties(device_index)->warpSize;
}

} // namespace

extern "C" void rocshmem_init() __attribute__((weak));

bool is_nvshmem_available() {
  static const bool ok =
      parse_rocshmem_version_ge(rocshmem::VERSION, 3, 5, 0);
  return ok;
}

ShmemOps shmem_ops() {
  return {
      static_cast<ShmemSignalOp>(ROCSHMEM_SIGNAL_SET),
      static_cast<ShmemSignalOp>(ROCSHMEM_SIGNAL_ADD),
      static_cast<ShmemCompareOp>(ROCSHMEM_CMP_EQ),
      static_cast<ShmemCompareOp>(ROCSHMEM_CMP_NE),
      static_cast<ShmemCompareOp>(ROCSHMEM_CMP_GT),
      static_cast<ShmemCompareOp>(ROCSHMEM_CMP_GE),
      static_cast<ShmemCompareOp>(ROCSHMEM_CMP_LT),
      static_cast<ShmemCompareOp>(ROCSHMEM_CMP_LE)};
}

void nvshmemx_cumodule_init(uintptr_t module) {
  auto hipmodule = reinterpret_cast<hipModule_t>(module);
  NVSHMEM_CHECK(
    rocshmem_hipmodule_init(hipmodule),
    "rocshmem_hipmodule_init failed");
}

at::Tensor nvshmem_broadcast(at::Tensor& input, const int64_t root, const std::string& group_name) {
  auto input_hdl = c10d::symmetric_memory::rendezvous(input, group_name);
  int rank = input_hdl->get_rank();
  void* buffer_ptr = input.mutable_data_ptr();
  auto buffer_size = input.numel() * input.element_size();
  auto& team_manager = TeamManager::get(input.device());
  auto team = team_manager.get_team(group_name, input_hdl->get_rank_to_global_rank());
  int team_size = rocshmem_team_n_pes(team);
  TORCH_CHECK(root < team_size, "root must be smaller than group size");

  auto stream = at::cuda::getCurrentCUDAStream();
  rocshmem_broadcastmem_on_stream(team, buffer_ptr, buffer_ptr, buffer_size, root, stream);
  return input;
}

void nvshmem_put(at::Tensor& tensor, const int64_t peer) {
  // TODO: support non-contiguous tensors
  TORCH_CHECK(tensor.is_contiguous(),
      "put op currently supports contiguous tensors only");
  // TODO: rendezvous should remember the group name
  auto hdl = c10d::symmetric_memory::rendezvous(tensor, "0");
  auto rank = hdl->get_rank();
  void* buffer_ptr = hdl->get_buffer_ptrs()[rank];
  auto buffer_size = tensor.numel() * tensor.element_size();
  TORCH_CHECK(peer < hdl->get_world_size(), "peer must be smaller than world size");

  c10::cuda::CUDAGuard guard(tensor.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  rocshmem_putmem_on_stream(buffer_ptr, tensor.data_ptr(), buffer_size, peer, stream);
}

void nvshmem_wait_for_signal(at::Tensor& sigpad, int64_t signal, int64_t peer) {
  c10::cuda::CUDAGuard guard(sigpad.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  rocshmem_signal_wait_until_on_stream(static_cast<uint64_t*>(sigpad.data_ptr()), ROCSHMEM_CMP_EQ, signal, stream);
}

void nvshmem_put_with_signal(at::Tensor& tensor, at::Tensor& sigpad, int64_t signal, int64_t peer) {
  auto buffer_size = tensor.numel() * tensor.element_size();

  c10::cuda::CUDAGuard guard(tensor.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  rocshmem_putmem_signal_on_stream(
    tensor.mutable_data_ptr(),
    tensor.mutable_data_ptr(),
    buffer_size,
    static_cast<uint64_t*>(sigpad.mutable_data_ptr()),
    signal,
    ROCSHMEM_SIGNAL_SET,
    peer,
    stream);
}

void nvshmem_get(at::Tensor& tensor, const int64_t peer) {
  // TODO: support non-contiguous tensors
  TORCH_CHECK(tensor.is_contiguous(),
      "get op currently supports contiguous tensors only");
  // TODO: rendezvous should remember the group name
  auto hdl = c10d::symmetric_memory::rendezvous(tensor, "0");
  auto rank = hdl->get_rank();
  void* buffer_ptr = hdl->get_buffer_ptrs()[rank];
  auto buffer_size = tensor.numel() * tensor.element_size();
  TORCH_CHECK(peer < hdl->get_world_size(), "peer must be smaller than world size");

  c10::cuda::CUDAGuard guard(tensor.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  rocshmem_getmem_on_stream(tensor.mutable_data_ptr(), buffer_ptr, buffer_size, peer, stream);
}

at::Tensor nvshmem_all_to_all(
    at::Tensor& input,
    at::Tensor& out,
    std::string group_name) {
  auto input_hdl = c10d::symmetric_memory::rendezvous(input, group_name);
  auto out_hdl = c10d::symmetric_memory::rendezvous(out, group_name);
  int rank = input_hdl->get_rank();
  int world_size = input_hdl->get_world_size();
  auto& team_manager = TeamManager::get(input.device());
  auto team = team_manager.get_team(group_name, input_hdl->get_rank_to_global_rank());

  void* input_ptr = input.data_ptr();
  void* output_ptr = out.mutable_data_ptr();
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous());
  TORCH_CHECK_EQ(input.numel(), out.numel());
  TORCH_CHECK_EQ(input.dtype(), out.dtype());
  TORCH_CHECK_EQ(input.numel() % world_size, 0);
  auto buffer_size = input.numel() * input.element_size();
  size_t bytes_per_rank = buffer_size / world_size;

  auto stream = at::cuda::getCurrentCUDAStream(input.device().index());
  rocshmem_alltoallmem_on_stream(team, output_ptr, input_ptr, bytes_per_rank, stream);
  return out;
}

namespace {

namespace symm = c10d::symmetric_memory;
using GroupPad = c10::intrusive_ptr<symm::SymmetricMemory>;

constexpr size_t kNDNoOutput = static_cast<size_t>(-1);

struct NDTile {
  size_t offset;
  size_t row_stride;
  size_t output_offset = kNDNoOutput;
};

struct RocshmemGroupPads {
  std::mutex mutex;
  std::map<std::pair<std::string, c10::DeviceIndex>, GroupPad> pads;
};

RocshmemGroupPads& rocshmem_group_pads() {
  static RocshmemGroupPads state;
  return state;
}

// Called with GroupStreamGuard held. Use a group-private IPC pad: rocSHMEM
// teams and heap allocation require world participation, while the input's
// own pad can be shared by different groups and user kernels.
GroupPad rocshmem_group_pad(
    const std::string& group_name,
    const c10::intrusive_ptr<c10d::ProcessGroup>& group,
    c10::DeviceIndex device,
    hipStream_t stream,
    bool direct_access) {
  auto& state = rocshmem_group_pads();
  const auto key = std::make_pair(group_name, device);
  {
    std::lock_guard lock(state.mutex);
    if (auto it = state.pads.find(key); it != state.pads.end()) {
      return it->second;
    }
  }

  hipStreamCaptureStatus capture;
  C10_CUDA_CHECK(hipStreamIsCapturing(stream, &capture));
  TORCH_CHECK(
      capture == hipStreamCaptureStatusNone,
      "rocSHMEM subgroup synchronization must be warmed up before graph capture");
  static symm::StoreExchange exchange("RocshmemGroupPad");
  const int peers = group->getSize();
  const auto options = exchange.all_gather<uint8_t>(
      group->getStore(), group->getRank(), peers, direct_access);
  TORCH_CHECK(
      std::all_of(options.begin(), options.end(), [](uint8_t v) { return v; }),
      "rocSHMEM collectives require a subgroup with direct GPU peer access");
  auto allocator = symm::get_allocator_by_name("CUDA");
  const size_t pad_bytes = peers * sizeof(NDTile);
  auto* ptr = allocator->alloc(pad_bytes, device, group_name);
  auto free = c10::make_scope_exit([&] { allocator->free(ptr); });
  auto pad = allocator->rendezvous(ptr, group_name);
  TORCH_INTERNAL_ASSERT(pad != nullptr);
  std::lock_guard lock(state.mutex);
  return state.pads.emplace(key, std::move(pad)).first->second;
}

void release_rocshmem_group_pads(const std::string& group_name) {
  auto& state = rocshmem_group_pads();
  std::vector<GroupPad> retired;
  {
    std::lock_guard lock(state.mutex);
    for (auto it = state.pads.begin(); it != state.pads.end();) {
      if (it->first.first == group_name) {
        retired.push_back(std::move(it->second));
        it = state.pads.erase(it);
      } else {
        ++it;
      }
    }
  }
  // The IPC handles synchronize local device work before unmapping.
}

struct StridedGet {
  size_t rows;
  size_t row_bytes;
  size_t dst_row_stride;
  size_t dst_peer_stride;
};

constexpr int kNDGetThreads = 256;
constexpr size_t kNDLinearBlocks = 16;

size_t nd_copy_blocks(size_t rows, size_t row_bytes) {
  if (rows == 1) {
    return kNDLinearBlocks;
  }
  // Target 48 KiB of rows per pass. Bound narrow-row parallelism so
  // independent compute can still make progress.
  size_t blocks = 32;
  while (blocks < 256 && row_bytes < (48 << 10) / blocks) {
    blocks *= 2;
  }
  return blocks;
}

__device__ void publish_nd_tile(
    void** descriptors,
    uint32_t** signals,
    int rank,
    int peer,
    NDTile source,
    size_t shard_stride) {
  source.offset += peer * shard_stride;
  static_cast<NDTile*>(descriptors[peer])[rank] = source;
  symm::put_signal<std::memory_order_release>(signals[peer] + rank);
  symm::wait_signal<std::memory_order_acquire>(signals[rank] + peer);
}

// Publish the exact view for each receiver before it reads our allocation.
__global__ void rocshmem_nd_ready(
    void** descriptors,
    uint32_t** signals,
    int rank,
    int peers,
    NDTile source,
    size_t shard_stride) {
  const int peer = threadIdx.x;
  if (peer < peers) {
    publish_nd_tile(descriptors, signals, rank, peer, source, shard_stride);
  }
}

__device__ void copy_nd_bytes(
    char* dst,
    const char* src,
    size_t bytes,
    size_t lane,
    size_t lanes) {
  // Source and destination views need not have the same alignment.
  constexpr size_t width = sizeof(uint4);
  for (size_t i = lane; i < bytes / width; i += lanes) {
    __builtin_memcpy(dst + i * width, src + i * width, width);
  }
  for (size_t i = bytes / width * width + lane; i < bytes; i += lanes) {
    dst[i] = src[i];
  }
}

__global__ void rocshmem_mapped_nd_get(
    char* out,
    void** buffers,
    NDTile source,
    StridedGet layout,
    int rank,
    void** descriptors) {
  const auto peer = blockIdx.x;
  if (descriptors) {
    source = static_cast<const NDTile*>(descriptors[rank])[peer];
  }
  const auto* src = static_cast<const char*>(buffers[peer]) + source.offset;
  auto* dst = out + peer * layout.dst_peer_stride;
  for (size_t row = blockIdx.y; row < layout.rows; row += gridDim.y) {
    copy_nd_bytes(
        dst + row * layout.dst_row_stride,
        src + row * source.row_stride,
        layout.row_bytes,
        blockIdx.z * blockDim.x + threadIdx.x,
        gridDim.z * blockDim.x);
  }
}

#if defined(USE_SDMA) && defined(USE_IPC)
bool use_nd_sdma(int peers, size_t bytes) {
  // On MI355X the per-peer submission cost dominates smaller transfers.
  constexpr size_t min_bytes = 16 << 20;
  static const bool enabled =
      c10::utils::get_env("ROCSHMEM_SDMA_ENABLED") == "1";
  if (!enabled || peers < 2 || peers > 8 || bytes < min_bytes) {
    return false;
  }
#if !defined(USE_GDA) && !defined(USE_RO)
  return true;
#elif defined(ROCSHMEM_VENDOR_MAJOR_VERSION) && \
    (ROCSHMEM_VENDOR_MAJOR_VERSION > 3 ||       \
     (ROCSHMEM_VENDOR_MAJOR_VERSION == 3 && ROCSHMEM_VENDOR_MINOR_VERSION >= 9))
  return rocshmem_query_backend_type() == BackendType::IPC_BACKEND;
#else
  return false;
#endif
}

// With more than two incoming peers, serialized GETs lose to mapped reads.
// READY has already published every destination in the local descriptor pad.
constexpr int kNDMaxGetPeers = 3;
constexpr int kNDBulkThreads = 32;
constexpr int kNDLocalThreads = 96 * kNDBulkThreads;

__global__ void rocshmem_bulk_nd_exchange(
    char* out,
    char* base,
    const char* src,
    size_t stride,
    void** buffers,
    void** descriptors,
    uint32_t** signals,
    NDTile source,
    const int* group_to_pe,
    int rank,
    int peers,
    size_t bytes) {
  const unsigned remote_blocks = peers - 1;
  const auto* tiles = static_cast<const NDTile*>(descriptors[rank]);
  if (peers > kNDMaxGetPeers) {
    for (int i = 0; i < peers; ++i) {
      if (tiles[i].output_offset == kNDNoOutput) {
        const auto peer = blockIdx.x / kNDLinearBlocks;
        copy_nd_bytes(
            out + peer * bytes,
            static_cast<const char*>(buffers[peer]) + tiles[peer].offset,
            bytes,
            (blockIdx.x % kNDLinearBlocks) * blockDim.x + threadIdx.x,
            kNDLinearBlocks * blockDim.x);
        return;
      }
    }
  }
  if (blockIdx.x < remote_blocks) {
    if (threadIdx.x == 0) {
      const int peer = (rank + 1 + blockIdx.x) % peers;
      if (peers == 2) {
        publish_nd_tile(descriptors, signals, rank, peer, source, stride);
      }
      const auto remote = tiles[peer];
      if (source.output_offset != kNDNoOutput &&
          remote.output_offset != kNDNoOutput) {
        rocshmem_putmem(
            base + remote.output_offset + rank * bytes,
            src + peer * stride,
            bytes,
            group_to_pe[peer]);
      } else {
        rocshmem_getmem(
            out + peer * bytes, base + remote.offset, bytes, group_to_pe[peer]);
      }
    }
    return;
  }
  const unsigned lane = (blockIdx.x - remote_blocks) * blockDim.x + threadIdx.x;
  if (lane < kNDLocalThreads) {
    copy_nd_bytes(
        out + rank * bytes, src + rank * stride, bytes, lane, kNDLocalThreads);
  }
}
#endif

void rocshmem_all_to_all_nd(
    const at::Tensor& input,
    at::Tensor& out,
    int64_t scatter_dim,
    int64_t gather_dim,
    const std::string& group_name) {
  const bool column_scatter = scatter_dim == 1 && gather_dim == 0;
  TORCH_CHECK(
      column_scatter || (scatter_dim == 0 && gather_dim == 1),
      "all_to_all_nd: supported (scatter_dim, gather_dim) pairs are (1, 0) and (0, 1)");
  TORCH_CHECK(
      input.layout() == c10::kStrided && (input.dim() == 2 || input.dim() == 3),
      "all_to_all_nd: input must be a strided 2-D or 3-D tensor");
  TORCH_CHECK(input.stride(-1) == 1, "all_to_all_nd: innermost input dimension must be contiguous");
  TORCH_CHECK(input.device() == out.device(), "all_to_all_nd: input and out must be on the same device");
  TORCH_CHECK(input.scalar_type() == out.scalar_type(), "all_to_all_nd: input and out must have the same dtype");
  TORCH_CHECK(out.is_contiguous(), "all_to_all_nd: out must be contiguous");
  const auto group = c10d::resolve_process_group(group_name);
  const int rank = group->getRank();
  const int peers = group->getSize();
  TORCH_CHECK(rank >= 0 && rank < peers, "all_to_all_nd: caller is not a member of the group");
  const bool expanded = input.dim() == 3;
  TORCH_CHECK(
      expanded ? input.size(scatter_dim) == peers
               : input.size(scatter_dim) % peers == 0,
      "all_to_all_nd: expanded scatter dimension must match group size, "
      "or flattened scatter dimension must be divisible by group size (",
      peers, ")");

  const int64_t rows = column_scatter ? input.size(0)
      : (expanded ? input.size(1) : input.size(0) / peers);
  const int64_t cols = !column_scatter || expanded ? input.size(-1)
      : input.size(1) / peers;
  const auto shape_3d = column_scatter
      ? std::array<int64_t, 3>{peers, rows, cols}
      : std::array<int64_t, 3>{rows, peers, cols};
  const int flat_dim = column_scatter ? 0 : 1;
  const bool flat_output = out.dim() == 2 &&
      out.size(flat_dim) % peers == 0 &&
      out.size(flat_dim) / peers == (column_scatter ? rows : cols) &&
      out.size(1 - flat_dim) == (column_scatter ? cols : rows);
  TORCH_CHECK(
      out.sizes().equals(shape_3d) || flat_output,
      "all_to_all_nd: out must have shape ", at::IntArrayRef(shape_3d),
      " or its flattened equivalent; got ", out.sizes());
  TORCH_CHECK(
      symm::get_backend(input.device()) == "NVSHMEM" && symm::is_symm_mem_tensor(input),
      "all_to_all_nd: input must be allocated in rocSHMEM symmetric memory");
  if (input.numel() == 0) {
    return;
  }

  c10::cuda::CUDAGuard device_guard(input.device());
  auto handle = symm::rendezvous(input, group_name);
  const size_t element_bytes = input.element_size();
  const size_t row_bytes = cols * element_bytes;
  const size_t shard_stride = column_scatter
      ? static_cast<size_t>(expanded ? input.stride(1) : cols)
      : static_cast<size_t>(input.stride(0)) * (expanded ? 1 : rows);
  const StridedGet layout{
      static_cast<size_t>(rows),
      row_bytes,
      column_scatter ? row_bytes : peers * row_bytes,
      column_scatter ? rows * row_bytes : row_bytes};
  const auto stream = at::cuda::getCurrentCUDAStream();
  symm::GroupStreamGuard guard(group_name);
  const auto src = static_cast<const char*>(input.const_data_ptr());
  const auto offset = handle->get_offset() +
      (src - static_cast<const char*>(input.storage().data_ptr().get()));
  NDTile source{
      offset,
      (column_scatter || !expanded ? input.stride(0) : input.stride(1)) *
          element_bytes};
  // Disjoint views of a shared arena can exchange directly.
  const auto dst = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  const auto begin = reinterpret_cast<uintptr_t>(src);
  const auto span = (peers - 1) * shard_stride * element_bytes +
      (rows - 1) * source.row_stride + row_bytes;
  const bool overlap = input.is_alias_of(out) &&
      (begin <= dst ? dst - begin < span : begin - dst < out.nbytes());
  auto target = overlap ? at::empty_like(out) : out;
  bool inline_ready = false;
#if defined(USE_SDMA) && defined(USE_IPC)
  const bool bulk = rows == 1 && use_nd_sdma(peers, row_bytes);
  // A single remote block can publish and consume the descriptor itself.
  inline_ready = bulk && peers == 2;
  const auto base = begin - offset;
  if (bulk && !overlap && input.is_alias_of(out)) {
    source.output_offset = dst - base;
  }
#endif
  GroupPad pad;
  void** descriptors = nullptr;
  uint32_t** signals = nullptr;
  if (peers > 1) {
    pad = rocshmem_group_pad(
        group_name, group, input.get_device(), stream,
        handle->world_within_direct_access());
    symm::check_channel(0, peers, symm::get_signal_pad_size());
    descriptors = pad->get_buffer_ptrs_dev();
    signals = reinterpret_cast<uint32_t**>(pad->get_signal_pad_ptrs_dev());
    if (!inline_ready) {
      rocshmem_nd_ready<<<1, std::max(peers, C10_WARP_SIZE_UPPER_BOUND), 0, stream>>>(
          descriptors, signals, rank, peers, source, shard_stride * element_bytes);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }

  auto* result = static_cast<char*>(target.mutable_data_ptr());
#if defined(USE_SDMA) && defined(USE_IPC)
  // An ineligible rank already knows the group cannot use all PUTs.
  // Eligible ranks need enough blocks for either outcome of the device check.
  const bool allow_get = peers <= kNDMaxGetPeers;
  if (bulk && (allow_get || source.output_offset != kNDNoOutput)) {
    const int threads = allow_get ? kNDBulkThreads : kNDGetThreads;
    const auto blocks = allow_get ? peers - 1 + kNDLocalThreads / threads
                                  : peers * kNDLinearBlocks;
    rocshmem_bulk_nd_exchange<<<blocks, threads, 0, stream>>>(
        result,
        reinterpret_cast<char*>(base),
        src,
        shard_stride * element_bytes,
        handle->get_buffer_ptrs_dev(),
        descriptors,
        signals,
        source,
        handle->get_rank_to_global_rank_dev(),
        rank,
        peers,
        row_bytes);
  } else
#endif
  {
    const size_t blocks = nd_copy_blocks(layout.rows, row_bytes);
    const auto stripes = std::min(
        at::ceil_div(row_bytes, kNDGetThreads * sizeof(uint4)),
        at::ceil_div(blocks, layout.rows));
    const dim3 grid(peers, std::min(blocks, layout.rows), stripes);
    rocshmem_mapped_nd_get<<<grid, kNDGetThreads, 0, stream>>>(
        result, handle->get_buffer_ptrs_dev(), source, layout, rank, descriptors);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (pad) {
    // All readers must retire before any rank can overwrite its input.
    symm::launch_barrier_kernel(signals, 0, rank, peers, 0);
  }
  if (!target.is_same(out)) {
    out.copy_(target);
  }
}

} // namespace

// This is an exclusive prefix sum function that calculates read (or write) offsets for each peer.
__device__ int64_t prefixSum(int64_t *odata, int64_t *idata, int n) {
  // Specialize BlockScan for a 1D block of threads, of type int64_t.
  // - `BLOCK_SCAN_WARP_SCANS` is a low-latency scan algorithm (instead of high
  // throughput which we don't need here).
  // - `at_cuda_detail::cub` is torch's cub wrapper, see #55292.
  using BlockScanT = ROCM_HIPCUB(at_cuda_detail::cub)::BlockScan<int64_t,
        THREADS_PER_BLOCK, ROCM_HIPCUB(at_cuda_detail::cub)::BLOCK_SCAN_WARP_SCANS>;
  // Allocate shared memory for BlockScan
  __shared__ typename BlockScanT::TempStorage temp_storage;

  // TODO: currently it is assumed that the number of PE's is smaller than
  // `THREADS_PER_BLOCK`
  CUDA_KERNEL_ASSERT(n <= THREADS_PER_BLOCK);

  // Obtain input item for each thread
  int tid = threadIdx.x;
  int64_t thread_data = (tid < n) ? idata[tid] : 0;

  // Collectively compute the block-wide exclusive prefix sum
  int64_t block_aggregate;
  BlockScanT(temp_storage).ExclusiveSum(thread_data, thread_data, block_aggregate);

  // Store the result
  odata[tid] = thread_data;
  return block_aggregate;
}

static int get_a2a_nblocks(size_t size, int world_size, bool intra_node) {
  // Check user setting first
  int num_blocks = c10d::symmetric_memory::getenv_nblocks();
  if (num_blocks > 0) {  // set by user
    return num_blocks;
  }
  // 16B per thread, 8 loops
  constexpr size_t chunk_size = 16 * THREADS_PER_BLOCK * 8;
  num_blocks = at::ceil_div(size, chunk_size);
  // Allow kernel to target even number of blocks per peer
  num_blocks = at::round_up(num_blocks, world_size);
  const int max_blocks = intra_node ? 64 : 16;
  return ::min(num_blocks, max_blocks);
}

// ROCm-only offset writeback kernel.
//
// On ROCm, allToAllV is a regular multi-block kernel with no grid-wide barrier.
// Writing source_offsets in-kernel can race with other blocks still reading it for
// remote gets. We therefore compute output offsets in a separate kernel after
// allToAllV has completed on the stream.
__global__ void writeOutputOffsets1d(int64_t* out_splits_offsets, int world_size) {
  auto output_splits = out_splits_offsets;
  auto output_offsets = out_splits_offsets + world_size;
  int tid = threadIdx.x;

  CUDA_KERNEL_ASSERT(world_size <= THREADS_PER_BLOCK);
  __shared__ int64_t peer_offsets[THREADS_PER_BLOCK];
  prefixSum(peer_offsets, output_splits, world_size);
  __syncthreads();

  if (tid < world_size) {
    output_offsets[tid] = peer_offsets[tid];
  }
}
// This kernel is used to exchange output splits and source offsets between peers.
// `in_out_splits` is of size (3, npes) and contains:
// - input splits (IN)
// - output splits (OUT) and
// - source offsets (OUT).
__global__ void exchangeSplitAndOffset(int64_t* input_splits, int64_t* out_splits_offsets, rocshmem_team_t team) {
  CUDA_KERNEL_ASSERT(team != ROCSHMEM_TEAM_INVALID);
  int mype = rocshmem_team_my_pe(team);
  int npes = rocshmem_team_n_pes(team);
  auto output_splits = out_splits_offsets;
  auto source_offsets = out_splits_offsets + npes;
  int tid = threadIdx.x;

  CUDA_KERNEL_ASSERT(npes <= THREADS_PER_BLOCK);
  __shared__ int64_t peer_offsets[THREADS_PER_BLOCK];

  // Scan input splits to get the source offsets
  prefixSum(peer_offsets, input_splits, npes);
  __syncthreads();;

  // Use 1 block to do the exchange
  if (tid < npes) {
    // tid is peer index within team, but put calls require global rank
    int peer_global = rocshmem_team_translate_pe(team, tid, ROCSHMEM_TEAM_WORLD);
    rocshmem_int64_p(source_offsets + mype, peer_offsets[tid], peer_global);
    rocshmem_int64_p(output_splits + mype, input_splits[tid], peer_global);
  }
  rocshmem_barrier_wg();
}

// This kernel is used to do the actual data exchange.
// `in_out_splits` has the same definition as in `exchangeSplitAndOffset`.
// `stride` is the stride at dim 0, unit in byte.
__global__ void allToAllV(void *send_data, void *recv_data, int64_t* out_splits_offsets, size_t stride, rocshmem_team_t team) {
  CUDA_KERNEL_ASSERT(team != ROCSHMEM_TEAM_INVALID);
  int mype = rocshmem_team_my_pe(team);
  int npes = rocshmem_team_n_pes(team);
  auto output_splits = out_splits_offsets;
  auto source_offsets = out_splits_offsets + npes;
  int bid = blockIdx.x;
  int blocks_per_peer = max(gridDim.x / npes, 1);

  // Calculate the output offsets
  CUDA_KERNEL_ASSERT(npes <= THREADS_PER_BLOCK);
  __shared__ int64_t peer_offsets[THREADS_PER_BLOCK];
  prefixSum(peer_offsets, output_splits, npes);
  __syncthreads();

  // Target a different peer based on bid
  for (int i = bid / blocks_per_peer; i < npes; i += gridDim.x / blocks_per_peer) {
    int peer = (mype + i) % npes;
    auto peer_global = rocshmem_team_translate_pe(team, peer, ROCSHMEM_TEAM_WORLD);
    // Partition whole rows, giving one extra row to the first remainder blocks.
    auto rows_per_block = output_splits[peer] / blocks_per_peer;
    auto remainder = output_splits[peer] % blocks_per_peer;
    int64_t peer_block = bid % blocks_per_peer;
    auto start_row = rows_per_block * peer_block + min(peer_block, remainder);
    auto block_size = (rows_per_block + (peer_block < remainder)) * stride;
    if (block_size == 0) {
      continue;
    }
    auto block_offset = start_row * stride;
    auto source_offset = source_offsets[peer] * stride + block_offset;
    auto write_offset = peer_offsets[peer] * stride + block_offset;
    rocshmem_getmem_nbi_wg(
      (char*)recv_data + write_offset,
      (char*)send_data + source_offset,
      block_size,
      peer_global);
  }
  rocshmem_quiet();
}

void all_to_all_vdev(
    at::Tensor& input,
    at::Tensor& out,
    at::Tensor& in_splits,
    at::Tensor& out_splits_offsets,
    std::string group_name) {
  /* Perform AllToAllv operation using NVSHMEM, with split information provided on device.
   * Step 1: Rendezvous tensors so all ranks have symmetric (device) pointers.
   * Step 2: Launch exchangeSplitAndOffset kernel to exchange per-rank split counts
   *         and compute source offsets (prefix sum); uses team barrier.
   * Step 3: Launch allToAllV kernel to copy data between peers according to
   *         the exchanged splits/offsets.
   * Arguments:
   *  - `input` is the send buffer
   *  - `out` is the receive buffer
   *  - `in_splits`: 1D[npes] num of elements this rank sends to each peer
   *  - `out_splits_offsets`:2D (2, npes). row0 = output splits, row1 = output offsets
   */
  auto input_hdl = c10d::symmetric_memory::rendezvous(input, group_name);
  auto out_hdl = c10d::symmetric_memory::rendezvous(out, group_name);
  auto in_splits_hdl = c10d::symmetric_memory::rendezvous(in_splits, group_name);
  auto out_splits_offsets_hdl = c10d::symmetric_memory::rendezvous(out_splits_offsets, group_name);
  int world_size = input_hdl->get_world_size();

  void* input_ptr = input.data_ptr();
  void* output_ptr = out.mutable_data_ptr();
  int64_t* in_splits_ptr = (int64_t*)(in_splits.const_data_ptr());
  int64_t* out_splits_offsets_ptr = (int64_t*)(out_splits_offsets.mutable_data_ptr());

  TORCH_CHECK_EQ(input.device(), out.device());
  auto device = input.device();
  c10::cuda::CUDAGuard guard(device);
  auto& team_manager = TeamManager::get(device);
  auto team = team_manager.get_team(group_name, input_hdl->get_rank_to_global_rank());
  auto stream = at::cuda::getCurrentCUDAStream(device.index());

  exchangeSplitAndOffset<<<dim3(1), dim3(THREADS_PER_BLOCK), 0, stream>>>(
      in_splits_ptr, out_splits_offsets_ptr, team);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(hipStreamSynchronize(stream));
  rocshmem::rocshmem_barrier_all();
  // CTA Tuning
  auto input_size = input.numel() * input.element_size();
  int num_blocks = get_a2a_nblocks(
    input_size,
    input_hdl->get_world_size(),
    input_hdl->world_within_direct_access());

  // Stride at dim 0 (assuming input is contiguous, TODO)
  size_t stride_bytes = input.stride(0) * input.element_size();

  allToAllV<<<dim3(num_blocks), dim3(THREADS_PER_BLOCK), 0, stream>>>(
      input_ptr, output_ptr, out_splits_offsets_ptr,
      stride_bytes, team);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(hipStreamSynchronize(stream));
  // `allToAllV` reads source_offsets while fetching remote shards. Since ROCm has
  // no grid-wide sync here, writing output offsets in the same kernel can race
  // with those reads. Write output offsets in a follow-up kernel instead.
  writeOutputOffsets1d<<<dim3(1), dim3(THREADS_PER_BLOCK), 0, stream>>>(
      out_splits_offsets_ptr, world_size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Start of `all_to_all_vdev_2d`

// This is a warp-scope, exclusive prefix sum. When called by a block of
// threads, each warp will perform an independent prefix sum, concurrently.
// Returns the sum of all elements in the warp.
// `NUM_WARPS` is the number of warps participating the concurrent prefix sum.
template <int NUM_WARPS>
__device__ int64_t prefixSum_warp(int64_t *odata, int64_t *idata, int n) {
  CUDA_KERNEL_ASSERT(n <= WARP_SIZE);

  // Specialize WarpScan for type int
  using WarpScan = ROCM_HIPCUB(at_cuda_detail::cub)::WarpScan<int64_t, WARP_SIZE>;
  // Allocate WarpScan shared memory for N warps
  __shared__ typename WarpScan::TempStorage temp_storage[NUM_WARPS];

  int warp_id = threadIdx.x / WARP_SIZE;
  if (warp_id >= NUM_WARPS) {
    return 0;
  }

  // Obtain input item for each thread
  int tid = threadIdx.x % WARP_SIZE;
  int64_t thread_data = (tid < n) ? idata[tid] : 0;

  // Total sum of all elements in the warp
  int64_t warp_aggregate;
  // Compute the warp-wide exclusive prefix sum
  WarpScan(temp_storage[warp_id]).ExclusiveSum(thread_data, thread_data, warp_aggregate);

  // Store only valid lanes to avoid out-of-bounds writes when n < WARP_SIZE.
  if (tid < n) {
    odata[tid] = thread_data;
  }
  return warp_aggregate;
}

// This is for abstracting a thread-group-scope, exclusive prefix sum.
// Since we use warp-scope prefix sum, the thread group size is limited to warp size.
#define A2AV_TILE_SIZE WARP_SIZE


__global__ void writeOutputOffsets_2d(
    int64_t* out_splits_offsets,
    int minor_size,
    int major_size,
    int64_t major_align) {
  int nsplits = minor_size * major_size;
  auto output_splits = out_splits_offsets;
  auto source_offsets = out_splits_offsets + nsplits;
  int tid = threadIdx.x;

  constexpr int NUM_TILES = THREADS_PER_BLOCK / A2AV_TILE_SIZE;
  int tileId = tid / A2AV_TILE_SIZE;
  int laneId = tid % A2AV_TILE_SIZE;
  __shared__ int64_t tile_prefix_sums[NUM_TILES][A2AV_TILE_SIZE];
  int nsplits_per_tile = min(minor_size, nsplits - tileId * minor_size);

  __shared__ int64_t len_per_tile[NUM_TILES];
  if (nsplits_per_tile > 0) {
    int64_t my_tile_len = prefixSum_warp<NUM_TILES>(tile_prefix_sums[tileId], output_splits + tileId * minor_size, nsplits_per_tile);
    if (laneId == A2AV_TILE_SIZE - 1) {
      if (major_align != 0) {
        auto aligned_len = (my_tile_len + major_align - 1) / major_align * major_align;
        len_per_tile[tileId] = max(aligned_len, major_align);
      } else {
        len_per_tile[tileId] = my_tile_len;
      }
    }
  }
  __syncthreads();

  __shared__ int64_t start_offset_per_tile[WARP_SIZE];
  prefixSum_warp<1>(start_offset_per_tile, len_per_tile, NUM_TILES);
  __syncthreads();

  tile_prefix_sums[tileId][laneId] += start_offset_per_tile[tileId];
  __syncthreads();

  if (tid < nsplits) {
    source_offsets[tid] = tile_prefix_sums[tid / minor_size][tid % minor_size];
  }
}

// `exchangeSplitAndOffset_2d` is used to exchange output splits and source
// offsets between peers.

/* Arguments:
 * `in_splits_offsets`: input splits and offsets (optional), of size (2, nsplits), or (1, nsplits) if no offsets are provided.
 * `out_splits_offsets`: output splits and offsets, of size (2, nsplits).
 * `mype`: the rank of the current PE.
 * `npes`: the number of PEs.
 * `ne`: the number of experts.
 * `input_dim0`: the size of dim 0 of the input tensor.
 * `rank_is_row_in` is a boolean flag indicating whether the input has ranks as row or experts as row.
*/

/* Template parameters:
 * `HAS_IN_OFFSETS` is a boolean flag indicating whether `in_splits_offsets` has offsets (2nd row) or not.
*/

template <bool HAS_IN_OFFSETS>
__global__ void exchangeSplitAndOffset_2d(int64_t* in_splits_offsets, int64_t* out_splits_offsets, rocshmem_team_t team, int ne, size_t input_dim0, bool rank_is_row_in) {
  CUDA_KERNEL_ASSERT(team != ROCSHMEM_TEAM_INVALID);
  int mype = rocshmem_team_my_pe(team);
  int npes = rocshmem_team_n_pes(team);
  int nsplits = npes * ne;
  auto input_splits = in_splits_offsets;
  auto output_splits = out_splits_offsets;
  // Borrowing the space below as a temporary exchange pad.
  auto source_offsets = out_splits_offsets + nsplits;
  int tid = threadIdx.x;

  int64_t* input_offsets = nullptr;
  if (HAS_IN_OFFSETS) {
    // input offset are provided, so we can use them directly
    input_offsets = in_splits_offsets + nsplits;
  } else {
    // input offset are not provided, so we need to calculate them.
    // Scan input splits to get the source offsets
    __shared__ int64_t peer_offsets[THREADS_PER_BLOCK];
    auto sum_of_splits = prefixSum(peer_offsets, input_splits, nsplits);
    __syncthreads();;
    CUDA_KERNEL_ASSERT(sum_of_splits <= input_dim0 && "sum of splits is larger than input dim\n");
    // Redirect the input splits to the calculated result
    input_offsets = peer_offsets;
  }

  // Use 1 block to do the exchange
  if (tid < nsplits) {
    int peer, e, dst_offset;
    if (rank_is_row_in) {
      peer = tid / ne;
      e = tid % ne;
      dst_offset = e * npes + mype;
    } else {  // expert is row in input
      peer = tid % npes;
      e = tid / npes;
      dst_offset = mype * ne + e;
    }
    // This does a transpose from rank-major order to expert-major order
    // (or vice versa).
    auto split_val = input_splits[tid];
    CUDA_KERNEL_ASSERT(split_val >= 0 && "split value is negative\n");
    auto peer_global = rocshmem_team_translate_pe(team, peer, ROCSHMEM_TEAM_WORLD);
    rocshmem_int64_p(source_offsets + dst_offset, input_offsets[tid], peer_global);
    rocshmem_int64_p(output_splits + dst_offset, split_val, peer_global);
  }
  rocshmem_barrier_wg();
}


// This kernel is used to do the actual data exchange.
// `in_out_splits` has the same definition as in `exchangeSplitAndOffset`.
// `stride` is the stride at dim 0, unit in byte.
// For meaning of `mype` and `npes`, see the docstring of `all_to_all_vdev_2d`.
// `major_align` is the alignment at dim 0, unit in element. If 0, no alignment is needed.

// `rank_is_row_out` is a boolean flag indicating whether the output has ranks as rows or experts as rows.
// In dispatch case, rank_is_row_out = false, major_size = ne, minor_size = npes.
// In combine case, rank_is_row_out = true, major_size = npes, minor_size = ne.

__global__ void allToAllV_2d(void *send_data, void *recv_data, int64_t* in_splits, int64_t* out_splits_offsets, size_t stride, int minor_size, int major_size, int64_t major_align, bool rank_is_row_out, rocshmem_team_t team) {
  int nsplits = minor_size * major_size;
  auto output_splits = out_splits_offsets;
  auto source_offsets = out_splits_offsets + nsplits;
  int bid = blockIdx.x;
  int tid = threadIdx.x;

  // Split the thread block into tiles
  constexpr int NUM_TILES = THREADS_PER_BLOCK / A2AV_TILE_SIZE;
  int tileId = tid / A2AV_TILE_SIZE;
  int laneId = tid % A2AV_TILE_SIZE;
  // Each tile calculates its own prefix sum
  __shared__ int64_t tile_prefix_sums[NUM_TILES][A2AV_TILE_SIZE];
  // A tile takes care of minor_size worth of splits
  int nsplits_per_tile = min(minor_size, nsplits - tileId * minor_size);
  // TODO: currently it is assumed that the number of PE's is smaller than
  // `A2AV_TILE_SIZE` bc the warp-scope prefix sum can only handle up to
  // WARP_SIZE elements
  CUDA_KERNEL_ASSERT(minor_size <= A2AV_TILE_SIZE && "minor_size is too large\n");
  // Similarly, the number of experts per rank is also assumed to be smaller
  // than `NUM_TILES`
  CUDA_KERNEL_ASSERT(major_size <= NUM_TILES && "major_size is too large\n");

  // Total length of each tile
  __shared__ int64_t len_per_tile[NUM_TILES];
  // When `nsplits` is small, not every tile gets data to sum. They can skip
  // this local prefix sum.
  if (nsplits_per_tile > 0) {
    // Each tile calculates its own prefix sum, return value is the sum of all elements in the tile.
    int64_t my_tile_len = prefixSum_warp<NUM_TILES>(tile_prefix_sums[tileId], output_splits + tileId * minor_size, nsplits_per_tile);
    // Last thread in each tile does the up aligning.
    if (laneId == A2AV_TILE_SIZE - 1) {
      if (major_align != 0) {  // Needs alignment
        auto aligned_len = (my_tile_len + major_align - 1) / major_align * major_align;
        // In case `aligned_len` is 0, we set it to `major_align` to avoid an
        // empty bin, bc cutlass currently does not support it. See
        // https://github.com/pytorch/pytorch/issues/152668.
        len_per_tile[tileId] = max(aligned_len, major_align);
      } else {  // 0 means alignment not needed
        len_per_tile[tileId] = my_tile_len;
      }
    }
  }
  __syncthreads();

  // Starting offset of each tile
  __shared__ int64_t start_offset_per_tile[NUM_TILES];
  // Prefix sum again to get the tiles' start offsets.
  // `NUM_TILES` is typically not greater than 32, because 32 tiles * 32 threads
  // = 1024 threads, and this kernel is launched within 1024 threads. Thus, we
  // can use warp-scope prefix sum.
  static_assert(NUM_TILES <= WARP_SIZE);
  // Only 1 warp is needed
  prefixSum_warp<1>(start_offset_per_tile, len_per_tile, NUM_TILES);
  __syncthreads();

  // Add tile offset to every element in the tile
  tile_prefix_sums[tileId][laneId] += start_offset_per_tile[tileId];
  __syncthreads();

  // Target a different e based on bid
  for (int eid = bid; eid < nsplits; eid += gridDim.x) {
    int row = eid / minor_size;
    int col = eid % minor_size;
    // Amount from `peer` for `e`
    auto peer_size = output_splits[eid] * stride;
    auto source_offset = source_offsets[eid] * stride;
    auto e_offset = tile_prefix_sums[row][col];
    auto write_offset = e_offset * stride;
    auto peer_global = rocshmem_team_translate_pe(team, rank_is_row_out ? row : col, ROCSHMEM_TEAM_WORLD);
    rocshmem_getmem_nbi_wg(
      (char*)recv_data + write_offset,
      (char*)send_data + source_offset,
      peer_size,
      peer_global);  // peer's global index
  }
  rocshmem_quiet();
}

void all_to_all_vdev_2d(
    at::Tensor& input,
    at::Tensor& out,
    at::Tensor& in_splits,
    at::Tensor& out_splits_offsets,
    std::string group_name,
    std::optional<int64_t> major_align) {
  /* Perform a 2D AllToAllv shuffle operation using NVSHMEM, with split information provided on device.
   * Arguments:
   *  - `input` is the input tensor
   *  - `out` is the output tensor
   *  - `in_out_splits` is a 2D tensor of size (3, `world_size` * `ne`). In the
        scenario of Mixture-of-Experts models, `ne` is the number of experts per
        rank. The rows of `in_out_splits` are (in order):
        input splits (IN)
        output splits (OUT) and
        output offsets (OUT).
   *  - `group_name` is the name of the group to use for the collective operation.
   *  - `major_align` is the alignment of the "major dimension" of the output
        sequence. See below for details.

   *  A 2D AllToAllv shuffle is illustrated below:
        (world_size = 2, ne = 2, total number of experts = 4)
        Source: |       Rank 0      |       Rank 1      |
                | c0 | c1 | c2 | c3 | d0 | d1 | d2 | d3 |

        Dest  : |       Rank 0      |       Rank 1      |
                | c0 | d0 | c1 | d1 | c2 | d2 | c3 | d3 |
        where each `c_i` / `d_i` are slices of the `input` tensor, targeting
        expert `i`, with length indicated by input splits (in
        `in_out_splits[0]`).  That is, the 2D AllToAllv shuffle achieves a
        transpose from rank-major order at input to expert-major order at
        output.

   *  If `major_align` is not 1, the output offsets of c1, c2, c3 will be
      up-aligned to this value. For example, if c0 has length 5 and d0 has
      length 7 (making a total of 12), and if the `major_align` is set to 16,
      the output offset of c1 will be 16. Similar for c2 and c3. This value has
      no effect on the offset of the minor dimension, i.e.  d0, d1, d2 and d3.
      Note: since cutlass does not support empty bins, we set the aligned length
      to `major_align` if it is 0. See
      https://github.com/pytorch/pytorch/issues/152668.
  */
  auto input_hdl = c10d::symmetric_memory::rendezvous(input, group_name);
  auto out_hdl = c10d::symmetric_memory::rendezvous(out, group_name);
  auto in_splits_hdl = c10d::symmetric_memory::rendezvous(in_splits, group_name);
  auto out_splits_offsets_hdl = c10d::symmetric_memory::rendezvous(out_splits_offsets, group_name);
  int world_size = input_hdl->get_world_size();
  // TODO: world_size is currently limited by the number of elements in a WarpScan.
  const int tile_size = a2av_tile_size(input.device().index());
  TORCH_CHECK(world_size <= tile_size, "world_size must be smaller than A2AV_TILE_SIZE", tile_size);

  // If `major_align` is not provided, use 1 as the default value.
  int64_t major_align_val = major_align.value_or(1);
  TORCH_CHECK(major_align_val > 0, "major_align must be positive");

  void* input_ptr = input.data_ptr();
  void* output_ptr = out.mutable_data_ptr();
  int64_t* in_splits_ptr = (int64_t*)(in_splits.data_ptr());
  int64_t* out_splits_offsets_ptr = (int64_t*)(out_splits_offsets.mutable_data_ptr());

  // Shape checks
  TORCH_CHECK(in_splits.is_contiguous()
      && out_splits_offsets.is_contiguous()
      && input.is_contiguous()
      && out.is_contiguous(),
      "input, out, in_splits and out_splits_offsets must be contiguous");
  auto in_split_shape = in_splits.sizes();
  auto out_split_shape = out_splits_offsets.sizes();
  TORCH_CHECK(out_split_shape.size() == 2
      && out_split_shape[0] == 2
      && out_split_shape[1] == in_split_shape[0]
      && in_split_shape[0] % world_size == 0,
      "out_splits_offsets must be 2D with 2 rows, "
      "each row must be a multiple of world_size");

  // Consistency checks
  TORCH_CHECK(input.dtype() == out.dtype()
      && input.stride(0) == out.stride(0),
      "input and out must have the same dtype and same stride at dim 0");
  TORCH_CHECK(in_splits.scalar_type() == at::kLong
      && out_splits_offsets.scalar_type() == at::kLong,
      "splits and offsets must be int64");

  // Number of experts per rank
  int ne = in_split_shape[0] / world_size;
  const int num_tiles = THREADS_PER_BLOCK / tile_size;
  TORCH_CHECK(ne <= num_tiles, "Number of experts must be smaller than NUM_TILES", num_tiles);

  // Set device context for getting the stream and launching kernels below
  auto device = input.device();
  TORCH_CHECK(device.type() == at::DeviceType::CUDA &&
      out.device() == device &&
      in_splits.device() == device &&
      out_splits_offsets.device() == device,
      "all tensor arguments must be on the same CUDA device");
  c10::cuda::CUDAGuard guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto& team_manager = TeamManager::get(device);
  auto team = team_manager.get_team(group_name, input_hdl->get_rank_to_global_rank());

  // Exchange output splits and source offsets
  auto input_dim0 = input.size(0);
  bool rank_is_row_in = true;
  exchangeSplitAndOffset_2d<false><<<dim3(1), dim3(THREADS_PER_BLOCK), 0, stream>>>(
      in_splits_ptr, out_splits_offsets_ptr, team,
      ne, input_dim0, rank_is_row_in);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(hipStreamSynchronize(stream));
  rocshmem::rocshmem_barrier_all();
  // CTA Tuning
  // Naive for now, use 1 block per expert.
  // Total number of blocks is limited to 64 (intra-node) or 8 (inter-node).
  int num_blocks = ::min(world_size * ne, world_size > 8 ? 8 : 64);

  // Stride at dim 0
  size_t stride_bytes = input.stride(0) * input.element_size();
  bool rank_is_row_out = !rank_is_row_in;

  allToAllV_2d<<<dim3(num_blocks), dim3(THREADS_PER_BLOCK), 0, stream>>>(
      input_ptr, output_ptr,
      in_splits_ptr, out_splits_offsets_ptr,
      stride_bytes, world_size,
      ne, major_align_val, rank_is_row_out, team);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // allToAllV_2d uses a regular multi-block launch with no grid-wide sync, so
  // in-kernel writeback can race with other blocks still reading source_offsets.
  writeOutputOffsets_2d<<<dim3(1), dim3(THREADS_PER_BLOCK), 0, stream>>>(
      out_splits_offsets_ptr, world_size, ne, major_align_val);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(hipStreamSynchronize(stream));
}

void all_to_all_vdev_2d_offset(
    at::Tensor& input,
    at::Tensor& out,
    at::Tensor& in_splits_offsets,
    at::Tensor& out_splits_offsets,
    std::string group_name) {
  /* Perform a 2D AllToAllv shuffle operation, with input split and offset
   * information provided on device. The input offsets are not required to be
   * exact prefix sum of the input splits, i.e. paddings are allowed between the
   * split chunks. The paddings, however, will not be transferred to peer
   * ranks.

   * In Mixture of Experts models, this operation can be used to combine tokens
   * processed by experts on parallel ranks. This operation can be viewed as an
   * "reverse" operation to the `all_to_all_vdev_2d` operation (which shuffles
   * tokens to experts).

   * Arguments:
   *  - `input` is the input tensor
   *  - `out` is the output tensor
   *  - `in_splits_offsets` is a 2D tensor of size (2, `ne` * `world_size`). In the
        scenario of Mixture-of-Experts models, `ne` is the number of experts per
        rank. The rows of `in_splits_offsets` are (in order):
        input splits (IN) and
        input offsets (IN)
   *  - `out_splits_offsets` is a 2D tensor of size (2, `world_size` * `ne`). The
        rows are (in order):
        output splits (OUT) and
        output offsets (OUT).
   *  - `group_name` is the name of the group to use for the collective operation.
  */
  auto input_hdl = c10d::symmetric_memory::rendezvous(input, group_name);
  auto out_hdl = c10d::symmetric_memory::rendezvous(out, group_name);
  auto out_splits_offsets_hdl = c10d::symmetric_memory::rendezvous(out_splits_offsets, group_name);
  auto in_splits_offsets_hdl = c10d::symmetric_memory::rendezvous(in_splits_offsets, group_name);
  int rank = input_hdl->get_rank();
  int world_size = input_hdl->get_world_size();
  const int tile_size = a2av_tile_size(input.device().index());
  const int num_tiles = THREADS_PER_BLOCK / tile_size;
  TORCH_CHECK(world_size <= num_tiles, "world_size must be smaller than NUM_TILES", num_tiles);

  int64_t major_align_val = 0;

  void* input_ptr = input.data_ptr();
  void* output_ptr = out.mutable_data_ptr();
  int64_t* out_splits_offsets_ptr = (int64_t*)(out_splits_offsets.mutable_data_ptr());
  int64_t* in_splits_offsets_ptr = (int64_t*)(in_splits_offsets.data_ptr());

  // Shape checks
  TORCH_CHECK(out_splits_offsets.is_contiguous()
      && in_splits_offsets.is_contiguous()
      && input.is_contiguous()
      && out.is_contiguous(),
      "input, out, in_splits_offsets and out_splits_offsets must be contiguous");
  auto out_split_shape = out_splits_offsets.sizes();
  auto in_split_shape = in_splits_offsets.sizes();
  TORCH_CHECK(in_split_shape.size() == 2
      && in_split_shape[0] == 2
      && in_split_shape[1] % world_size == 0,
      "in_splits_offsets must be 2D with 2 rows, "
      "each row must be a multiple of world_size");

  // Consistency checks
  TORCH_CHECK(input.dtype() == out.dtype()
      && input.stride(0) == out.stride(0),
      "input and out must have the same dtype and same stride at dim 0");
  TORCH_CHECK(out_splits_offsets.scalar_type() == at::kLong
      && in_splits_offsets.scalar_type() == at::kLong,
      "splits and offsets must be int64");

  // Number of experts per rank
  int ne = in_split_shape[1] / world_size;
  // TODO: number of experts is currently limited by the number of elements in a WarpScan.
  TORCH_CHECK(ne <= tile_size, "Number of experts must be smaller than A2AV_TILE_SIZE", tile_size);

  // Set device context for getting the stream and launching kernels below
  auto device = input.device();
  TORCH_CHECK(device.type() == at::DeviceType::CUDA &&
      out.device() == device &&
      in_splits_offsets.device() == device &&
      out_splits_offsets.device() == device,
      "all tensor arguments must be on the same CUDA device");
  c10::cuda::CUDAGuard guard(device);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto& team_manager = TeamManager::get(device);
  auto team = team_manager.get_team(group_name, input_hdl->get_rank_to_global_rank());

  // Exchange output splits and source offsets
  auto input_dim0 = input.size(0);
  bool rank_is_row_in = false;
  exchangeSplitAndOffset_2d<true><<<dim3(1), dim3(THREADS_PER_BLOCK), 0, stream>>>(
      in_splits_offsets_ptr,
      out_splits_offsets_ptr,
      team,
      ne, input_dim0, rank_is_row_in);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(hipStreamSynchronize(stream));
  rocshmem::rocshmem_barrier_all();
  // CTA Tuning
  // Naive for now, use 1 block per expert.
  // Total number of blocks is limited to 64 (intra-node) or 8 (inter-node).
  int num_blocks = ::min(world_size * ne, world_size > 8 ? 8 : 64);

  // Stride at dim 0
  size_t stride_bytes = input.stride(0) * input.element_size();
  bool rank_is_row_out = !rank_is_row_in;

  allToAllV_2d<<<dim3(num_blocks), dim3(THREADS_PER_BLOCK), 0, stream>>>(
      input_ptr,
      output_ptr,
      in_splits_offsets_ptr,
      out_splits_offsets_ptr,
      stride_bytes,
      ne,
      world_size,
      major_align_val,
      rank_is_row_out,
      team);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  writeOutputOffsets_2d<<<dim3(1), dim3(THREADS_PER_BLOCK), 0, stream>>>(
      out_splits_offsets_ptr, ne, world_size, major_align_val);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(hipStreamSynchronize(stream));
}

void release_nvshmem_team_pool(const std::string& group_name) {
  release_rocshmem_group_pads(group_name);
  TeamManager::release_group_if_initialized(group_name);
}

} // namespace c10d::nvshmem_extension

TORCH_LIBRARY_IMPL(symm_mem, CUDA, m) {
  m.impl("nvshmem_broadcast", c10d::nvshmem_extension::nvshmem_broadcast);
  m.impl("nvshmem_put", c10d::nvshmem_extension::nvshmem_put);
  m.impl("nvshmem_get", c10d::nvshmem_extension::nvshmem_get);
  m.impl("nvshmem_wait_for_signal", c10d::nvshmem_extension::nvshmem_wait_for_signal);
  m.impl("nvshmem_put_with_signal", c10d::nvshmem_extension::nvshmem_put_with_signal);
  m.impl("nvshmem_all_to_all", c10d::nvshmem_extension::nvshmem_all_to_all);
  m.impl("_rocshmem_all_to_all_nd", c10d::nvshmem_extension::rocshmem_all_to_all_nd);
  m.impl("all_to_all_vdev", c10d::nvshmem_extension::all_to_all_vdev);
  m.impl("all_to_all_vdev_2d", c10d::nvshmem_extension::all_to_all_vdev_2d);
  m.impl("all_to_all_vdev_2d_offset", c10d::nvshmem_extension::all_to_all_vdev_2d_offset);
}
