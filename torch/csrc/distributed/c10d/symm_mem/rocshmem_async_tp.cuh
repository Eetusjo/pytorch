#pragma once

#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <c10/util/irange.h>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemory-inl.cuh>

#include <algorithm>
#include <atomic>
#include <memory>
#include <tuple>

namespace c10d::nvshmem_extension {
namespace {

namespace async_tp_symm = c10d::symmetric_memory;

constexpr int kAsyncTPAGWindowWaves = 8;
constexpr int kAsyncTPAGWindowThreads = 64;

struct AsyncTPWorkspaceOwner {
  c10::intrusive_ptr<async_tp_symm::SymmetricMemoryAllocator> allocator;
  void* ptr = nullptr;

  ~AsyncTPWorkspaceOwner() {
    if (ptr != nullptr) {
      allocator->free(ptr);
    }
  }
};

void delete_async_tp_workspace(void* context) {
  delete static_cast<AsyncTPWorkspaceOwner*>(context);
}

std::tuple<at::Tensor, bool> rocshmem_async_tp_allocate_workspace(
    const at::Tensor& like,
    int64_t size,
    const std::string& group_name,
    const at::Tensor* previous,
    bool captured) {
  // The rocSHMEM heap is world-collective. Do not initialize or grow this
  // workspace on a subset of PEs, even if they can directly access one another.
  TORCH_CHECK(group_name == "0" && size > 0);
  const c10::cuda::CUDAGuard guard(like.device());
  auto allocator = async_tp_symm::get_allocator_by_name("NVSHMEM");
  if (previous != nullptr) {
    TORCH_CHECK(
        previous->device() == like.device() && previous->dim() == 1 &&
        previous->scalar_type() == at::kByte && previous->is_contiguous() &&
        previous->storage_offset() == 0 && previous->numel() > 0 &&
        previous->numel() < size && previous->storage().nbytes() == previous->nbytes() &&
        previous->storage().data_ptr().get_deleter() ==
            &delete_async_tp_workspace);
  }
  auto owner = std::make_unique<AsyncTPWorkspaceOwner>();
  owner->allocator = allocator;
  owner->ptr = allocator->alloc(size, like.get_device(), std::nullopt);
  auto* ptr = owner->ptr;
  auto workspace = at::for_blob(ptr, {size})
                       .context(owner.release(), &delete_async_tp_workspace)
                       .options(like.options().dtype(at::kByte))
                       .make_tensor();
  // Reserve the error metadata before publishing this storage to callers.
  // Invalidating it at retirement must not need a new metadata allocation.
  workspace.storage().unsafeGetStorageImpl()->get_extra_meta();
  auto handle = allocator->rendezvous(ptr, group_name);
  const auto peers = handle->get_buffer_ptrs();
  const bool direct = std::all_of(
      peers.begin(), peers.end(), [](const void* peer) { return peer != nullptr; });
  static async_tp_symm::StoreExchange exchange("rocshmem_async_tp");
  auto group = c10d::resolve_process_group(group_name);
  constexpr uint8_t kDirect = 1;
  constexpr uint8_t kCaptured = 2;
  constexpr uint8_t kGrowing = 4;
  const auto status = exchange.all_gather<uint8_t>(
      group->getStore(),
      group->getRank(),
      group->getSize(),
      (direct ? kDirect : 0) | (captured ? kCaptured : 0) |
          (previous != nullptr ? kGrowing : 0));
  // An ordinary allocation caller (including opt-out peers) cannot
  // promise that its old generation is unpinned or free it here.
  const bool retain = std::any_of(status.begin(), status.end(), [](uint8_t v) {
    return (v & (kGrowing | kCaptured)) != kGrowing;
  });
  if (std::any_of(status.begin(), status.end(), [](uint8_t v) {
        return (v & kDirect) == 0;
      })) {
    // The failed new allocation is freed by its owner on every rank;
    // the old allocation and its capture bit must stay intact.
    return {at::empty({0}, workspace.options()), true};
  }
  if (previous != nullptr && !retain) {
    // The Python scheduler drained eager use under its workspace lock.
    // Invalidate shared storage, then run its collective deleter *here*,
    // even if Python still holds aliases to the old Tensor.
    const auto storage = previous->storage();
    storage.unsafeGetStorageImpl()
        ->release_data_and_set_meta_custom_data_ptr_error_msg_(std::nullopt);
    auto old_data = storage.set_data_ptr(at::DataPtr(nullptr, like.device()));
    old_data.clear();
  }
  return {std::move(workspace), retain};
}

at::Tensor rocshmem_async_tp_workspace(
    const at::Tensor& like,
    int64_t size,
    const std::string& group_name) {
  return std::get<0>(rocshmem_async_tp_allocate_workspace(
      like, size, group_name, nullptr, false));
}

std::tuple<at::Tensor, bool> rocshmem_async_tp_workspace_grow(
    const at::Tensor& like,
    int64_t size,
    const std::string& group_name,
    at::Tensor& previous,
    bool captured) {
  return rocshmem_async_tp_allocate_workspace(
      like, size, group_name, &previous, captured);
}

void rocshmem_async_tp_barrier(
    const at::Tensor& workspace,
    const std::string& group_name) {
  const c10::cuda::CUDAGuard guard(workspace.device());
  async_tp_symm::get_allocator_by_name("NVSHMEM")
      ->rendezvous(workspace.storage().data_ptr().get(), group_name)
      ->barrier(/*channel=*/0, /*timeout_ms=*/0);
}

bool rocshmem_async_tp_push_available(const at::Tensor& workspace) {
  [[maybe_unused]] const c10::cuda::CUDAGuard guard(workspace.device());
#if defined(USE_IPC)
#if !defined(USE_GDA) && !defined(USE_RO)
  return true;
#elif defined(ROCSHMEM_VENDOR_MAJOR_VERSION) && \
    (ROCSHMEM_VENDOR_MAJOR_VERSION > 3 ||       \
     (ROCSHMEM_VENDOR_MAJOR_VERSION == 3 && ROCSHMEM_VENDOR_MINOR_VERSION >= 9))
  return rocshmem::rocshmem_query_backend_type() ==
      rocshmem::BackendType::IPC_BACKEND;
#endif
#endif
  return false;
}

// A kernel that calls a rocSHMEM device transfer function needs about 100
// vector registers and slows a GEMM for as long as it is resident beside it,
// and rocSHMEM's put-with-signal blocks until the copy completes. So no
// sender waits for a copy: it issues non-blocking puts and returns. A "done"
// cell queued behind the data on the same SDMA queue lands in the peer's
// symmetric done area, and a second kernel with no rocSHMEM call polls that
// cell through the IPC mapping before publishing the ready flag.
constexpr size_t kAsyncTPDoneCell = 1024;  // the default scalar SDMA threshold
constexpr int kAsyncTPDonePeers = 8;
constexpr int kAsyncTPDoneSlots = 32;
constexpr int kAsyncTPDoneRSSlot = 31;
constexpr int kAsyncTPDoneSrcCells = kAsyncTPDonePeers * 16 + kAsyncTPDonePeers;

struct AsyncTPDone {
  char* local{};
  char* peer[kAsyncTPDonePeers]{};
  uint32_t* src{};
  uint32_t seq{};
};

// World-collective on first use: every rank reaches its first send together.
AsyncTPDone rocshmem_async_tp_done_area(
    c10::DeviceIndex device,
    const std::string& group_name,
    int peers) {
  static const auto area = [&] {
    AsyncTPDone d;
    auto allocator = async_tp_symm::get_allocator_by_name("NVSHMEM");
    const size_t bytes = kAsyncTPDoneSlots * kAsyncTPDonePeers * kAsyncTPDoneCell;
    d.local = static_cast<char*>(allocator->alloc(bytes, device, std::nullopt));
    C10_CUDA_CHECK(hipMemset(d.local, 0, bytes));
    const auto done_handle = allocator->rendezvous(d.local, group_name);
    const auto ptrs = done_handle->get_buffer_ptrs();
    for (int p = 0; p < peers; ++p) {
      d.peer[p] = static_cast<char*>(ptrs[p]);
    }
    void* src = nullptr;
    C10_CUDA_CHECK(hipMalloc(&src, kAsyncTPDoneSrcCells * kAsyncTPDoneCell));
    d.src = static_cast<uint32_t*>(src);
    C10_CUDA_CHECK(hipDeviceSynchronize());
    return d;
  }();
  static std::atomic<uint32_t> next_seq{0};
  auto done = area;
  // The pollers clear each cell to 0 once observed, so 0 never means done.
  do {
    done.seq = next_seq.fetch_add(1, std::memory_order_relaxed) + 1;
  } while (done.seq == 0);
  return done;
}

// The reduce-scatter sender. rocshmem_async_tp_wait_done_kernel then waits
// for every peer's done cell, and the stream barrier publishes completion.
__global__ void rocshmem_async_tp_put_peers_kernel(
    char* dst,
    const char* src,
    size_t bytes,
    size_t src_peer_stride,
    const int* rank_to_pe,
    int rank,
    int world_size,
    AsyncTPDone done) {
  if (threadIdx.x == 0) {
    const int peer = (rank + 1 + blockIdx.x) % world_size;
    rocshmem::rocshmem_putmem_nbi(
        dst, src + peer * src_peer_stride, bytes, rank_to_pe[peer]);
    auto* cell = done.src +
        (kAsyncTPDonePeers * 16 + blockIdx.x) * (kAsyncTPDoneCell / sizeof(uint32_t));
    __hip_atomic_store(cell, done.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    rocshmem::rocshmem_putmem_nbi(
        done.local + (kAsyncTPDoneRSSlot * world_size + rank) * kAsyncTPDoneCell,
        cell,
        kAsyncTPDoneCell,
        rank_to_pe[peer]);
  }
}

__global__ void rocshmem_async_tp_wait_done_kernel(
    int rank,
    int world_size,
    AsyncTPDone done) {
  if (threadIdx.x == 0) {
    const int peer = (rank + 1 + blockIdx.x) % world_size;
    auto* cell = reinterpret_cast<uint32_t*>(
        done.peer[peer] +
        (kAsyncTPDoneRSSlot * world_size + rank) * kAsyncTPDoneCell);
    while (__hip_atomic_load(cell, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) !=
           done.seq) {
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_s_sleep(8);
#endif
    }
    // A graph replays the same seq. Clear the cell so a replay cannot match
    // the value left by the previous one. The stream barrier after this
    // kernel orders the clear before the sender's next write to this cell;
    // in the all-gather, the ready flag and the bank retire do.
    __hip_atomic_store(cell, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

void rocshmem_async_tp_put_peers(
    at::Tensor& inbox,
    const at::Tensor& src,
    const std::string& group_name) {
  const bool per_peer = src.dim() == inbox.dim();
  TORCH_CHECK(
      inbox.device() == src.device() && inbox.dim() >= 2 &&
      inbox.is_contiguous() && src.is_contiguous() && src.numel() > 0 &&
      inbox.scalar_type() == src.scalar_type() &&
      (per_peer ? inbox.sizes().equals(src.sizes())
                : inbox.sizes().slice(1).equals(src.sizes())));
  const c10::cuda::CUDAGuard guard(inbox.device());
  const auto handle = async_tp_symm::get_allocator_by_name("NVSHMEM")->rendezvous(
      inbox.storage().data_ptr().get(), group_name);
  const auto peers = handle->get_world_size();
  TORCH_CHECK(peers > 1 && inbox.size(0) == peers);
  const size_t bytes = inbox.nbytes() / peers;
  const int rank = handle->get_rank();
  const auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(peers <= kAsyncTPDonePeers);
  const auto done =
      rocshmem_async_tp_done_area(inbox.get_device(), group_name, peers);
  rocshmem_async_tp_put_peers_kernel<<<peers - 1, 64, 0, stream>>>(
      static_cast<char*>(inbox.mutable_data_ptr()) + rank * bytes,
      static_cast<const char*>(src.const_data_ptr()),
      bytes,
      per_peer ? bytes : 0,
      handle->get_rank_to_global_rank_dev(),
      rank,
      peers,
      done);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  rocshmem_async_tp_wait_done_kernel<<<peers - 1, 64, 0, stream>>>(
      rank, peers, done);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct AsyncTPAGWindowLayout {
  const char* sources[2]{};
  size_t widths[2]{};
  size_t offsets[2]{};
  size_t rows{};
  size_t start{};
  size_t tile{};
  size_t slot_bytes{};
  int waves{};
  int operands{};
};

// Issues one bank of all-gather waves to one peer per workgroup.
__global__ void rocshmem_async_tp_ag_send_kernel(
    char* inbox,
    AsyncTPAGWindowLayout layout,
    const int* rank_to_pe,
    int rank,
    int peers,
    int first_slot,
    AsyncTPDone done) {
  if (threadIdx.x != 0) {
    return;
  }
  const int peer = (rank + 1 + blockIdx.x) % peers;
  for (int wave = 0; wave < layout.waves; ++wave) {
    const int slot = first_slot + wave;
    const size_t start = layout.start + wave * layout.tile;
    const size_t left = layout.rows - start;
    const size_t count = left < layout.tile ? left : layout.tile;
    for (int operand = 0; operand < layout.operands; ++operand) {
      const size_t width = layout.widths[operand];
      rocshmem::rocshmem_putmem_nbi(
          inbox + slot * layout.slot_bytes + layout.offsets[operand] +
              rank * count * width,
          layout.sources[operand] + start * width,
          count * width,
          rank_to_pe[peer]);
    }
    auto* cell = done.src +
        (blockIdx.x * 16 + wave) * (kAsyncTPDoneCell / sizeof(uint32_t));
    __hip_atomic_store(cell, done.seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    rocshmem::rocshmem_putmem_nbi(
        done.local + (slot * peers + rank) * kAsyncTPDoneCell,
        cell,
        kAsyncTPDoneCell,
        rank_to_pe[peer]);
  }
}

// Channel zero is reserved for retirement; channels 1..8 are per-slot ready
// flags, which the receiver clears before the slot's bank is retired.
__global__ void rocshmem_async_tp_ag_publish_kernel(
    uint32_t** pads,
    int rank,
    int peers,
    int first_slot,
    int waves,
    AsyncTPDone done) {
  if (threadIdx.x != 0) {
    return;
  }
  const int peer = (rank + 1 + blockIdx.x) % peers;
  for (int wave = 0; wave < waves; ++wave) {
    const int slot = first_slot + wave;
    auto* cell = reinterpret_cast<uint32_t*>(
        done.peer[peer] + (slot * peers + rank) * kAsyncTPDoneCell);
    while (__hip_atomic_load(cell, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) !=
           done.seq) {
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_s_sleep(8);
#endif
    }
    // See rocshmem_async_tp_wait_done_kernel.
    __hip_atomic_store(cell, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    async_tp_symm::cas<std::memory_order_release>(
        pads[peer] + (slot + 1) * peers + rank, 0, 1);
  }
}

__global__ void rocshmem_async_tp_ag_retire_bank_kernel(
    uint32_t** pads,
    int rank,
    int peers,
    int channel) {
  const int peer = threadIdx.x;
  if (peer < peers && peer != rank) {
    async_tp_symm::put_signal<std::memory_order_release>(
        pads[peer] + channel * peers + rank);
    async_tp_symm::wait_signal<std::memory_order_acquire>(
        pads[rank] + channel * peers + peer);
  }
}

__global__ void rocshmem_async_tp_ag_wait_wave_kernel(
    uint32_t** pads,
    int rank,
    int peers,
    int wave) {
  const int sender = threadIdx.x;
  if (sender < peers && sender != rank) {
    async_tp_symm::wait_signal<std::memory_order_acquire>(
        pads[rank] + (wave + 1) * peers + sender);
  }
}

void rocshmem_async_tp_ag_send_bank(
    at::Tensor& workspace,
    at::TensorList sources,
    const std::string& group_name,
    int64_t start,
    int64_t tile,
    int64_t waves,
    int64_t first_slot) {
  TORCH_CHECK(
      !sources.empty() && sources.size() <= 2 && workspace.dim() == 1 &&
      workspace.scalar_type() == at::kByte && workspace.is_contiguous() &&
      workspace.storage_offset() == 0 && start >= 0 && tile > 0 && waves > 0 &&
      first_slot >= 0 && first_slot <= kAsyncTPAGWindowWaves - waves);
  const c10::cuda::CUDAGuard guard(workspace.device());
  const auto handle = async_tp_symm::get_allocator_by_name("NVSHMEM")->rendezvous(
      workspace.storage().data_ptr().get(), group_name);
  const int peers = handle->get_world_size();
  TORCH_CHECK(peers > 1 && peers <= kAsyncTPDonePeers);
  async_tp_symm::check_channel(
      kAsyncTPAGWindowWaves + 2, peers, async_tp_symm::get_signal_pad_size());
  const size_t slot_capacity = workspace.nbytes() / (first_slot + waves);
  AsyncTPAGWindowLayout layout;
  TORCH_CHECK(sources[0].dim() > 0);
  layout.rows = sources[0].size(0);
  TORCH_CHECK(
      start < layout.rows && tile <= layout.rows &&
      waves <= (layout.rows - start + tile - 1) / tile);
  layout.start = start;
  layout.tile = tile;
  layout.waves = waves;
  layout.operands = sources.size();
  for (const auto i : c10::irange(sources.size())) {
    const auto& src = sources[i];
    TORCH_CHECK(
        src.device() == workspace.device() && src.is_contiguous() &&
        src.dim() > 0 && src.size(0) == layout.rows && src.numel() > 0);
    layout.sources[i] = static_cast<const char*>(src.const_data_ptr());
    layout.widths[i] = src.nbytes() / layout.rows;
    layout.offsets[i] = layout.slot_bytes;
    TORCH_CHECK(layout.widths[i] <= slot_capacity / peers / tile);
    const auto region_bytes = (peers * tile * layout.widths[i] + 15) / 16 * 16;
    TORCH_CHECK(region_bytes <= slot_capacity - layout.slot_bytes);
    layout.slot_bytes += region_bytes;
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int rank = handle->get_rank();
  const auto done =
      rocshmem_async_tp_done_area(workspace.get_device(), group_name, peers);
  rocshmem_async_tp_ag_send_kernel<<<
      peers - 1, kAsyncTPAGWindowThreads, 0, stream>>>(
      static_cast<char*>(workspace.mutable_data_ptr()),
      layout,
      handle->get_rank_to_global_rank_dev(),
      rank,
      peers,
      static_cast<int>(first_slot),
      done);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  rocshmem_async_tp_ag_publish_kernel<<<
      peers - 1, kAsyncTPAGWindowThreads, 0, stream>>>(
      reinterpret_cast<uint32_t**>(handle->get_signal_pad_ptrs_dev()),
      rank,
      peers,
      static_cast<int>(first_slot),
      static_cast<int>(waves),
      done);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rocshmem_async_tp_ag_retire_bank(
    const at::Tensor& workspace,
    const std::string& group_name,
    int64_t bank) {
  TORCH_CHECK(bank == 0 || bank == 1);
  const c10::cuda::CUDAGuard guard(workspace.device());
  const auto handle = async_tp_symm::get_allocator_by_name("NVSHMEM")->rendezvous(
      workspace.storage().data_ptr().get(), group_name);
  const int peers = handle->get_world_size();
  TORCH_CHECK(peers > 1 && peers <= kAsyncTPAGWindowThreads);
  // Channel 0 drains an invocation; 1..8 are per-slot ready flags.
  const int channel = kAsyncTPAGWindowWaves + 1 + bank;
  async_tp_symm::check_channel(channel, peers, async_tp_symm::get_signal_pad_size());
  const auto stream = at::cuda::getCurrentCUDAStream();
  rocshmem_async_tp_ag_retire_bank_kernel<<<1, kAsyncTPAGWindowThreads, 0, stream>>>(
      reinterpret_cast<uint32_t**>(handle->get_signal_pad_ptrs_dev()),
      handle->get_rank(),
      peers,
      channel);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rocshmem_async_tp_ag_wait_wave(
    const at::Tensor& workspace,
    const std::string& group_name,
    int64_t wave) {
  TORCH_CHECK(wave >= 0 && wave < kAsyncTPAGWindowWaves);
  const c10::cuda::CUDAGuard guard(workspace.device());
  const auto handle = async_tp_symm::get_allocator_by_name("NVSHMEM")->rendezvous(
      workspace.storage().data_ptr().get(), group_name);
  const int peers = handle->get_world_size();
  TORCH_CHECK(peers > 1 && peers <= kAsyncTPAGWindowThreads);
  async_tp_symm::check_channel(wave + 1, peers, async_tp_symm::get_signal_pad_size());
  const auto stream = at::cuda::getCurrentCUDAStream();
  // One bounded waiter CTA leaves execution capacity for the sender CTAs.
  rocshmem_async_tp_ag_wait_wave_kernel<<<1, kAsyncTPAGWindowThreads, 0, stream>>>(
      reinterpret_cast<uint32_t**>(handle->get_signal_pad_ptrs_dev()),
      handle->get_rank(),
      peers,
      wave);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace
} // namespace c10d::nvshmem_extension
