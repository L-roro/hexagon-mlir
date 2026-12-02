//===- RuntimeDMA.cc - DMA APIs for users ---------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// The Hexagon User DMA hardware allows users to have low level controls over
// cache behaviour during DMA transfers. It is possible to avoid cache actions
// for enforcing coherency by programming the "bypassCache" bits. It is
// possible for the Hexagon hardware to check if a memory location is modified
// by other hardware units (eg. DMA) and if so, to mark cache line for that
// location, if present in the cache, as invalid (stale). This "snooping" could
// cost power and time. If the programmer is sure that the write location is
// absent in cache (eg. that location is mapped to VTCM), this 'snoop and
// invalidate' action is redundant. We can prevent this redundant effort using
// the "bypassCache" flag (we can specify bypass cache options - details in the
// API description). This optimization should be used carefully, or data
// coherence could be hit.
//
//===----------------------------------------------------------------------===//

#include "RuntimeDMA.h"
#include "HexagonCommon.h"
#include "UserDMA.h"
#include "qurt.h"
#include <atomic>

namespace hexagon {
namespace userdma {

// Fork divergence note
// Avoid relying on global static C++ constructor execution when this code is
// linked into generated kernel shared objects.
// Each thread gets its own UserDMA: a shared one is not thread-safe (its
// descriptor chain and ring buffer are updated without locking), and the
// runtime executes dispatches concurrently on several threads. DMA tokens are
// therefore only valid on the thread that issued them.
//
// The instances are kept in a list owned by this module
// An instance stays until the module is unloaded; a later thread with the
// same id reuses it.
namespace {
struct ThreadDMA {
  explicit ThreadDMA(qurt_thread_t tid) : tid(tid) {}
  const qurt_thread_t tid;
  ThreadDMA *next = nullptr;
  UserDMA dma{MAX_NUM_DMA_DESCRIPTORS};
};

// Constant-initialized; only ever prepended to while the module is loaded.
std::atomic<ThreadDMA *> threadDMAs{nullptr};

// Module unload: no thread may use DMA through this module any more.
__attribute__((destructor)) void releaseDMAs() {
  ThreadDMA *t = threadDMAs.exchange(nullptr, std::memory_order_acquire);
  while (t) {
    ThreadDMA *next = t->next;
    delete t;
    t = next;
  }
}
} // namespace

static UserDMA *getDMA() {
  qurt_thread_t self = qurt_thread_get_id();
  ThreadDMA *head = threadDMAs.load(std::memory_order_acquire);
  //  no need for atomic traversal: list is only ever pre-pended
  for (ThreadDMA *t = head; t; t = t->next)
    if (t->tid == self)
      return &t->dma;
  // Only this thread adds an entry for `self`, so it cannot have appeared
  // since the lookup.
  ThreadDMA *t = new ThreadDMA(self);
  t->next = head;
  while (!threadDMAs.compare_exchange_weak(
      t->next, t, std::memory_order_release, std::memory_order_acquire))
    ;// on failure, t->next is reloaded with the current head
  return &t->dma;
}

/*!
 * Initiate DMA to copy memory from source to destination address
 * src: Source address
 * srcAS: Source address space
 * dst: Destination address
 * dstAS: Destination address space
 * length: Length in bytes to copy
 * bypassCacheSrc: if set to true, HW cache will be bypassed when reading from
 * memory bypassCacheDst: if set to true, HW cache will be bypassed when writing
 * to memory returns a token that could be used for waiting on this DMA
 */
extern "C" uint32_t
hexagon_runtime_dma_start(void *src, AddrSpace srcAS, void *dst,
                          AddrSpace dstAS, uint32_t length, bool bypassCacheSrc,
                          bool bypassCacheDst, DMAStatus *status) {
  return getDMA()->copy(src, srcAS, dst, dstAS, length, bypassCacheSrc,
                        bypassCacheDst, status);
}

/*!
 * Initiate DMA to copy 2D memory from source to destination address
 * The assumption here is that src and dst are contiguous (stride 1 in innermost
 * dim).
 * src: Source address
 * srcAS: Source address space
 * dst: Destination address
 * dstAS: Destination address space
 * width: width of 2D region to copy
 * height: height of 2D region to copy (num bytes = width * height)
 * srcStride: stride for source
 * dstStride: stride for destination
 * bypassCacheSrc: if set to true, HW cache will be bypassed when reading from
 memory
 * bypassCacheDst: if set to true, HW cache will be bypassed when writing to
 memory
 * isOrdered: if set to true, this DMA will be initiated after all previous
 *   DMA transfers initiated earlier complete
 * cacheAllocationPolicy:
    b00: No Read/Write allocation
    b01: Write allocation
    b10: Read allocation
    b11: Read/Write allocation
 * status: address of location to which status of DMA initiation will be written
 * returns a token that could be used for waiting on this DMA
 */
extern "C" uint32_t hexagon_runtime_dma2d_start(
    void *src, AddrSpace srcAS, void *dst, AddrSpace dstAS, uint32_t width,
    uint32_t height, uint32_t srcStride, uint32_t dstStride,
    bool bypassCacheSrc, bool bypassCacheDst, bool isOrdered,
    uint32_t cacheAllocationPolicy, DMAStatus *status) {
  return getDMA()->copy2D(src, srcAS, dst, dstAS, width, height, srcStride,
                          dstStride, bypassCacheSrc, bypassCacheDst, isOrdered,
                          cacheAllocationPolicy, status);
}

/*!
 * Wait till the DMA transfer corresponding to the input token is
 * complete
 * token: token corresponding to the DMA transfer to wait
 */
extern "C" void hexagon_runtime_dma_wait(uint32_t token) {
  getDMA()->wait(token);
}

} // namespace userdma
} // namespace hexagon
