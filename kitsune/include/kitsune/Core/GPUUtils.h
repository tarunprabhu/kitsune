//===- GPUUtils.h - Utilities for GPU-centric code --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Miscellaneous types and utilities to work with code intended for the GPU.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_GPU_UTILS_H
#define KITSUNE_CORE_GPU_UTILS_H

#include "kitsune/Core/TTID.h"
#include "kitsune/Support/FromInt.h"
#include "kitsune/Support/FromString.h"
#include "kitsune/Support/ToString.h"

#include <cstdint>

namespace llvm {

class TTOptions;

/// When dynamically allocating memory for use on a GPU, we can either allocate
/// the memory directly in GPU's global memory, or in unified virtual memory.
/// This enum may be used in situations where we have to make a choice between
/// allocating the one or the other.
enum class GPUDynMemAllocKind : uint32_t {
  Global = 1,
  UVM,
};

/// Get the warp size of the GPU. \p tto contains the tapir target options that
/// will be used to determine the warp size. \p tt must be a GPU-centric tapir
/// target that is used to determine which of the options in \p tto to examine.
/// If \p tt is a `TTID::Cuda`, the warp size for the NVIDIA GPU whose
/// architecture is given by `TTOptions::getCudaArch()` will be returned. If \p
/// tt is `TTID::Hip`, the warp size for an AMD GPU will be returned.
unsigned getGPUWarpSize(TTID tt, const TTOptions &tto);

} // namespace llvm

#endif // KITSUNE_CORE_GPU_UTILS_H
