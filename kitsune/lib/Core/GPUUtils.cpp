//===- GPUUtils.cpp - Utilities for GPU-centric code ----------------------===//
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

#include "kitsune/Core/GPUUtils.h"
#include "kitsune/Core/TTOptions.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"
#include "llvm/TargetParser/TargetParser.h"

using namespace llvm;

template <> std::optional<GPUDynMemAllocKind> llvm::fromInt(int64_t v) {
  switch (v) {
  case 1: return GPUDynMemAllocKind::Global;
  case 2: return GPUDynMemAllocKind::UVM;
  default: return std::nullopt;
  }
}

template <> std::optional<GPUDynMemAllocKind> llvm::fromString(StringRef s) {
  return StringSwitch<std::optional<GPUDynMemAllocKind>>(s)
      .Case("global", GPUDynMemAllocKind::Global)
      .Case("uvm", GPUDynMemAllocKind::UVM)
      .Default(std::nullopt);
}

template <> std::string llvm::toString(const GPUDynMemAllocKind &memAllocKind) {
  switch (memAllocKind) {
  case GPUDynMemAllocKind::Global: return "global";
  case GPUDynMemAllocKind::UVM: return "uvm";
  }
  llvm_unreachable("toString: GPUDynMemAllocKind not handled!");
}

static unsigned getHipWavefrontSize(const TTOptions &tto) {
  // Dealing with the warp size on AMDGPU is tricky. Some devices only support a
  // warp size of 32, others only support 64, while a few support both. To
  // determine which to use, we first check the hip target features.
  //
  //   - If either "+wavefrontsize32", or "+wavefrontsize64" are present in
  //     target features for the architecture, set the wavefront depending on
  //     which of the two is present.
  //
  //   - Otherwise, check the device architecture set in the hip tapir target
  //     options and use the default wavefront size for that architecture.
  //
  // At this point, if we have been unable to determine a wavefrontsize for
  // whatever reason, raise an error. We do not revert to a default because
  // there is no guarantee that the chosen default will work across devices.
  StringRef arch = tto.getHipArch();
  StringRef features = tto.getHipTargetFeatures();
  bool hasFeature32 = features.contains("+wavefrontsize32");
  bool hasFeature64 = features.contains("+wavefrontsize64");
  if (hasFeature32 && !hasFeature64) {
    return 32;
  } else if (hasFeature64 && !hasFeature32) {
    return 64;
  } else if (AMDGPU::GPUKind kind = AMDGPU::parseArchAMDGCN(arch)) {
    const unsigned archAttrs = AMDGPU::getArchAttrAMDGCN(kind);
    const bool hasWave32 = (archAttrs & AMDGPU::FEATURE_WAVE32);
    return hasWave32 ? 32 : 64;
  }
  llvm_unreachable("Could not determine wavefront size");
}

static unsigned getCudaWarpSize(const TTOptions &tto) {
  // The warp size on all NVIDIA GPU's is always 32.
  return 32;
}

unsigned llvm::getGPUWarpSize(TTID tt, const TTOptions &tto) {
  switch (tt) {
  case TTID::Cuda: return getCudaWarpSize(tto);
  case TTID::Hip: return getHipWavefrontSize(tto);
  default: break;
  }
  llvm_unreachable("getWarpSize: TTID is not GPU-centric");
}
