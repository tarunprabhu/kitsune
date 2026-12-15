//===- EmbLowerIntrinsics.cpp - Lower Kitsune-specific intrinsics ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower Kitsune-specific intrinsics in an embedded module. Although most
// Kitsune-specific intrinsics are lowered by the backend, lowering of the
// GPU-specific intrinsics is run as part of Kitsune's lowering pipeline in the
// middle-end.
//
// In some cases, the intrinsics lower to LLVM-IR that can be optimized. In such
// cases, we don't strictly need to lower the intrinsics before codegen, but it
// would be sub-optimal to not do so. In other cases, the intrinsics *must* be
// lowered early. For example, when compiling for AMD GPU's, the standard set of
// optimization passes run on the embedded bitcode module includes the
// AMDGPUAttributor pass, which adds target-specific function attributes. This
// includes attributes such as `amdgpu-no-workgroup-id-y` that indicates that
// the function does not query workGroupId.y. There are corresponding attributes
// for `workitem`, `workGroupSize` etc. The attributor pass looks for the
// correct target-specific intrinsic calls to determine whether these parameters
// are queried. If these attributes are added, but the function does query these
// parameters, an invalid value will be returned at runtime.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Transforms/EmbLowerIntrinsics.h"
#include "LowerIntrinsics.h"

#define DEBUG_TYPE "emb-lower-intrinsics"

using namespace llvm;

static constexpr KitIntrKinds defaultKindsToLower =
    KitIntrKind::GPUAlloca | KitIntrKind::GPUReduce | KitIntrKind::GPUIndex |
    KitIntrKind::GPUWarp;

EmbLowerIntrinsicsPass::EmbLowerIntrinsicsPass(const TTOptions &tto)
    : EmbLowerIntrinsicsPass(tto, defaultKindsToLower) {}

EmbLowerIntrinsicsPass::EmbLowerIntrinsicsPass(const TTOptions &tto,
                                               KitIntrKind kind)
    : EmbLowerIntrinsicsPass(tto, KitIntrKinds(kind)) {}

EmbLowerIntrinsicsPass::EmbLowerIntrinsicsPass(const TTOptions &tto,
                                               KitIntrKinds kindsToLower)
    : tto(tto), kindsToLower(kindsToLower) {}

bool EmbLowerIntrinsicsPass::run(TTID tt, Module &devM, Module &hostM,
                                 ModuleAnalysisManager &hostAM) {
  bool changed = false;

  // Lowering the reduce intrinsics may result in calls to warp-level intrinsics
  // being inserted. If the reduction strategy involves performing warp
  // shuffles, the result of the `kit.gpu.warp.ballot` intrinsic is required.
  // If calls to this intrinsic have already been lowered, finding this result
  // is much more difficult. So we do this in phases. We first lower just the
  // reduce intrinsics so we can be certain that calls to the ballot intrinsic,
  // can be found easily.
  if (hasKind(kindsToLower, KitIntrKind::GPUReduce))
    changed |=
        detail::LowerIntrinsicsImpl(tto, KitIntrKind::GPUReduce).runOn(devM);

  // At this point, it is safe to reduce everything. It is possible that
  // lowering some warp intrinsics may again introduce reduce intrinsics -
  // though these should be with the naive strategy, so they will not require
  // the results of ballot intrinsics or other warp-level intrinsics.
  changed |= detail::LowerIntrinsicsImpl(tto, kindsToLower).runOn(devM);

  return changed;
}
