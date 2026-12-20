//==- HostDevicePrefetch.h - Generate host/device prefetch calls -*- C++ -*-==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Generate prefetch calls to initiate movement of data between host and device.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_TRANSFORMS_HOST_DEVICE_PREFETCH_H
#define KITSUNE_TRANSFORMS_HOST_DEVICE_PREFETCH_H

#include "kitsune/Passes/Pass.h"

namespace llvm {

class TTOptions;

/// \ingroup kitsune
/// This pass generates calls to initiate movement of data between host and
/// device.
class HostDevicePrefetchPass : public KitPass<HostDevicePrefetchPass> {
protected:
  const TTOptions &tto;

public:
  HostDevicePrefetchPass(const TTOptions &tto) : tto(tto) {}

  PreservedAnalyses run(Function &f, FunctionAnalysisManager &am);
};

} // namespace llvm

#endif // KITSUNE_TRANSFORMS_HOST_DEVICE_PREFETCH_H
