//==- DivideAndConquerLoop.h - Divide and conquer loop processor -*- C++ -*-==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Loop outline processor that transforms a tapir loop using a recursive divide
// and conquer strategy.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_TARGETS_DIVIDE_AND_CONQUER_LOOP_H
#define KITSUNE_TARGETS_DIVIDE_AND_CONQUER_LOOP_H

#include "kitsune/Targets/LoopOutlineProcessor.h"

namespace llvm {

/// \ingroup kitsune
/// Loop outline processor that transforms a tapir loop where the iterations are
/// executed using a parallel, recursive, divide-and-conquer strategy.
class DivideAndConquerLoopProcessor : public KitLoopProcessor {
private:
  void implementDACIterSpawnOnHelper(TapirLoopInfo &tapirLoop,
                                     TaskOutlineInfo &toi,
                                     ValueToValueMapTy &vmap);

public:
  DivideAndConquerLoopProcessor(Module &m,
                                const SpawningAnalyses &spawningAnalyses,
                                const TTOptions &ttOpts)
      : KitLoopProcessor(m, spawningAnalyses, ttOpts) {}

  void postProcessOutline(TapirLoopInfo &tapirLoop, TaskOutlineInfo &toi,
                          ValueToValueMapTy &vmap) override final;
};

} // namespace llvm

#endif // KITSUNE_TARGETS_DIVIDE_AND_CONQUER_LOOP_H
