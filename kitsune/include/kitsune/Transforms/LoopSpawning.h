//===- LoopSpawning.h - Lower tapir loops ----------------------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower tapir loops.
//
// This is almost entirely based on Tapir's original loop-spawning pass in
// LoopSpawningTI.cpp, but with Kitsune-specific changes.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_TRANSFORMS_LOOP_SPAWNING_H
#define KITSUNE_TRANSFORMS_LOOP_SPAWNING_H

#include "kitsune/Passes/Pass.h"

namespace llvm {

class TTOptions;

/// \ingroup kitsune
/// Loop spawning pass. This will extract the loops into a separate function or
/// module, remove the tapir instructions from the loops, and add appropriate
/// calls to Kitsune's runtime to execute the loops
class LoopSpawningPass : public KitPass<LoopSpawningPass> {
private:
  const TTOptions &ttOpts;

public:
  LoopSpawningPass(const TTOptions &ttOpts) : ttOpts(ttOpts) {}

  PreservedAnalyses run(Module &m, ModuleAnalysisManager &am);
};

} // namespace llvm

#endif // KITSUNE_TRANSFORMS_LOOP_SPAWNING_H
