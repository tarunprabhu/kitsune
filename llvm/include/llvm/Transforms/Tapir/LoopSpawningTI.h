//===- LoopSpawningTI.h - Spawn loop iterations efficiently -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass modifies Tapir loops to spawn their iterations efficiently.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_TAPIR_LOOPSPAWNING_H
#define LLVM_TRANSFORMS_TAPIR_LOOPSPAWNING_H

#include "llvm/IR/PassManager.h"
#include "llvm/Passes/OptimizationLevel.h"

namespace llvm {

class TTOptions;

/// The LoopSpawning Pass.
struct TapirLoopSpawningPass : public PassInfoMixin<TapirLoopSpawningPass> {
protected:
  const TTOptions &TTOpts;

public:
  TapirLoopSpawningPass(const TTOptions &TTOpts) : TTOpts(TTOpts) {}

  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
};

} // end namespace llvm

#endif // LLVM_TRANSFORMS_TAPIR_LOOPSPAWNING_H
