//===- EmbDeadWarpIntrinsicElimination.cpp - Erase dead wrap intrinsics ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Eliminate dead calls to warp-level intrinsics.
//
// Currently, this only removes unused calls to the kit.gpu.warp.ballot
// intrinsic. In the future, though, it should be expanded to eliminate other
// redundant warp-level intrinsics, including those that do not necessarily
// return a value such as a warp-level synchronizations.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Transforms/EmbDeadWarpIntrinsicElimination.h"
#include "kitsune/Core/FuncUtils.h"
#include "kitsune/Core/InstUtils.h"

#define DEBUG_TYPE "emb-dwie"

using namespace llvm;

static bool runOn(Function &f) {
  return eraseInstsIf(f, [](const Instruction &inst) -> bool {
    if (auto *call = dyn_cast<CallInst>(&inst))
      if (getKitIntrKind(*call) == KitIntrKind::GPUWarp)
        return !call->getType()->isVoidTy() && call->getNumUses() == 0;
    return false;
  });
}

bool EmbDeadWarpIntrinsicEliminationPass::run(TTID tt, Function &devF,
                                              Module &hostM,
                                              ModuleAnalysisManager &hostMAM) {
  return runOn(devF);
}
