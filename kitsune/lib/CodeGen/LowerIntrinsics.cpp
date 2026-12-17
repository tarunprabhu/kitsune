//===- LowerIntrinsics.cpp - Lower Kitsune-specific intrinsics ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower kitsune-specific intrinsics.
//
// These are nearly always lowered to a corresponding Kitsune's runtime
// function, but this need not always be the case. This only lowers calls to
// intrinsics in the host module.
//
//===----------------------------------------------------------------------===//

#include "kitsune/CodeGen/LowerIntrinsics.h"
#include "kitsune/Transforms/LowerIntrinsics.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/Pass.h"

#define DEBUG_TYPE "kit-lower-intrinsics"

using namespace llvm;

namespace {

// Pass, for the legacy pass manager, that lowers kitsune-specific intrinsics.
class LowerIntrinsicsLegacyPass : public FunctionPass {
private:
  const TTOptions &tto;

public:
  LowerIntrinsicsLegacyPass(const TTOptions &tto) : FunctionPass(ID), tto(tto) {
    initializeLowerIntrinsicsLegacyPassPass(*PassRegistry::getPassRegistry());
  }

  StringRef getPassName() const override { return "Lower Kitsune intrinsics"; }

  void getAnalysisUsage(AnalysisUsage &au) const override {}

  bool runOnFunction(Function &f) override {
    return LowerIntrinsics(tto, KitIntrKinds::Other).runOn(f);
  }

public:
  static char ID;
};

} // namespace

char LowerIntrinsicsLegacyPass::ID = 0;

INITIALIZE_PASS_BEGIN(LowerIntrinsicsLegacyPass, DEBUG_TYPE,
                      "Lower Kitsune intrinsics", false, false)
INITIALIZE_PASS_END(LowerIntrinsicsLegacyPass, DEBUG_TYPE,
                    "Lower Kitsune intrinsics", false, false)

FunctionPass *llvm::createLowerIntrinsicsLegacyPass(const TTOptions &tto) {
  return new LowerIntrinsicsLegacyPass(tto);
}

PreservedAnalyses LowerIntrinsicsPass::run(Function &f,
                                           FunctionAnalysisManager &am) {
  if (LowerIntrinsics(tto, KitIntrKinds::Other).runOn(f))
    return PreservedAnalyses::none();
  return PreservedAnalyses::all();
}
