//===- LoopOutlineProcessor.h - Base loop outline processor ----*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Base class for all Kitsune's loop outline processors.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_TARGETS_LOOP_OUTLINE_PROCESSOR_H
#define KITSUNE_TARGETS_LOOP_OUTLINE_PROCESSOR_H

#include "llvm/Transforms/Tapir/LoweringUtils.h"

namespace llvm {

/// \ingroup kitsune
/// Base class for Kitsune's loop outline processors.
class KitLoopProcessor : public LoopOutlineProcessor {
protected:
  KitLoopProcessor(Module &srcM, Module &destM,
                   const SpawningAnalyses &spawningAnalyses,
                   const TTOptions &tto)
      : LoopOutlineProcessor(srcM, destM, spawningAnalyses, tto) {}

  KitLoopProcessor(Module &m, const SpawningAnalyses &spawningAnalyses,
                   const TTOptions &tto)
      : KitLoopProcessor(m, m, spawningAnalyses, tto) {}

public:
  virtual ~KitLoopProcessor() = default;

  /// Setup the loop-control arguments \p LCArgs and loop-control inputs
  /// \p LCInputs for the Tapir loop \p TL.
  virtual void
  setupLoopControlArgs(TapirLoopInfo *tapirLoop,
                       SmallVectorImpl<Value *> &lcArgs,
                       SmallVectorImpl<Value *> &lcInputs) override;

  /// Prepares the set \p helperArgs of function arguments for the outlined
  /// helper function for a tapir loop. Also prepares the list \p helperInputs
  /// of input values passed to a call to the helper. \p HelperArgs and
  /// \p helperInputs are derived from the loop-control arguments \p lcCtlArgs
  /// and loop-control inputs \p loopCtlInputs for the tapir loop, as well the
  /// set \p tapirLoopInputsFixed of arguments to the task underlying the tapir
  /// loop.
  virtual void setupLoopOutlineArgs(
      Function &f, ValueSet &helperArgs, SmallVectorImpl<Value *> &helperInputs,
      ValueSet &inputSet, const SmallVectorImpl<Value *> &loopCtlArgs,
      const SmallVectorImpl<Value *> &loopCtlInputs,
      const ValueSet &tapirLoopInputsFixed) override;

  /// Returns an integer identifying the index of the helper-function argument
  /// in Args that specifies the starting iteration number.  This return value
  /// must complement the behavior of setupLoopOutlineArgs().
  virtual unsigned getIVArgIndex(const Function &F,
                                 const ValueSet &Args) const override;

  /// Processes an outlined Function Helper for a Tapir loop, just after the
  /// function has been outlined.
  virtual void postProcessOutline(TapirLoopInfo &tapirLoop,
                                  TaskOutlineInfo &toi,
                                  ValueToValueMapTy &vmap) override;
};

} // namespace llvm

#endif // KITSUNE_TARGETS_LOOP_OUTLINE_PROCESSOR_H
