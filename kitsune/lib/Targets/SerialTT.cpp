//===- SerialTT.cpp - Tapir target that serializes tapir loops ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tapir target that serializes tapir loops.
//
// Since the serial tapir target explicitly disables loop outlining, the tapir
// loops are simply ignored by the loop spawning pass that drives the tapir
// targets. That leaves us with only two reasonable options: the
// preProcessFunction and postProcessFunction callbacks.
//
// If the tapir loops were in preProcessFunction, the loop spawning pass would
// have to be modified to drop the serialized loops from its internal data
// structures. It's not bad, but given that we are being forced to compromise
// anyway, it is, arguably, a bit too much.
//
// Since the tapir loops will have been ignored by kit-loop-spawning, they will
// still be around when postProcessFunction is called. However, serializing them
// here has other drawbacks. For one, to do so, we need the results of
// TaskAnalysis. Unlike with preProcessFunction, this analysis is *NOT* passed
// to postProcessFunction (this is not unreasonable since this analysis may have
// been invalidated during lowering). This requires us to recompute TaskInfo in
// postProcessFunction before serializing the tapir loops.
//
// Since serializing the loops in postProcessFunction can be done without
// breaking kit-loop-spawning, this is what we have done.
//
// Unlike earlier implementations of this tapir target that nearly always caused
// conflicts with loop spawning when something about the serialization process
// was changed, this may actually be more stable. The major question that
// remains unanswered is what happens when multi-target execution is enabled.
// This decision may well have to be revisited in that case.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Targets/SerialTT.h"
#include "kitsune/Core/LoopAttrs.h"
#include "kitsune/Core/LoopUtils.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"

using namespace llvm;

#define DEBUG_TYPE "serialtt"

SerialTT::SerialTT(Module &m, const TTOptions &tto) : TapirTarget(m, tto) {}

bool SerialTT::shouldDoOutlining(const Function &f) const { return false; }

Value *SerialTT::lowerGrainsizeCall(CallInst *call) {
  // This callback is not called by the kit-loop-spawning pass - it is only
  // called by tapir-to-target. Since this pass serializes all tapir loops,
  // there should be nothing for tapir-to-target to find, so this should never
  // be called.
  //
  // Fail catastrophically if it is called since it likely means that something
  // significant has changed elsewhere in the pipeline.
  llvm_unreachable(
      "Did not expect SerialTT::lowerGrainsizeCall() to be called");
}

void SerialTT::lowerSync(SyncInst &si) {
  // This callback is not called by the kit-loop-spawning pass - it is only
  // called by tapir-to-target. Since this pass serializes all tapir loops,
  // there should be nothing for tapir-to-target to find, so this should never
  // be called.
  //
  // Fail catastrophically if it is called since it likely means that something
  // significant has changed elsewhere in the pipeline.
  llvm_unreachable("Did not expect SerialTT::lowerSync() to be called");
}

void SerialTT::postProcessFunction(Function &f, bool processingTapirLoops) {
  // With the current implementation, loops with the serial tapir target are
  // serialized in the kit-prepare pass very early in the pipeline. There is a
  // long comment in the implementation of that pass that describes why we do
  // that (in particular, why we ought to be doing something different instead).
  //
  // So, this code will do nothing in the normal case, but we keep it around
  // because it is how it should be implemented. Plus, it is useful for testing.

  // FIXME: It would be good to pass these analyses into this callback - or use
  // some other mechanism to retrieve these analyses from the loop spawning
  // pass that drives the tapir targets - rather than computing them here.
  DominatorTree dt(f);
  LoopInfo li(dt);

  for (Loop *loop : getTopLevelTapirLoops(li))
    if (*getTargetAttr(*loop) == TTID::Serial)
      serializeTapirLoop(*loop);
}
