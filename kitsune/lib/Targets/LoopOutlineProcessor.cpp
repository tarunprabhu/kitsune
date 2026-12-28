//===- LoopOutlineProcessor.cpp - Base loop outline processor -------------===//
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

#include "kitsune/Targets/LoopOutlineProcessor.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Transforms/Tapir/TapirLoopInfo.h"

#define DEBUG_TYPE "kit-loop-spawning"

using namespace llvm;

static bool isSRetInput(const Value *v, const Function &f) {
  if (!isa<Argument>(v))
    return false;

  if (f.hasParamAttribute(0, Attribute::StructRet) && v == f.getArg(0))
    return true;

  if (f.hasParamAttribute(1, Attribute::StructRet) && v == f.getArg(1))
    return true;

  return false;
}

// Get the grainsize for the tapir loop \p tapirLoop. If the loop has a
// tapir.loop.grainsize attribute, that value will be used. Otherwise, a call
// to an intrinsic will be inserted which will determine the grainsize at
// runtime. This will be lowered in a target-specific way by subsequent lowering
// passes.
static Value *getGrainsize(TapirLoopInfo *tapirLoop) {
  assert(tapirLoop->getTripCount() && "Tapir loop has a known trip count");

  Loop *loop = tapirLoop->getLoop();
  Value *tc = tapirLoop->getTripCount();
  Type *ty = tc->getType();

  if (unsigned gs = tapirLoop->getGrainsize()) {
    return ConstantInt::get(ty, gs);
  } else {
    BasicBlock *ph = loop->getLoopPreheader();
    IRBuilder<> builder(ph->getTerminator());
    builder.SetCurrentDebugLocation(tapirLoop->getDebugLoc());
    return builder.CreateIntrinsic(Intrinsic::tapir_loop_grainsize, {ty}, {tc});
  }
}

void KitLoopProcessor::setupLoopControlArgs(
    TapirLoopInfo *tapirLoop, SmallVectorImpl<Value *> &lcArgs,
    SmallVectorImpl<Value *> &lcInputs) {
  Loop *loop = tapirLoop->getLoop();
  assert(loop->getLoopPreheader() && "Loop has preheader");
  assert(loop->getCanonicalInductionVariable() &&
         "Loop has canonical induction variable");
  assert(tapirLoop->getTripCount() && "Loop has known trip count");

  BasicBlock *ph = loop->getLoopPreheader();

  // Add an argument for the primary induction variable.
  PHINode *iv = loop->getCanonicalInductionVariable();
  Type *ivTy = iv->getType();
  StringRef ivName = iv->getName();
  Argument *ivArg = new Argument(ivTy, ivName + ".start");
  lcArgs.push_back(ivArg);
  lcInputs.push_back(iv->getIncomingValueForBlock(ph));

  // Add an argument for the trip count.
  Value *tc = tapirLoop->getTripCount();
  Type *tcTy = tc->getType();
  Argument *tcArg = new Argument(tcTy, ivName + ".end");
  lcArgs.push_back(tcArg);
  lcInputs.push_back(tc);

  // Add an argument for the grainsize.
  Value *gs = getGrainsize(tapirLoop);
  Type *gsTy = gs->getType();
  Argument *gsArg = new Argument(gsTy, ivName + ".gs");
  lcArgs.push_back(gsArg);
  lcInputs.push_back(gs);

  LLVM_DEBUG(dbgs() << "Loop control arguments:\n");
  LLVM_DEBUG(dbgs() << "  IV: " << *iv << "\n");
  LLVM_DEBUG(dbgs() << "  Trip count: " << *tc << "\n");
  LLVM_DEBUG(dbgs() << "  Grainsize: " << *gs << "\n");
  LoopCtlArgs.append({ivArg, tcArg, gsArg});
}

void KitLoopProcessor::setupLoopOutlineArgs(
    Function &f, ValueSet &helperArgs, SmallVectorImpl<Value *> &helperInputs,
    ValueSet &inputSet, const SmallVectorImpl<Value *> &lcArgs,
    const SmallVectorImpl<Value *> &lcInputs, const ValueSet &loopInputs) {
  // Add tapir-loop inputs to vectors for args and helpers.

  // First add the sret task input, if it exists.
  ValueSet::iterator loopInput = loopInputs.begin();
  if ((loopInput != loopInputs.end()) && isSRetInput(*loopInput, f)) {
    Value *v = *loopInput;
    helperArgs.insert(v);
    helperInputs.push_back(v);
    ++loopInput;
  }

  // Then add the loop control inputs.
  for (Value *v : lcArgs)
    helperArgs.insert(v);

  for (Value *v : lcInputs) {
    helperInputs.push_back(v);
    inputSet.insert(v);
  }

  // Finally add the other inputs.
  while (loopInput != loopInputs.end()) {
    Value *v = *loopInput++;
    assert(!helperArgs.count(v));

    helperArgs.insert(v);
    helperInputs.push_back(v);
  }
}

unsigned KitLoopProcessor::getIVArgIndex(const Function &f,
                                         const ValueSet &args) const {
  // The argument for the primary induction variable is either the first or
  // second input, depending on whether there is an sret input.
  unsigned ivIdx = 0;
  if (isSRetInput(args[ivIdx], f))
    ++ivIdx;
  return ivIdx;
}

void KitLoopProcessor::postProcessOutline(TapirLoopInfo &tapirLoop,
                                          TaskOutlineInfo &toi,
                                          ValueToValueMapTy &vmap) {
  Function *helper = toi.Outline;

  // Use a fast calling convention for the helper.
  // NOTE: This was in the original implementation from tapir. It is not clear
  // why we should always use the fast calling convention here.
  helper->setCallingConv(CallingConv::Fast);

  // Note that the address of the helper is unimportant.
  // TODO: Why can't we add this when outlining all tapir loops?
  helper->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);

  // The helper is internal to this module.
  // TODO: Why can't we add this when outlining all tapir loops?
  helper->setLinkage(GlobalValue::InternalLinkage);
}
