//===- DivideAndConquerLoop.cpp - Divide and conquer loop processor -------===//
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

#include "kitsune/Targets/DivideAndConquerLoop.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Transforms/Tapir/TapirLoopInfo.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

#define DEBUG_TYPE "kit-loop-spawning"

using namespace llvm;

// Set up a basic unwind for a detached task:
//
// callunwind:
//   lpad = landingpad
//            catch null
//   invoke detached_rethrow(lpad), label unreachable, label detach_unwind
static BasicBlock *createTaskUnwind(Function *F, BasicBlock *UnwindDest,
                                    Value *SyncRegion, const Twine &Name = "") {
  Module *M = F->getParent();
  LLVMContext &Ctx = M->getContext();
  BasicBlock *CallUnwind = BasicBlock::Create(Ctx, Name, F);

  // Create the landing bad.
  IRBuilder<> Builder(CallUnwind);
  LandingPadInst *LPad =
      Builder.CreateLandingPad(UnwindDest->getLandingPadInst()->getType(), 0);
  LPad->setCleanup(true);
  // Create the normal return for the detached rethrow.
  BasicBlock *DRUnreachable =
      BasicBlock::Create(Ctx, CallUnwind->getName() + ".unreachable", F);
  // Invoke the detached rethrow.
  Builder.CreateInvoke(Intrinsic::getOrInsertDeclaration(
                           M, Intrinsic::detached_rethrow, {LPad->getType()}),
                       DRUnreachable, UnwindDest, {SyncRegion, LPad});

  // Terminate the normal return of the detached rethrow with unreachable.
  Builder.SetInsertPoint(DRUnreachable);
  Builder.CreateUnreachable();

  return CallUnwind;
}

// Implement the parallel loop control for a given outlined Tapir loop to
// process loop iterations in a parallel recursive divide-and-conquer fashion.
void DivideAndConquerLoopProcessor::implementDACIterSpawnOnHelper(
    TapirLoopInfo &TL, TaskOutlineInfo &Out, ValueToValueMapTy &VMap) {
  Task *T = TL.getTask();
  Loop *L = TL.getLoop();

  DebugLoc TLDebugLoc = cast<Instruction>(VMap[T->getDetach()])->getDebugLoc();
  Value *SyncRegion = cast<Value>(VMap[T->getDetach()->getSyncRegion()]);
  Function *Helper = Out.Outline;
  BasicBlock *Preheader = cast<BasicBlock>(VMap[L->getLoopPreheader()]);

  // PHINode *PrimaryIV = cast<PHINode>(VMap[TL.getPrimaryInduction().first]);
  PHINode *PrimaryIV = cast<PHINode>(VMap[L->getCanonicalInductionVariable()]);

  // Remove the norecurse attribute from Helper.
  if (Helper->doesNotRecurse())
    Helper->removeFnAttr(Attribute::NoRecurse);

  // Convert the cloned loop into the strip-mined loop body.
  assert(Preheader->getParent() == Helper &&
         "Preheader does not belong to helper function.");
  assert(PrimaryIV->getParent()->getParent() == Helper &&
         "PrimaryIV does not belong to header");

  // Get end and grainsize arguments
  Argument *End, *Grainsize;
  {
    auto *OutlineArgsIter = Helper->arg_begin();
    if (Helper->hasParamAttribute(0, Attribute::StructRet))
      ++OutlineArgsIter;
    // End argument is second LC input.
    End = &*++OutlineArgsIter;
    // Grainsize argument is third LC input.
    Grainsize = &*++OutlineArgsIter;
  }

  BasicBlock *DACHead = Preheader;
  if (&(Helper->getEntryBlock()) == Preheader) {
    // Split the entry block.  We'll want to create a backedge into
    // the split block later.
    DACHead =
        SplitBlock(Preheader, &Preheader->front(), (DomTreeUpdater *)nullptr,
                   nullptr, nullptr, Preheader->getName() + ".dac.head");

    // Move the syncregion corresponding with the original loop into Preheader,
    // so the new detach can use it.
    if (Instruction *SyncRegionI = dyn_cast<Instruction>(SyncRegion))
      SyncRegionI->moveBefore(Preheader->getFirstInsertionPt());

    if (!Preheader->getTerminator()->getDebugLoc())
      Preheader->getTerminator()->setDebugLoc(
          DACHead->getTerminator()->getDebugLoc());
  }

  Value *PrimaryIVInput = PrimaryIV->getIncomingValueForBlock(DACHead);
  Value *PrimaryIVInc = PrimaryIV->getIncomingValueForBlock(
      cast<BasicBlock>(VMap[L->getLoopLatch()]));

  // At this point, DACHead is the preheader to the loop and is guaranteed to
  // not be the function entry:
  //
  // DACHead:           ; preds = %entry
  //   br label Header
  //
  // From this block, we first create the skeleton of the parallel D&C loop
  // control:
  //
  // DACHead:
  //   PrimaryIVStart = phi ???
  //   IterCount = sub End, PrimaryIVStart
  //   IterCountCmp = icmp ugt IterCount, Grainsize
  //   br i1 IterCountCmp, label RecurHead, label Header
  //
  // RecurHead:
  //   br label RecurDet
  //
  // RecurDet:
  //   br label RecurCont
  //
  // RecurCont:
  //   br label DACHead
  BasicBlock *RecurHead, *RecurDet, *RecurCont;
  Value *IterCount;
  PHINode *PrimaryIVStart;
  Value *Start;
  {
    Instruction *PreheaderOrigFront = &(DACHead->front());
    IRBuilder<> Builder(PreheaderOrigFront);
    if (!Builder.getCurrentDebugLocation())
      Builder.SetCurrentDebugLocation(
          Preheader->getTerminator()->getDebugLoc());
    // Create branch based on grainsize.
    PrimaryIVStart = Builder.CreatePHI(PrimaryIV->getType(), 2,
                                       PrimaryIV->getName() + ".dac");
    PrimaryIVStart->setDebugLoc(PrimaryIV->getDebugLoc());
    PrimaryIVInput->replaceAllUsesWith(PrimaryIVStart);
    Start = PrimaryIVStart;
    // Extend or truncate start, if necessary.
    if (PrimaryIVStart->getType() != End->getType())
      Start = Builder.CreateZExtOrTrunc(PrimaryIVStart, End->getType());
    IterCount = Builder.CreateSub(End, Start, "itercount");
    Value *IterCountCmp = nullptr;
    if (TL.isInclusiveRange()) {
      IterCountCmp = Builder.CreateICmpUGE(IterCount, Grainsize);
    } else {
      IterCountCmp = Builder.CreateICmpUGT(IterCount, Grainsize);
    }
    Instruction *RecurTerm =
        SplitBlockAndInsertIfThen(IterCountCmp, PreheaderOrigFront,
                                  /*Unreachable=*/false,
                                  /*BranchWeights=*/nullptr);
    RecurHead = RecurTerm->getParent();
    // Create RecurHead, RecurDet, and RecurCont, with appropriate branches.
    RecurDet = SplitBlock(RecurHead, RecurHead->getTerminator(),
                          (DomTreeUpdater *)nullptr, nullptr, nullptr,
                          Preheader->getName() + ".dac.detach");
    RecurCont = SplitBlock(RecurDet, RecurDet->getTerminator(),
                           (DomTreeUpdater *)nullptr, nullptr, nullptr,
                           Preheader->getName() + ".dac.cont");
    RecurCont->getTerminator()->replaceUsesOfWith(RecurTerm->getSuccessor(0),
                                                  DACHead);
  }

  // Compute the mid iteration in RecurHead:
  //
  // RecurHead:
  //   %halfcount = lshr IterCount, 1
  //   MidIter = add PrimaryIVStart, %halfcount
  //   br label RecurDet
  Instruction *MidIter;
  {
    IRBuilder<> Builder(&(RecurHead->front()));
    Value *HalfCount = Builder.CreateLShr(IterCount, 1, "halfcount");
    MidIter = cast<Instruction>(Builder.CreateAdd(Start, HalfCount, "miditer"));
    // Copy flags from the increment operation on the primary IV.
    MidIter->copyIRFlags(PrimaryIVInc);
  }

  // Create a recursive call in RecurDet.  If the call cannot throw, then
  // RecurDet becomes:
  //
  // RecurDet:
  //   call Helper(..., PrimaryIVStart, MidIter, ...)
  //   br label RecurCont
  //
  // Otherwise an a new unwind destination, CallUnwind, is created or the
  // invoke, and RecurDet becomes:
  //
  // RecurDet:
  //   invoke Helper(..., PrimaryIVStart, MidIter, ...)
  //     to label CallDest unwind label CallUnwind
  //
  // CallDest:
  //   br label RecurCont
  BasicBlock *RecurCallDest = RecurDet;
  BasicBlock *UnwindDest = nullptr;
  if (TL.getUnwindDest())
    UnwindDest = cast<BasicBlock>(VMap[TL.getUnwindDest()]);
  {
    // Create input array for recursive call.
    IRBuilder<> Builder(&(RecurDet->front()));
    SmallVector<Value *, 8> RecurCallInputs;
    for (Value &V : Helper->args()) {
      // Only the inputs for the start and end iterations need special care.
      // All other inputs should match the arguments of Helper.
      if (&V == PrimaryIVInput)
        RecurCallInputs.push_back(PrimaryIVStart);
      else if (&V == End)
        RecurCallInputs.push_back(MidIter);
      else
        RecurCallInputs.push_back(&V);
    }

    if (!UnwindDest) {
      // Common case.  Insert a call to the outline immediately before the
      // detach.
      CallInst *RecurCall;
      // Create call instruction.
      RecurCall = Builder.CreateCall(Helper, RecurCallInputs);
      // Use a fast calling convention for the outline.
      RecurCall->setCallingConv(Helper->getCallingConv());
      RecurCall->setDebugLoc(TLDebugLoc);
      if (Helper->doesNotThrow())
        RecurCall->setDoesNotThrow();
    } else {
      InvokeInst *RecurCall;
      BasicBlock *CallDest = SplitBlock(
          RecurDet, RecurDet->getTerminator(), (DomTreeUpdater *)nullptr,
          nullptr, nullptr, RecurDet->getName() + ".noexc");
      BasicBlock *CallUnwind = createTaskUnwind(
          Helper, UnwindDest, SyncRegion, RecurDet->getName() + ".unwind");
      RecurCall =
          InvokeInst::Create(Helper, CallDest, CallUnwind, RecurCallInputs);
      // Use a fast calling convention for the outline.
      RecurCall->setCallingConv(Helper->getCallingConv());
      RecurCall->setDebugLoc(TLDebugLoc);
      ReplaceInstWithInst(RecurDet->getTerminator(), RecurCall);
      RecurCallDest = CallDest;
    }
  }

  // Set up continuation of detached recursive call to compute the next loop
  // iteration to execute.  For inclusive ranges, this means adding one to
  // MidIter:
  //
  // RecurCont:
  //   MidIterPlusOne = add MidIter, 1
  //   br label DACHead
  Instruction *NextIter = MidIter;
  if (TL.isInclusiveRange()) {
    IRBuilder<> Builder(&(RecurCont->front()));
    NextIter = cast<Instruction>(Builder.CreateAdd(
        MidIter, ConstantInt::get(End->getType(), 1), "miditerplusone"));
    // Copy flags from the increment operation on the primary IV.
    NextIter->copyIRFlags(PrimaryIVInc);
    // Extend or truncate NextIter, if necessary
    if (PrimaryIVStart->getType() != NextIter->getType())
      NextIter = cast<Instruction>(
          Builder.CreateZExtOrTrunc(NextIter, PrimaryIVStart->getType()));
  } else if (PrimaryIVStart->getType() != NextIter->getType()) {
    IRBuilder<> Builder(&(RecurCont->front()));
    NextIter = cast<Instruction>(
        Builder.CreateZExtOrTrunc(NextIter, PrimaryIVStart->getType()));
  }

  // Finish the phi node in DACHead.
  //
  // DACHead:
  //   PrimaryIVStart = phi [ PrimaryIVInput, %entry ], [ NextIter, RecurCont ]
  //   ...
  PrimaryIVStart->addIncoming(PrimaryIVInput, Preheader);
  PrimaryIVStart->addIncoming(NextIter, RecurCont);

  // Make the recursive DAC call parallel.
  //
  // RecurHead:
  //   detach within SyncRegion, label RecurDet, label RecurCont
  //     (unwind label DetachUnwind)
  //
  // RecurDet:
  //   call Helper(...)
  //   reattach label RecurCont
  //
  // or
  //
  // RecurDet:
  //   invoke Helper(...) to CallDest unwind UnwindDest
  //
  // CallDest:
  //   reattach label RecurCont
  {
    IRBuilder<> Builder(RecurHead->getTerminator());
    // Create the detach.
    DetachInst *NewDI;
    if (!UnwindDest)
      NewDI = Builder.CreateDetach(RecurDet, RecurCont, SyncRegion);
    else
      NewDI = Builder.CreateDetach(RecurDet, RecurCont, UnwindDest, SyncRegion);
    NewDI->setDebugLoc(TLDebugLoc);
    RecurHead->getTerminator()->eraseFromParent();

    // Create the reattach.
    Builder.SetInsertPoint(RecurCallDest->getTerminator());
    ReattachInst *RI = Builder.CreateReattach(RecurCont, SyncRegion);
    RI->setDebugLoc(TLDebugLoc);
    RecurCallDest->getTerminator()->eraseFromParent();
  }
}

void DivideAndConquerLoopProcessor::postProcessOutline(
    TapirLoopInfo &tapirLoop, TaskOutlineInfo &toi, ValueToValueMapTy &vmap) {
  LoopOutlineProcessor::postProcessOutline(tapirLoop, toi, vmap);

  maybeEncloseInTaskFrame(tapirLoop, toi, vmap);
  implementDACIterSpawnOnHelper(tapirLoop, toi, vmap);

  // Move Cilksan instrumentation.
  moveCilksanInstrumentation(tapirLoop, toi, vmap);

  // Add syncs to all exits of the outline.
  addSyncToOutlineReturns(tapirLoop, toi, vmap);
}
