//===- SecondaryIVElimination.cpp - Eliminate secondary indvars -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Replace all uses of non-primary induction variables in tapir loops with a
// value that is derived from the primary loop induction variable. This ensures
// that all tapir loops have exactly one induction variable. This can only
// replace secondary induction variables that are non-side-effecting functions
// of the canonical induction variable of the tapir loop.
//
// NOTE: This pass does not actually eliminate the secondary IV's. An earlier
// implementation actually removed the IV as well, so the name actually
// reflected the nature of the pass. However, secondary IV's sometimes have
// dependencies on other secondary IV's - which makes it tricky to eliminate
// them here. The logic would have duplicated some of the logic from the *DCE
// family of passes. Rather than do that, we only replace all uses here, and
// ensure that a DCE pass runs after this in the pipeline.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Transforms/SecondaryIVElimination.h"
#include "kitsune/Core/Diagnostics.h"
#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/LoopUtils.h"
#include "kitsune/Core/UseUtils.h"
#include "kitsune/Support/ErrorHandling.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"

#define DEBUG_TYPE "kit-ive"

using namespace llvm;

namespace {

// Main implementation class to eliminate secondary induction variables.
class SecondaryIVElimination {
private:
  LoopInfo &li;
  ScalarEvolution &se;

private:
  bool checkIntOrFPInduction(PHINode &iv, Loop &loop);
  bool checkPtrInduction(PHINode &iv, Loop &loop);
  bool checkInductionType(PHINode &iv, Loop &loop);
  bool check(Loop &loop);

  bool replaceUsesInLoop(PHINode &iv, Value *repl, Loop &loop);

  bool tryToEliminateFPAdd(PHINode &secIV, Value *step, Loop &loop);
  bool tryToEliminateFPSub(PHINode &secIV, Value *step, Loop &loop);
  bool tryToEliminateFPMul(PHINode &secIV, Value *step, Loop &loop);
  bool tryToEliminateFPDiv(PHINode &secIV, Value *step, Loop &loop);
  bool tryToEliminateFPRem(PHINode &secIV, Value *step, Loop &loop);

  bool tryToEliminateIntAdd(PHINode &secIV, Value *step, Loop &loop);
  bool tryToEliminateIntSub(PHINode &secIV, Value *step, Loop &loop);
  bool tryToEliminateIntMul(PHINode &secIV, Value *step, Loop &loop);
  bool tryToEliminateIntDiv(PHINode &secIV, Value *step, bool isSigned,
                            Loop &loop);
  bool tryToEliminateIntRem(PHINode &secIV, Value *step, bool isSigned,
                            Loop &loop);
  bool tryToEliminateIntLShl(PHINode &secIV, Value *step, Loop &loop);
  bool tryToEliminateIntLShr(PHINode &secIV, Value *step, Loop &loop);
  bool tryToEliminateIntAShr(PHINode &secIV, Value *step, Loop &loop);

  bool tryToEliminateIntIVWithSCEV(PHINode &secIV, Loop &loop);
  bool tryToEliminateIntIV(PHINode &secIV, Loop &loop);
  bool tryToEliminateFPIV(PHINode &secIV, Loop &loop);
  bool tryToEliminatePtrIVWithSCEV(PHINode &secIV, Loop &loop);
  bool tryToEliminatePtrIV(PHINode &secIV, Loop &loop);
  bool tryToEliminate(PHINode &secIV, Loop &loop);

public:
  SecondaryIVElimination(LoopInfo &li, ScalarEvolution &se) : li(li), se(se) {}

  bool run(Loop &loop);
};

} // namespace

static inline IRBuilder<> getIRBuilder(Loop &loop) {
  // We really should not be adding anything to the tapir loop header. The
  // normalized form of the tapir loop should have only PHI nodes and a detach
  // instruction in the header. However, other passes in LLVM such as
  // InstCombine have not been updated to be aware of tapir loops and they will
  // add instructions to it as they see fit.
  //
  // TODO: InstCombine and other passes should be fixed to be aware of tapir
  // loops so they don't add instructions to the header.
  //
  // Until then, we add instructions to the header as well since other passes
  // may have added instructions there. If we were to add the instructions to
  // the detached block - as we ought to - we may end up with an invalid
  // module since we may have a definition after a use.
  BasicBlock *header = loop.getHeader();
  return IRBuilder<>(&*header->getFirstNonPHIOrDbg());
}

bool SecondaryIVElimination::replaceUsesInLoop(PHINode &secIV, Value *repl,
                                               Loop &loop) {
  LLVM_DEBUG(dbgs() << "SecIVE:   Replacing uses of secondary induction '"
                    << getName(secIV) << "'\n");

  BasicBlock *latch = loop.getLoopLatch();
  secIV.replaceUsesWithIf(repl,
                          [latch](Use &u) { return !isUseInBlock(u, *latch); });

  // Ideally, we should return false if no uses were actually replaced. But
  // that is not the easiest thing to do cleanly, so we always return true.
  return true;
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is a floating-point type, and the
// updated value `siv'` is:
//
//     siv' = siv + step
//
// `siv` can be computed from `civ`, the canonical induction variable of the
// loop as shown:
//
//     siv = init + (type)civ * step
//
bool SecondaryIVElimination::tryToEliminateFPAdd(PHINode &secIV, Value *step,
                                                 Loop &loop) {
  LLVM_DEBUG(dbgs() << "SecIVE:   Floating point addition induction with step '"
                    << *step << "'\n");

  BasicBlock *ph = loop.getLoopPreheader();
  Value *secInit = secIV.getIncomingValueForBlock(ph);
  Type *secType = secIV.getType();
  PHINode *primIV = loop.getCanonicalInductionVariable();

  IRBuilder<> builder = getIRBuilder(loop);
  Value *cstPIV = builder.CreateSIToFP(primIV, secType);
  Value *stride = builder.CreateFMul(cstPIV, step);
  Value *repl = builder.CreateFAdd(secInit, stride);

  return replaceUsesInLoop(secIV, repl, loop);
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is a floating-point type, and the
// updated value `siv'` is:
//
//     siv' = siv - step
//
// `siv` can be computed from `civ`, the canonical induction variable of the
// loop as shown:
//
//     siv = init - (type)civ * step
//
bool SecondaryIVElimination::tryToEliminateFPSub(PHINode &secIV, Value *step,
                                                 Loop &loop) {
  LLVM_DEBUG(
      dbgs() << "SecIVE:   Floating point subtraction induction with step '"
             << *step << "'\n");

  BasicBlock *ph = loop.getLoopPreheader();
  Value *secInit = secIV.getIncomingValueForBlock(ph);
  Type *secType = secIV.getType();
  PHINode *primIV = loop.getCanonicalInductionVariable();

  IRBuilder<> builder = getIRBuilder(loop);
  Value *cstPIV = builder.CreateSIToFP(primIV, secType);
  Value *stride = builder.CreateFMul(cstPIV, step);
  Value *repl = builder.CreateFSub(secInit, stride);

  return replaceUsesInLoop(secIV, repl, loop);
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is a floating-point type, and the
// updated value `siv'` is:
//
//     siv' = siv * step
//
// `siv` can be computed from `civ`, the canonical induction variable of the
// loop as shown:
//
//     siv = init * step^civ
//
// where `^` is the exponentiation operator.
//
bool SecondaryIVElimination::tryToEliminateFPMul(PHINode &secIV, Value *step,
                                                 Loop &loop) {
  LLVM_DEBUG(
      dbgs() << "SecIVE:   Floating point multiplication induction with step '"
             << *step << "'\n");

  BasicBlock *ph = loop.getLoopPreheader();
  Value *secInit = secIV.getIncomingValueForBlock(ph);
  Type *secType = secIV.getType();
  PHINode *primIV = loop.getCanonicalInductionVariable();
  Type *primType = primIV->getType();

  IRBuilder<> builder = getIRBuilder(loop);
  Value *stride = builder.CreateIntrinsic(Intrinsic::powi, {secType, primType},
                                          {step, primIV});
  Value *repl = builder.CreateFMul(secInit, stride);

  return replaceUsesInLoop(secIV, repl, loop);
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is a floating-point type, and the
// updated value `siv'` is:
//
//     siv' = siv / step
//
// `siv` can be computed from `civ`, the canonical induction variable of the
// loop as shown:
//
//     siv = init / step^civ
//
// where `^` is the exponentiation operator.
//
bool SecondaryIVElimination::tryToEliminateFPDiv(PHINode &secIV, Value *step,
                                                 Loop &loop) {
  LLVM_DEBUG(
      dbgs() << "SecIVE:   Floating point remainder induction with step '"
             << *step << "'\n");

  BasicBlock *ph = loop.getLoopPreheader();
  Value *secInit = secIV.getIncomingValueForBlock(ph);
  Type *secType = secIV.getType();
  PHINode *primIV = loop.getCanonicalInductionVariable();
  Type *primType = primIV->getType();

  IRBuilder<> builder = getIRBuilder(loop);
  Value *stride = builder.CreateIntrinsic(Intrinsic::powi, {secType, primType},
                                          {step, primIV});
  Value *repl = builder.CreateFDiv(secInit, stride);

  return replaceUsesInLoop(secIV, repl, loop);
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is an integer type, and the updated
// value `siv'` is:
//
//     siv' = siv + step
//
// `siv` can be computed from `civ`, the canonical induction variable of the
// loop as shown:
//
//     siv = init + step*civ
//
bool SecondaryIVElimination::tryToEliminateIntAdd(PHINode &secIV, Value *step,
                                                  Loop &loop) {
  LLVM_DEBUG(dbgs() << "SecIVE:   Integer addition induction with step '"
                    << *step << "'\n");

  BasicBlock *ph = loop.getLoopPreheader();
  Value *secInit = secIV.getIncomingValueForBlock(ph);
  Type *secType = secIV.getType();
  PHINode *primIV = loop.getCanonicalInductionVariable();

  IRBuilder<> builder = getIRBuilder(loop);
  Value *cstPIV = builder.CreateIntCast(primIV, secType, /*IsSigned=*/false);
  Value *stride = builder.CreateMul(cstPIV, step);
  Value *repl = builder.CreateAdd(secInit, stride);

  return replaceUsesInLoop(secIV, repl, loop);
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is an integer type, and the updated
// value `siv'` is:
//
//     siv' = siv - step
//
// `siv` can be computed from `civ`, the canonical induction variable of the
// loop as shown:
//
//     siv = init - step*civ
//
bool SecondaryIVElimination::tryToEliminateIntSub(PHINode &secIV, Value *step,
                                                  Loop &loop) {
  LLVM_DEBUG(dbgs() << "SecIVE:   Integer subtraction induction with step '"
                    << *step << "'\n");

  BasicBlock *ph = loop.getLoopPreheader();
  Value *secInit = secIV.getIncomingValueForBlock(ph);
  Type *secType = secIV.getType();
  PHINode *primIV = loop.getCanonicalInductionVariable();

  IRBuilder<> builder = getIRBuilder(loop);
  Value *cstPIV = builder.CreateIntCast(primIV, secType, /*IsSigned=*/false);
  Value *stride = builder.CreateMul(cstPIV, step);
  Value *repl = builder.CreateSub(secInit, stride);

  return replaceUsesInLoop(secIV, repl, loop);
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is an integer type, and the updated
// value `siv'` is:
//
//     siv' = siv * step
//
// `siv` can be computed from `civ`, the canonical induction variable of the
// loop as shown:
//
//     siv = init * step^civ
//
// where `^` is the exponentiation operator.
//
bool SecondaryIVElimination::tryToEliminateIntMul(PHINode &secIV, Value *step,
                                                  Loop &loop) {
  LLVM_DEBUG(dbgs() << "SecIVE:   Integer multiplication induction with step '"
                    << *step << "'\n");

  // We can't just use the same approach as floating-point mul here because LLVM
  // does not have an integer power intrinsic, and neither libc, nor libm,
  // provide an integer power function. It is not too difficult to write one of
  // our own - perhaps as part of Kitsune's runtime, but we don't have one at
  // this time.
  //
  // It may be a good idea to implement an integer power intrinsic in Kitsune.
  // The implementation of this transformation would then be similar to the
  // transformation for secondary floating point mul inductions.
  emitDiagnostic(secIV, DiagID::ErrNYI,
                 "eliminate secondary int mul induction from tapir loops");
  exitOnError();
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is an integer type, and the updated
// value `siv'` is:
//
//     siv' = siv / step
//
// `siv` can be computed from `civ`, the canonical induction variable of the
// loop as shown:
//
//     siv = init / step^civ
//
// where `^` is the exponentiation operator.
//
bool SecondaryIVElimination::tryToEliminateIntDiv(PHINode &secIV, Value *step,
                                                  bool isSigned, Loop &loop) {
  LLVM_DEBUG(dbgs() << "SecIVE:   Integer division induction with step '"
                    << *step << "'\n");

  // If we implement an integer pow intrinsic in Kitsune, this will become
  // fairly easy to support since we can simply use a transformation similar to
  // the floating point div inductions.
  emitDiagnostic(secIV, DiagID::ErrNYI,
                 "eliminate secondary int div induction from tapir loops");
  exitOnError();
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is an integer type, and the updated
// value `siv'` is:
//
//     siv' = siv << step
//
// where `<<` is the logical left shift operator. `siv` can be computed from
// `civ`, the canonical induction variable of the loop as shown:
//
//     siv = init << step*civ
//
bool SecondaryIVElimination::tryToEliminateIntLShl(PHINode &secIV, Value *step,
                                                   Loop &loop) {
  LLVM_DEBUG(dbgs() << "SecIVE:   Logical shift left induction with step '"
                    << *step << "'\n");

  BasicBlock *ph = loop.getLoopPreheader();
  Value *secInit = secIV.getIncomingValueForBlock(ph);
  Type *secType = secIV.getType();
  PHINode *primIV = loop.getCanonicalInductionVariable();

  IRBuilder<> builder = getIRBuilder(loop);
  Value *cstPIV = builder.CreateIntCast(primIV, secType, /*IsSigned=*/false);
  Value *stride = builder.CreateMul(cstPIV, step);
  Value *repl = builder.CreateShl(secInit, stride);

  return replaceUsesInLoop(secIV, repl, loop);
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is an integer type, and the updated
// value `siv'` is:
//
//     siv' = siv >> step
//
// where `>>` is the logical right shift operator. `siv` can be computed from
// `civ`, the canonical induction variable of the loop as shown:
//
//     siv = init >> step*civ
//
bool SecondaryIVElimination::tryToEliminateIntLShr(PHINode &secIV, Value *step,
                                                   Loop &loop) {
  LLVM_DEBUG(dbgs() << "SecIVE:   Logical shift right induction with step '"
                    << *step << "'\n");

  BasicBlock *ph = loop.getLoopPreheader();
  Value *secInit = secIV.getIncomingValueForBlock(ph);
  Type *secType = secIV.getType();
  PHINode *primIV = loop.getCanonicalInductionVariable();

  IRBuilder<> builder = getIRBuilder(loop);
  Value *cstPIV = builder.CreateIntCast(primIV, secType, /*IsSigned=*/false);
  Value *stride = builder.CreateMul(cstPIV, step);
  Value *repl = builder.CreateLShr(secInit, stride);

  return replaceUsesInLoop(secIV, repl, loop);
}

// Replace a secondary induction variable, `siv` with initial value `init`,
// step `step`, and type `type`. Here `type` is an integer type, and the updated
// value `siv'` is:
//
//     siv' = siv >>> step
//
// where `>>>` is the arithmetic right shift operator. `siv` can be computed
// from `civ`, the canonical induction variable of the loop as shown:
//
//     siv = init >>> step*civ
//
bool SecondaryIVElimination::tryToEliminateIntAShr(PHINode &secIV, Value *step,
                                                   Loop &loop) {
  LLVM_DEBUG(dbgs() << "SecIVE:   Arithmetic shift right induction with step '"
                    << *step << "'\n");

  BasicBlock *ph = loop.getLoopPreheader();
  Value *secInit = secIV.getIncomingValueForBlock(ph);
  Type *secType = secIV.getType();
  PHINode *primIV = loop.getCanonicalInductionVariable();

  IRBuilder<> builder = getIRBuilder(loop);
  Value *cstPIV = builder.CreateIntCast(primIV, secType, /*IsSigned=*/false);
  Value *stride = builder.CreateMul(cstPIV, step);
  Value *repl = builder.CreateAShr(secInit, stride);

  return replaceUsesInLoop(secIV, repl, loop);
}

bool SecondaryIVElimination::tryToEliminateIntIVWithSCEV(PHINode &secIV,
                                                         Loop &loop) {
  if (auto *scRec = dyn_cast_or_null<SCEVAddRecExpr>(se.getSCEV(&secIV))) {
    IRBuilder<> builder = getIRBuilder(loop);
    SCEVExpander scExpander(se, /*name=*/"");

    const SCEV *scStart = scRec->getStart();
    const SCEV *scStep = scRec->getStepRecurrence(se);
    Instruction *insertPt = &*builder.GetInsertPoint();
    assert(scExpander.isSafeToExpandAt(scStart, insertPt) &&
           "Safe to expand start of secondary recurrence");
    assert(scExpander.isSafeToExpandAt(scStep, insertPt) &&
           "Safe to expand step of secondary recurrence");

    PHINode *primIV = loop.getCanonicalInductionVariable();
    Type *secType = secIV.getType();
    Value *secInit = scExpander.expandCodeFor(scStart, secType, insertPt);
    Value *secStep = scExpander.expandCodeFor(scStep, secType, insertPt);

    Value *cstPIV = builder.CreateIntCast(primIV, secType, /*IsSigned=*/false);
    Value *stride = builder.CreateMul(cstPIV, secStep);
    Value *repl = builder.CreateAdd(secInit, stride);

    return replaceUsesInLoop(secIV, repl, loop);
  }
  return false;
}

bool SecondaryIVElimination::tryToEliminateIntIV(PHINode &secIV, Loop &loop) {
  // Check for the simple case first. If ScalarEvolution can compute a
  // recurrence for the secondary IV, we can use that to compute the value of
  // the IV as a function of the primary loop induction variable.
  if (tryToEliminateIntIVWithSCEV(secIV, loop))
    return true;

  // Don't need to check anything here because everything has been validated
  // in check(). The loop is in simplify form, so a preheader and unique latch
  // are guaranteed to exist.
  Value *upd = secIV.getIncomingValueForBlock(loop.getLoopLatch());
  BinaryOperator *binOp = cast<BinaryOperator>(upd);
  Value *step = getNonMatchingOperand(*binOp, &secIV);
  switch (binOp->getOpcode()) {
  case BinaryOperator::Add: return tryToEliminateIntAdd(secIV, step, loop);
  case BinaryOperator::Sub: return tryToEliminateIntSub(secIV, step, loop);
  case BinaryOperator::Mul: return tryToEliminateIntMul(secIV, step, loop);
  case BinaryOperator::SDiv:
    return tryToEliminateIntDiv(secIV, step, /*isSigned=*/true, loop);
  case BinaryOperator::UDiv:
    return tryToEliminateIntDiv(secIV, step, /*isSigned=*/false, loop);
  case BinaryOperator::Shl: return tryToEliminateIntLShl(secIV, step, loop);
  case BinaryOperator::LShr: return tryToEliminateIntLShr(secIV, step, loop);
  case BinaryOperator::AShr: return tryToEliminateIntAShr(secIV, step, loop);
  default: break;
  }
  llvm_unreachable("tryToEliminateIntIV: BinaryOperator not handled");
}

bool SecondaryIVElimination::tryToEliminateFPIV(PHINode &secIV, Loop &loop) {
  // Don't need to check anything here because everything has been validated
  // in check(). The loop is in simplify form, so a preheader and unique latch
  // are guaranteed to exist.
  Value *upd = secIV.getIncomingValueForBlock(loop.getLoopLatch());
  BinaryOperator *binOp = cast<BinaryOperator>(upd);
  Value *step = getNonMatchingOperand(*binOp, &secIV);
  switch (binOp->getOpcode()) {
  case BinaryOperator::FAdd: return tryToEliminateFPAdd(secIV, step, loop);
  case BinaryOperator::FSub: return tryToEliminateFPSub(secIV, step, loop);
  case BinaryOperator::FMul: return tryToEliminateFPMul(secIV, step, loop);
  case BinaryOperator::FDiv: return tryToEliminateFPDiv(secIV, step, loop);
  default: break;
  }
  llvm_unreachable("tryToEliminateFPIV: BinaryOperator not handled");
}

bool SecondaryIVElimination::tryToEliminatePtrIVWithSCEV(PHINode &secIV,
                                                         Loop &loop) {
  // TODO: Implement this. Pointer types are SCEVable, but we currently don't
  // have an example where we need to do this.
  return false;
}

bool SecondaryIVElimination::tryToEliminatePtrIV(PHINode &secIV, Loop &loop) {
  // Pointer types are SCEVable, so it may be that we can do something with
  // ScalarEvolution.
  if (tryToEliminatePtrIVWithSCEV(secIV, loop))
    return true;

  // Currently, we only support the following case:
  //
  //     %obj = load ptr, ptr %p
  //
  //   header:
  //     %secIV = phi ptr [ %obj, %entry ], [ %next.obj, %latch ]
  //     ...
  //
  //   latch:
  //     %next.obj = load ptr, ptr %p
  //
  // The semantics of tapir loops require that all loads from %p in the loop
  // return the same value, and that value must be the same as the %obj. We can,
  // therefore, replace all uses of both %secIV and %next.obj with %obj.

  BasicBlock *ph = loop.getLoopPreheader();
  BasicBlock *latch = loop.getLoopLatch();
  LoadInst *init = cast<LoadInst>(secIV.getIncomingValueForBlock(ph));
  LoadInst *next = cast<LoadInst>(secIV.getIncomingValueForBlock(latch));

  secIV.replaceAllUsesWith(init);
  next->replaceAllUsesWith(init);
  next->eraseFromParent();
  secIV.eraseFromParent();

  return true;
}

bool SecondaryIVElimination::tryToEliminate(PHINode &secIV, Loop &loop) {
  LLVM_DEBUG(dbgs() << "SecIVE:   Found secondary induction '" << getName(secIV)
                    << "'\n");

  Type *ivTy = secIV.getType();
  if (ivTy->isIntegerTy())
    return tryToEliminateIntIV(secIV, loop);
  else if (ivTy->isFloatingPointTy())
    return tryToEliminateFPIV(secIV, loop);
  else if (ivTy->isPointerTy())
    return tryToEliminatePtrIV(secIV, loop);
  else
    llvm_unreachable("tryToEliminate: type not handled");
}

bool SecondaryIVElimination::checkIntOrFPInduction(PHINode &iv, Loop &loop) {
  auto isSupportedBinOp = [](unsigned op) -> bool {
    switch (op) {
    case BinaryOperator::Add:
    case BinaryOperator::Sub:
    case BinaryOperator::Mul:
    case BinaryOperator::SDiv:
    case BinaryOperator::UDiv:
    case BinaryOperator::Shl:
    case BinaryOperator::LShr:
    case BinaryOperator::AShr:
    case BinaryOperator::FAdd:
    case BinaryOperator::FSub:
    case BinaryOperator::FMul:
    case BinaryOperator::FDiv: return true;
    default: return false;
    }
  };

  auto getBinOpName = [](unsigned op) -> StringRef {
    switch (op) {
    case BinaryOperator::Add: return "add";
    case BinaryOperator::Sub: return "sub";
    case BinaryOperator::Mul: return "imul";
    case BinaryOperator::SDiv: return "sdiv";
    case BinaryOperator::UDiv: return "udiv";
    case BinaryOperator::SRem: return "srem";
    case BinaryOperator::URem: return "urem";
    case BinaryOperator::Shl: return "lshl";
    case BinaryOperator::LShr: return "lshr";
    case BinaryOperator::AShr: return "ashr";
    case BinaryOperator::FAdd: return "fadd";
    case BinaryOperator::FSub: return "fsub";
    case BinaryOperator::FMul: return "fmul";
    case BinaryOperator::FDiv: return "fdiv";
    case BinaryOperator::FRem: return "frem";
    case BinaryOperator::And: return "and";
    case BinaryOperator::Or: return "or";
    case BinaryOperator::Xor: return "xor";
    }
    llvm_unreachable("getBinOpName: Binary opcode not handled");
  };

  // Check if one argument of the binary operator is the given induction
  // variable and the other is a constant.
  auto hasConstantStep = [](BinaryOperator &binOp, PHINode &iv,
                            Loop &loop) -> bool {
    if (Value *step = getNonMatchingOperand(binOp, &iv))
      return loop.isLoopInvariant(step);
    return false;
  };

  BasicBlock *latch = loop.getLoopLatch();

  // The only uses of the secondary IV in the loop latch must be the increment
  // that flows back to the loop header. If that is not the case, we may not
  // be able to safely eliminate the IV.
  SmallVector<Value *, 1> usesInLatch;
  for (Use &u : iv.uses())
    if (isUseInBlock(u, *latch))
      usesInLatch.push_back(u.getUser());

  if (usesInLatch.size() > 1)
    return emitDiagExit(iv, DiagID::ErrTapirLoopIVUsesInLatch);

  // If the secondary induction can be described as a scalar recurrence, we can
  // replace it fairly easily.
  if (se.isSCEVable(iv.getType()) &&
      dyn_cast_or_null<SCEVAddRecExpr>(se.getSCEV(&iv)))
    return true;

  // In certain cases, the secondary IV may not have been updated in the loop
  // latch. In this case, ScalarEvolution must have computed a recurrence for
  // the IV. If it was not able to do so, there is certainly nothing we can do.
  if (usesInLatch.empty() ||
      iv.getIncomingValueForBlock(latch) != usesInLatch[0])
    return emitDiagExit(iv, DiagID::ErrTapirLoopIVNotUpdatedInLatch);

  // Otherwise, we currently only support eliminating secondary arithmetic
  // inductions of the form
  //
  //     x = x OP s
  //
  // where OP must be a supported binary operator and s must be loop-invariant.
  //
  Value *upd = iv.getIncomingValueForBlock(latch);
  BinaryOperator *binOp = dyn_cast<BinaryOperator>(upd);
  if (!binOp)
    return emitDiagExit(iv, DiagID::ErrSecIVNotBinOp, *upd);
  else if (!hasConstantStep(*binOp, iv, loop))
    return emitDiagExit(iv, DiagID::ErrSecIVLoopVariantStep);

  unsigned opcode = binOp->getOpcode();
  if (!isSupportedBinOp(opcode))
    return emitDiagExit(iv, DiagID::ErrSecIVOperator, getBinOpName(opcode));

  return true;
}

bool SecondaryIVElimination::checkPtrInduction(PHINode &iv, Loop &loop) {
  // Currently, we only support a limited form of pointer induction. Currently,
  // we only support the following case:
  //
  //     %obj = load ptr, ptr %p
  //
  //   header:
  //     %secIV = phi ptr [ %obj, %entry ], [ %next.obj, %latch ]
  //     ...
  //
  //   latch:
  //     %next.obj = load ptr, ptr %p
  //
  // Here, the value of the ptr pointer induction variable is determined by
  // loading from the location pointed to by %p. The returned value may be
  // different if the contents of %p has changed at some point during the
  // execution of the loop body.
  //
  // Since this is a tapir loop, there are guaranteed to be no loop-carried
  // dependencies. This implies that all loads from %p must return the same
  // value. In addition, that returned value must be the same as the value
  // loaded just before the loop was entered, in this case, %obj.
  //
  // If, at some iteration i, the value loaded from %p were to be different from
  // %obj, it implies that the memory location pointed to by %p was modified in
  // iteration i. Some subsequent iteration j, where j > i, would then depend on
  // i, since the result of the load from %p in iteration j would depend on
  // whether j ran before or after i. This violates the semantics of the tapir
  // loop that allows iterations to be run out of order.
  //
  BasicBlock *ph = loop.getLoopPreheader();
  BasicBlock *latch = loop.getLoopLatch();
  LoadInst *init = dyn_cast<LoadInst>(iv.getIncomingValueForBlock(ph));
  LoadInst *next = dyn_cast<LoadInst>(iv.getIncomingValueForBlock(latch));
  if (!init || !next || init->getPointerOperand() != next->getPointerOperand())
    return emitDiagExit(iv, DiagID::ErrSecIVPtr);

  return true;
}

bool SecondaryIVElimination::checkInductionType(PHINode &iv, Loop &loop) {
  Type *ivTy = iv.getType();
  if (ivTy->isIntegerTy() || ivTy->isFloatingPointTy())
    return checkIntOrFPInduction(iv, loop);
  else if (ivTy->isPointerTy())
    return checkPtrInduction(iv, loop);
  else
    return emitDiagExit(iv, DiagID::ErrSecIVType, *ivTy);
}

bool SecondaryIVElimination::check(Loop &loop) {
  // The computation of the secondary IV as a function of the primary IV assumes
  // that the primary IV is canonical.
  PHINode *primIV = loop.getCanonicalInductionVariable();
  if (!primIV)
    return emitDiagExit(loop, DiagID::ErrTapirLoopIVNotCanonical);

  // Strictly speaking, this pass only requires the loop to have a unique latch,
  // but it is safer to require the loop to be in simplify-form.
  if (!loop.isLoopSimplifyForm())
    return emitDiagExit(loop, DiagID::ErrLoopNotSimplifyForm);

  for (PHINode &iv : loop.getHeader()->phis()) {
    if (&iv == primIV)
      continue;

    if (!checkInductionType(iv, loop))
      return false;

    if (isUsedOutsideLoop(iv, loop, li))
      return emitDiagExit(iv, DiagID::ErrTapirLoopIVUsedOutsideLoop);
  }

  return true;
}

static SmallVector<PHINode *, 4> getSecIVs(Loop &loop) {
  SmallVector<PHINode *, 4> secIVs;
  PHINode *primIV = loop.getCanonicalInductionVariable();
  for (PHINode &iv : loop.getHeader()->phis())
    if (&iv != primIV)
      secIVs.push_back(&iv);
  return secIVs;
}

bool SecondaryIVElimination::run(Loop &loop) {
  bool changed = false;
  if (!isTapirLoop(loop)) {
    return false;
  } else if (getNumIndVars(loop) <= 1) {
    LLVM_DEBUG(dbgs() << "SecIVE: Nothing to do for loop " << getName(loop)
                      << "\n");
    return false;
  }

  // If the loop must be transformed, and it cannot be for whatever reason, it
  // will cause issues later in the pipeline. In the worst case, the code will
  // be silently miscompiled. To avoid this, if something cannot be transformed,
  // fail immediately.
  if (!check(loop))
    exitOnError();

  LLVM_DEBUG(dbgs() << "SecIVE: Checking loop " << getName(loop) << "\n");
  SmallVector<PHINode *, 4> secIVs = getSecIVs(loop);
  for (PHINode *iv : secIVs)
    changed |= tryToEliminate(*iv, loop);

  return changed;
}

PreservedAnalyses
SecondaryIVEliminationPass::run(Loop &loop, LoopAnalysisManager &am,
                                LoopStandardAnalysisResults &ar,
                                LPMUpdater &updater) {
  LoopInfo &li = ar.LI;
  ScalarEvolution &se = ar.SE;

  if (!SecondaryIVElimination(li, se).run(loop))
    return PreservedAnalyses::all();
  return getLoopPassPreservedAnalyses();
}
