//===- IndVarCanonicalize.cpp - Canonicalize tapir loop indvars -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Canonicalize the induction variable of tapir loops. The IndVarSimplify pass
// does not always canonicalize induction variables. This pass does not modify
// any existing induction variables - instead, where it can infer trip counts,
// it will add a canonical induction variable. The primary induction variable of
// the loop would now become a secondary IV, while any secondary IV's that will
// remain unchanged.
//
// This pass is, in effect, more aggressive than IndVarSimplify since it will
// add induction variables to loops that IndVarSimplify ignores.
//
// The pass is intended to be run after IndVarSimplify during Kitsune's
// kit-prepare pipeline.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Transforms/IndVarCanonicalize.h"
#include "kitsune/Core/Diagnostics.h"
#include "kitsune/Core/LoopUtils.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"

#define DEBUG_TYPE "kit-indvars"

using namespace llvm;

namespace {

class IndVarCanonicalize {
protected:
  LoopInfo &li;
  ScalarEvolution &se;

protected:
  bool check(const Loop &loop);
  bool runOn(Loop &loop);

public:
  IndVarCanonicalize(LoopInfo &li, ScalarEvolution &se) : li(li), se(se) {}

  bool runOn(Function &f);
};

} // namespace

bool IndVarCanonicalize::runOn(Loop &loop) {
  LLVM_DEBUG(dbgs() << "kit-indvars: Running on loop '" << getName(loop)
                    << "'\n");

  // The loop is guaranteed to be in simplify form, so there is guaranteed to be
  // exactly one latch, and a preheader. We have also checked that the trip
  // count is computable and the loop has a unique non-dead-end exiting block.
  // This implies that the loop also has a unique non-dead-end exit block.
  BasicBlock *ph = loop.getLoopPreheader();
  BasicBlock *header = loop.getHeader();
  BasicBlock *latch = loop.getLoopLatch();
  BasicBlock *exitBlock = getUniqueNonDeadEndExitBlock(loop);

  const SCEV *scEC = se.getExitCount(&loop, latch);
  const SCEV *scTC = se.getTripCountFromExitCount(scEC, scEC->getType(), &loop);
  Type *type = scTC->getType();

  BasicBlock::iterator phTerm = ph->getTerminator()->getIterator();
  BasicBlock::iterator latchTerm = latch->getTerminator()->getIterator();

  // The loop trip count must be finite, so it should be computable before
  // entering the loop body.
  SCEVExpander scevExpander(se, /*name=*/"");
  assert(scevExpander.isSafeToExpandAt(scTC, &*phTerm));
  Value *tc = scevExpander.expandCodeFor(scTC, type, phTerm);

  Constant *zero = ConstantInt::get(type, 0, /*isSigned=*/false);
  Constant *one = ConstantInt::get(type, 1, /*isSigned=*/false);

  // Create a canonical induction variable.
  PHINode *civ =
      PHINode::Create(type, /*NumReservedValues=*/2, "civ", header->begin());

  // Create instructions to update the induction variable, and the comparison
  // instruction for the backedge.
  BinaryOperator *inc =
      BinaryOperator::Create(Instruction::Add, civ, one, "", latchTerm);
  CmpInst *cmp = new ICmpInst(latchTerm, CmpInst::ICMP_EQ, inc, tc, "");
  CondBrInst *br = CondBrInst::Create(cmp, exitBlock, header);
  br->setMetadata(LLVMContext::MD_loop, loop.getLoopID());

  // At this point, the backedge is conditional on the new induction variable.
  ReplaceInstWithInst(latch->getTerminator(), br);

  // Finalize the new canonical induction variable.
  civ->addIncoming(zero, ph);
  civ->addIncoming(inc, latch);

  return true;
}

bool IndVarCanonicalize::check(const Loop &loop) {
  if (!loop.isLoopSimplifyForm())
    return emitDiagnostic(loop, DiagID::ErrLoopNotSimplifyForm);

  // We need at least a primary induction variable that controls the loop. If
  // that is missing, the loop will not have a computable trip count, which is
  // required by later passes, so we bail early. In principle, we may be able to
  // compute a trip count in some cases even if a primary induction variable is
  // missing, but we leave that for future work.
  PHINode *iv = loop.getInductionVariable(se);
  if (!iv)
    return emitDiagnostic(loop, DiagID::ErrTapirLoopPrimaryIVMissing);

  // If a primary induction variable is found, we need to determine the trip
  // count in order to generate a canonical induction variable. For this to be
  // possible, we need exactly one exiting block. For loops with assertions, we
  // may more than one exiting block, but those will be "dead-ends", i.e. they
  // will always lead to an UnreachableInst.
  BasicBlock *exitingBlock = getUniqueNonDeadEndExitingBlock(loop);
  if (!exitingBlock)
    return emitDiagnostic(loop,
                          DiagID::ErrTapirLoopNoUniqueNonDeadEndExitingBlock);

  // The loop must have a computable trip count, otherwise we cannot generate a
  // canonical induction variable for it. The exit count is the number of times
  // the backedge is taken, so the trip count can usually be computed from it.
  const SCEV *exitCount = se.getExitCount(&loop, exitingBlock);
  const SCEV *tripCount = se.getTripCountFromExitCount(exitCount);
  if (isa<SCEVCouldNotCompute>(tripCount))
    return emitDiagnostic(loop, DiagID::ErrTapirLoopNoFiniteTripCount);

  // We have already checked that the loop has a unique non-dead-end exiting
  // block. This implies that the loop also has a unique non-dead-end exit
  // block. This is a sanity check in case something bizarre happens.
  assert(getUniqueNonDeadEndExitBlock(loop) &&
         "Loop has a unique non-dead-end exit block");

  return true;
}

bool IndVarCanonicalize::runOn(Function &f) {
  bool changed = false;

  for (Loop *loop : getTapirLoops(li)) {
    if (loop->getCanonicalInductionVariable())
      LLVM_DEBUG(dbgs() << "kit-indvars: Nothing to do for loop '"
                        << getName(*loop) << "'\n");
    else if (!check(*loop))
      exitOnError();
    else
      changed |= runOn(*loop);
  }

  return changed;
}

PreservedAnalyses IndVarCanonicalizePass::run(Function &f,
                                              FunctionAnalysisManager &am) {
  LoopInfo &li = am.getResult<LoopAnalysis>(f);
  ScalarEvolution &se = am.getResult<ScalarEvolutionAnalysis>(f);

  if (IndVarCanonicalize(li, se).runOn(f))
    return PreservedAnalyses::none();
  return PreservedAnalyses::all();
}
