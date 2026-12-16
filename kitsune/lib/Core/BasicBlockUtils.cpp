//===- BasicBlockUtils.cpp - Utilities for LLVM's Basic Blocks ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities for LLVM's Basic Blocks.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/BasicBlockUtils.h"
#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/ValueUtils.h"
#include "kitsune/Support/ContainerUtils.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Instructions.h"

using namespace llvm;

Module *llvm::getModule(BasicBlock &bb) {
  if (Function *f = bb.getParent())
    return f->getParent();
  return nullptr;
}

const Module *llvm::getModule(const BasicBlock &bb) {
  if (const Function *f = bb.getParent())
    return f->getParent();
  return nullptr;
}

Function *llvm::getFunction(BasicBlock &bb) { return bb.getParent(); }

const Function *llvm::getFunction(const BasicBlock &bb) {
  return bb.getParent();
}

std::string llvm::getName(const BasicBlock &bb) {
  if (bb.hasName())
    return bb.getName().str();

  std::string buf;
  raw_string_ostream os(buf);

  bb.printAsOperand(os, /*PrintType=*/false, getModule(bb));
  return buf;
}

bool llvm::isEntryBlock(const BasicBlock &bb) {
  if (const Function *f = getFunction(bb))
    if (&f->getEntryBlock() == &bb)
      return true;
  return false;
}

bool llvm::isDisconnected(const BasicBlock &bb) {
  assert(bb.hasTerminator() && "Basic block has a terminator");
  return pred_size(&bb) == 0 && succ_size(&bb) == 0;
}

bool llvm::isOrphaned(const BasicBlock &bb) { return pred_size(&bb) == 0; }

bool llvm::isDeadEnd(const BasicBlock &bb) {
  assert(bb.hasTerminator() && "Basic block has a terminator");
  const Instruction *term = bb.getTerminator();
  if (isa<UnreachableInst>(term))
    return true;
  else if (isa<UncondBrInst>(*term))
    return isDeadEnd(**succ_begin(&bb));
  else
    return false;
}

PHINode *llvm::getUniquePHI(BasicBlock &bb) {
  iterator_range<BasicBlock::phi_iterator> phis = bb.phis();
  if (std::distance(phis.begin(), phis.end()) == 1)
    return &*phis.begin();
  return nullptr;
}

SmallVector<CallInst *, 0> llvm::getCalls(BasicBlock &bb, Intrinsic::ID intr) {
  SmallVector<CallInst *, 0> calls;
  for (Instruction &inst : bb)
    if (CallInst *call = dyn_cast<CallInst>(&inst))
      if (call->getIntrinsicID() == intr)
        calls.push_back(call);
  return calls;
}

std::optional<CallInst *> llvm::getUniqueCall(BasicBlock &bb,
                                              Intrinsic::ID intr) {
  return getUniqueElem(getCalls(bb, intr));
}

Instruction *llvm::getFirstNonPHIOrAlloca(BasicBlock &bb) {
  // We cannot simply use BasicBlock::getFirstNonPHIOrAlloca because that method
  // assumes that basic blocks that are not the function entry blocks do not
  // contain alloca's.
  for (Instruction &inst : bb)
    if (!isa<PHINode>(inst) && !isa<AllocaInst>(inst))
      return &inst;
  return nullptr;
}

bool llvm::eraseInstsIf(BasicBlock &bb,
                        std::function<bool(const Instruction &)> predicate) {
  SmallVector<Instruction *, 0> toErase;
  for (Instruction &inst : bb)
    if (predicate(inst))
      toErase.push_back(&inst);

  for (Instruction *inst : toErase)
    inst->eraseFromParent();

  return toErase.size();
}
