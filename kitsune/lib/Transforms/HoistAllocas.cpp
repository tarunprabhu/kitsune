//===- HoistAllocas.cpp - Hoist allocas to the function entry block -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Hoist allocas to the start of the entry block of the function. This will
// hoist both alloca instructions and calls to the @llvm.kit.alloca intrinsic.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Transforms/HoistAllocas.h"
#include "kitsune/Core/InstUtils.h"

#define DEBUG_TYPE "kit-hoist-allocas"

using namespace llvm;

static bool shouldHoist(const Instruction &inst) {
  // If any operand of the instruction is an instruction, it is not safe to
  // hoist. In practice, we don't expect this to ever be the case, but better
  // safe than sorry.
  for (const Value *op : inst.operands())
    if (isa<Instruction>(op))
      return false;
  return true;
}

// Hoist calls to the kit.alloca intrinsic to the start of the function entry
// block. When we say "start of the function entry block", we mean that the
// instructions will be moved so they are immediately after the last alloca
// instruction in the entry block.
static bool hoistAllocaInsts(Function &f) {
  BasicBlock &entry = f.getEntryBlock();
  BasicBlock::iterator insertPt = entry.getFirstNonPHIOrDbgOrAlloca();

  // First, look for any allocas in the entry block that are after the first
  // non-alloca instruction.
  SmallVector<Instruction *> allocas;
  for (BasicBlock::iterator i = insertPt, e = entry.end(); i != e; ++i)
    if (isa<AllocaInst>(*i) && shouldHoist(*i))
      allocas.push_back(&*i);

  // Then, look for allocas in the rest of the function.
  Function::iterator entryIt = entry.getIterator();
  for (Function::iterator bb = ++entryIt, e = f.end(); bb != e; ++bb)
    for (Instruction &inst : *bb)
      if (isa<AllocaInst>(inst) && shouldHoist(inst))
        allocas.push_back(&inst);

  if (!allocas.empty()) {
    allocas[0]->moveBefore(insertPt);
    for (unsigned i = 1, e = allocas.size(); i < e; ++i)
      allocas[i]->moveAfter(allocas[i - 1]);
  }

  return allocas.size();
}

// Hoist calls to the kit.alloca intrinsic to the start of the function entry
// block. When we say "start of the function entry block", we mean that the
// instructions will be moved so they are immediately after the last alloca
// instruction in the entry block.
static bool hoistAllocaIntrs(Function &f) {
  // Just look for all calls in the function. Some of these may already be at
  // the start of the function entry block, but that's fine.
  SmallVector<Instruction *> calls;
  for (BasicBlock &bb : f)
    for (Instruction &inst : bb)
      if (isIntrinsicCall(inst, Intrinsic::kit_alloca) && shouldHoist(inst))
        calls.push_back(&inst);

  // Then, look for allocas in the rest of the function.
  BasicBlock &entry = f.getEntryBlock();
  BasicBlock::iterator insertPt = entry.getFirstNonPHIOrDbgOrAlloca();
  if (!calls.empty()) {
    calls[0]->moveBefore(insertPt);
    for (unsigned i = 1, e = calls.size(); i < e; ++i)
      calls[i]->moveAfter(calls[i - 1]);
  }

  return calls.size();
}

// Hoist alloca instructions and calls to the kit.alloca intrinsic to the start
// of the function entry block. When we say "start of the function entry block",
// we mean that the instructions will be moved so they are immediately after the
// last alloca instruction in the entry block.
static bool hoistAllocas(Function &f) {
  bool changed = false;
  changed |= hoistAllocaInsts(f);
  changed |= hoistAllocaIntrs(f);
  return changed;
}

PreservedAnalyses HoistAllocasPass::run(Function &f,
                                        FunctionAnalysisManager &am) {
  // This might invalidate alias analyses and MemorySSA, but everything else
  // should still be ok. We should fix this so we don't blindly invalidate
  // everything
  if (hoistAllocas(f))
    return PreservedAnalyses::none();
  return PreservedAnalyses::all();
}

bool EmbHoistAllocasPass::run(TTID tt, Function &devF, Module &hostM,
                              ModuleAnalysisManager &hostMAM) {
  return hoistAllocas(devF);
}
