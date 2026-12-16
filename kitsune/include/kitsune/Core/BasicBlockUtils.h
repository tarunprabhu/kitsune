//===- BasicBlockUtils.h - Utilities for LLVM's Basic Blocks ---*- C++ -*--===//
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

#ifndef KITSUNE_CORE_BASIC_BLOCK_UTILS_H
#define KITSUNE_CORE_BASIC_BLOCK_UTILS_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Intrinsics.h"

namespace llvm {

class BasicBlock;
class CallInst;
class Function;
class Instruction;
class Module;
class PHINode;

/// \@addtogroup kitsune
/// @{

/// Get the module containing the function that contains a basic block, or
/// nullptr, if the basic block is not in a function, or if the function
/// containing it is not in a module.
Module *getModule(BasicBlock &bb);
const Module *getModule(const BasicBlock &bb);

/// Get the function containing the basic block, or nullptr if the basic block
/// is not in a function. Although there is a BasicBlock::getParent() method,
/// this is sometimes useful in templates and macro expansions.
Function *getFunction(BasicBlock &bb);
const Function *getFunction(const BasicBlock &bb);

/// Get the name of a basic block. If the basic block is unnamed, a string of
/// the form `%<N>` will be returned. This is how the basic block might appear
/// in human-readable LLVM-IR.
std::string getName(const BasicBlock &bb);

/// Return true if BOTH the following conditions hold:
///
///    - \p bb is in a function
///    - \p bb is the entry block of that function
bool isEntryBlock(const BasicBlock &bb);

/// Return true if BOTH the following conditions hold:
///
///   - The basic block \p bb has no predecessors
///   - \p bb has no successors
///
/// See also \ref isOrphaned
bool isDisconnected(const BasicBlock &bb);

/// Return true if the basic block \p bb has no predecessors. It may or may not
/// have any successors. See also \ref isDisconnected
bool isOrphaned(const BasicBlock &bb);

/// Return true if the basic block \p bb is a dead-end. \p bb is a dead-end if
/// either of the following is true:
///
///   - The terminator of \p bb is an UnreachableInst.
///
///   - The terminator of \p bb is an unconditional branch, and the sole
///     successor of \p bb is a dead-end.
///
bool isDeadEnd(const BasicBlock &bb);

/// If the basic block has a since PHI node, return it, otherwise return
/// nullptr.
PHINode *getUniquePHI(BasicBlock &bb);

/// Get the first instruction in the basic block \p bb that is not a PHINode or
/// AllocaInst. \p bb must not be empty, i.e. it must have a terminator.
Instruction *getFirstNonPHIOrAlloca(BasicBlock &bb);

/// Get all calls to the intrinsic \p intr in a basic block.
SmallVector<CallInst *, 0> getCalls(BasicBlock &bb, Intrinsic::ID intr);

/// Get the unique call to the intrinsic \p intr in the basic block \p bb. If a
/// unique call is not present, i.e. if the intrinsic is never called, or if
/// there is more than one call to the intrinsic, return nullptr.
std::optional<CallInst *> getUniqueCall(BasicBlock &bb, Intrinsic::ID intr);

/// Erase all instructions in the basic block for which the predicate
/// \p predicate is true. Returns true if at least one instruction was erased,
/// false otherwise.
bool eraseInstsIf(BasicBlock &bb, std::function<bool(const Instruction &)>);

/// @}

} // namespace llvm

#endif // KITSUNE_CORE_BASIC_BLOCK_UTILS_H
