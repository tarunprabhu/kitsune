//===- InstUtils.h - Utilities for LLVM instructions -----------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities for LLVM instructions.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_INST_UTILS_H
#define KITSUNE_CORE_INST_UTILS_H

#include "kitsune/Core/IntrinsicKinds.h"
#include "kitsune/Core/Reductions.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

namespace llvm {

class BasicBlock;
class BinaryOperator;
class CallBase;
class Instruction;
class LLVMContext;
class Module;
class PHINode;
class Value;

/// \addtogroup kitsune
/// @{

/// Get the LLVM context from an instruction. This is useful when generating
/// code from tablegen macros.
LLVMContext &getContext(const Instruction &inst);

/// Get the module containing the instruction, or nullptr if the instruction is
/// not contained in a function, or the containing function is not in a module.
Module *getModule(Instruction &inst);
const Module *getModule(const Instruction &inst);

/// Get the function containing the instruction, or nullptr if the instruction
/// is not part of a function. Although instructions have a getFunction() method
/// that returns this, these utilities are both more readable, and potentially
/// useful in macro definitions.
Function *getFunction(Instruction &inst);
const Function *getFunction(const Instruction &inst);

/// Get the basic block containing the instruction, or nullptr if the
/// instruction is not part of a basic block. Although instructions have a
/// getParent() method that returns this, these utilities are both more
/// readable, and potentially useful in macro definitions.
BasicBlock *getBasicBlock(Instruction &inst);
const BasicBlock *getBasicBlock(const Instruction &inst);

/// Get the name of an instruction. If the global is unnamed, a string of the
/// form `%<N>` will be returned. This is how the instruction would appear in
/// human-readable LLVM-IR.
std::string getName(const Instruction &inst);

/// Get the class name of the given instruction. This will be a string literal
/// representing the C++ name of the concrete class of the instruction. For
/// instance, "BinaryOperator", "ICmpInst", "FCmpInst", "DetachInst" etc.
StringRef getInstClassName(const Instruction &inst);

/// Get the \p i th argument operand in the call instruction \p call, or nullptr
/// if such an argument does not exist. \p i is 0-indexed.
Value *getArgOperandOrNull(const CallBase &call, unsigned i);

/// Get the number of non-variadic arguments in \p call. The callee need not be
/// a variadic function. \p call must be a direct call.
unsigned getNumNonVariadicArgs(const CallBase &call);

/// From a call to a variadic function, get the variadic arguments. If the call
/// is to a non-variadic function, returns an empty list. \p call must be a
/// direct call.
SmallVector<Value *, 0> getVariadicArgs(const CallBase &call);

/// Get the index of the operand matching \p v in instruction \p inst, or -1 if
/// if none of the operands of \p inst are \p v.
int getOperandIndex(const Instruction &inst, Value *v);

/// Replace all operands in the instruction \p inst that are not equal to
/// \p match with \p v. When matching the operands, this will only check for the
/// exact same pointer value - no equivalence checks will be performed. Return
/// true if at least one operand was replaced, false otherwise. The type of \p v
/// must be the same as the type of any operand being replaced. A type mismatch
/// will result in a catastrophic error.
///
/// This is most useful in instructions with two operands where one of the
/// operands is to be replaced.
bool replaceNonMatchingOperands(Instruction &inst, Value *match, Value *v);

/// Replace all operands in the instruction \p inst that are equal to \p match
/// with \p newOp. When matching the operands, this will only check for the
/// exact same pointer value - no equivalence checks will be performed. Return
/// true if at least one operand was replaced, false otherwise. The type of \p v
/// must be the same as the type of any operand being replaced. A type mismatch
/// will result in a catastrophic error.
///
/// This is most useful in instructions with two operands where one of the
/// operands is to be replaced.
bool replaceMatchingOperands(Instruction &inst, Value *match, Value *v);

/// Get the operand in the instruction \p inst that is not equal to \p match.
/// If neither operand matches \p match, return \p nullptr.
Value *getNonMatchingOperand(BinaryOperator &binOp, Value *match);

/// Get the successor of the instruction that does not match the given basic
/// block. If the instruction does not have exactly two successors, returns
/// nullptr.
BasicBlock *getNonMatchingSuccessor(Instruction &inst, BasicBlock *bb);

/// Replace the strategy in a call to Kitsune's reduce intrinsic. Always return
/// true.
bool replaceStrategy(Instruction &inst, ReduceStrategy newStrategy);

/// Is the instruction a call to the given intrinsic.
bool isIntrinsicCall(const Instruction &inst, Intrinsic::ID id);

/// If the calleee in \p call is a Kitsune intrinsic, returns its kind. If a
/// kind could not be determined, or if the call does not call a
/// Kitsune-specific intrinsic, return KitIntrKind::Unknown.
KitIntrKind getKitIntrKind(const CallInst &call);

/// @}

} // namespace llvm

#endif // KITSUNE_CORE_INST_UTILS_H
