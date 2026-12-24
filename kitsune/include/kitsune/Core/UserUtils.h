//===- UserUtils.h - Kitsune-specific outlining utilities ------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities for User objects.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_USER_UTILS_H
#define KITSUNE_CORE_USER_UTILS_H

namespace llvm {

class BasicBlock;
class Function;
class LLVMContext;
class Module;
class User;

/// \addtogroup kitsune
/// @{

/// Get the LLVM context from a user. This is occasionally useful when using
/// macros.
LLVMContext &getContext(User &user);
LLVMContext &getContext(const User &user);

/// If the user \p user is an instruction, return the module containing the
/// instruction. Return nullptr if \p user is not an instruction, or if the
/// instruction is not contained within a module.
Module *getModule(User &user);
const Module *getModule(const User &user);

/// If the user \p user is an instruction, return the function containing the
/// instruction. Return nullptr if \p user is not an instruction, or if the
/// instruction is not contained within a function.
Function *getFunction(User &user);
const Function *getFunction(const User &user);

/// If the user \p user is an instruction, return the basic block containing the
/// instruction. Return nullptr if \p user is not an instruction, or if the
/// instruction is not contained within a function.
BasicBlock *getBasicBlock(User &user);
const BasicBlock *getBasicBlock(const User &user);

/// @}

} // namespace llvm

#endif // KITSUNE_CORE_USER_UTILS_H
