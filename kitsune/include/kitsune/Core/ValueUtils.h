//===- ValueUtils.h - Utilities for LLVM Value's ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities for LLVM values.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_VALUE_UTILS_H
#define KITSUNE_CORE_VALUE_UTILS_H

#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Support/TypeTraits.h"
#include "llvm/ADT/StringRef.h"

namespace llvm {

class BasicBlock;
class Function;
class Module;
class PHINode;
class Type;
class Value;

/// \addtogroup kitsune
/// @{

/// Get the module in which the given LLVM Value is contained. \p v must be an
/// Argument, BasicBlock, GlobalValue, or Instruction. In all other cases, this
/// will always return nullptr.
Module *getModule(Value &v);
const Module *getModule(const Value &v);

/// Get the function in which an LLVM Value is contained. The value must be an
/// Argument, BasicBlock, or Instruction. In all other cases, this will always
/// return nullptr.
Function *getFunction(Value &v);
const Function *getFunction(const Value &v);

/// If the given LLVM Value is an instruction, return the basic block in which
/// it is contained.
BasicBlock *getBasicBlock(Value &v);
const BasicBlock *getBasicBlock(const Value &v);

/// Return true if the given value has type `i1`, false otherwise.
bool isBool(const Value *v);
bool isBool(const Value &v);

/// Return true if the given value has type `i8`, false otherwise.
bool isInt8(const Value *v);
bool isInt8(const Value &v);

/// Return true if the given value has type `i16`, false otherwise.
bool isInt16(const Value *v);
bool isInt16(const Value &v);

/// Return true if the given value has type `i32`, false otherwise.
bool isInt32(const Value *v);
bool isInt32(const Value &v);

/// Return true if the given value has type `i64`, false otherwise.
bool isInt64(const Value *v);
bool isInt64(const Value &v);

/// Return true if the given value has type `float`, false otherwise.
bool isFloat(const Value *v);
bool isFloat(const Value &v);

/// Return true if the given value has type `double`, false otherwise.
bool isDouble(const Value *v);
bool isDouble(const Value &v);

/// Return true if the \p v has type `ptr`, false otherwise. This will return
/// true regardless of the address space of the pointer.
bool isPointer(const Value *v);
bool isPointer(const Value &v);

/// Return true if the \p v has type `ptr` in the given address space, false
/// otherwise.
bool isPointer(const Value *v, unsigned addrSpace);
bool isPointer(const Value &v, unsigned addrSpace);

/// Get the name of an LLVM Value. If the value does not have a name, a string
/// that matches how the value would be rendered in LLVM-IR is returned. If the
/// value is a function or global variable, this will be of the form `@<N>`
/// where \<N\> is a non-negative integer. If the value is an instruction, this
/// will be of the form `%<N>`.
///
/// \p v must be an Argument, BasicBlock, GlobalValue, or Instruction. It is an
/// error to pass any other value, such a Constant to this function.
std::string getName(const Value &v);

/// Check that the given value is a constant `false`.
bool isFalse(const Value *v);

/// Check that the given value is a constant `true`.
bool isTrue(const Value *v);

/// Check that the given value is a constant 0 of integer or floating point
/// type.
bool isZero(const Value *v);

/// Check that the given value is a constant 0 of the given type.
bool isZero(const Value *v, Type *ty);

/// Check that the given value is a constant 1 of integer type.
bool isIntOne(const Value *v);

/// Check that the given value is a constant 1 of the given type.
bool isIntOne(const Value *v, Type *ty);

/// Is the value \p v the increment of a canonical induction variable, \p iv.
/// Since canonical induction variables are always incremented by one, this
/// checks that \p inst is an add instruction where one operand is \p iv and the
/// other is 1.
bool isCanonicalIVIncr(Value &v, PHINode &iv);

/// Is the value \p an address space cast instruction from Kitsune's mobile
/// address space to the default address space.
bool isMobileToDefaultCast(const Value &v);

/// Utilities to convert LLVM Value's to C++ values.
/// @{

template <typename T, std::enable_if_t<std::can_convert_from_llvm_value_v<T> &&
                                           !std::is_enum_v<T>,
                                       int> = 0>
std::optional<T> fromValue(const Value &v);

template <typename T, std::enable_if_t<std::is_enum_v<T>, int> = 0>
std::optional<T> fromValue(const Value &v) {
  if (const auto *c = dyn_cast<Constant>(&v))
    return fromConstant<T>(*c);
  return std::nullopt;
}

/// @}

/// @}

} // namespace llvm

#endif // KITSUNE_CORE_VALUE_UTILS_H
