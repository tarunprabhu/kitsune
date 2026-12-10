//===- TypeUtils.h - Helper functions for LLVM types -----------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities for LLVM types.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_TYPE_UTILS_H
#define KITSUNE_CORE_TYPE_UTILS_H

#include "kitsune/Shared/TypeTraits.h"
#include "kitsune/Support/TypeTraits.h"
#include "llvm/IR/DerivedTypes.h"

namespace llvm {

/// \addtogroup kitsune
/// @{

/// Is the type a primitive type. Currently, only integer and floating pointer
/// types are considered to be primitive.
bool isPrimitiveTy(Type *ty);

/// Is the type an array of bytes.
bool isByteArrayTy(Type *ty);

/// Is the type a mobile pointer.
bool isMobileTy(Type *ty);

/// Get mobile pointer type.
PointerType *getMobileTy(LLVMContext &ctx);

/// Get the type of an array with \p size bytes.
ArrayType *getByteArrayType(LLVMContext &ctx, unsigned size);

/// Get the LLVM type for a given C++ type. This only works for primitive and
/// pointer types. This cannot be used for struct/class types. However, pointers
/// to struct's or classes are allowed.
template <typename T, std::enable_if_t<!std::is_pointer_v<T>, int> = 0>
Type *getLLVMTypeFor(LLVMContext &ctx);

template <typename T, std::enable_if_t<std::is_pointer_v<T>, int> = 0>
Type *getLLVMTypeFor(LLVMContext &ctx) {
  return PointerType::getUnqual(ctx);
}

/// Get the type of the byte array that would be obtained by serializing the
/// type \p type.
template <typename T, std::enable_if_t<std::is_interop_v<T>, int> = 0>
ArrayType *getLLVMByteArrayTypeFor(LLVMContext &ctx) {
  return ArrayType::get(Type::getInt8Ty(ctx), sizeof(T));
}

/// Get a short name for the type. This is only available for primitive types,
/// i.e. integers and floating point types. The returned name will be of the
/// form "[i|f]<N>" where the first character will be 'i' for integer types,
/// and 'f' for pointer types. '<N>' is the bit-width of the type with booleans
/// always having a bitwidth of 1. It is an error to pass a non-primitive type
/// to this method.
std::string getShortName(Type *ty);

/// @}

} // namespace llvm

#endif // KITSUNE_CORE_TYPE_UTILS_H
