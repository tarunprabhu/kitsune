//===- ReduceOp.h - The core ReduceOp enum ----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The core reduction operation enum.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_REDUCE_OP_H
#define KITSUNE_CORE_REDUCE_OP_H

#include "kitsune/Support/FromInt.h"
#include "kitsune/Support/ToString.h"
#include "llvm/IR/Instructions.h"

namespace llvm {

class Value;

/// \addtogroup kitsune
/// @{

/// The supported builtin reduction operators. We have signed, unsigned, and
/// floating point variants of these operators in order to match the builtin
/// reduction operators supported by LLVM's AtomicRMW instruction. Those, in
/// turn,  are a superset of those provided by NVIDIA and AMD GPU's. We provide
/// support for a few additional reduction operations, in addition to fully
/// custom reductions that are unlikely to have native hardware support.
///
/// NOTE: Do not change the numerical values of these enumerations. While they
/// are largely arbitrary, many tests explicitly look for them. If they are
/// changed, a large number of tests may have to updated, and this is not at all
/// worth it.
///
/// Some numerical values are deliberately missing. This has been done to
/// accomodate "related" operators that we may support in the future. For
/// instance, the bitwise operators have values 1, 2, and 3, but 4 is currently
/// unused. This is to accomodate a NAND reduction that we may support in the
/// future. A bit of grouping is nice, and it doesn't cost us anything to leave
/// some empty slots.
enum class ReduceOp : uint32_t {
  Custom = 0,       ///< Custom (requires separate reducer function)
  And = 1,          ///< Bitwise AND
  Or = 2,           ///< Bitwise OR
  Xor = 3,          ///< Bitwise XOR
  Add = 5,          ///< Integer addition
  FAdd = 6,         ///< Floating point addition
  Mul = 7,          ///< Integer multiplication
  FMul = 8,         ///< Floating point multiplication
  Sub = 9,          ///< Integer subtraction
  FSub = 10,        ///< Floating point subtraction
  FMax = 16,        ///< Equivalent to the llvm.maxnum intrinsic with nsz flag
  FMaximum = 17,    ///< Equivalent to the llvm.maximum intrinsic
  FMaximumNum = 18, ///< Equivalent to the llvm.maximumnum intrinsic
  FMin = 20,        ///< Equivalent to the llvm.minnum intrinsic with nsz flag
  FMinimum = 21,    ///< Equivalent to the llvm.minimum intrinsic
  FMinimumNum = 22, ///< Equivalent to the llvm.minimumnum intrinsic
  SMax = 24,        ///< Maximum of two signed integers
  SMin = 25,        ///< Minimum of two signed integers
  UMax = 26,        ///< Maximum of two unsigned integers
  UMin = 27,        ///< Minimum of two unsigned integers
};

/// Assume that a reduction over N values a0, a1, ..., aN is being performed
/// with the reduction operator being +. The equation below shows how this may
/// be expressed.
///
///     r = r0 + a0 + a1 + a2 + a3 + ... + aN
///
/// Here, r is the final result, r0 is the initial value of the final result.
///
/// When parallelizing reductions, what we are doing is essentially dividing up
/// the values being reduced across some number of "threads" or "workers" that
/// will each reduce a subset of the values. Each of these will then accumulate
/// these contributions into the final result. In the example above, this is
/// equivalent to the following:
///
///     r = r0 + (a0 + a1) + (a2 + a3) + ...
///
/// Here, we assume that each thread will reduce a pair of values, which we have
/// grouped using the parenthesis. In this case, the operator for each of these
/// "local" reductions is the same as the original operator. However, for some
/// operators, this is not the case. Assume that the reduction operator is -:
///
///     r = r0 - a0 - a1 - a2 - a3 - ...
///
/// In this case, once we group the values being reduced as we did for +, we get
///
///     r = r0 - (a0 + a1) - (a2 + a3) - ...
///
/// Note here, that the "local" reduction operator is different from the
/// original.
///
/// Given an operator \p op, this will return the local reduction operator.
ReduceOp getLocalReduceOpFor(ReduceOp op);
Value *getLocalReduceOpFor(const Value &op);

/// Get the unit value with type \p ty for a reduction operator \p op.
Constant *getUnitValue(ReduceOp op, Type *ty, bool isSigned = false);

/// Get an AtomicRMWInst::BinOp corresponding to a reduction operator, if one
/// exists. Otherwise, return std::nullopt.
std::optional<AtomicRMWInst::BinOp> getAtomicOp(ReduceOp op);

/// @}

} // namespace llvm

#endif // KITSUNE_CORE_REDUCE_OP_H
