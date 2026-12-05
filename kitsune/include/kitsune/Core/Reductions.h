//===- Reductions.h - Base types and utilities for reductions ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Base types and utilities for Kitsune's reduction support.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_REDUCTIONS_H
#define KITSUNE_CORE_REDUCTIONS_H

#include "kitsune/Core/Diagnostics.h"
#include "kitsune/Core/ReduceOp.h"
#include "kitsune/Core/ReduceStrategy.h"
#include "kitsune/Core/TTID.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace llvm {

class Constant;
class Function;
class Loop;
class LoopInfo;
class Module;
class Value;
class Type;

/// Information about a reduction obtained by parsing a call to Kitsune's reduce
/// intrinsic. This is tightly coupled with the call itself. If the call object
/// is erased, this object will no longer be valid.
class ReductionInfo {
public:
  static constexpr unsigned argNumTTID = 0;
  static constexpr unsigned argNumReduceOp = 1;
  static constexpr unsigned argNumDest = 2;
  static constexpr unsigned argNumValue = 3;
  static constexpr unsigned argNumStrategy = 4;
  static constexpr unsigned argNumElemSize = 5;
  static constexpr unsigned argNumUnit = 6;
  static constexpr unsigned argNumReducer = 7;
  static constexpr unsigned argNumExtra = 8;

public:
  CallInst *call = nullptr; ///< The call to a reduce intrinsic
  TTID tt;                  ///< The TTID of the tapir reduction loop
  ReduceOp reduceOp;        ///< The reduction operator
  ReduceStrategy strategy;  ///< The reduction strategy to use
  unsigned elemSize = 0;    ///< The size (in bytes) of the reduced result

public:
  ReductionInfo(CallInst *call);

  /// Get the operand corresponding to the tapir target in the call.
  Value *getTTV() const { return call->getArgOperand(argNumTTID); }

  /// Get the operand corresponding to the reduce operator in the call.
  Value *getReduceOpV() const { return call->getArgOperand(argNumReduceOp); }

  /// Get the destination of the reduction.
  Value *getDest() const { return call->getArgOperand(argNumDest); }

  /// Get the value being reduced in the call
  Value *getValue() const { return call->getArgOperand(argNumValue); }

  /// Get the strategy used to perform this reduction.
  Value *getStrategyV() const { return call->getArgOperand(argNumStrategy); }

  /// Get the operand corresponding to the element size in the call.
  Value *getElemSizeV() const { return call->getArgOperand(argNumElemSize); }

  /// Get the unit value for this reduction.
  Value *getUnit() const { return call->getArgOperand(argNumUnit); }

  /// Get the type of the value being reduced. This simply returns the type of
  /// the value being reduced. If we ever support pointer operands here, the
  /// result of this function will not be correct since we will almost
  /// certainly be reducing the pointee in such cases.
  Type *getType() const { return getValue()->getType(); }

  /// Get a type into which the result of the reduction can be stored. This will
  /// be the same as the type of the value being reduced if the value is not a
  /// pointer. If it is a pointer, an array of bytes of suitable size will be
  /// returned.
  Type *getResultBufferType() const;

  /// Get the overload types needed by this intrinsic. This is useful when
  /// creating an equivalent call to this intrinsic.
  SmallVector<Type *, 2> getOverloadTypes() const;

  /// Get the custom reducer for this reduction. This must only be called if the
  /// reduction is known to be a custom reduction.
  Value *getCustomReducer() const;

  /// Get the type of the reducer function. This is inferred from the types of
  /// the value and any extra arguments that might be provided.
  FunctionType *getCustomReducerType() const;

  /// Custom reducers will always be passed at least the destination and the
  /// value to be reduced. But the reducer may require additional arguments.
  /// This will return only those additional arguments.
  SmallVector<Value *, 0> getCustomReducerArgs() const;

  /// Check the uses of the destination of this reduction. The only uses of the
  /// destination in the reduction loop must be destinations of this, or other
  /// reductions. If the destination is used in more than one reduction call,
  /// the reduction operators must be identical. If any of these constraints are
  /// not satisfied, a diagnostic identifier will be returned. If the uses of
  /// the destination is valid, return std::nullopt.
  std::optional<DiagID> checkUsesOfDest(LoopInfo &li) const;
};

/// Type for a container that contains an info object for every reduction in an
/// entity.
using Reductions = SmallVector<ReductionInfo, 0>;

/// Collect the reductions in loop \p loop.
Reductions getReductions(Loop &loop);

/// Collect the reductions in a function.
Reductions getReductions(Function &f);

} // namespace llvm

#endif // KITSUNE_CORE_REDUCTIONS_H
