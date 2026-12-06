//===- Reductions.cpp - Base types and utilities for reduction support ----===//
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

#include "kitsune/Core/Reductions.h"
#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/FuncUtils.h"
#include "kitsune/Core/LoopUtils.h"
#include "kitsune/Core/ValueUtils.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"

using namespace llvm;

ReductionInfo::ReductionInfo(CallInst *call) : call(call) {
  tt = *fromValue<TTID>(*call->getArgOperand(argNumTTID));
  reduceOp = *fromValue<ReduceOp>(*call->getArgOperand(argNumOp));
  strategy = *fromValue<ReduceStrategy>(*call->getArgOperand(argNumStrategy));
  elemSize = *fromValue<unsigned>(*call->getArgOperand(argNumElemSize));
}

SmallVector<Type *, 2> ReductionInfo::getOverloadTypes() const {
  Type *type = getValue()->getType();
  SmallVector<Type *, 1> overloadTypes = {type};
  if (Value *reducer = getCustomReducer())
    overloadTypes.push_back(reducer->getType());
  for (Value *arg : getCustomReducerArgs())
    overloadTypes.push_back(arg->getType());
  return overloadTypes;
}

Type *ReductionInfo::getResultBufferType() const {
  Type *type = getType();
  if (!isa<PointerType>(type))
    return type;

  LLVMContext &ctx = type->getContext();
  Type *i8 = Type::getInt8Ty(ctx);
  return ArrayType::get(i8, elemSize);
};

Value *ReductionInfo::getCustomReducer() const {
  if (reduceOp == ReduceOp::Custom)
    return call->getArgOperand(argNumReducer);
  return nullptr;
}

FunctionType *ReductionInfo::getCustomReducerType() const {
  LLVMContext &ctx = call->getContext();
  Type *voidTy = Type::getVoidTy(ctx);
  SmallVector<Type *, 2> params = {getDest()->getType(), getValue()->getType()};
  for (Value *arg : getCustomReducerArgs())
    params.push_back(arg->getType());
  return FunctionType::get(voidTy, params, /*isVarArg=*/false);
}

SmallVector<Value *, 0> ReductionInfo::getCustomReducerArgs() const {
  SmallVector<Value *, 0> extra;
  for (unsigned i = argNumExtra; i < call->arg_size(); ++i)
    extra.push_back(call->getArgOperand(i));
  return extra;
}

Reductions llvm::getReductions(Loop &loop) {
  Reductions redxns;
  for (CallInst *call : getCalls(loop, Intrinsic::kit_reduce))
    redxns.emplace_back(call);
  return redxns;
}

Reductions llvm::getReductions(Function &f) {
  Reductions redxns;
  for (CallInst *call : getCalls(f, Intrinsic::kit_reduce))
    redxns.emplace_back(call);
  return redxns;
}
