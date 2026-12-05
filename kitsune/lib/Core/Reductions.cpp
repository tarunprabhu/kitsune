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
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"

using namespace llvm;

template <typename T>
static std::optional<T> fromConstantOp(CallInst *call, unsigned argNo) {
  return fromConstant<T>(*cast<Constant>(call->getArgOperand(argNo)));
}

ReductionInfo::ReductionInfo(CallInst *call) : call(call) {
  tt = *fromConstantOp<TTID>(call, argNumTTID);
  reduceOp = *fromConstantOp<ReduceOp>(call, argNumReduceOp);
  strategy = *fromConstantOp<ReduceStrategy>(call, argNumStrategy);
  elemSize = *fromConstantOp<unsigned>(call, argNumElemSize);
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

std::optional<DiagID> ReductionInfo::checkUsesOfDest(LoopInfo &li) const {
  Value *dest = getDest();
  Loop &loop = *getLoopFor(*call, li);
  Loop &root = *getOutermostTapirLoopInNest(loop);

  SmallVector<Instruction *, 1> uses;
  for (const Use &u : dest->uses())
    if (auto *inst = dyn_cast<Instruction>(u.getUser()))
      if (isInLoop(*inst, root, li))
        uses.push_back(inst);

  if (uses.size() == 1)
    return std::nullopt;

  for (Instruction *inst : uses) {
    auto *call = dyn_cast<CallInst>(inst);
    if (!call || call->getIntrinsicID() != Intrinsic::kit_reduce)
      return DiagID::ErrReduceDestUsedInLoop;

    // At this point, the instruction is a reduce intrinsic.
    const ReductionInfo redxn(call);
    if (redxn.getValue() == dest || redxn.getUnit() == dest ||
        redxn.getCustomReducer() == dest)
      return DiagID::ErrReduceDestUsedInLoop;

    SmallVector<Value *, 0> extraArgs = redxn.getCustomReducerArgs();
    for (Value *arg : extraArgs)
      if (arg == dest)
        return DiagID::ErrReduceDestUsedInLoop;
  }

  // If the destination of a reduction is used in two different reductions in
  // the loop, the two reductions must have the same operator.
  SmallSet<ReduceOp, 1> reduceOpsForDest;
  for (Instruction *use : uses)
    if (auto *call = dyn_cast<CallInst>(use))
      if (call->getIntrinsicID() == Intrinsic::kit_reduce)
        reduceOpsForDest.insert(ReductionInfo(call).reduceOp);
  if (reduceOpsForDest.size() > 1)
    return DiagID::ErrReduceDestMultipleOps;

  return std::nullopt;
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
