//===- Verifier.cpp - Interface for Kitsune-specific verifiers ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Kitsune-specific verifiers
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/Verifier.h"
#include "ArgAttrsImpl.h"
#include "AttrsImpl.h"
#include "FuncAttrsImpl.h"
#include "GVAttrsImpl.h"
#include "InstAttrsImpl.h"
#include "LoopAttrsImpl.h"
#include "ModuleAttrsImpl.h"
#include "VerifierImpl.h"
#include "kitsune/Core/Attrs.h"
#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/IntrinsicUtils.h"
#include "kitsune/Core/LoopUtils.h"
#include "kitsune/Core/Reductions.h"
#include "kitsune/Core/TTUtils.h"
#include "kitsune/Core/ValueUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"

using namespace llvm;

KitVerifier &KitVerifier::verify(const Argument &a) {
  for (const MDNode &attr : detail::attrs(a))
    detail::verifyAttr(*this, a, detail::getRawAttrName(attr));
  return *this;
}

KitVerifier &KitVerifier::verify(const Function &f) {
  for (const MDNode &attr : detail::attrs(f))
    detail::verifyAttr(*this, f, detail::getRawAttrName(attr));

  for (const Argument &a : f.args())
    verify(a);

  // Functions without a body may have attributes that must be verified. The
  // same for the arguments. But don't bother with anything else.
  if (!f.size())
    return *this;

  DominatorTree dt(const_cast<Function &>(f));
  LoopInfo li(dt);
  Analyses analyses = {dt, li};

  for (const_inst_iterator i = inst_begin(f), e = inst_end(f); i != e; ++i)
    verify(*i, analyses);

  for (const Loop *loop : li)
    for (const MDNode &attr : detail::attrs(*loop))
      detail::verifyAttr(*this, *loop, detail::getRawAttrName(attr));

  return *this;
}

KitVerifier &KitVerifier::verify(const GlobalAlias &g) {
  // Nothing Kitsune-specific to be done here.
  return *this;
}

KitVerifier &KitVerifier::verify(const GlobalIFunc &g) {
  // Nothing Kitsune-specific to be done here.
  return *this;
}

KitVerifier &KitVerifier::verify(const GlobalVariable &g) {
  for (const MDNode &attr : detail::attrs(g))
    detail::verifyAttr(*this, g, detail::getRawAttrName(attr));
  return *this;
}

KitVerifier &KitVerifier::verifyIntrAlloca(const CallBase &call) {
  Value *sizeArg = call.getArgOperand(1);
  Value *initArg = call.getArgOperand(2);
  Type *initType = initArg->getType();
  int size = *fromValue<int>(*sizeArg);

  // We do not allow creation of zero-sized allocas. If the initializer is of
  // pointer type, no checks of the size will be performed, so we do it
  // explicitly.
  check(size > 0, DiagID::ErrAllocaInvalidSize, size, getName(call));

  // If a pointer to the initializer has been provided, we can't check anything
  // at compile-time.
  if (!isa<PointerType>(initType)) {
    const DataLayout &dl = call.getDataLayout();
    int initSize = dl.getTypeSizeInBits(initType) / 8;

    check(size == initSize, DiagID::ErrAllocaMismatchSize, getName(call));
  }

  return *this;
}

KitVerifier &KitVerifier::verifyIntrMobileInit(const CallBase &call) {
  auto isSupportedScalar = [](Type *ty) {
    return ty->isIntegerTy(1) || ty->isIntegerTy(8) || ty->isIntegerTy(16) ||
           ty->isIntegerTy(32) || ty->isIntegerTy(64) || ty->isFloatTy() ||
           ty->isDoubleTy();
  };

  LLVMContext &ctx = call.getContext();
  Type *i32 = Type::getInt32Ty(ctx);
  Type *initTy = call.getArgOperand(3)->getType();
  unsigned numArgs = call.arg_size();
  switch (numArgs) {
  case 4:
    if (initTy->isPointerTy())
      check(false, DiagID::ErrMobileInitExpectSize, getName(call), *i32);
    else
      check(isSupportedScalar(initTy), DiagID::ErrMobileInitUnsupportedType,
            *initTy, call);
    break;
  case 5:
    check(initTy->isPointerTy(), DiagID::ErrMobileInitExpectPointer,
          getName(call));
    check(isInt32(call.getArgOperand(4)), DiagID::ErrMobileInitExpectSize,
          getName(call), *i32);
    break;
  default:
    check(false, DiagID::ErrNumCallArgs, call, initTy->isPointerTy() ? 5 : 4,
          numArgs);
    break;
  }
  return *this;
}

KitVerifier &KitVerifier::verifyIntrReduce(const CallBase &call) {
  Value *opV = call.getArgOperand(ReductionInfo::argNumOp);
  Value *strategyV = call.getArgOperand(ReductionInfo::argNumStrategy);
  Value *size = call.getArgOperand(ReductionInfo::argNumElemSize);
  Value *reducerV = getArgOperandOrNull(call, ReductionInfo::argNumReducer);

  auto op = fromValue<ReduceOp>(*opV);
  check(op.has_value(), DiagID::ErrReduceOpUnknown, *opV);

  auto strategy = fromValue<ReduceStrategy>(*strategyV);
  check(strategy.has_value(), DiagID::ErrReduceStrategyUnknown, *strategyV);

  check(fromValue<int>(*size) > 0, DiagID::ErrReduceElemSizeInvalid, *size);

  if (op != ReduceOp::Custom)
    check(!reducerV, DiagID::ErrReduceBuiltinReducer);
  else
    check(reducerV, DiagID::ErrReduceMissingReducer);

  // A custom reducer may have been passed as an argument to the function
  // containing this call. There is no guarantee that it can be cast to a
  // Function, but that is permitted.
  Function *reducer = dyn_cast_or_null<Function>(reducerV);
  if (!reducer)
    return *this;

  LLVMContext &ctx = call.getContext();
  Type *ptr = PointerType::getUnqual(ctx);

  FunctionType *reducerTy = reducer->getFunctionType();
  unsigned numParams = reducerTy->getNumParams();
  StringRef reducerName = reducer->getName();

  check(reducerTy->getReturnType()->isVoidTy(), DiagID::ErrReducerReturnType,
        reducerName);
  if (numParams < 2) {
    check(false, DiagID::ErrReducerMinArgs, reducerName);
    return *this;
  }

  Argument *destArg = reducer->getArg(0);
  check(destArg->getType()->isPointerTy(), DiagID::ErrReducerTypeMismatch,
        reducerName, 1, *ptr);

  Value *unit = call.getArgOperand(ReductionInfo::argNumUnit);
  Type *unitTy = unit->getType();
  Argument *valArg = reducer->getArg(1);
  check(valArg->getType() == unit->getType(), DiagID::ErrReducerTypeMismatch,
        reducerName, 2, *unitTy);

  unsigned numArgs = call.arg_size();
  bool hasExtraArgs = numArgs > ReductionInfo::argNumExtra;
  if (hasExtraArgs) {
    unsigned numExtraFunc = numParams - 2;
    unsigned numExtraCall = numArgs - ReductionInfo::argNumExtra;
    if (numExtraCall != numExtraFunc) {
      check(false, DiagID::ErrReducerNumParams, reducerName, numExtraCall + 2,
            numParams);
    } else {
      for (unsigned i = 2, j = ReductionInfo::argNumExtra; i < numParams;
           ++i, ++j) {
        Type *paramTy = reducerTy->getParamType(i);
        Type *argTy = call.getArgOperand(j)->getType();
        check(paramTy == argTy, DiagID::ErrReducerTypeMismatch, reducerName,
              i + 1, *argTy);
      }
    }
  } else {
    check(numParams == 2, DiagID::ErrReducerNumParams, reducerName, 2,
          numParams);
  }

  return *this;
}

KitVerifier &KitVerifier::verifyIntrWarpIdOrLane(const CallBase &call) {
  Value *dimsV = call.getArgOperand(1);
  unsigned dims = *fromConstant<unsigned>(cast<Constant>(*dimsV));

  check(dims > 0 && dims < 4, DiagID::ErrGPUDimensionsNotInRange, dims);

  return *this;
}

KitVerifier &KitVerifier::verify(const CallBase &call) {
  Intrinsic::ID id = call.getIntrinsicID();
  if (isKitIntrinsic(id)) {
    std::optional<TTID> tt = getTTIDFromKitIntrCall(call);
    if (!tt.has_value())
      check(false, DiagID::ErrKitIntrNoTTID);
    else if (isKitIntrinsicCPU(id))
      check(isCPUTT(*tt), DiagID::ErrKitIntrTTIDNotCPU);
    else if (isKitIntrinsicGPU(id))
      check(isGPUTT(*tt), DiagID::ErrKitIntrTTIDNotGPU);
  }

  switch (call.getIntrinsicID()) {
  case Intrinsic::kit_alloca: return verifyIntrAlloca(call);
  case Intrinsic::kit_gpu_register_devcode_end:
    if (std::optional<TTID> tt = getTTIDFromKitIntrCall(call))
      check(*tt == TTID::Cuda, DiagID::ErrKitIntrWrongTTID, TTID::Cuda);
    return *this;
  case Intrinsic::kit_gpu_warp_id:
  case Intrinsic::kit_gpu_warp_lane: return verifyIntrWarpIdOrLane(call);
  case Intrinsic::kit_mobile_init: return verifyIntrMobileInit(call);
  case Intrinsic::kit_reduce: return verifyIntrReduce(call);
  default: return *this;
  }
}

KitVerifier &KitVerifier::verify(const Instruction &inst,
                                 const Analyses &analyses) {
  for (const MDNode &attr : detail::attrs(inst))
    detail::verifyAttr(*this, inst, detail::getRawAttrName(attr));

  if (std::optional<TTID> tti = getTargetAttr(inst))
    if (Loop *loop = getTapirLoopFor(inst, analyses.li))
      if (std::optional<TTID> ttl = getTargetAttr(*loop))
        check(tti == ttl, DiagID::ErrAttrInstLoopTargetMismatch, *tti, *ttl);

  if (const auto *call = dyn_cast<CallBase>(&inst))
    return verify(*call);
  return *this;
}

KitVerifier &KitVerifier::verify(const Module &m) {
  for (const Function &f : m.functions())
    verify(f);

  for (const GlobalAlias &g : m.aliases())
    verify(g);

  for (const GlobalIFunc &ifunc : m.ifuncs())
    verify(ifunc);

  for (const GlobalVariable &g : m.globals())
    verify(g);

  for (const MDNode &attr : detail::attrs(m))
    detail::verifyAttr(*this, m, detail::getRawAttrName(attr));

  // Some checks of "related" attributes cannot be reasonably added to the
  // verifier of either attribute. Do those here.

  // There can be at most one global variable containing device code per
  // tapir target.
  SmallDenseMap<TTID, unsigned> dcGlobals(4);
  for (const GlobalVariable &g : m.globals())
    if (std::optional<TTID> tt = getDeviceCodeAttr(g))
      ++dcGlobals[*tt];

  for (const auto &[tt, n] : dcGlobals)
    check(n <= 1, DiagID::ErrTooManyDeviceCodeGlobals, tt);

  // If a global variable containing bitcode exists, then a corresponding global
  // containing device code must also exist. The reverse is not true. Once the
  // device code has been generated, the global containing bitcode is removed.
  SmallDenseMap<TTID, unsigned> bcGlobals(4);
  for (const GlobalVariable &g : m.globals())
    if (std::optional<TTID> tt = getBitCodeAttr(g))
      ++bcGlobals[*tt];

  for (const auto &[tt, n] : bcGlobals) {
    check(n <= 1, DiagID::ErrTooManyBitCodeGlobals, tt);
    check(dcGlobals.contains(tt), DiagID::ErrMissingDeviceCodeGlobal, tt);
  }

  return *this;
}

bool llvm::verifyFunction(const Function &f, bool kitOnly, raw_ostream *os) {
  if (kitOnly)
    return KitVerifier(os).verify(f).result();

  // LLVM's verifyFunction will call this function with kitOnly == true, so
  // Kitsune-specific verification will be performed then. But the value
  // returned by llvm::verifyFunction will be the opposite of what this function
  // should return.
  return !verifyFunction(f, os);
}

bool llvm::verifyModule(const Module &m, bool kitOnly, raw_ostream *os) {
  if (kitOnly)
    return KitVerifier(os).verify(m).result();

  // LLVM's verifyModule will call this function with kitOnly == true, so
  // Kitsune-specific verification will be performed then. But the value
  // returned by llvm::verifyModule will be the opposite of what this function
  // should return.
  return !verifyModule(m, os);
}
