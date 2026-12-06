//===- ReduceOp.cpp - The ReduceOp enum -----------------------------------===//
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

#include "kitsune/Core/ReduceOp.h"
#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/Diagnostics.h"
#include "kitsune/Core/ValueUtils.h"
#include "llvm/IR/Constants.h"

using namespace llvm;

template <> std::optional<ReduceOp> llvm::fromInt(int64_t i) {
  switch (i) {
  case 0: return ReduceOp::Custom;
  case 1: return ReduceOp::And;
  case 2: return ReduceOp::Or;
  case 3: return ReduceOp::Xor;
  case 5: return ReduceOp::Add;
  case 6: return ReduceOp::FAdd;
  case 7: return ReduceOp::Mul;
  case 8: return ReduceOp::FMul;
  case 9: return ReduceOp::Sub;
  case 10: return ReduceOp::FSub;
  case 16: return ReduceOp::FMax;
  case 17: return ReduceOp::FMaximum;
  case 18: return ReduceOp::FMaximumNum;
  case 20: return ReduceOp::FMin;
  case 21: return ReduceOp::FMinimum;
  case 22: return ReduceOp::FMinimumNum;
  case 24: return ReduceOp::SMax;
  case 25: return ReduceOp::SMin;
  case 26: return ReduceOp::UMax;
  case 27: return ReduceOp::UMin;
  default: return std::nullopt;
  }
}

template <> std::string llvm::toString(const ReduceOp &op) {
  switch (op) {
  case ReduceOp::Custom: return "custom";
  case ReduceOp::And: return "and";
  case ReduceOp::Or: return "or";
  case ReduceOp::Xor: return "xor";
  case ReduceOp::Add:
  case ReduceOp::FAdd: return "add";
  case ReduceOp::Mul:
  case ReduceOp::FMul: return "mul";
  case ReduceOp::Sub:
  case ReduceOp::FSub: return "sub";
  case ReduceOp::FMax: return "fmax";
  case ReduceOp::SMax: return "smax";
  case ReduceOp::UMax: return "umax";
  case ReduceOp::FMaximum: return "maximum";
  case ReduceOp::FMaximumNum: return "maximumnum";
  case ReduceOp::FMin: return "fmin";
  case ReduceOp::SMin: return "smin";
  case ReduceOp::UMin: return "umin";
  case ReduceOp::FMinimum: return "minimum";
  case ReduceOp::FMinimumNum: return "minimumnum";
  }
  llvm_unreachable("toString: Reduction operator not handled");
}

std::optional<AtomicRMWInst::BinOp> llvm::getAtomicOp(ReduceOp op) {
  switch (op) {
  case ReduceOp::And: return AtomicRMWInst::And;
  case ReduceOp::Or: return AtomicRMWInst::Or;
  case ReduceOp::Xor: return AtomicRMWInst::Xor;
  case ReduceOp::Add: return AtomicRMWInst::Add;
  case ReduceOp::FAdd: return AtomicRMWInst::FAdd;
  case ReduceOp::Sub: return AtomicRMWInst::Sub;
  case ReduceOp::FSub: return AtomicRMWInst::FSub;
  case ReduceOp::FMax: return AtomicRMWInst::FMax;
  case ReduceOp::FMaximum: return AtomicRMWInst::FMaximum;
  case ReduceOp::FMaximumNum: return AtomicRMWInst::FMaximumNum;
  case ReduceOp::FMin: return AtomicRMWInst::FMin;
  case ReduceOp::FMinimum: return AtomicRMWInst::FMinimum;
  case ReduceOp::FMinimumNum: return AtomicRMWInst::FMinimumNum;
  case ReduceOp::SMax: return AtomicRMWInst::Max;
  case ReduceOp::SMin: return AtomicRMWInst::Min;
  case ReduceOp::UMax: return AtomicRMWInst::UMax;
  case ReduceOp::UMin: return AtomicRMWInst::UMin;
  case ReduceOp::Custom:
  case ReduceOp::Mul:
  case ReduceOp::FMul: return std::nullopt;
  }
  llvm_unreachable("getAtomicOp: ReduceOp not handled");
}

template <typename T> static T getMin() {
  return std::numeric_limits<T>::min();
}

static Constant *getMinInt(IntegerType *ity, bool isSigned) {
  if (isSigned) {
    switch (ity->getBitWidth()) {
    case 8: return ConstantInt::get(ity, getMin<int8_t>(), isSigned);
    case 16: return ConstantInt::get(ity, getMin<int16_t>(), isSigned);
    case 32: return ConstantInt::get(ity, getMin<int32_t>(), isSigned);
    case 64: return ConstantInt::get(ity, getMin<int64_t>(), isSigned);
    default: break;
    }
  } else {
    switch (ity->getBitWidth()) {
    case 8: return ConstantInt::get(ity, uint8_t(0), isSigned);
    case 16: return ConstantInt::get(ity, uint16_t(0), isSigned);
    case 32: return ConstantInt::get(ity, uint32_t(0), isSigned);
    case 64: return ConstantInt::get(ity, uint64_t(0), isSigned);
    default: break;
    }
  }
  llvm_unreachable("getMinInt: Bitwidth not handled");
}

static Constant *getMin(Type *type, bool isSigned) {
  LLVMContext &ctx = type->getContext();
  if (auto *ity = dyn_cast<IntegerType>(type))
    return getMinInt(ity, isSigned);
  else if (type->isFloatTy())
    return ConstantFP::get(ctx, APFloat(std::numeric_limits<float>::min()));
  else if (type->isDoubleTy())
    return ConstantFP::get(ctx, APFloat(std::numeric_limits<double>::min()));
  llvm_unreachable("getMin: Type not handled");
}

template <typename T> static T getMax() {
  return std::numeric_limits<T>::max();
}

static Constant *getMaxInt(IntegerType *ity, bool isSigned) {
  if (isSigned) {
    switch (ity->getBitWidth()) {
    case 1: return ConstantInt::getTrue(ity);
    case 8: return ConstantInt::get(ity, getMax<int8_t>(), isSigned);
    case 16: return ConstantInt::get(ity, getMax<int16_t>(), isSigned);
    case 32: return ConstantInt::get(ity, getMax<int32_t>(), isSigned);
    case 64: return ConstantInt::get(ity, getMax<int64_t>(), isSigned);
    default: break;
    }
  } else {
    switch (ity->getBitWidth()) {
    case 1: return ConstantInt::getTrue(ity);
    case 8: return ConstantInt::get(ity, getMax<uint8_t>(), isSigned);
    case 16: return ConstantInt::get(ity, getMax<uint16_t>(), isSigned);
    case 32: return ConstantInt::get(ity, getMax<uint32_t>(), isSigned);
    case 64: return ConstantInt::get(ity, getMax<uint64_t>(), isSigned);
    default: break;
    }
  }
  llvm_unreachable("getMaxInt: Bitwidth not handled");
}

static Constant *getMax(Type *type, bool isSigned) {
  LLVMContext &ctx = type->getContext();
  if (auto *ity = dyn_cast<IntegerType>(type))
    return getMaxInt(ity, isSigned);
  else if (type->isFloatTy())
    return ConstantFP::get(ctx, APFloat(std::numeric_limits<float>::max()));
  else if (type->isDoubleTy())
    return ConstantFP::get(ctx, APFloat(std::numeric_limits<double>::max()));
  llvm_unreachable("getMax: Type not handled");
}

static Constant *getOnes(Type *type, bool isSigned) {
  assert(isa<IntegerType>(type) && "Getting ones for an integer type");
  if (isSigned)
    return ConstantInt::get(type, -1, isSigned);
  else
    return getMaxInt(cast<IntegerType>(type), isSigned);
}

ReduceOp llvm::getLocalReduceOpFor(ReduceOp op) {
  switch (op) {
  case ReduceOp::Sub: return ReduceOp::Add;
  case ReduceOp::FSub: return ReduceOp::FAdd;
  case ReduceOp::And:
  case ReduceOp::Or:
  case ReduceOp::Xor:
  case ReduceOp::Add:
  case ReduceOp::FAdd:
  case ReduceOp::Mul:
  case ReduceOp::FMul:
  case ReduceOp::FMax:
  case ReduceOp::FMaximum:
  case ReduceOp::FMaximumNum:
  case ReduceOp::FMin:
  case ReduceOp::FMinimum:
  case ReduceOp::FMinimumNum:
  case ReduceOp::SMax:
  case ReduceOp::UMax:
  case ReduceOp::SMin:
  case ReduceOp::UMin: return op;
  case ReduceOp::Custom:
    // FIXME: This is definitely not correct. It assumes that the custom reducer
    // is applicable for both local and global reductions. It is definitely a
    // limitation of Kitsune for the moment, but we don't support custom
    // operators properly anyway, so as a placeholder, this will do. But emit a
    // warning so users aren't completely surprised if things go sideways.
    emitDiagnostic(
        DiagID::WarnGeneric,
        "Custom reducer function used for both local and global reductions");
    return op;
  }
  llvm_unreachable("getLocalReduceOpFor: ReduceOp not handled");
}

Value *llvm::getLocalReduceOpFor(const Value &opV) {
  if (std::optional<ReduceOp> op = fromValue<ReduceOp>(opV)) {
    LLVMContext &ctx = opV.getContext();
    ReduceOp localOp = getLocalReduceOpFor(*op);
    return toConstant(localOp, ctx);
  }
  llvm_unreachable("Could not get ReduceOp from Value");
}

Constant *llvm::getUnitValue(ReduceOp op, Type *type, bool isSigned) {
  switch (op) {
  case ReduceOp::Custom:
    llvm_unreachable("getUnitValueFor: cannot be used with ReduceOp::Custom");
  case ReduceOp::Or:
  case ReduceOp::Xor:
  case ReduceOp::Add:
  case ReduceOp::FAdd:
  case ReduceOp::Sub:
  case ReduceOp::FSub: return getZero(type);
  case ReduceOp::Mul:
  case ReduceOp::FMul: return getOne(type);
  case ReduceOp::And: return getOnes(type, isSigned);
  case ReduceOp::FMin:
  case ReduceOp::FMinimum:
  case ReduceOp::FMinimumNum:
  case ReduceOp::SMin: return getMax(type, /*isSigned=*/true);
  case ReduceOp::UMin: return getMax(type, /*isSigned=*/false);
  case ReduceOp::FMax:
  case ReduceOp::FMaximum:
  case ReduceOp::FMaximumNum:
  case ReduceOp::SMax: return getMin(type, /*isSigned=*/true);
  case ReduceOp::UMax: return getMin(type, /*isSigned=*/false);
  }
  llvm_unreachable("getUnitValue: Reduction operand not handled");
}
