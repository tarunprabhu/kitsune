//===- ValueUtils.cpp - Utilities for LLVM Value's ------------------------===//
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

#include "kitsune/Core/ValueUtils.h"
#include "kitsune/Core/AddrSpace.h"
#include "kitsune/Core/ArgUtils.h"
#include "kitsune/Core/BasicBlockUtils.h"
#include "kitsune/Core/FuncUtils.h"
#include "kitsune/Core/GVUtils.h"
#include "kitsune/Core/InstUtils.h"
#include "llvm/IR/Constants.h"

using namespace llvm;

static const Constant *asConst(const Value *v) {
  if (const auto *c = dyn_cast<Constant>(v))
    return stripCasts(c);
  return nullptr;
}

bool llvm::isBool(const Value *v) { return v->getType()->isIntegerTy(1); }
bool llvm::isBool(const Value &v) { return isBool(&v); }

bool llvm::isInt8(const Value *v) { return v->getType()->isIntegerTy(8); }
bool llvm::isInt8(const Value &v) { return isInt8(&v); }

bool llvm::isInt16(const Value *v) { return v->getType()->isIntegerTy(16); }
bool llvm::isInt16(const Value &v) { return isInt16(&v); }

bool llvm::isInt32(const Value *v) { return v->getType()->isIntegerTy(32); }
bool llvm::isInt32(const Value &v) { return isInt32(&v); }

bool llvm::isInt64(const Value *v) { return v->getType()->isIntegerTy(64); }
bool llvm::isInt64(const Value &v) { return isInt64(&v); }

bool llvm::isFloat(const Value *v) { return v->getType()->isFloatTy(); }
bool llvm::isFloat(const Value &v) { return isFloat(&v); }

bool llvm::isDouble(const Value *v) { return v->getType()->isDoubleTy(); }
bool llvm::isDouble(const Value &v) { return isDouble(&v); }

bool llvm::isPointer(const Value *v) { return v->getType()->isPointerTy(); }
bool llvm::isPointer(const Value &v) { return isPointer(&v); }

bool llvm::isPointer(const Value *v, unsigned addrSpace) {
  if (auto *pty = dyn_cast<PointerType>(v->getType()))
    return pty->getAddressSpace() == addrSpace;
  return false;
}

bool llvm::isPointer(const Value &v, unsigned addrSpace) {
  return isPointer(&v, addrSpace);
}

bool llvm::isFalse(const Value *v) {
  if (const Constant *c = asConst(v))
    if (auto *cint = dyn_cast<ConstantInt>(c))
      return isBool(cint) && cint->isZero();
  return false;
}

bool llvm::isTrue(const Value *v) {
  if (const Constant *c = asConst(v))
    if (auto *cint = dyn_cast<ConstantInt>(c))
      return isBool(cint) && !cint->isZero();
  return false;
}

bool llvm::isZero(const Value *v) {
  if (const Constant *c = asConst(v)) {
    if (const auto *cint = dyn_cast<ConstantInt>(c))
      return cint->isZero();
    else if (const auto *cfp = dyn_cast<ConstantFP>(c))
      return cfp->isZero();
  }
  return false;
}

bool llvm::isZero(const Value *v, Type *ty) {
  return v->getType() == ty && isZero(v);
}

bool llvm::isIntOne(const Value *v) {
  if (const Constant *c = asConst(v))
    if (const auto *cint = dyn_cast<ConstantInt>(c))
      return cint->isOne();
  return false;
}

bool llvm::isIntOne(const Value *v, Type *ty) {
  return v->getType() == ty && isIntOne(v);
}

template <typename M, typename V,
          std::enable_if_t<std::is_same_v<std::remove_cv_t<V>, Value>, int> = 0>
static M *getModuleImpl(V &v) {
  if (auto *a = dyn_cast<Argument>(&v))
    return getModule(*a);
  else if (auto *bb = dyn_cast<BasicBlock>(&v))
    return getModule(*bb);
  else if (auto *f = dyn_cast<Function>(&v))
    return getModule(*f);
  else if (auto *g = dyn_cast<GlobalVariable>(&v))
    return getModule(*g);
  else if (auto *inst = dyn_cast<Instruction>(&v))
    return getModule(*inst);
  return nullptr;
}

Module *llvm::getModule(Value &v) { return getModuleImpl<Module>(v); }

const Module *llvm::getModule(const Value &v) {
  return getModuleImpl<const Module>(v);
}

template <typename F, typename V,
          std::enable_if_t<std::is_same_v<std::remove_cv_t<V>, Value>, int> = 0>
static F *getFunctionImpl(V &v) {
  if (auto *a = dyn_cast<Argument>(&v))
    return getFunction(*a);
  else if (auto *bb = dyn_cast<BasicBlock>(&v))
    return getFunction(*bb);
  else if (auto *inst = dyn_cast<Instruction>(&v))
    return getFunction(*inst);
  return nullptr;
}

Function *llvm::getFunction(Value &v) { return getFunctionImpl<Function>(v); }

const Function *llvm::getFunction(const Value &v) {
  return getFunctionImpl<const Function>(v);
}

template <typename B, typename V,
          std::enable_if_t<std::is_same_v<std::remove_cv_t<V>, Value>, int> = 0>
static B *getBasicBlockImpl(V &v) {
  if (auto *inst = dyn_cast<Instruction>(&v))
    return inst->getParent();
  return nullptr;
}

BasicBlock *llvm::getBasicBlock(Value &v) {
  return getBasicBlockImpl<BasicBlock>(v);
}

const BasicBlock *llvm::getBasicBlock(const Value &v) {
  return getBasicBlockImpl<const BasicBlock>(v);
}

std::string llvm::getName(const Value &v) {
  if (v.hasName())
    return v.getName().str();

  if (auto *a = dyn_cast<Argument>(&v))
    return getName(*a);
  else if (auto *bb = dyn_cast<BasicBlock>(&v))
    return getName(*bb);
  else if (auto *f = dyn_cast<Function>(&v))
    return getName(*f);
  else if (auto *g = dyn_cast<GlobalVariable>(&v))
    return getName(*g);
  else if (auto *inst = dyn_cast<Instruction>(&v))
    return getName(*inst);

  std::string buf;
  raw_string_ostream os(buf);

  v.printAsOperand(os, /*PrintType=*/false, getModule(v));
  return buf;
}

bool llvm::isCanonicalIVIncr(Value &v, PHINode &iv) {
  Type *ty = v.getType();
  if (auto *inst = dyn_cast<Instruction>(&v)) {
    if (inst->getOpcode() == Instruction::Add) {
      Value *op0 = inst->getOperand(0);
      Value *op1 = inst->getOperand(1);
      if ((isIntOne(op0, ty) && op1 == &iv) ||
          (isIntOne(op1, ty) && op0 == &iv))
        return true;
    }
  }
  return false;
}

bool llvm::isMobileToDefaultCast(const Value &v) {
  if (const auto *asCast = dyn_cast<AddrSpaceCastInst>(&v))
    if (asCast->getSrcAddressSpace() == KitAS::Mobile &&
        asCast->getDestAddressSpace() == KitAS::Default)
      return true;
  return false;
}

template <typename T,
          std::enable_if_t<
              std::can_convert_from_llvm_value_v<T> && !std::is_enum_v<T>, int>>
std::optional<T> llvm::fromValue(const Value &v) {
  if (const auto *c = dyn_cast<Constant>(&v))
    return fromConstant<T>(*c);
  return std::nullopt;
}

template std::optional<bool> llvm::fromValue(const Value &v);
template std::optional<int8_t> llvm::fromValue(const Value &v);
template std::optional<uint8_t> llvm::fromValue(const Value &v);
template std::optional<int16_t> llvm::fromValue(const Value &v);
template std::optional<uint16_t> llvm::fromValue(const Value &v);
template std::optional<int32_t> llvm::fromValue(const Value &v);
template std::optional<uint32_t> llvm::fromValue(const Value &v);
template std::optional<int64_t> llvm::fromValue(const Value &v);
template std::optional<uint64_t> llvm::fromValue(const Value &v);
template std::optional<float> llvm::fromValue(const Value &v);
template std::optional<double> llvm::fromValue(const Value &v);
template std::optional<StringRef> llvm::fromValue(const Value &v);
