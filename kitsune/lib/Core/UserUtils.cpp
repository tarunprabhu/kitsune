//===- UserUtils.cpp - Kitsune-specific outlining utilities ---------------===//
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

#include "kitsune/Core/UserUtils.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

using namespace llvm;

LLVMContext &llvm::getContext(User &u) { return u.getContext(); }

LLVMContext &llvm::getContext(const User &u) { return u.getContext(); }

template <typename BB, typename U> static BB *getBasicBlockImpl(U &u) {
  if (auto *i = dyn_cast<Instruction>(&u))
    return i->getParent();
  return nullptr;
}

template <typename F, typename U> static F *getFunctionImpl(U &u) {
  if (auto *bb = getBasicBlock(u))
    return bb->getParent();
  return nullptr;
}

template <typename M, typename U> static M *getModuleImpl(U &u) {
  if (auto *f = getFunction(u))
    return f->getParent();
  return nullptr;
}

Module *llvm::getModule(User &u) { return getModuleImpl<Module>(u); }
const Module *llvm::getModule(const User &u) {
  return getModuleImpl<const Module>(u);
}

Function *llvm::getFunction(User &u) { return getFunctionImpl<Function>(u); }
const Function *llvm::getFunction(const User &u) {
  return getFunctionImpl<const Function>(u);
}

BasicBlock *llvm::getBasicBlock(User &u) {
  return getBasicBlockImpl<BasicBlock>(u);
}

const BasicBlock *llvm::getBasicBlock(const User &u) {
  return getBasicBlockImpl<const BasicBlock>(u);
}
