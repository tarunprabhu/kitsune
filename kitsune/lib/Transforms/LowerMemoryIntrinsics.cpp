//===- LowerMemoryIntrinsics.cpp - Lower memory intrinsics ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower Kitsune's memory intrinsics that may be used with both CPU- and
// GPU-centric tapir targets.
//

//===----------------------------------------------------------------------===//

#include "kitsune/Core/AddrSpace.h"
#include "kitsune/Core/BasicBlockUtils.h"
#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/TypeUtils.h"
#include "kitsune/Core/ValueUtils.h"
#include "kitsune/Transforms/LowerIntrinsics.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"

#define DEBUG_TYPE "kit-lower-intrinsics"

using namespace llvm;

bool LowerIntrinsics::lowerAlloca(CallInst &call) {
  // Get the type of the alloca to create. In general, this tries to generate
  // somewhat readable IR by looking at the type of the initializer. If the
  // initializer is a scalar, it returns that type, otherwise, it returns a
  // byte array with the given size.
  auto getAllocaType = [](Value *size, Value *init) -> Type * {
    LLVMContext &ctx = size->getContext();
    switch (init->getType()->getTypeID()) {
    case Type::IntegerTyID:
    case Type::ByteTyID:
    case Type::FloatTyID:
    case Type::DoubleTyID: //
      return init->getType();
    case Type::PointerTyID:
      return getByteArrayType(ctx, *fromValue<unsigned>(*size));
    default: break;
    }
    llvm_unreachable("lowerAllocaIntrinsic: Unexpected initializer type");
  };

  LLVMContext &ctx = call.getContext();
  IRBuilder<> builder(ctx);

  Value *size = call.getArgOperand(1);
  Value *init = call.getArgOperand(2);
  Type *allocaType = getAllocaType(size, init);

  // Add a call at the first available insertion point in the block containing
  // the call. We force the alloca to be created in the default address space,
  // otherwise, the builder will create the alloca in the correct address space
  // for the module. This may make it impossible to do a replaceAllUsesWith
  // since the type of the alloca will no longer match that of the uses it is
  // trying to replace. We have an embedded bitcode pass that runs late in the
  // pipeline that fixes the address spaces for all entities in the module
  // anyway, so we might as well let it do the hard work.
  BasicBlock &bb = *getBasicBlock(call);
  builder.SetInsertPoint(getFirstNonPHIOrAlloca(bb));
  AllocaInst *alloca = builder.CreateAlloca(allocaType, KitAS::Default);

  // The initialization is added just before the original call. This is because
  // the initializer argument may not be a compile-time constant, and could
  // instead by the result of an instruction that dominates the call.
  builder.SetInsertPoint(&call);
  if (isa<PointerType>(init->getType()))
    builder.CreateMemCpy(alloca, MaybeAlign(), init, MaybeAlign(), size);
  else
    builder.CreateStore(init, alloca);

  alloca->takeName(&call);
  call.replaceAllUsesWith(alloca);
  call.eraseFromParent();

  return true;
}
