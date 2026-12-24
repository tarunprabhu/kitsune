//===- UserUtilsTest.cpp - Tests for Kitsune's User utilities -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/UserUtils.h"
#include "TestUtils.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

#include "gtest/gtest.h"

using namespace llvm;

namespace {

TEST(UserUtils, getEntity) {
  LLVMContext ctx;
  Type *voidTy = Type::getVoidTy(ctx);
  Type *i32 = Type::getInt32Ty(ctx);

  Constant *c = ConstantInt::get(i32, 1);

  EXPECT_FALSE(getBasicBlock(*c));
  EXPECT_FALSE(getFunction(*c));
  EXPECT_FALSE(getModule(*c));

  Module m("", ctx);
  Function *f = cast<Function>(m.getOrInsertFunction("f", voidTy).getCallee());
  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  ReturnInst *ret = ReturnInst::Create(ctx, bb);

  EXPECT_EQ(getModule(*ret), &m);
  EXPECT_EQ(getFunction(*ret), f);
  EXPECT_EQ(getBasicBlock(*ret), bb);

  f->removeFromParent();
  EXPECT_FALSE(getModule(*ret));
  EXPECT_EQ(getFunction(*ret), f);
  EXPECT_EQ(getBasicBlock(*ret), bb);

  bb->removeFromParent();
  EXPECT_FALSE(getModule(*ret));
  EXPECT_FALSE(getFunction(*ret));
  EXPECT_EQ(getBasicBlock(*ret), bb);

  ret->removeFromParent();
  EXPECT_FALSE(getModule(*ret));
  EXPECT_FALSE(getFunction(*ret));
  EXPECT_FALSE(getBasicBlock(*ret));

  EXPECT_EQ(&getContext(*c), &ctx);
}

} // namespace
