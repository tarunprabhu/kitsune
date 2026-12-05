//===- ReductionsTest.cpp - Unit tests for reduction utilities ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/Reductions.h"
#include "TestUtils.h"
#include "kitsune/Core/ModuleUtils.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

#include "gtest/gtest.h"

using namespace llvm;

namespace {

TEST(KitReductions, getCustomReducer) {
  LLVMContext ctx;
  Module m("", ctx);

  PointerType *ptr = PointerType::getUnqual(ctx);
  Type *voidTy = Type::getVoidTy(ctx);
  Type *i32 = Type::getInt32Ty(ctx);

  Function *f = getOrInsertFunction(m, "test", voidTy);
  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  IRBuilder<> builder(ctx);

  builder.SetInsertPoint(bb);
  builder.CreateRetVoid();

  Constant *cnull = ConstantPointerNull::get(ptr);
  Constant *zero = ConstantInt::get(i32, 0);
  Constant *one = ConstantInt::get(i32, 1);
  Constant *four = ConstantInt::get(i32, 4);
  Constant *ten = ConstantInt::get(i32, 10);

  Function *reducer = getOrInsertFunction(m, "reducer", voidTy, ptr, i32, ptr);
  Value *call = builder.CreateIntrinsic(
      Intrinsic::kit_reduce, {i32, ptr},
      {one, zero, cnull, ten, zero, four, zero, reducer, cnull});

  EXPECT_EQ(ReductionInfo(cast<CallInst>(call)).getCustomReducer(), reducer);
}

TEST(KitReductions, getCustomReducerType) {
  LLVMContext ctx;
  Module m("", ctx);

  PointerType *ptr = PointerType::getUnqual(ctx);
  Type *i32 = Type::getInt32Ty(ctx);

  Constant *cnull = ConstantPointerNull::get(ptr);
  Constant *zero = ConstantInt::get(i32, 0);
  Constant *one = ConstantInt::get(i32, 1);
  Constant *four = ConstantInt::get(i32, 4);
  Constant *ten = ConstantInt::get(i32, 10);

  Function *f = getOrInsertFunction(m, "test", i32);
  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  IRBuilder<> builder(bb);

  Value *cf =
      builder.CreateIntrinsic(Intrinsic::kit_reduce, {i32, ptr},
                              {one, zero, cnull, ten, zero, four, zero, cnull});
  ReductionInfo redf(cast<CallInst>(cf));
  FunctionType *tyf = redf.getCustomReducerType();

  EXPECT_EQ(tyf->getNumParams(), 2U);
  EXPECT_EQ(tyf->getParamType(0), ptr);
  EXPECT_EQ(tyf->getParamType(1), i32);
  EXPECT_FALSE(tyf->isVarArg());

  Value *cv = builder.CreateIntrinsic(
      Intrinsic::kit_reduce, {i32, ptr, ptr},
      {one, zero, cnull, ten, zero, four, zero, cnull, cnull});
  ReductionInfo redv(cast<CallInst>(cv));
  FunctionType *tyv = redv.getCustomReducerType();

  EXPECT_EQ(tyv->getNumParams(), 3U);
  EXPECT_EQ(tyv->getParamType(0), ptr);
  EXPECT_EQ(tyv->getParamType(1), i32);
  EXPECT_EQ(tyv->getParamType(2), ptr);
  EXPECT_FALSE(tyv->isVarArg());
}

TEST(KitReductions, getCustomReducerArgs) {
  LLVMContext ctx;
  Module m("", ctx);

  PointerType *ptr = PointerType::getUnqual(ctx);
  Type *voidTy = Type::getVoidTy(ctx);
  Type *i32 = Type::getInt32Ty(ctx);

  Function *f = getOrInsertFunction(m, "test", voidTy);
  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  IRBuilder<> builder(ctx);

  builder.SetInsertPoint(bb);
  builder.CreateRetVoid();

  EXPECT_TRUE(getReductions(*f).empty());

  Constant *cnull = ConstantPointerNull::get(ptr);
  Constant *zero = ConstantInt::get(i32, 0);
  Constant *one = ConstantInt::get(i32, 1);
  Constant *four = ConstantInt::get(i32, 4);
  Constant *ten = ConstantInt::get(i32, 10);

  builder.SetInsertPoint(&bb->front());
  Value *call0 =
      builder.CreateIntrinsic(Intrinsic::kit_reduce, {i32},
                              {one, zero, cnull, ten, zero, four, zero, f});
  EXPECT_EQ(ReductionInfo(cast<CallInst>(call0)).getCustomReducerArgs().size(),
            0U);

  Function *reducer = getOrInsertFunction(m, "reducer", voidTy, ptr, i32, ptr);
  Value *call1 = builder.CreateIntrinsic(
      Intrinsic::kit_reduce, {i32, ptr, ptr},
      {one, zero, cnull, ten, zero, four, zero, reducer, cnull});

  SmallVector<Value *, 0> expected1 = {cnull};
  EXPECT_EQ(ReductionInfo(cast<CallInst>(call1)).getCustomReducerArgs(),
            expected1);
}

static constexpr StringRef redxnLoops = R"(
define void @f(ptr %res1, ptr %res2, i64 %i) {
  br label %loop1

loop1:
  %done1 = call i1 @done()
  br i1 %done1, label %loop2, label %loop1, !llvm.loop !0

loop2:
  call void (i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1024, i32 5, ptr %res1, i64 %i, i32 0, i32 8, i64 0)
  call void (i32, i32, ptr, i64, i32, i32, i64, ...) @llvm.kit.reduce(i32 1024, i32 5, ptr %res2, i64 %i, i32 0, i32 8, i64 0)
  %done2 = call i1 @done()
  br i1 %done2, label %exit, label %loop2, !llvm.loop !1

exit:
  ret void
}

declare i1 @done()

!0 = distinct !{!0}
!1 = distinct !{!1}
)";

TEST(KitReductions, getReductionsInLoop) {
  LLVMContext ctx;
  std::unique_ptr<Module> m = parseIR(ctx, redxnLoops);
  Function *f = m->getFunction("f");
  std::unique_ptr<DominatorTree> dt = std::make_unique<DominatorTree>(*f);
  std::unique_ptr<LoopInfo> li = std::make_unique<LoopInfo>(*dt);

  SmallVector<Loop *, 4> loops = li->getLoopsInPreorder();
  EXPECT_EQ(getReductions(*loops[0]).size(), 0U);
  EXPECT_EQ(getReductions(*loops[1]).size(), 2U);
}

TEST(KitReductions, getReductionsInFunction) {
  LLVMContext ctx;
  Module m("", ctx);

  PointerType *ptr = PointerType::getUnqual(ctx);
  Type *voidTy = Type::getVoidTy(ctx);
  Type *i32 = Type::getInt32Ty(ctx);

  Function *f = getOrInsertFunction(m, "test", voidTy);
  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  IRBuilder<> builder(ctx);

  builder.SetInsertPoint(bb);
  builder.CreateRetVoid();

  EXPECT_TRUE(getReductions(*f).empty());

  Constant *cnull = ConstantPointerNull::get(ptr);
  Constant *zero = ConstantInt::get(i32, 0);
  Constant *one = ConstantInt::get(i32, 1);
  Constant *four = ConstantInt::get(i32, 4);
  Constant *five = ConstantInt::get(i32, 5);
  Constant *ten = ConstantInt::get(i32, 10);

  builder.SetInsertPoint(&bb->front());
  builder.CreateIntrinsic(Intrinsic::kit_reduce, {i32},
                          {one, five, cnull, ten, zero, four, zero, cnull});
  builder.CreateIntrinsic(
      Intrinsic::kit_reduce, {i32, ptr},
      {one, five, cnull, ten, zero, four, zero, cnull, cnull});

  EXPECT_EQ(getReductions(*f).size(), 2U);
}

} // namespace
