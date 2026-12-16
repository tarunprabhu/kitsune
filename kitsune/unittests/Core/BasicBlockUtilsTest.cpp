//==- BasicBlockUtilsTest.cpp - Unit tests for Kitsune's basic block utils -==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/BasicBlockUtils.h"
#include "TestUtils.h"
#include "kitsune/Core/InstUtils.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

#include "gtest/gtest.h"

using namespace llvm;

static constexpr StringRef ll = R"(
define i64 @f(i64 %0) {
  br label %end

end:
  ret i64 %0
}
)";

namespace {

TEST(KitBasicBlockUtils, getModule) {
  LLVMContext ctx;
  Type *voidTy = Type::getVoidTy(ctx);
  FunctionType *funcTy = FunctionType::get(voidTy, {}, /*IsVarArg=*/false);
  GlobalValue::LinkageTypes linkage = GlobalValue::ExternalLinkage;

  Module m("", ctx);
  Function *fO = Function::Create(funcTy, linkage, "fO");
  Function *fM = Function::Create(funcTy, linkage, "fM", &m);

  BasicBlock *bbO = BasicBlock::Create(ctx);
  BasicBlock *bbFO = BasicBlock::Create(ctx, "", fO);
  BasicBlock *bbFM = BasicBlock::Create(ctx, "", fM);

  EXPECT_FALSE(getModule(*bbO));
  EXPECT_FALSE(getModule(*bbFO));
  EXPECT_EQ(getModule(*bbFM), &m);
}

TEST(KitBasicBlockUtils, getFunction) {
  LLVMContext ctx;
  Type *voidTy = Type::getVoidTy(ctx);
  FunctionType *funcTy = FunctionType::get(voidTy, {}, /*IsVarArg=*/false);
  GlobalValue::LinkageTypes linkage = GlobalValue::ExternalLinkage;

  Module m("", ctx);
  Function *f = Function::Create(funcTy, linkage, "fO");

  BasicBlock *bb0 = BasicBlock::Create(ctx);
  BasicBlock *bbF = BasicBlock::Create(ctx, "", f);
  const BasicBlock *bb0C = bb0;
  const BasicBlock *bbFC = bbF;

  EXPECT_FALSE(getFunction(*bb0));
  EXPECT_FALSE(getFunction(*bb0C));

  EXPECT_EQ(getFunction(*bbF), f);
  EXPECT_EQ(getFunction(*bbFC), f);
}

TEST(KitBasicBlockUtils, getName) {
  LLVMContext ctx;
  std::unique_ptr<Module> m = parseIR(ctx, ll);

  Function *f = m->getFunction("f");
  SmallVector<std::string> names;
  for (BasicBlock &bb : *f)
    names.push_back(getName(bb));

  unsigned i = 0;
  EXPECT_EQ(names[i++], "%1");  // The entry basic block is unnamed
  EXPECT_EQ(names[i++], "end"); // The basic block is named
}

TEST(KitBasicBlockUtils, isEntryBlock) {
  LLVMContext ctx;
  Type *voidTy = Type::getVoidTy(ctx);
  FunctionType *fty = FunctionType::get(voidTy, {}, /*isVarArg=*/false);

  Module m("", ctx);
  Function *f = cast<Function>(m.getOrInsertFunction("f", fty).getCallee());

  BasicBlock *bb0 = BasicBlock::Create(ctx);
  BasicBlock *bbOther = BasicBlock::Create(ctx, "", f);
  BasicBlock *bbEntry = BasicBlock::Create(ctx, "", f, bbOther);

  EXPECT_FALSE(isEntryBlock(*bb0));
  EXPECT_FALSE(isEntryBlock(*bbOther));
  EXPECT_TRUE(isEntryBlock(*bbEntry));
}

TEST(KitBasicBlockUtils, isDisconnected) {
  LLVMContext ctx;
  BasicBlock *bbNoPreds = BasicBlock::Create(ctx);
  BasicBlock *bbNoSuccs = BasicBlock::Create(ctx);

  UncondBrInst::Create(bbNoSuccs, bbNoPreds->getFirstInsertionPt());
  ReturnInst::Create(ctx, bbNoSuccs);

  // Basic block has no predecessors, but does have a successor, and is,
  // therefore, not disconnected.
  EXPECT_FALSE(isDisconnected(*bbNoPreds));

  // The basic block has no successors, but does have a predecessor, and is,
  // therefore, not disconnected.
  EXPECT_FALSE(isDisconnected(*bbNoSuccs));
}

TEST(KitBasicBlockUtils, isOrphaned) {
  LLVMContext ctx;
  BasicBlock *bb0 = BasicBlock::Create(ctx);
  BasicBlock *bbNoPreds = BasicBlock::Create(ctx);
  BasicBlock *bbNoSuccs = BasicBlock::Create(ctx);

  UncondBrInst::Create(bbNoSuccs, bbNoPreds->getFirstInsertionPt());
  ReturnInst::Create(ctx, bbNoSuccs);

  // The basic block has neither predecessors, nor successors. It is, therefore,
  // orphaned.
  EXPECT_TRUE(isOrphaned(*bb0));

  // Basic block has no predecessors. It does have a successor, but even so, it
  // is orphaned.
  EXPECT_TRUE(isOrphaned(*bbNoPreds));

  // The basic block has no successors, but does have a predecessor, and is,
  // therefore, not orphaned.
  EXPECT_FALSE(isOrphaned(*bbNoSuccs));
}

TEST(KitBasicBlockUtils, isDeadEnd) {
  LLVMContext ctx;

  // Empty basic blocks are not dead-ends.
  BasicBlock *bbU = BasicBlock::Create(ctx);

  // Terminator of the basic block is an unconditional branch, but the sole
  // successor of the block is not a dead-end.
  //
  //   bb1 -> bbU
  //
  BasicBlock *bb1 = BasicBlock::Create(ctx);
  UncondBrInst::Create(bbU, bb1);
  (void)new UnreachableInst(ctx, bbU->getFirstInsertionPt());

  EXPECT_TRUE(isDeadEnd(*bbU));
  EXPECT_TRUE(isDeadEnd(*bb1));

  // Traverse multiple unconditional branches to determine if it is a dead-end.
  //
  //   bb2 -> bb3 -> bbU
  //
  BasicBlock *bb2 = BasicBlock::Create(ctx);
  BasicBlock *bb3 = BasicBlock::Create(ctx);
  UncondBrInst::Create(bb3, bb2);
  UncondBrInst::Create(bbU, bb3);
  EXPECT_TRUE(isDeadEnd(*bb2));
  EXPECT_TRUE(isDeadEnd(*bb3));

  // Even if both branches of a conditional branch are dead-ends, the block
  // itself will not be a dead-end.
  Constant *cond = ConstantInt::getTrue(ctx);
  BasicBlock *bb4 = BasicBlock::Create(ctx);
  CondBrInst::Create(cond, bbU, bbU, bb4);

  EXPECT_FALSE(isDeadEnd(*bb4));
}

TEST(KitBasicBlockUtils, getUniquePHI) {
  LLVMContext ctx;
  Type *i32 = Type::getInt32Ty(ctx);

  BasicBlock *bb = BasicBlock::Create(ctx, "");
  ReturnInst *ret = ReturnInst::Create(ctx, bb);

  EXPECT_FALSE(getUniquePHI(*bb));

  PHINode *phi =
      PHINode::Create(i32, /*NumReservedValues=*/2, "", ret->getIterator());
  EXPECT_EQ(bb->size(), 2U);
  EXPECT_EQ(getUniquePHI(*bb), phi);

  (void)PHINode::Create(i32, /*NumReservedValues=*/2, "", ret->getIterator());
  EXPECT_EQ(bb->size(), 3U);
  EXPECT_FALSE(getUniquePHI(*bb));
}

TEST(KitBasicBlockUtils, getCalls) {
  LLVMContext ctx;
  Type *i32 = Type::getInt32Ty(ctx);
  Type *voidTy = Type::getVoidTy(ctx);
  Constant *one = ConstantInt::get(i32, 1, /*isSigned=*/false);
  Constant *two = ConstantInt::get(i32, 2, /*isSigned=*/false);

  Module m("", ctx);
  Function *f = cast<Function>(m.getOrInsertFunction("f", voidTy).getCallee());
  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  IRBuilder<> builder(bb);

  builder.CreateIntrinsic(Intrinsic::kit_cpu_num_threads, {one});
  builder.CreateIntrinsic(Intrinsic::kit_cpu_num_threads, {two});
  builder.CreateRetVoid();

  EXPECT_TRUE(getCalls(*bb, Intrinsic::kit_mobile_free).empty());

  SmallVector<CallInst *, 0> calls =
      getCalls(*bb, Intrinsic::kit_cpu_num_threads);
  EXPECT_EQ(calls.size(), 2U);
  EXPECT_EQ(calls[0]->getArgOperand(0), one);
  EXPECT_EQ(calls[1]->getArgOperand(0), two);
}

TEST(KitBasicBlockUtils, getUniqueCall) {
  LLVMContext ctx;
  Type *i32 = Type::getInt32Ty(ctx);
  Type *voidTy = Type::getVoidTy(ctx);
  Constant *one = ConstantInt::get(i32, 1, /*isSigned=*/false);
  Constant *two = ConstantInt::get(i32, 2, /*isSigned=*/false);

  Module m("", ctx);
  FunctionCallee callee = m.getOrInsertFunction("f", voidTy, i32);
  Function *f = cast<Function>(callee.getCallee());
  Argument *arg = f->getArg(0);

  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  IRBuilder<> builder(bb);

  Value *sr = builder.CreateIntrinsic(Intrinsic::syncregion_start, {});
  builder.CreateIntrinsic(Intrinsic::kit_cpu_num_threads, {one});
  builder.CreateIntrinsic(Intrinsic::kit_cpu_num_threads, {two});
  Value *ctpop = builder.CreateIntrinsic(Intrinsic::ctpop, {i32}, {arg});
  builder.CreateRetVoid();

  EXPECT_EQ(getUniqueCall(*bb, Intrinsic::kit_mobile_free), std::nullopt);
  EXPECT_EQ(getUniqueCall(*bb, Intrinsic::kit_cpu_num_threads), std::nullopt);
  EXPECT_EQ(getUniqueCall(*bb, Intrinsic::syncregion_start), sr);
  EXPECT_EQ(getUniqueCall(*bb, Intrinsic::ctpop), ctpop);
}

TEST(KitBasicBlockUtils, eraseInstsIf) {
  LLVMContext ctx;
  Type *i32 = Type::getInt32Ty(ctx);
  Type *voidTy = Type::getVoidTy(ctx);
  Constant *one = ConstantInt::get(i32, 1, /*isSigned=*/false);
  Constant *two = ConstantInt::get(i32, 2, /*isSigned=*/false);

  Module m("", ctx);
  FunctionCallee callee = m.getOrInsertFunction("f", voidTy, i32);
  Function *f = cast<Function>(callee.getCallee());
  Argument *arg = f->getArg(0);

  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  IRBuilder<> builder(bb);

  builder.CreateIntrinsic(Intrinsic::syncregion_start, {});
  builder.CreateIntrinsic(Intrinsic::kit_cpu_num_threads, {one});
  builder.CreateIntrinsic(Intrinsic::kit_cpu_num_threads, {two});
  builder.CreateIntrinsic(Intrinsic::ctpop, {i32}, {arg});
  builder.CreateRetVoid();

  EXPECT_FALSE(eraseInstsIf(
      *bb, [](const Instruction &inst) { return isa<PHINode>(inst); }));

  EXPECT_TRUE(eraseInstsIf(*bb, [](const Instruction &inst) {
    return isIntrinsicCall(inst, Intrinsic::kit_cpu_num_threads);
  }));

  EXPECT_TRUE(getCalls(*bb, Intrinsic::kit_cpu_num_threads).empty());
}

TEST(KitBasicBlockUtils, getFirstNonPHIOrAlloca) {
  LLVMContext ctx;
  Type *i8 = Type::getInt8Ty(ctx);
  Type *voidTy = Type::getVoidTy(ctx);

  Module m("", ctx);
  Function *f = cast<Function>(m.getOrInsertFunction("f", voidTy).getCallee());
  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  BasicBlock *bbExit = BasicBlock::Create(ctx, "", f);

  EXPECT_FALSE(getFirstNonPHIOrAlloca(*bb));

  Instruction *br = UncondBrInst::Create(bbExit, bb);
  EXPECT_EQ(getFirstNonPHIOrAlloca(*bb), br);

  AllocaInst *alloca =
      new AllocaInst(i8, /*AddrSpace=*/0, "", br->getIterator());
  EXPECT_EQ(&bb->front(), alloca);
  EXPECT_EQ(getFirstNonPHIOrAlloca(*bb), br);

  PHINode *phi =
      PHINode::Create(i8, /*NumReservedValues=*/1, "", alloca->getIterator());
  EXPECT_EQ(&bb->front(), phi);
  EXPECT_EQ(getFirstNonPHIOrAlloca(*bb), br);
}

} // namespace
