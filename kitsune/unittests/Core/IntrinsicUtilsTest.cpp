//==- IntrinsicUtilsTest.cpp - Unit tests for Kitsune intrinsic utilities --==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/IntrinsicUtils.h"
#include "kitsune/Core/AddrSpace.h"
#include "kitsune/Core/TTID.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"

#include "gtest/gtest.h"

using namespace llvm;

namespace {

TEST(KitIntrinsicUtils, isKitIntrinsic) {
  // This is not a comprehensive list, it just attempts to ensure some sanity.
  EXPECT_TRUE(isKitIntrinsic(Intrinsic::kit_async_cpu_threads_launch));
  EXPECT_TRUE(isKitIntrinsic(Intrinsic::kit_async_gpu_kernel_launch));
  EXPECT_TRUE(isKitIntrinsic(Intrinsic::kit_async_gpu_prefetch_dtoh));
  EXPECT_TRUE(isKitIntrinsic(Intrinsic::kit_async_gpu_prefetch_htod));
  EXPECT_TRUE(isKitIntrinsic(Intrinsic::kit_cpu_threads_launch));
  EXPECT_TRUE(isKitIntrinsic(Intrinsic::kit_cpu_threads_sync));
  EXPECT_TRUE(isKitIntrinsic(Intrinsic::kit_gpu_memcpy_dtoh));
  EXPECT_TRUE(isKitIntrinsic(Intrinsic::kit_gpu_memcpy_htod));
  EXPECT_TRUE(isKitIntrinsic(Intrinsic::kit_gpu_stream_sync));

  EXPECT_FALSE(isKitIntrinsic(Intrinsic::prefetch));
  EXPECT_FALSE(isKitIntrinsic(Intrinsic::memcpy));
  EXPECT_FALSE(isKitIntrinsic(Intrinsic::memset));
}

TEST(KitIntrinsicUtils, isKitIntrinsicAsync) {
  // This ought to be a comprehensive list.
  EXPECT_TRUE(isKitIntrinsicAsync(Intrinsic::kit_async_gpu_kernel_launch));
  EXPECT_TRUE(isKitIntrinsicAsync(Intrinsic::kit_async_cpu_threads_launch));
  EXPECT_TRUE(isKitIntrinsicAsync(Intrinsic::kit_async_gpu_memcpy_dtoh));
  EXPECT_TRUE(isKitIntrinsicAsync(Intrinsic::kit_async_gpu_memcpy_htod));
  EXPECT_TRUE(isKitIntrinsicAsync(Intrinsic::kit_async_gpu_prefetch_dtoh));
  EXPECT_TRUE(isKitIntrinsicAsync(Intrinsic::kit_async_gpu_prefetch_htod));

  EXPECT_FALSE(isKitIntrinsicAsync(Intrinsic::kit_gpu_stream_sync));
  EXPECT_FALSE(isKitIntrinsicAsync(Intrinsic::kit_cpu_threads_sync));
  EXPECT_FALSE(isKitIntrinsicAsync(Intrinsic::kit_gpu_memcpy_dtoh));
  EXPECT_FALSE(isKitIntrinsicAsync(Intrinsic::kit_gpu_memcpy_htod));
  EXPECT_FALSE(isKitIntrinsicAsync(Intrinsic::kit_mobile_init));
}

TEST(KitIntrinsicUtils, isKitIntrinsicBlocking) {
  // Most Kitsune intrinsics are blocking. This is mainly here to ensure that
  // this function does not report async calls as blocking. At least the async
  // calls here ought to be comprehensive.
  EXPECT_FALSE(isKitIntrinsicBlocking(Intrinsic::kit_async_gpu_kernel_launch));
  EXPECT_FALSE(isKitIntrinsicBlocking(Intrinsic::kit_async_cpu_threads_launch));
  EXPECT_FALSE(isKitIntrinsicBlocking(Intrinsic::kit_async_gpu_memcpy_dtoh));
  EXPECT_FALSE(isKitIntrinsicBlocking(Intrinsic::kit_async_gpu_memcpy_htod));
  EXPECT_FALSE(isKitIntrinsicBlocking(Intrinsic::kit_async_gpu_prefetch_dtoh));
  EXPECT_FALSE(isKitIntrinsicBlocking(Intrinsic::kit_async_gpu_prefetch_htod));

  EXPECT_TRUE(isKitIntrinsicBlocking(Intrinsic::kit_gpu_stream_sync));
  EXPECT_TRUE(isKitIntrinsicBlocking(Intrinsic::kit_cpu_threads_launch));
  EXPECT_TRUE(isKitIntrinsicBlocking(Intrinsic::kit_cpu_threads_sync));
  EXPECT_TRUE(isKitIntrinsicBlocking(Intrinsic::kit_gpu_memcpy_dtoh));
  EXPECT_TRUE(isKitIntrinsicBlocking(Intrinsic::kit_gpu_memcpy_htod));
  EXPECT_TRUE(isKitIntrinsicBlocking(Intrinsic::kit_mobile_init));
}

TEST(KitIntrinsicUtils, isKitIntrinsicCPU) {
  // This is not a comprehensive list. It's mainly here to ensure some measure
  // of sanity.
  EXPECT_TRUE(isKitIntrinsicCPU(Intrinsic::kit_async_cpu_threads_launch));
  EXPECT_TRUE(isKitIntrinsicCPU(Intrinsic::kit_cpu_threads_launch));

  EXPECT_FALSE(isKitIntrinsicCPU(Intrinsic::kit_async_gpu_kernel_launch));
  EXPECT_FALSE(isKitIntrinsicCPU(Intrinsic::kit_gpu_thread_id_x));
  EXPECT_FALSE(isKitIntrinsicCPU(Intrinsic::kit_mobile_alloc));
  EXPECT_FALSE(isKitIntrinsicCPU(Intrinsic::kit_reduce));
  EXPECT_FALSE(isKitIntrinsicCPU(Intrinsic::kit_mobile_init));
}

TEST(KitIntrinsicUtils, isKitIntrinsicGPU) {
  // This is not a comprehensive list. It's mainly here to ensure some measure
  // of sanity.
  EXPECT_TRUE(isKitIntrinsicGPU(Intrinsic::kit_async_gpu_kernel_launch));
  EXPECT_TRUE(isKitIntrinsicGPU(Intrinsic::kit_gpu_thread_id_x));

  EXPECT_FALSE(isKitIntrinsicGPU(Intrinsic::kit_async_cpu_threads_launch));
  EXPECT_FALSE(isKitIntrinsicGPU(Intrinsic::kit_cpu_threads_launch));
  EXPECT_FALSE(isKitIntrinsicGPU(Intrinsic::kit_mobile_alloc));
  EXPECT_FALSE(isKitIntrinsicGPU(Intrinsic::kit_reduce));
  EXPECT_FALSE(isKitIntrinsicGPU(Intrinsic::kit_mobile_init));
}

TEST(KitIntrinsicUtils, getStreamFromLaunch) {
  LLVMContext ctx;
  Module m("", ctx);
  Function *f = Intrinsic::getOrInsertDeclaration(
      &m, Intrinsic::kit_async_gpu_kernel_launch);

  FunctionType *fty = f->getFunctionType();
  PointerType *ptr = PointerType::getUnqual(ctx);
  Type *i32 = Type::getInt32Ty(ctx);
  Type *i64 = Type::getInt64Ty(ctx);
  Type *f32 = Type::getFloatTy(ctx);

  Constant *g = m.getOrInsertGlobal("g", ptr);
  Constant *cnull = ConstantPointerNull::get(ptr);
  Constant *c0_4 = ConstantInt::get(i32, 0);
  Constant *c0_8 = ConstantInt::get(i64, 0);
  Constant *ctt = ConstantInt::get(i32, unsigned(TTID::Cuda));
  Constant *cfp = ConstantFP::get(f32, 3.14159);

  CallInst *call0 = CallInst::Create(
      fty, f, {ctt, cnull, cnull, c0_8, c0_8, c0_8, c0_4, cnull, g});
  CallInst *call1 = CallInst::Create(
      fty, f, {ctt, cnull, cnull, c0_8, c0_8, c0_8, c0_4, cnull, g, cfp});

  EXPECT_EQ(getStreamFromLaunch(*call0), g);
  EXPECT_EQ(getStreamFromLaunch(*call1), g);

  call0->deleteValue();
  call1->deleteValue();
}

TEST(KitIntrinsicUtils, getTTIDFromKitIntrCall) {
  LLVMContext ctx;
  Module m("", ctx);
  Type *i32 = Type::getInt32Ty(ctx);
  PointerType *ptr = PointerType::get(ctx, KitAS::Mobile);

  Constant *c0 = ConstantInt::get(i32, 0);
  Constant *c1 = ConstantInt::get(i32, uint32_t(TTID::Serial));
  Constant *c_1 = ConstantInt::get(i32, -1, /*isSigned=*/true);
  Constant *cnull = ConstantPointerNull::get(ptr);

  Function *min = Intrinsic::getOrInsertDeclaration(&m, Intrinsic::umin, {i32});
  Function *thrds =
      Intrinsic::getOrInsertDeclaration(&m, Intrinsic::kit_cpu_num_threads);
  Function *free =
      Intrinsic::getOrInsertDeclaration(&m, Intrinsic::kit_mobile_free);

  CallInst *callMin = CallInst::Create(min, {c0, c1});
  CallInst *callThrds = CallInst::Create(thrds, {c_1});
  CallInst *callFree = CallInst::Create(free, {c1, cnull});

  EXPECT_FALSE(getTTIDFromKitIntrCall(*callMin).has_value());
  EXPECT_FALSE(getTTIDFromKitIntrCall(*callThrds).has_value());
  EXPECT_EQ(getTTIDFromKitIntrCall(*callFree), TTID::Serial);

  callMin->deleteValue();
  callThrds->deleteValue();
  callFree->deleteValue();
}

TEST(KitIntrinsicUtils, createCall) {
  LLVMContext ctx;

  Type *voidTy = Type::getVoidTy(ctx);
  Type *i32 = Type::getInt32Ty(ctx);
  Type *i64 = Type::getInt64Ty(ctx);
  FunctionType *fty = FunctionType::get(voidTy, {}, /*IsVarArg=*/false);

  Constant *c1 = ConstantInt::get(i32, 1, /*isSigned=*/false);
  Constant *c512 = ConstantInt::get(i32, 512, /*isSigned=*/false);

  Constant *c8 = ConstantInt::get(i64, 8, /*isSigned=*/false);

  Module m("", ctx);
  Function *f = cast<Function>(m.getOrInsertFunction("f", fty).getCallee());
  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  CallInst *call0 = dyn_cast<CallInst>(
      createCall(bb, Intrinsic::kit_cpu_malloc, {c1, c8}, "cranfield"));

  EXPECT_EQ(bb->size(), 1U);
  EXPECT_EQ(&bb->front(), call0);

  EXPECT_TRUE(call0);
  EXPECT_EQ(call0->getIntrinsicID(), Intrinsic::kit_cpu_malloc);
  EXPECT_EQ(call0->arg_size(), 2U);
  EXPECT_EQ(call0->getArgOperand(0), c1);
  EXPECT_EQ(call0->getArgOperand(1), c8);
  EXPECT_EQ(call0->getName(), "cranfield");

  CallInst *call1 = cast<CallInst>(
      createCall(call0->getIterator(), Intrinsic::kit_cpu_malloc, {c512, c8}));

  EXPECT_EQ(bb->size(), 2U);
  EXPECT_EQ(&bb->front(), call1);
  EXPECT_EQ(&bb->back(), call0);

  EXPECT_TRUE(call1);
  EXPECT_EQ(call1->getIntrinsicID(), Intrinsic::kit_cpu_malloc);
  EXPECT_EQ(call1->arg_size(), 2U);
  EXPECT_EQ(call1->getArgOperand(0), c512);
  EXPECT_EQ(call1->getArgOperand(1), c8);
  EXPECT_FALSE(call1->hasName());
}

TEST(KitIntrinsicUtils, createKitAlloca) {
  auto toString = [](const CallInst &call) -> std::string {
    std::string buf;
    llvm::raw_string_ostream os(buf);
    os << call;
    os.flush();
    return buf;
  };

  LLVMContext ctx;

  Type *voidTy = Type::getVoidTy(ctx);
  Type *i32 = Type::getInt32Ty(ctx);
  FunctionType *fty = FunctionType::get(voidTy, {}, /*IsVarArg=*/false);

  Constant *c0 = ConstantInt::get(i32, 0, /*isSigned=*/false);
  Constant *c1 = ConstantInt::get(i32, 1, /*isSigned=*/false);
  Constant *c8 = ConstantInt::get(i32, 4, /*isSigned=*/false);
  Constant *c512 = ConstantInt::get(i32, 512, /*isSigned=*/false);

  Module m("", ctx);
  Function *f = cast<Function>(m.getOrInsertFunction("f", fty).getCallee());
  BasicBlock *bb = BasicBlock::Create(ctx, "", f);
  CallInst *call0 = createKitAlloca(bb, c1, c8, c0, "bangor");

  EXPECT_EQ(bb->size(), 1U);
  EXPECT_EQ(&bb->front(), call0);

  EXPECT_TRUE(call0);
  EXPECT_EQ(call0->getIntrinsicID(), Intrinsic::kit_alloca);
  EXPECT_EQ(call0->arg_size(), 3U);
  EXPECT_EQ(call0->getArgOperand(0), c1);
  EXPECT_EQ(call0->getArgOperand(1), c8);
  EXPECT_EQ(call0->getArgOperand(2), c0);
  EXPECT_EQ(call0->getName(), "bangor");
  EXPECT_TRUE(StringRef(toString(*call0)).contains("noalias"));

  CallInst *call1 = createKitAlloca(call0->getIterator(), c512, c8, c0);

  EXPECT_EQ(bb->size(), 2U);
  EXPECT_EQ(&bb->front(), call1);
  EXPECT_EQ(&bb->back(), call0);

  EXPECT_TRUE(call1);
  EXPECT_EQ(call1->getIntrinsicID(), Intrinsic::kit_alloca);
  EXPECT_EQ(call1->arg_size(), 3U);
  EXPECT_EQ(call1->getArgOperand(0), c512);
  EXPECT_EQ(call1->getArgOperand(1), c8);
  EXPECT_EQ(call1->getArgOperand(2), c0);
  EXPECT_FALSE(call1->hasName());
  EXPECT_TRUE(StringRef(toString(*call1)).contains("noalias"));
}

} // namespace
