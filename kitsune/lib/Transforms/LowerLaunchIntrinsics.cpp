//===- LowerLaunchIntrinsics.cpp - Lower kernel/thread launch intrinsics --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower Kitsune's kernel/thread launch intrinsics.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/IntrinsicUtils.h"
#include "kitsune/Core/LibFuncs.h"
#include "kitsune/Transforms/LowerIntrinsics.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

#define DEBUG_TYPE "kit-lower-intrinsics"

using namespace llvm;

static KitFunc getLaunchKernelFunc(const CallInst &call) {
  switch (*getTTIDFromKitIntrCall(call)) {
  case TTID::Cuda: return KitFunc::kitcuda_kernel_launch;
  case TTID::Hip: return KitFunc::kithip_kernel_launch;
  default: break;
  }
  llvm_unreachable("getLaunchKernelFunc: TTID not handled");
}

// Lower the kernel launch intrinsic. This is a vararg intrinsic, but the
// corresponding runtime functions need the arguments to be passed an array of
// pointers to the arguments. We implement this by creating a stack slot for
// each argument, and an array of pointers, each of which is a pointer to one of
// these stack slots. The runtime function is passed a pointer to this array of
// pointers.
bool LowerIntrinsics::lowerLaunchKernel(CallInst &call) {
  LLVMContext &ctx = call.getContext();
  PointerType *ptrTy = PointerType::getUnqual(ctx);
  IRBuilder<> builder(ctx);

  Function &f = *call.getFunction();
  BasicBlock &bbEntry = f.getEntryBlock();
  builder.SetInsertPoint(bbEntry.begin());

  SmallVector<Value *, 8> kernelArgs = getVariadicArgs(call);
  SmallVector<AllocaInst *, 8> slots;
  for (Value *kernelArg : kernelArgs)
    slots.push_back(builder.CreateAlloca(kernelArg->getType()));

  ArrayType *arrTy = ArrayType::get(ptrTy, kernelArgs.size());
  AllocaInst *argArray = builder.CreateAlloca(arrTy);

  builder.SetInsertPoint(&call);
  for (size_t i = 0; i < kernelArgs.size(); ++i) {
    builder.CreateStore(kernelArgs[i], slots[i]);
    Value *off = builder.CreateConstInBoundsGEP2_32(arrTy, argArray, 0, i);
    builder.CreateStore(slots[i], off);
  }

  SmallVector<Value *, 8> args;
  for (unsigned i = 1; i < getNumNonVariadicArgs(call); ++i)
    args.push_back(call.getArgOperand(i));
  args.push_back(argArray);

  Module &m = *call.getModule();
  FunctionCallee rtFunc = getRuntimeFunc(m, getLaunchKernelFunc(call));
  Value *newCall = createNewCallFor(call, rtFunc, args);

  // The call will use the argument bundle, so it cannot be a tail call.
  cast<CallInst>(newCall)->setTailCallKind(CallInst::TCK_None);

  return true;
}

static KitFunc getLaunchThreadsFunc(const CallInst &call) {
  switch (*getTTIDFromKitIntrCall(call)) {
  case TTID::OpenMP: return KitFunc::kitomp_launch;
  case TTID::Pthreads: return KitFunc::kitpthr_async_launch;
  case TTID::Qthreads: return KitFunc::kitqthr_launch;
  default: break;
  }
  llvm_unreachable("getLaunchThreadsFunc: TTID not handled");
}

// Lower the thread launch intrinsic. This is a vararg intrinsic, but the
// runtime expects the variadic arguments to be bundled into a struct. We
// allocate a struct on the stack for these arguments.
//
// TODO: We should look at the number of arguments that are required and
// consider allocating a struct on the heap instead.
bool LowerIntrinsics::lowerLaunchThreads(CallInst &call) {
  Function &f = *call.getFunction();
  LLVMContext &ctx = f.getContext();
  IRBuilder<> builder(ctx);

  SmallVector<Value *, 4> args = getVariadicArgs(call);
  SmallVector<Type *, 4> tys;
  for (Value *arg : args)
    tys.push_back(arg->getType());
  StructType *bundleTy = StructType::get(ctx, tys, /*isPacked=*/false);

  builder.SetInsertPoint(f.getEntryBlock().begin());
  Value *bundle = builder.CreateAlloca(bundleTy);

  builder.SetInsertPoint(call.getIterator());
  for (unsigned i = 0; i < args.size(); ++i) {
    Value *off = builder.CreateConstInBoundsGEP2_32(bundleTy, bundle, 0, i);
    builder.CreateStore(args[i], off);
  }

  Module &m = *getModule(call);
  const DataLayout &dl = m.getDataLayout();
  uint32_t bundleSize = dl.getTypeStoreSize(bundleTy).getFixedValue();
  SmallVector<Value *, 4> launchArgs;
  for (unsigned i = 1; i < getNumNonVariadicArgs(call); ++i)
    launchArgs.push_back(call.getArgOperand(i));
  launchArgs.push_back(bundle);
  launchArgs.push_back(toConstant(bundleSize, ctx));

  FunctionCallee rtFunc = getRuntimeFunc(m, getLaunchThreadsFunc(call));
  Value *newCall = createNewCallFor(call, rtFunc, launchArgs);

  // The call will use the argument bundle, so it cannot be a tail call.
  cast<CallInst>(newCall)->setTailCallKind(CallInst::TCK_None);

  return true;
}

bool LowerIntrinsics::lowerLaunchIntrinsic(CallInst &call) {
  switch (call.getIntrinsicID()) {
  case Intrinsic::kit_async_gpu_kernel_launch: return lowerLaunchKernel(call);
  case Intrinsic::kit_async_cpu_threads_launch:
  case Intrinsic::kit_cpu_threads_launch: return lowerLaunchThreads(call);
  default: break;
  }
  llvm_unreachable("lowerLaunchIntrinsics: Intrinsic not handled");
}
