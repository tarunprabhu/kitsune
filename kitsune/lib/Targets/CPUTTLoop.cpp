//===- CPUTTLoop.cpp - CPU-centric loop outline processor -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Base class for loop outline processors used by the CPU-centric
// threading-focused tapir target such as openmp, pthreads, and qthreads.
//
//===----------------------------------------------------------------------===//

#include "CPUTTLoop.h"
#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/LoopUtils.h"
#include "kitsune/Core/ModuleUtils.h"
#include "kitsune/Core/ValueUtils.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Transforms/Tapir/TapirLoopInfo.h"

#define DEBUG_TYPE "kit-loop-spawning"

using namespace llvm;

CPUTTLoopProcessor::CPUTTLoopProcessor(TTID tt,
                                       const SpawningAnalyses &analyses,
                                       const TTOptions &tto, bool asyncLaunch,
                                       Module &m)
    : KitLoopProcessor(m, analyses, tto), tt(tt), asyncLaunch(asyncLaunch) {}

void CPUTTLoopProcessor::setupLoopControlArgs(
    TapirLoopInfo *tapirLoop, SmallVectorImpl<Value *> &lcArgs,
    SmallVectorImpl<Value *> &lcInputs) {
  Loop *loop = tapirLoop->getLoop();
  assert(loop->getCanonicalInductionVariable() &&
         "Loop has a canonical induction variable");
  assert(loop->getLoopPreheader() && "Loop has a preheader");
  assert(getNumIndVars(*loop) == 1 && "Loop has a single induction variable");
  assert(tapirLoop->getTripCount() && "Loop has known trip count");

  BasicBlock *ph = loop->getLoopPreheader();

  PHINode *iv = loop->getCanonicalInductionVariable();
  Type *ivTy = iv->getType();
  Value *ivBeg = iv->getIncomingValueForBlock(ph);
  Argument *ivArg = new Argument(ivTy, "zero.x");
  lcArgs.push_back(ivArg);
  lcInputs.push_back(ivBeg);

  Value *tc = tapirLoop->getTripCount();
  Type *tcTy = tc->getType();
  Argument *tcArg = new Argument(tcTy, "tc.x");
  lcArgs.push_back(tcArg);
  lcInputs.push_back(tc);

  assert(ivTy == tcTy &&
         "Loop trip count and induction variable have the same type");
  assert(isZero(ivBeg) && "Initial value of loop induction variable is zero");

  LLVM_DEBUG(dbgs() << "CPU loop control arguments:\n");
  LLVM_DEBUG(dbgs() << "  IV: " << *iv);
  LLVM_DEBUG(dbgs() << "  Trip count: " << *tc);
  LoopCtlArgs.append({ivArg, tcArg});
}

Function *CPUTTLoopProcessor::genWrapperFor(Function &outlined) {
  LLVMContext &ctx = outlined.getContext();

  FunctionType *outlinedTy = outlined.getFunctionType();
  Type *begTy = outlinedTy->getParamType(0);
  Type *endTy = outlinedTy->getParamType(1);
  assert(begTy == endTy &&
         "Begin and end params of outlined function must have the same type");

  Type *ptrTy = PointerType::getUnqual(ctx);
  Type *voidTy = Type::getVoidTy(ctx);

  SmallVector<Type *, 4> bundleTys;
  for (unsigned i = 2; i < outlined.arg_size(); ++i)
    bundleTys.push_back(outlinedTy->getParamType(i));
  StructType *bundleTy = StructType::get(ctx, bundleTys);

  Module &m = *outlined.getParent();
  Twine wrapperName = outlined.getName() + ".wrapper";
  Function *wrapper =
      getOrInsertFunction(m, wrapperName.str(), voidTy, begTy, ptrTy);
  wrapper->setLinkage(GlobalValue::LinkageTypes::InternalLinkage);
  wrapper->setCallingConv(CallingConv::Fast);
  wrapper->getArg(0)->setName("beg");
  wrapper->getArg(1)->setName("args");

  BasicBlock *bbEntry = BasicBlock::Create(ctx, "entry", wrapper);
  BasicBlock *bbExit = BasicBlock::Create(ctx, "exit", wrapper);

  Value *one = ConstantInt::get(begTy, 1, /*isSigned=*/false);

  IRBuilder<> builder(bbEntry);
  Value *beg = wrapper->getArg(0);
  Value *end = builder.CreateAdd(beg, one);

  SmallVector<Value *, 4> outlinedArgs = {beg, end};
  for (unsigned i = 0; i < bundleTys.size(); ++i) {
    Value *bundle = wrapper->getArg(1);
    Type *elemTy = bundleTys[i];
    StringRef name = outlined.getArg(i + 2)->getName();
    Value *off = builder.CreateConstInBoundsGEP2_32(bundleTy, bundle, 0, i);
    Value *load = builder.CreateLoad(elemTy, off, name);
    outlinedArgs.push_back(load);
  }

  CallInst *call =
      cast<CallInst>(builder.CreateCall(outlinedTy, &outlined, outlinedArgs));
  call->setCallingConv(outlined.getCallingConv());
  builder.CreateBr(bbExit);

  builder.SetInsertPoint(bbExit);
  builder.CreateRetVoid();

  // Inline the outlined function into the wrapper. We merge the attributes from
  // the outlined function with those of the wrapper since the latter is
  // effectively a replacement for the former.
  InlineFunctionInfo ifi;
  InlineResult result = InlineFunction(*call, ifi, /*MergeAttributes=*/true);
  assert(result.isSuccess() &&
         "Inlining outlined function into wrapper failed");

  return wrapper;
}

void CPUTTLoopProcessor::processOutlinedLoopCall(TapirLoopInfo &tl,
                                                 TaskOutlineInfo &toi,
                                                 DominatorTree &dt) {
  CallBase *replCall = cast<CallBase>(toi.ReplCall);
  assert(replCall->getType()->isVoidTy() &&
         "The outlined function must not return a value");
  assert(replCall->arg_size() >= 2 &&
         "Expect outlined function to have at least two arguments");
  assert(replCall->getCalledFunction() &&
         "Outlined function must be called directly");

  LLVMContext &ctx = replCall->getContext();
  Type *i64 = Type::getInt64Ty(ctx);

  // The first two arguments of the call are the lower and upper bounds of the
  // iteration range. The rest are other entities used in the body of the
  // parallel loop that was outlined. This outlined function will be executed by
  // each thread. The underlying runtimes, such as OpenMP and Qthreads, however,
  // require any additional arguments to be bundled into a single struct.
  // Therefore, we generate a wrapper function that will receive such an
  // argument bundle. That original outlined function will be inlined into this
  // wrapper.
  Function *outlined = replCall->getCalledFunction();
  Function *wrapper = genWrapperFor(*outlined);

  IRBuilder<> builder(replCall);
  Value *beg = builder.CreateIntCast(replCall->getArgOperand(0), i64,
                                     /*isSigned=*/false);
  Value *end = builder.CreateIntCast(replCall->getArgOperand(1), i64,
                                     /*isSigned=*/false);
  Constant *ctt = toConstant(tt, replCall->getContext());
  SmallVector<Value *, 4> launchArgs = {ctt, wrapper, beg, end};
  for (unsigned i = 2; i < replCall->arg_size(); ++i)
    launchArgs.push_back(replCall->getArgOperand(i));

  if (asyncLaunch) {
    Value *launchCtx = builder.CreateIntrinsic(
        Intrinsic::kit_async_cpu_threads_launch, launchArgs);
    Value *syncArgs[] = {ctt, launchCtx};
    builder.CreateIntrinsic(Intrinsic::kit_cpu_threads_sync, syncArgs);
  } else {
    builder.CreateIntrinsic(Intrinsic::kit_cpu_threads_launch, launchArgs);
  }

  assert(replCall->getNumUses() == 0 &&
         "The outlined function must not have any uses");
  replCall->eraseFromParent();
}
