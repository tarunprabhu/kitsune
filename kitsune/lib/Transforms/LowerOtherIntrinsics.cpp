//===- LowerOtherIntrinsics.cpp - Lower Kitsune's intrinsics --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower Kitsune's intrinsics.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/IntrinsicUtils.h"
#include "kitsune/Core/TTID.h"
#include "kitsune/Transforms/LowerIntrinsics.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"

#define DEBUG_TYPE "kit-lower-intrinsics"

using namespace llvm;

// This only lowers calls to @llvm.kit.cpu.num.threads with the serial tapir
// target. Calls to this intrinsic with other tapir targets will be lowered
// in a codegen pass.
bool LowerIntrinsics::lowerCPUNumThreads(CallInst &call) {
  auto getOne = [](const CallInst &call) -> Value * {
    Type *ty = call.getType();
    return ConstantInt::get(ty, 1, /*isSigned=*/false);
  };

  auto getKitFunc = [](CallInst &call) -> KitFunc {
    switch (*getTTIDFromKitIntrCall(call)) {
    case TTID::OpenCilk: return KitFunc::kitocilk_num_workers;
    case TTID::OpenMP: return KitFunc::kitomp_num_threads;
    case TTID::Pthreads: return KitFunc::kitpthr_num_threads;
    case TTID::Qthreads: return KitFunc::kitqthr_num_workers;
    default: break;
    }
    llvm_unreachable("getRTFunc: TTID not handled");
  };

  auto getRTFunc = [&](CallInst &call) -> FunctionCallee {
    Module &m = *call.getModule();
    return getRuntimeFunc(m, getKitFunc(call));
  };

  TTID tt = *getTTIDFromKitIntrCall(call);
  switch (tt) {
  case TTID::OpenCilk:
  case TTID::OpenMP:
  case TTID::Pthreads:
  case TTID::Qthreads: //
    return lowerCall(call, getRTFunc(call));
  case TTID::Serial:
    call.replaceAllUsesWith(getOne(call));
    call.eraseFromParent();
    return true;
  default: break;
  }
  llvm_unreachable("lowerCPUNumThreads: TTID not handled");
}
