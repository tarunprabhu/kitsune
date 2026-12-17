//===- LowerGPUMemoryIntrinsics.cpp - Lower GPU memory intrinsics ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower Kitsune's intrinsics that work with GPU memory.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/IntrinsicUtils.h"
#include "kitsune/Core/LibFuncs.h"
#include "kitsune/Core/ValueUtils.h"
#include "kitsune/Transforms/LowerIntrinsics.h"

#define DEBUG_TYPE "kit-lower-intrinsics"

using namespace llvm;

static KitFunc getMemsetFuncCuda(const CallInst &call) {
  Value *init = call.getArgOperand(3);
  if (isBool(init))
    return KitFunc::kitcuda_memset_bool;
  else if (isInt8(init))
    return KitFunc::kitcuda_memset_i8;
  else if (isInt16(init))
    return KitFunc::kitcuda_memset_i16;
  else if (isInt32(init))
    return KitFunc::kitcuda_memset_i32;
  else if (isInt64(init))
    return KitFunc::kitcuda_memset_i64;
  else if (isFloat(init))
    return KitFunc::kitcuda_memset_float;
  else if (isDouble(init))
    return KitFunc::kitcuda_memset_double;
  else if (isPointer(init))
    return KitFunc::kitcuda_memset_from;
  else
    llvm_unreachable("lowerGPUMemset: Unsupported initializer type");
}

static KitFunc getMemsetFuncHip(const CallInst &call) {
  Value *init = call.getArgOperand(3);
  if (isBool(init))
    return KitFunc::kithip_memset_bool;
  else if (isInt8(init))
    return KitFunc::kithip_memset_i8;
  else if (isInt16(init))
    return KitFunc::kithip_memset_i16;
  else if (isInt32(init))
    return KitFunc::kithip_memset_i32;
  else if (isInt64(init))
    return KitFunc::kithip_memset_i64;
  else if (isFloat(init))
    return KitFunc::kithip_memset_float;
  else if (isDouble(init))
    return KitFunc::kithip_memset_double;
  else if (isPointer(init))
    return KitFunc::kithip_memset_from;
  else
    llvm_unreachable("lowerGPUMemset: Unsupported initializer type");
}

static KitFunc getMemsetFunc(const CallInst &call) {
  switch (*getTTIDFromKitIntrCall(call)) {
  case TTID::Cuda: return getMemsetFuncCuda(call);
  case TTID::Hip: return getMemsetFuncHip(call);
  default: break;
  }
  llvm_unreachable("lowerGPUMemset: TTID not handled");
}

bool LowerIntrinsics::lowerGPUMemset(CallInst &call) {
  Module &m = *call.getModule();
  FunctionCallee rtFunc = getRuntimeFunc(m, getMemsetFunc(call));
  return lowerCall(call, rtFunc);
}

bool LowerIntrinsics::lowerGPUMemoryIntrinsic(CallInst &call) {
  switch (call.getIntrinsicID()) {
  case Intrinsic::kit_gpu_memset: return lowerGPUMemset(call);
  default: break;
  }
  llvm_unreachable("lowerGPUMemoryIntrinsics: Intrinsic not handled");
}
