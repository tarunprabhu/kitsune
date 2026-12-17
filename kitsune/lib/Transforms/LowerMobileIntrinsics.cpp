//===- LowerMobileIntrinsics.cpp - Lower mobile intrinsics ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower Kitsune's mobile intrinsics.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/LibFuncs.h"
#include "kitsune/Core/ValueUtils.h"
#include "kitsune/Transforms/LowerIntrinsics.h"
#include "llvm/IR/Instructions.h"

#define DEBUG_TYPE "kit-lower-intrinsics"

using namespace llvm;

bool LowerIntrinsics::lowerMobileInit(CallInst &call) {
  auto getMobileInitFunc = [](CallInst &call) -> KitFunc {
    // TODO: Currently, we always lower to a runtime function provided by
    // Kitsune that runs on the host. We should probably lower this differently
    // depending on how the buffer is being used. In some cases, it may be
    // better to do the initialization on the device.
    Value *init = call.getArgOperand(3);
    if (isBool(init))
      return KitFunc::kitrt_mobile_init_bool;
    else if (isInt8(init))
      return KitFunc::kitrt_mobile_init_i8;
    else if (isInt16(init))
      return KitFunc::kitrt_mobile_init_i16;
    else if (isInt32(init))
      return KitFunc::kitrt_mobile_init_i32;
    else if (isInt64(init))
      return KitFunc::kitrt_mobile_init_i64;
    else if (isFloat(init))
      return KitFunc::kitrt_mobile_init_float;
    else if (isDouble(init))
      return KitFunc::kitrt_mobile_init_double;
    else if (isPointer(init))
      return KitFunc::kitrt_mobile_init_from;
    else
      llvm_unreachable("Unsupported initializer type");
  };

  Module &m = *call.getModule();
  FunctionCallee rtFunc = getRuntimeFunc(m, getMobileInitFunc(call));
  return lowerCall(call, rtFunc);
}

bool LowerIntrinsics::lowerMobileIntrinsic(CallInst &call) {
  switch (call.getIntrinsicID()) {
  case Intrinsic::kit_mobile_init: return lowerMobileInit(call);
  default: break;
  }
  llvm_unreachable("lowerMobileIntrinsics: Intrinsic ID not handled");
}
