//===- IntrinsicKinds.cpp - Categories for Kitsune's intrinsics -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Categories for Kitsune's intrinsics.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/IntrinsicKinds.h"
#include "kitsune/Support/ErrorHandling.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/FormatVariadic.h"

using namespace llvm;

template <> std::optional<KitIntrKind> llvm::fromString(StringRef s) {
  return StringSwitch<std::optional<KitIntrKind>>(s)
      .Case("other", KitIntrKind::Other)
      .Case("cpualloca", KitIntrKind::CPUAlloca)
      .Case("cpureduce", KitIntrKind::CPUReduce)
      .Case("gpualloca", KitIntrKind::GPUAlloca)
      .Case("gpuindex", KitIntrKind::GPUIndex)
      .Case("gpureduce", KitIntrKind::GPUReduce)
      .Case("gpuwarp", KitIntrKind::GPUWarp)
      .Case("serialnumthreads", KitIntrKind::SerialNumThreads)
      .Default(std::nullopt);
}

template <> std::string llvm::toString(const KitIntrKind &kind) {
  switch (kind) {
  case KitIntrKind::Other: return "other";
  case KitIntrKind::CPUAlloca: return "cpualloca";
  case KitIntrKind::CPUReduce: return "cpureduce";
  case KitIntrKind::GPUAlloca: return "gpualloca";
  case KitIntrKind::GPUIndex: return "gpuindex";
  case KitIntrKind::GPUReduce: return "gpureduce";
  case KitIntrKind::GPUWarp: return "gpuwarp";
  case KitIntrKind::SerialNumThreads: return "serialnumthreads";
  case KitIntrKind::Unknown: break;
  }
  llvm_unreachable("toString: Kitsune intrinsic kind not handled");
}

Expected<KitIntrKinds> llvm::parseKitIntrKindPassParams(StringRef params) {
  KitIntrKinds kinds = 0x0;
  while (!params.empty()) {
    StringRef param;
    std::tie(param, params) = params.split(';');
    if (std::optional<KitIntrKind> kind = fromString<KitIntrKind>(param))
      kinds |= *kind;
    else
      return make_error<StringError>(
          formatv("invalid intrinsic kind '{}'", param).str(),
          inconvertibleErrorCode());
  }
  return kinds;
}
