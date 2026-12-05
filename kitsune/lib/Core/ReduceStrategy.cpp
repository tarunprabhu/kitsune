//===- ReduceStrategy.cpp - The ReduceStrategy enum -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The core reduction strategy enum.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/ReduceStrategy.h"
#include "kitsune/Support/ErrorHandling.h"
#include "llvm/ADT/StringSwitch.h"

using namespace llvm;

template <> StringRef llvm::toString<ReduceStrategy>() {
  return "llvm::ReduceStrategy";
}

template <> std::string llvm::toString(const ReduceStrategy &strategy) {
  switch (strategy) {
  case ReduceStrategy::Auto: return "auto";
  case ReduceStrategy::Naive: return "naive";
  case ReduceStrategy::Direct: return "direct";
  case ReduceStrategy::GPUSharedMemory: return "shmem";
  case ReduceStrategy::GPUWarpShuffle: return "wshfl";
  case ReduceStrategy::GPUWarpShuffleWithSharedMemory: return "wsfhlshmem";
  }
  llvm_unreachable("toString: ReduceStrategy not handled");
}

raw_ostream &llvm::operator<<(raw_ostream &os, const ReduceStrategy &strategy) {
  os << toString(strategy);
  return os;
}

template <> std::optional<ReduceStrategy> llvm::fromString(StringRef s) {
  return StringSwitch<std::optional<ReduceStrategy>>(s)
      .Case("auto", ReduceStrategy::Auto)
      .Case("naive", ReduceStrategy::Naive)
      .Case("direct", ReduceStrategy::Direct)
      .Case("shmem", ReduceStrategy::GPUSharedMemory)
      .Case("wshfl", ReduceStrategy::GPUWarpShuffle)
      .Case("wshflshmem", ReduceStrategy::GPUWarpShuffleWithSharedMemory)
      .Default(std::nullopt);
}

template <> std::optional<ReduceStrategy> llvm::fromInt(int64_t v) {
  switch (v) {
  case 0x0: return ReduceStrategy::Auto;
  case 0x1: return ReduceStrategy::Naive;
  case 0x2: return ReduceStrategy::Direct;
  case 0x6: return ReduceStrategy::GPUSharedMemory;
  case 0xA: return ReduceStrategy::GPUWarpShuffle;
  case 0xE: return ReduceStrategy::GPUWarpShuffleWithSharedMemory;
  default: return std::nullopt;
  }
}

bool llvm::isCPUStrategy(ReduceStrategy strategy) {
  switch (strategy) {
  case ReduceStrategy::Auto:
  case ReduceStrategy::Naive:
  case ReduceStrategy::Direct: //
    return true;
  case ReduceStrategy::GPUSharedMemory:
  case ReduceStrategy::GPUWarpShuffle:
  case ReduceStrategy::GPUWarpShuffleWithSharedMemory: //
    return false;
  }
  llvm_unreachable("isCPUStrategy: ReduceStrategy not handled");
}

bool llvm::isGPUStrategy(ReduceStrategy strategy) {
  switch (strategy) {
  case ReduceStrategy::Auto:
  case ReduceStrategy::Naive:
  case ReduceStrategy::Direct:
  case ReduceStrategy::GPUSharedMemory:
  case ReduceStrategy::GPUWarpShuffle:
  case ReduceStrategy::GPUWarpShuffleWithSharedMemory: //
    return true;
  }
  llvm_unreachable("isGPUStrategy: ReduceStrategy not handled");
}
