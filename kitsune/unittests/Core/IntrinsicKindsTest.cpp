//=- IntrinsicKindsTest.cpp - Unit tests for Kitsune's intrinsic categories -=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/IntrinsicKinds.h"

#include "gtest/gtest.h"

using namespace llvm;

namespace {

TEST(KitIntrinsicKinds, hasKind) {
  EXPECT_FALSE(hasKind(0x0, KitIntrKind::Unknown));
  EXPECT_FALSE(hasKind(0x0, KitIntrKind::Other));
  EXPECT_FALSE(hasKind(0x0, KitIntrKind::SerialNumThreads));
  EXPECT_FALSE(hasKind(0x0, KitIntrKind::GPUAlloca));

  EXPECT_FALSE(hasKind(-1L, KitIntrKind::Unknown));
  EXPECT_TRUE(hasKind(-1L, KitIntrKind::Other));
  EXPECT_TRUE(hasKind(-1L, KitIntrKind::GPUReduce));
  EXPECT_TRUE(hasKind(-1L, KitIntrKind::CPUAlloca));
  EXPECT_TRUE(hasKind(-1L, KitIntrKind::SerialNumThreads));

  KitIntrKinds cpuKinds = KitIntrKind::CPUAlloca | KitIntrKind::CPUReduce;
  EXPECT_FALSE(hasKind(cpuKinds, KitIntrKind::Unknown));
  EXPECT_FALSE(hasKind(cpuKinds, KitIntrKind::Other));
  EXPECT_FALSE(hasKind(cpuKinds, KitIntrKind::GPUAlloca));
  EXPECT_FALSE(hasKind(cpuKinds, KitIntrKind::GPUReduce));
  EXPECT_FALSE(hasKind(cpuKinds, KitIntrKind::GPUWarp));
  EXPECT_TRUE(hasKind(cpuKinds, KitIntrKind::CPUAlloca));
  EXPECT_TRUE(hasKind(cpuKinds, KitIntrKind::CPUReduce));

  KitIntrKinds gpuKinds = KitIntrKind::GPUAlloca | KitIntrKind::GPUIndex |
                          KitIntrKind::GPUReduce | KitIntrKind::GPUWarp;
  EXPECT_FALSE(hasKind(gpuKinds, KitIntrKind::Unknown));
  EXPECT_FALSE(hasKind(gpuKinds, KitIntrKind::Other));
  EXPECT_FALSE(hasKind(gpuKinds, KitIntrKind::CPUAlloca));
  EXPECT_FALSE(hasKind(gpuKinds, KitIntrKind::CPUReduce));
  EXPECT_TRUE(hasKind(gpuKinds, KitIntrKind::GPUAlloca));
  EXPECT_TRUE(hasKind(gpuKinds, KitIntrKind::GPUIndex));
  EXPECT_TRUE(hasKind(gpuKinds, KitIntrKind::GPUReduce));
  EXPECT_TRUE(hasKind(gpuKinds, KitIntrKind::GPUWarp));
}

} // namespace
