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

TEST(KitIntrinsicsKinds, fromString) {
  EXPECT_EQ(fromString<KitIntrKind>(""), std::nullopt);
  EXPECT_EQ(fromString<KitIntrKind>("unknown"), std::nullopt);

  EXPECT_EQ(fromString<KitIntrKind>("cpualloca"), KitIntrKind::CPUAlloca);
  EXPECT_EQ(fromString<KitIntrKind>("cpureduce"), KitIntrKind::CPUReduce);
  EXPECT_EQ(fromString<KitIntrKind>("gpualloca"), KitIntrKind::GPUAlloca);
  EXPECT_EQ(fromString<KitIntrKind>("gpuindex"), KitIntrKind::GPUIndex);
  EXPECT_EQ(fromString<KitIntrKind>("gpureduce"), KitIntrKind::GPUReduce);
  EXPECT_EQ(fromString<KitIntrKind>("gpuwarp"), KitIntrKind::GPUWarp);
  EXPECT_EQ(fromString<KitIntrKind>("serialthreads"),
            KitIntrKind::SerialNumThreads);
}

TEST(KitIntrinsicKinds, contains) {
  KitIntrKinds none = KitIntrKinds::none();
  EXPECT_FALSE(none.contains(KitIntrKind::Unknown));
  EXPECT_FALSE(none.contains(KitIntrKind::Other));
  EXPECT_FALSE(none.contains(KitIntrKind::SerialNumThreads));
  EXPECT_FALSE(none.contains(KitIntrKind::GPUAlloca));

  KitIntrKinds all = KitIntrKinds::all();
  EXPECT_FALSE(all.contains(KitIntrKind::Unknown));
  EXPECT_TRUE(all.contains(KitIntrKind::Other));
  EXPECT_TRUE(all.contains(KitIntrKind::GPUReduce));
  EXPECT_TRUE(all.contains(KitIntrKind::CPUAlloca));
  EXPECT_TRUE(all.contains(KitIntrKind::SerialNumThreads));

  KitIntrKinds cpuKinds = KitIntrKind::CPUAlloca | KitIntrKind::CPUReduce;
  EXPECT_FALSE(cpuKinds.contains(KitIntrKind::Unknown));
  EXPECT_FALSE(cpuKinds.contains(KitIntrKind::Other));
  EXPECT_FALSE(cpuKinds.contains(KitIntrKind::GPUAlloca));
  EXPECT_FALSE(cpuKinds.contains(KitIntrKind::GPUReduce));
  EXPECT_FALSE(cpuKinds.contains(KitIntrKind::GPUWarp));
  EXPECT_TRUE(cpuKinds.contains(KitIntrKind::CPUAlloca));
  EXPECT_TRUE(cpuKinds.contains(KitIntrKind::CPUReduce));

  KitIntrKinds gpuKinds = KitIntrKind::GPUAlloca | KitIntrKind::GPUIndex |
                          KitIntrKind::GPUReduce | KitIntrKind::GPUWarp;
  EXPECT_FALSE(gpuKinds.contains(KitIntrKind::Unknown));
  EXPECT_FALSE(gpuKinds.contains(KitIntrKind::Other));
  EXPECT_FALSE(gpuKinds.contains(KitIntrKind::CPUAlloca));
  EXPECT_FALSE(gpuKinds.contains(KitIntrKind::CPUReduce));
  EXPECT_TRUE(gpuKinds.contains(KitIntrKind::GPUAlloca));
  EXPECT_TRUE(gpuKinds.contains(KitIntrKind::GPUIndex));
  EXPECT_TRUE(gpuKinds.contains(KitIntrKind::GPUReduce));
  EXPECT_TRUE(gpuKinds.contains(KitIntrKind::GPUWarp));
}

} // namespace
