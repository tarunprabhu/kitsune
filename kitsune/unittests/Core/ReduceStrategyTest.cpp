//===- ReduceStrategyTest.cpp - Unit tests for the ReduceStrategy enum ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/ReduceStrategy.h"

#include "gtest/gtest.h"

using namespace llvm;

namespace {

TEST(KitReduceStrategy, fromInt) {
  EXPECT_EQ(fromInt<ReduceStrategy>(0), ReduceStrategy::Auto);
  EXPECT_EQ(fromInt<ReduceStrategy>(1), ReduceStrategy::Naive);
  EXPECT_EQ(fromInt<ReduceStrategy>(2), ReduceStrategy::Direct);
  EXPECT_EQ(fromInt<ReduceStrategy>(6), ReduceStrategy::GPUSharedMemory);
  EXPECT_EQ(fromInt<ReduceStrategy>(10), ReduceStrategy::GPUWarpShuffle);
  EXPECT_EQ(fromInt<ReduceStrategy>(14),
            ReduceStrategy::GPUWarpShuffleWithSharedMemory);
}

TEST(KitReduceStrategy, fromString) {
  EXPECT_EQ(fromString<ReduceStrategy>("auto"), ReduceStrategy::Auto);
  EXPECT_EQ(fromString<ReduceStrategy>("naive"), ReduceStrategy::Naive);
  EXPECT_EQ(fromString<ReduceStrategy>("direct"), ReduceStrategy::Direct);
  EXPECT_EQ(fromString<ReduceStrategy>("shmem"),
            ReduceStrategy::GPUSharedMemory);
  EXPECT_EQ(fromString<ReduceStrategy>("wshfl"),
            ReduceStrategy::GPUWarpShuffle);
  EXPECT_EQ(fromString<ReduceStrategy>("wshflshmem"),
            ReduceStrategy::GPUWarpShuffleWithSharedMemory);
}

TEST(KitReduceStrategy, isCPUStrategy) {
  EXPECT_TRUE(isCPUStrategy(ReduceStrategy::Auto));
  EXPECT_TRUE(isCPUStrategy(ReduceStrategy::Naive));
  EXPECT_TRUE(isCPUStrategy(ReduceStrategy::Direct));

  EXPECT_FALSE(isCPUStrategy(ReduceStrategy::GPUSharedMemory));
  EXPECT_FALSE(isCPUStrategy(ReduceStrategy::GPUWarpShuffle));
  EXPECT_FALSE(isCPUStrategy(ReduceStrategy::GPUWarpShuffleWithSharedMemory));
}

TEST(KitReduceStrategy, isGPUStrategy) {
  EXPECT_TRUE(isGPUStrategy(ReduceStrategy::Auto));
  EXPECT_TRUE(isGPUStrategy(ReduceStrategy::Naive));
  EXPECT_TRUE(isGPUStrategy(ReduceStrategy::Direct));
  EXPECT_TRUE(isGPUStrategy(ReduceStrategy::GPUSharedMemory));
  EXPECT_TRUE(isGPUStrategy(ReduceStrategy::GPUWarpShuffle));
  EXPECT_TRUE(isGPUStrategy(ReduceStrategy::GPUWarpShuffleWithSharedMemory));
}

} // namespace
