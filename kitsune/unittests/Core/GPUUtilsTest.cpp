//===- GPUUtilsTest.cpp - Tests for GPU utilities -------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/GPUUtils.h"
#include "kitsune/Core/KitOptions.h"
#include "kitsune/Core/TTOptions.h"

#include "gtest/gtest.h"

using namespace llvm;

namespace {

TEST(KitGPUUtils, toInt) {
  EXPECT_EQ((int)GPUDynMemAllocKind::Global, 1);
  EXPECT_EQ((int)GPUDynMemAllocKind::UVM, 2);
}

TEST(KitGPUUtils, toString) {
  EXPECT_EQ(toString(GPUDynMemAllocKind::Global), "global");
  EXPECT_EQ(toString(GPUDynMemAllocKind::UVM), "uvm");
}

TEST(KitGPUUtils, fromInt) {
  EXPECT_FALSE(fromInt<GPUDynMemAllocKind>(0));
  EXPECT_EQ(fromInt<GPUDynMemAllocKind>(1), GPUDynMemAllocKind::Global);
  EXPECT_EQ(fromInt<GPUDynMemAllocKind>(2), GPUDynMemAllocKind::UVM);
  EXPECT_FALSE(fromInt<GPUDynMemAllocKind>(3));
}

TEST(KitGPUUtils, fromString) {
  EXPECT_FALSE(fromString<GPUDynMemAllocKind>(""));
  EXPECT_FALSE(fromString<GPUDynMemAllocKind>("UVM"));

  EXPECT_EQ(fromString<GPUDynMemAllocKind>("global"),
            GPUDynMemAllocKind::Global);
  EXPECT_EQ(fromString<GPUDynMemAllocKind>("uvm"), GPUDynMemAllocKind::UVM);
}

TEST(KitGPUUtils, getGPUWarpSize) {
  auto getTTO = [](const KitOptions &kitOpts) -> TTOptions {
    TTOptions tto;
    tto.init(kitOpts, OptimizationLevel::O1, FPOpFusionMode::Standard);
    return tto;
  };

  auto checkNVIDIA = [&](StringRef arch) {
    // The TTOptions object is intended to be created from either command-line
    // options or a frontend. Since we have neither here, the best we can do is
    // create a KitOptions object since it allows setting the fields manually.
    KitOptions kitOpts;
    kitOpts.setTTID(TTID::Cuda);
    kitOpts.setHipArch(arch);

    // All NVIDIA GPU's currently have a warp size of 32.
    EXPECT_EQ(getGPUWarpSize(TTID::Cuda, getTTO(kitOpts)), 32U);

    // The wavefrontsize* target features are ignored.
    kitOpts.setHipFeatures("+wavefrontsize32");
    EXPECT_EQ(getGPUWarpSize(TTID::Cuda, getTTO(kitOpts)), 32U);

    kitOpts.setHipFeatures("+wavefrontsize64");
    EXPECT_EQ(getGPUWarpSize(TTID::Cuda, getTTO(kitOpts)), 32U);
  };

  auto checkAMD = [&](StringRef arch, unsigned warpSize) {
    // The TTOptions object is intended to be created from either command-line
    // options or a frontend. Since we have neither here, the best we can do is
    // create a KitOptions object since it allows setting the fields manually.
    KitOptions kitOpts;
    kitOpts.setTTID(TTID::Hip);
    kitOpts.setHipArch(arch);

    // If +wavefront32 or +wavefront64 are not present in the target features,
    // the default wavefront size for the AMD GPU will be returned.
    EXPECT_EQ(getGPUWarpSize(TTID::Hip, getTTO(kitOpts)), warpSize);

    // If both +wavefront32 and +wavefront64 are set, they are ignored and the
    // default for the architecture is returned.
    kitOpts.setHipFeatures("+wavefrontsize32,+wavefrontsize64");
    EXPECT_EQ(getGPUWarpSize(TTID::Hip, getTTO(kitOpts)), warpSize);

    // Otherwise, the presence of exactly one of +wavefront32, or +wavefront64,
    // will determine the warp size that is returned.
    kitOpts.setHipFeatures("+wavefrontsize32");
    EXPECT_EQ(getGPUWarpSize(TTID::Hip, getTTO(kitOpts)), 32U);

    kitOpts.setHipFeatures("+wavefrontsize64");
    EXPECT_EQ(getGPUWarpSize(TTID::Hip, getTTO(kitOpts)), 64U);
  };

  KitOptions kitOpts;

  // We just pick a handful of architectures just for sanity. The implementation
  // of this function relies on utilities from LLVM itself, so it is not clear
  // what is to be gained by doing more exhaustive testing.
  //
  // We do not test what happens when an invalid architecture or a tapir target
  // is provided. The code is designed to fail catastrophically in these cases.
  checkNVIDIA("sm_80");
  checkAMD("gfx1103", /*defaultWarpSize=*/32);
  checkAMD("gfx90a", /*defaultWarpSize=*/64);
}

} // namespace
