//===- FunctionalTest.cpp - Tests for Kitsune's functional utilities ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/Functional.h"

#include "gtest/gtest.h"

using namespace llvm;

TEST(Functional, FuncOr) {
  int ans = 42;

  EXPECT_EQ(func::Or(0, 0), 0);
  EXPECT_EQ(func::Or(0ULL, 1ULL), 1ULL);
  EXPECT_EQ(func::Or(0.0, -0.1), -0.1);
  EXPECT_EQ(func::Or<void*>(nullptr, &ans), &ans);

  EXPECT_EQ(func::Or(1ULL, 0ULL), 1ULL);
  EXPECT_EQ(func::Or(-0.1, 0.0), -0.1);
  EXPECT_EQ(func::Or<void*>(&ans, nullptr), &ans);
}
