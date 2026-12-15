//===- ContainerUtilstest.cpp - Unit tests for container utilities --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Support/ContainerUtils.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include "gtest/gtest.h"

using namespace llvm;

namespace {

TEST(KitContainerUtils, getUniqueElem) {
  EXPECT_EQ(getUniqueElem(std::vector<long>({})), std::nullopt);
  EXPECT_EQ(getUniqueElem(std::vector<long>({1, 1})), std::nullopt);
  EXPECT_EQ(getUniqueElem(std::vector<long>({1, 2})), std::nullopt);
  EXPECT_EQ(getUniqueElem(std::vector<long>({1})), 1);

  EXPECT_EQ(getUniqueElem(SmallVector<char>({})), std::nullopt);
  EXPECT_EQ(getUniqueElem(SmallVector<char>({'1', '1'})), std::nullopt);
  EXPECT_EQ(getUniqueElem(SmallVector<char>({'1', '2'})), std::nullopt);
  EXPECT_EQ(getUniqueElem(SmallVector<char>({'1'})), '1');

  EXPECT_EQ(getUniqueElem(std::set<StringRef>({})), std::nullopt);
  EXPECT_EQ(getUniqueElem(std::set<StringRef>({"1", "2"})), std::nullopt);
  EXPECT_EQ(getUniqueElem(std::set<StringRef>({"1"})), "1");
  EXPECT_EQ(getUniqueElem(std::set<StringRef>({"1", "1"})), "1");

  EXPECT_EQ(getUniqueElem(SmallSet<float, 2>()), std::nullopt);
  EXPECT_EQ(getUniqueElem(SmallSet<float, 2>({0.1f, 2.34f})), std::nullopt);
  EXPECT_EQ(getUniqueElem(SmallSet<float, 2>({-0.1f})), -0.1f);
  EXPECT_EQ(getUniqueElem(SmallSet<float, 2>({-0.1f, -0.1f})), -0.1f);
}

} // namespace
