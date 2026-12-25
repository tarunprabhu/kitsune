//===- FromStringTest.cpp - Unit tests for string conversions -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Support/FromString.h"

#include "gtest/gtest.h"

using namespace llvm;

namespace {

template <typename T> static T min() { return std::numeric_limits<T>::min(); }
template <typename T> static T max() { return std::numeric_limits<T>::max(); }

TEST(FromString, fromStringToI8) {
  EXPECT_FALSE(fromString<int8_t>(""));
  EXPECT_FALSE(fromString<int8_t>("-129"));
  EXPECT_FALSE(fromString<int8_t>("128"));
  EXPECT_FALSE(fromString<int8_t>("zero"));
  EXPECT_FALSE(fromString<int8_t>("0U"));

  EXPECT_EQ(fromString<int8_t>("-128"), min<int8_t>());
  EXPECT_EQ(fromString<int8_t>("-1"), -1);
  EXPECT_EQ(fromString<int8_t>("0"), 0);
  EXPECT_EQ(fromString<int8_t>("1"), 1);
  EXPECT_EQ(fromString<int8_t>("127"), max<int8_t>());
}

TEST(FromString, fromStringToU8) {
  EXPECT_FALSE(fromString<uint8_t>(""));
  EXPECT_FALSE(fromString<uint8_t>("-1"));
  EXPECT_FALSE(fromString<uint8_t>("256"));
  EXPECT_FALSE(fromString<uint8_t>("zero"));
  EXPECT_FALSE(fromString<uint8_t>("0U"));

  EXPECT_EQ(fromString<uint8_t>("0"), 0);
  EXPECT_EQ(fromString<uint8_t>("1"), 1);
  EXPECT_EQ(fromString<uint8_t>("254"), max<uint8_t>() - 1);
  EXPECT_EQ(fromString<uint8_t>("255"), max<uint8_t>());
}

TEST(FromString, fromStringToI16) {
  EXPECT_FALSE(fromString<int16_t>(""));
  EXPECT_FALSE(fromString<int16_t>("-32769"));
  EXPECT_FALSE(fromString<int16_t>("32768"));
  EXPECT_FALSE(fromString<int16_t>("zero"));
  EXPECT_FALSE(fromString<int16_t>("0U"));

  EXPECT_EQ(fromString<int16_t>("-32768"), min<int16_t>());
  EXPECT_EQ(fromString<int16_t>("-1"), -1);
  EXPECT_EQ(fromString<int16_t>("0"), 0);
  EXPECT_EQ(fromString<int16_t>("1"), 1);
  EXPECT_EQ(fromString<int16_t>("32767"), max<int16_t>());
}

TEST(FromString, fromStringToU16) {
  EXPECT_FALSE(fromString<uint16_t>(""));
  EXPECT_FALSE(fromString<uint16_t>("-1"));
  EXPECT_FALSE(fromString<uint16_t>("65536"));
  EXPECT_FALSE(fromString<uint16_t>("zero"));
  EXPECT_FALSE(fromString<uint16_t>("0U"));

  EXPECT_EQ(fromString<uint16_t>("0"), 0);
  EXPECT_EQ(fromString<uint16_t>("1"), 1);
  EXPECT_EQ(fromString<uint16_t>("65534"), max<uint16_t>() - 1);
  EXPECT_EQ(fromString<uint16_t>("65535"), max<uint16_t>());
}

TEST(FromString, fromStringToI32) {
  EXPECT_FALSE(fromString<int32_t>(""));
  EXPECT_FALSE(fromString<int32_t>("-2147483649"));
  EXPECT_FALSE(fromString<int32_t>("2147483648"));
  EXPECT_FALSE(fromString<int32_t>("zero"));
  EXPECT_FALSE(fromString<int32_t>("0U"));

  EXPECT_EQ(fromString<int32_t>("-2147483648"), min<int32_t>());
  EXPECT_EQ(fromString<int32_t>("-1"), -1);
  EXPECT_EQ(fromString<int32_t>("0"), 0);
  EXPECT_EQ(fromString<int32_t>("1"), 1);
  EXPECT_EQ(fromString<int32_t>("2147483647"), max<int32_t>());
}

TEST(FromString, fromStringToU32) {
  EXPECT_FALSE(fromString<uint32_t>(""));
  EXPECT_FALSE(fromString<uint32_t>("-1"));
  EXPECT_FALSE(fromString<uint32_t>("4294967296"));
  EXPECT_FALSE(fromString<uint32_t>("zero"));
  EXPECT_FALSE(fromString<uint32_t>("0U"));

  EXPECT_EQ(fromString<uint32_t>("0"), 0);
  EXPECT_EQ(fromString<uint32_t>("1"), 1);
  EXPECT_EQ(fromString<uint32_t>("4294967294"), max<uint32_t>() - 1);
  EXPECT_EQ(fromString<uint32_t>("4294967295"), max<uint32_t>());
}

TEST(FromString, fromStringToI64) {
  EXPECT_FALSE(fromString<int64_t>(""));
  EXPECT_FALSE(fromString<int64_t>("-9223372036854775809"));
  EXPECT_FALSE(fromString<int64_t>("9223372036854775808"));
  EXPECT_FALSE(fromString<int64_t>("zero"));
  EXPECT_FALSE(fromString<int64_t>("0U"));

  EXPECT_EQ(fromString<int64_t>("-9223372036854775808"), min<int64_t>());
  EXPECT_EQ(fromString<int64_t>("-1"), -1);
  EXPECT_EQ(fromString<int64_t>("0"), 0);
  EXPECT_EQ(fromString<int64_t>("1"), 1);
  EXPECT_EQ(fromString<int64_t>("9223372036854775807"), max<int64_t>());
}

TEST(FromString, fromStringToU64) {
  EXPECT_FALSE(fromString<uint64_t>(""));
  EXPECT_FALSE(fromString<uint64_t>("-1"));
  EXPECT_FALSE(fromString<uint64_t>("18446744073709551616"));
  EXPECT_FALSE(fromString<uint64_t>("zero"));
  EXPECT_FALSE(fromString<uint64_t>("0U"));

  EXPECT_EQ(fromString<uint64_t>("0"), 0);
  EXPECT_EQ(fromString<uint64_t>("1"), 1);
  EXPECT_EQ(fromString<uint64_t>("18446744073709551614"), max<uint64_t>() - 1);
  EXPECT_EQ(fromString<uint64_t>("18446744073709551615"), max<uint64_t>());
}

} // namespace
