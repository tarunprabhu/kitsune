//===- TypeTraitsTest.cpp - Unit tests for type traits --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Support/TypeTraits.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include "gtest/gtest.h"

namespace {

using Bool = bool;

TEST(KitTypeTraits, isBool) {
  EXPECT_TRUE(std::is_bool_v<bool>);
  EXPECT_TRUE(std::is_bool_v<const bool>);
  EXPECT_TRUE(std::is_bool_v<Bool>);

  EXPECT_FALSE(std::is_bool_v<bool &>);
  EXPECT_FALSE(std::is_bool_v<const bool &>);

  EXPECT_FALSE(std::is_bool_v<int8_t>);
  EXPECT_FALSE(std::is_bool_v<uint8_t>);
  EXPECT_FALSE(std::is_bool_v<unsigned char>);
}

TEST(KitTypeTraits, isInteger) {
  EXPECT_TRUE(std::is_integer_v<int8_t>);
  EXPECT_TRUE(std::is_integer_v<int16_t>);
  EXPECT_TRUE(std::is_integer_v<int32_t>);
  EXPECT_TRUE(std::is_integer_v<int64_t>);
  EXPECT_TRUE(std::is_integer_v<uint8_t>);
  EXPECT_TRUE(std::is_integer_v<uint16_t>);
  EXPECT_TRUE(std::is_integer_v<uint32_t>);
  EXPECT_TRUE(std::is_integer_v<uint64_t>);

  EXPECT_TRUE(std::is_integer_v<char>);
  EXPECT_TRUE(std::is_integer_v<signed char>);
  EXPECT_TRUE(std::is_integer_v<unsigned char>);
  EXPECT_TRUE(std::is_integer_v<short>);
  EXPECT_TRUE(std::is_integer_v<int>);
  EXPECT_TRUE(std::is_integer_v<long>);
  EXPECT_TRUE(std::is_integer_v<long long>);
  EXPECT_TRUE(std::is_integer_v<unsigned>);
  EXPECT_TRUE(std::is_integer_v<unsigned char>);
  EXPECT_TRUE(std::is_integer_v<unsigned short>);
  EXPECT_TRUE(std::is_integer_v<unsigned int>);
  EXPECT_TRUE(std::is_integer_v<unsigned long>);
  EXPECT_TRUE(std::is_integer_v<unsigned long long>);

  EXPECT_TRUE(std::is_integer_v<const int8_t>);
  EXPECT_TRUE(std::is_integer_v<const int16_t>);
  EXPECT_TRUE(std::is_integer_v<const int32_t>);
  EXPECT_TRUE(std::is_integer_v<const int64_t>);
  EXPECT_TRUE(std::is_integer_v<const uint8_t>);
  EXPECT_TRUE(std::is_integer_v<const uint16_t>);
  EXPECT_TRUE(std::is_integer_v<const uint32_t>);
  EXPECT_TRUE(std::is_integer_v<const uint64_t>);

  EXPECT_TRUE(std::is_integer_v<const char>);
  EXPECT_TRUE(std::is_integer_v<const signed char>);
  EXPECT_TRUE(std::is_integer_v<const unsigned char>);
  EXPECT_TRUE(std::is_integer_v<const short>);
  EXPECT_TRUE(std::is_integer_v<const int>);
  EXPECT_TRUE(std::is_integer_v<const long>);
  EXPECT_TRUE(std::is_integer_v<const long long>);
  EXPECT_TRUE(std::is_integer_v<const unsigned>);
  EXPECT_TRUE(std::is_integer_v<const unsigned char>);
  EXPECT_TRUE(std::is_integer_v<const unsigned short>);
  EXPECT_TRUE(std::is_integer_v<const unsigned int>);
  EXPECT_TRUE(std::is_integer_v<const unsigned long>);
  EXPECT_TRUE(std::is_integer_v<const unsigned long long>);

  EXPECT_FALSE(std::is_integer_v<int8_t &>);
  EXPECT_FALSE(std::is_integer_v<int16_t &>);
  EXPECT_FALSE(std::is_integer_v<int32_t &>);
  EXPECT_FALSE(std::is_integer_v<int64_t &>);
  EXPECT_FALSE(std::is_integer_v<uint8_t &>);
  EXPECT_FALSE(std::is_integer_v<uint16_t &>);
  EXPECT_FALSE(std::is_integer_v<uint32_t &>);
  EXPECT_FALSE(std::is_integer_v<uint64_t &>);

  EXPECT_FALSE(std::is_integer_v<bool>);
  EXPECT_FALSE(std::is_integer_v<const bool>);
  EXPECT_FALSE(std::is_integer_v<Bool>);
}

TEST(KitTypeTraits, isSint) {
  EXPECT_TRUE(std::is_sint_v<int8_t>);
  EXPECT_TRUE(std::is_sint_v<int16_t>);
  EXPECT_TRUE(std::is_sint_v<int32_t>);
  EXPECT_TRUE(std::is_sint_v<int64_t>);
  EXPECT_TRUE(std::is_sint_v<const int8_t>);
  EXPECT_TRUE(std::is_sint_v<const int16_t>);
  EXPECT_TRUE(std::is_sint_v<const int32_t>);
  EXPECT_TRUE(std::is_sint_v<const int64_t>);

  EXPECT_FALSE(std::is_sint_v<uint8_t>);
  EXPECT_FALSE(std::is_sint_v<uint16_t>);
  EXPECT_FALSE(std::is_sint_v<uint32_t>);
  EXPECT_FALSE(std::is_sint_v<uint64_t>);
  EXPECT_FALSE(std::is_sint_v<const uint8_t>);
  EXPECT_FALSE(std::is_sint_v<const uint16_t>);
  EXPECT_FALSE(std::is_sint_v<const uint32_t>);
  EXPECT_FALSE(std::is_sint_v<const uint64_t>);

  EXPECT_FALSE(std::is_sint_v<bool>);
  EXPECT_FALSE(std::is_sint_v<const bool>);
  EXPECT_FALSE(std::is_sint_v<float>);
  EXPECT_FALSE(std::is_sint_v<const float>);
  EXPECT_FALSE(std::is_sint_v<double>);
  EXPECT_FALSE(std::is_sint_v<const double>);
  EXPECT_FALSE(std::is_sint_v<long double>);
  EXPECT_FALSE(std::is_sint_v<const long double>);
  EXPECT_FALSE(std::is_sint_v<int &>);
  EXPECT_FALSE(std::is_sint_v<const long &>);
  EXPECT_FALSE(std::is_sint_v<void *>);
}

TEST(KitTypeTraits, isUint) {
  EXPECT_TRUE(std::is_uint_v<uint8_t>);
  EXPECT_TRUE(std::is_uint_v<uint16_t>);
  EXPECT_TRUE(std::is_uint_v<uint32_t>);
  EXPECT_TRUE(std::is_uint_v<uint64_t>);
  EXPECT_TRUE(std::is_uint_v<const uint8_t>);
  EXPECT_TRUE(std::is_uint_v<const uint16_t>);
  EXPECT_TRUE(std::is_uint_v<const uint32_t>);
  EXPECT_TRUE(std::is_uint_v<const uint64_t>);

  EXPECT_FALSE(std::is_uint_v<int8_t>);
  EXPECT_FALSE(std::is_uint_v<int16_t>);
  EXPECT_FALSE(std::is_uint_v<int32_t>);
  EXPECT_FALSE(std::is_uint_v<int64_t>);
  EXPECT_FALSE(std::is_uint_v<const int8_t>);
  EXPECT_FALSE(std::is_uint_v<const int16_t>);
  EXPECT_FALSE(std::is_uint_v<const int32_t>);
  EXPECT_FALSE(std::is_uint_v<const int64_t>);

  EXPECT_FALSE(std::is_uint_v<bool>);
  EXPECT_FALSE(std::is_uint_v<const bool>);
  EXPECT_FALSE(std::is_uint_v<float>);
  EXPECT_FALSE(std::is_uint_v<const float>);
  EXPECT_FALSE(std::is_uint_v<double>);
  EXPECT_FALSE(std::is_uint_v<const double>);
  EXPECT_FALSE(std::is_uint_v<long double>);
  EXPECT_FALSE(std::is_uint_v<const long double>);
  EXPECT_FALSE(std::is_uint_v<int &>);
  EXPECT_FALSE(std::is_uint_v<const long &>);
  EXPECT_FALSE(std::is_uint_v<void *>);
}

TEST(KitTypeTraits, isFloat) {
  using Float = float;

  EXPECT_FALSE(std::is_float_v<int32_t>);
  EXPECT_FALSE(std::is_float_v<double>);
  EXPECT_FALSE(std::is_float_v<long double>);
  EXPECT_FALSE(std::is_float_v<float *>);
  EXPECT_FALSE(std::is_float_v<float &>);
  EXPECT_FALSE(std::is_float_v<const float &>);

  EXPECT_TRUE(std::is_float_v<Float>);
  EXPECT_TRUE(std::is_float_v<float>);
  EXPECT_TRUE(std::is_float_v<const float>);
}

TEST(KitTypeTraits, isDouble) {
  using Double = double;

  EXPECT_FALSE(std::is_double_v<int64_t>);
  EXPECT_FALSE(std::is_double_v<float>);
  EXPECT_FALSE(std::is_double_v<long double>);
  EXPECT_FALSE(std::is_double_v<double *>);
  EXPECT_FALSE(std::is_double_v<double &>);
  EXPECT_FALSE(std::is_double_v<const double &>);

  EXPECT_TRUE(std::is_double_v<Double>);
  EXPECT_TRUE(std::is_double_v<double>);
  EXPECT_TRUE(std::is_double_v<const double>);
}

TEST(KitTypeTraits, isLongDouble) {
  using LongDouble = long double;

  EXPECT_FALSE(std::is_long_double_v<int64_t>);
  EXPECT_FALSE(std::is_long_double_v<double>);
  EXPECT_FALSE(std::is_long_double_v<long double *>);
  EXPECT_FALSE(std::is_long_double_v<long double &>);
  EXPECT_FALSE(std::is_long_double_v<const long double &>);

  EXPECT_TRUE(std::is_long_double_v<LongDouble>);
  EXPECT_TRUE(std::is_long_double_v<long double>);
  EXPECT_TRUE(std::is_long_double_v<const long double>);
}

TEST(KitTypeTraits, isStringRef) {
  EXPECT_FALSE(std::is_stringref_v<std::string>);
  EXPECT_FALSE(std::is_stringref_v<const char *>);
  EXPECT_FALSE(std::is_stringref_v<llvm::StringLiteral>);
  EXPECT_FALSE(std::is_stringref_v<const llvm::StringRef &>);

  EXPECT_TRUE(std::is_stringref_v<llvm::StringRef>);
  EXPECT_TRUE(std::is_stringref_v<const llvm::StringRef>);
}

struct Iterable {
  int begin();
  int end();
};

struct NotIterableB {
  int begin();
};

struct NotIterableE {
  int end();
};

struct NotIterable2 {};

TEST(KitTypeTraits, isIterable) {
  EXPECT_FALSE(std::is_iterable_v<NotIterable2>);
  EXPECT_FALSE(std::is_iterable_v<NotIterableB>);
  EXPECT_FALSE(std::is_iterable_v<NotIterableE>);
  EXPECT_TRUE(std::is_iterable_v<Iterable>);
}

TEST(KitTypeTraits, isStringLike) {
  EXPECT_FALSE(std::is_string_like_v<const char *>);
  EXPECT_FALSE(std::is_string_like_v<char[12]>);

  EXPECT_TRUE(std::is_string_like_v<std::string>);
  EXPECT_TRUE(std::is_string_like_v<llvm::StringRef>);
  EXPECT_TRUE(std::is_string_like_v<llvm::StringLiteral>);
  EXPECT_TRUE(std::is_string_like_v<llvm::SmallString<0>>);
  EXPECT_TRUE(std::is_string_like_v<llvm::SmallString<8>>);
}

TEST(KitTypeTraits, isSmallString) {
  EXPECT_TRUE(std::is_small_string_v<llvm::SmallString<8>>);
  EXPECT_TRUE(std::is_small_string_v<llvm::SmallString<0>>);

  EXPECT_FALSE(std::is_small_string_v<std::string>);
  EXPECT_FALSE(std::is_small_string_v<llvm::StringRef>);
  EXPECT_FALSE(std::is_small_string_v<llvm::StringLiteral>);
}

TEST(KitTypeTraits, isSmallSet) {
  EXPECT_TRUE((std::is_small_set_v<llvm::SmallSet<int, 0>>));
  EXPECT_TRUE((std::is_small_set_v<llvm::SmallSet<llvm::StringRef, 4>>));

  EXPECT_FALSE((std::is_small_set_v<llvm::SmallVector<int, 2>>));
  EXPECT_FALSE(std::is_small_set_v<llvm::SmallString<1024>>);
  EXPECT_FALSE(std::is_small_set_v<std::set<int>>);
}

TEST(KitTypeTraits, isSmallVector) {
  EXPECT_TRUE((std::is_small_vector_v<llvm::SmallVector<int, 0>>));
  EXPECT_TRUE((std::is_small_vector_v<llvm::SmallVector<llvm::StringRef, 0>>));

  EXPECT_FALSE((std::is_small_vector_v<llvm::SmallSet<int, 2>>));
  EXPECT_FALSE(std::is_small_vector_v<llvm::SmallString<8>>);
  EXPECT_FALSE(std::is_small_vector_v<std::vector<int>>);
}

enum class Enum {
  Zero,
  One,
};

TEST(KitTypeTraits, canConvertFromLLVMValue) {
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<int8_t>);
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<uint8_t>);
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<int16_t>);
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<uint16_t>);
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<int32_t>);
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<int64_t>);
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<uint64_t>);
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<float>);
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<double>);
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<llvm::StringRef>);
  EXPECT_TRUE(std::can_convert_from_llvm_value_v<Enum>);

  EXPECT_FALSE(std::can_convert_from_llvm_value_v<long double>);
  EXPECT_FALSE(std::can_convert_from_llvm_value_v<std::vector<int>>);
  EXPECT_FALSE(std::can_convert_from_llvm_value_v<std::string>);
  EXPECT_FALSE(std::can_convert_from_llvm_value_v<const char *>);
  EXPECT_FALSE(std::can_convert_from_llvm_value_v<void *>);

  EXPECT_TRUE(std::can_convert_from_llvm_value_v<int8_t>);
}

} // namespace
