//===- FromString.cpp - Conversion functions from strings -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Functions to parse types from their string representations. The parsing of
// Kitsune-specific types are handled in other files. This contains
// implementations of conversions to built-in types. While there are standard
// library functions for these, this provides an interface that is more
// consistent with other conversion functions in Kitsune.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Support/FromString.h"
#include "kitsune/Support/TypeTraits.h"

#include <limits>

using namespace llvm;

template <typename T, std::enable_if_t<std::is_sint_v<T>, int> = 0>
static std::optional<T> fromString(StringRef s, unsigned radix) {
  errno = 0;
  char *end;
  const int64_t v = strtoll(s.data(), &end, radix);

  if (end == s.data() || *end != '\0' || errno == ERANGE ||
      v < std::numeric_limits<T>::min() || v > std::numeric_limits<T>::max())
    return std::nullopt;
  return v;
}

template <typename T, std::enable_if_t<std::is_uint_v<T>, int> = 0>
static std::optional<T> fromString(StringRef str, unsigned radix) {
  errno = 0;
  char *end;
  const char *s = str.data();

  // We cannot directly use strtoull with str == "-1" and T == uint64_t because
  // the standard wraps negative numbers, which results in -1 being accepted.
  // Instead, we must explicitly look for a minus sign.
  while (*s != '\0' && isspace(*s))
    s++;

  if (*s == '-')
    return std::nullopt;

  const uint64_t v = strtoull(s, &end, radix);
  if (end == s || *end != '\0' || errno == ERANGE ||
      v < std::numeric_limits<T>::min() || v > std::numeric_limits<T>::max())
    return std::nullopt;
  return v;
}

template <> std::optional<int8_t> llvm::fromString(StringRef s) {
  return ::fromString<int8_t>(s, 10);
}

template <> std::optional<int16_t> llvm::fromString(StringRef s) {
  return ::fromString<int16_t>(s, 10);
}

template <> std::optional<int32_t> llvm::fromString(StringRef s) {
  return ::fromString<int32_t>(s, 10);
}

template <> std::optional<int64_t> llvm::fromString(StringRef s) {
  return ::fromString<int64_t>(s, 10);
}

template <> std::optional<uint8_t> llvm::fromString(StringRef s) {
  return ::fromString<uint8_t>(s, 10);
}

template <> std::optional<uint16_t> llvm::fromString(StringRef s) {
  return ::fromString<uint16_t>(s, 10);
}

template <> std::optional<uint32_t> llvm::fromString(StringRef s) {
  return ::fromString<uint32_t>(s, 10);
}

template <> std::optional<uint64_t> llvm::fromString(StringRef s) {
  return ::fromString<uint64_t>(s, 10);
}
