//===- Functional.h - Miscellaneous "functional" utilities -----*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Miscellaneous utilities with a functional flavor.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_FUNCTIONAL_H
#define KITSUNE_CORE_FUNCTIONAL_H

#include <type_traits>

namespace llvm {

/// \addtogroup kitsune
/// @{

namespace func {

/// Return the first "truthy" value from the given list of arguments. This is
/// very much like the or function from CommonLisp.
template <typename T, std::enable_if_t<std::is_convertible_v<T, bool>, int> = 0>
inline constexpr T Or(T v1, T v2) {
  return v1 ? v1 : v2;
}

} // namespace func

/// @}

} // namespace llvm

#endif // KITSUNE_CORE_FUNCTIONAL_H
