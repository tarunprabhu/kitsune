//===- ContainerUtils.h - Generic utilities for containers -----*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Generic utilities for containers. These are intended to work with both STL
// containers and LLVM-specific ADT's.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_SUPPORT_CONTAINER_UTILS_H
#define KITSUNE_SUPPORT_CONTAINER_UTILS_H

#include "kitsune/Support/TypeTraits.h"

#include <optional>

namespace llvm {

/// \addtogroup kitsune
/// @{

/// If the container \p container has a single element, return that. In all
/// other cases, return std::nullopt.
template <typename E, template <typename, typename...> class C,
          typename... Args,
          std::enable_if_t<std::is_iterable_v<C<E, Args...>>, int> = 0>
std::optional<E> getUniqueElem(const C<E, Args...> &container) {
  if (std::distance(container.begin(), container.end()) == 1)
    return *container.begin();
  return std::nullopt;
}

/// If the container \p container has a single element, return that. In all
/// other cases, return std::nullopt.
///
/// This overload is provided to deal with LLVM's Small* ADT's whose second
/// parameter is a non-optional integer.
template <typename E, template <typename, auto, typename...> class C, auto N,
          typename... Args,
          std::enable_if_t<std::is_iterable_v<C<E, N, Args...>>, int> = 0>
std::optional<E> getUniqueElem(const C<E, N, Args...> &container) {
  if (std::distance(container.begin(), container.end()) == 1)
    return *container.begin();
  return std::nullopt;
}

/// @}

} // namespace llvm

#endif // KITSUNE_SUPPORT_CONTAINER_UTILS_H
