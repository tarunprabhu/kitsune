//===- Pass.h - Base class for Kitsune-specific passes ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Base class for Kitsune-specific passes.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_PASSES_PASS_H
#define KITSUNE_PASSES_PASS_H

#include "llvm/IR/PassManager.h"

namespace llvm {

/// \addtogroup kitsune
/// @{

/// CRTP mixin for Kitsune-specific passes. This is not intended to much except
/// act as a marker indicating that a pass is Kitsune-specific. Kitsune's
/// passes are not strictly required to inherit from this. Inheriting from
/// PassInfoMixin is ok, but it means that some functionality such as running
/// verifiers immediately after the pass using --kit-verify=passes will not
/// work.
template <typename P> class KitPass : public PassInfoMixin<P> {};

/// Type trait to check if a pass is Kitsune-specific.
template <typename P>
static constexpr bool is_kitsune_pass = std::is_base_of_v<KitPass<P>, P>;

/// @}

} // namespace llvm

#endif // KITSUNE_PASSES_PASS_H
