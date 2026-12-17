//===- IntrinsicKinds.h - Categories for Kitsune's intrinsics --*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Categories for Kitsune's intrinsics.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_INTRINSIC_KINDS_H
#define KITSUNE_CORE_INTRINSIC_KINDS_H

#include "kitsune/Support/FromString.h"
#include "kitsune/Support/ToString.h"

namespace llvm {

/// \addtogroup @kitsune
/// @{

/// Helper class that is a collection of intrinsic kinds. These kinds are the
/// categories into which Kitsune's intrinsics can be grouped. These are used
/// almost exclusively during lowering; the category of an intrinsic determines
/// when, in the pass pipeline, it is lowered.
class KitIntrKinds {
public:
  /// The "categories" of intrinsics to be lowered. Depending on the intrinsic,
  /// it may have to be lowered at different points in Kitsune's pipeline. For
  /// instance, reduce intrinsics intended to run on a GPU must be lowered only
  /// after outlining into a device code module since the lowering will
  /// typically generate convergent code that is not allowed in standard tapir
  /// loops.
  ///
  /// The kinds here are logical groupings and do not necessarily correspond to
  /// particular intrinsics, or even groups of them. For instance, the
  /// \ref CPUNumThreads refers to just the @llvm.kit.cpu.num.threads intrinsic.
  /// \ref GPUReduce kind corresponds to the @llvm.kit.reduce intrinsic, but
  /// where the TTID argument in a call is a GPU-centric tapir target, while
  /// \ref CPUReduce is the same, except that the TTID argument in a call is
  /// CPU-centric. Meanwhile, the \ref GPUIndex kind covers a set of intrinsics,
  /// in this case, those that return the thread, thread-group and related
  /// indices on GPU's.
  ///
  /// The members of this enumeration are flags - the integer representation of
  /// each member must have a single set bit. These can be OR'ed together to
  /// form a mask that will be used by the \ref lowerIntrinsics functions.
  ///
  enum KitIntrKind {
    /// The intrinsic is not Kitsune-specific.
    Unknown = 0x0,

    /// Kind for an intrinsic that does not fit into any specific category.
    Other = 0x1,

    /// The @llvm.kit.cpu.num.threads intrinsic called with the 'serial' tapir
    /// target.
    SerialNumThreads = 0x2,

    /// The @llvm.kit.reduce intrinsic where the TTID argument in the call is a
    /// CPU-centric tapir target.
    CPUReduce = 0x4,

    /// The @llvm.kit.reduce intrinsic where the TTID argument in the call is a
    /// GPU-centric tapir target.
    GPUReduce = 0x8,

    /// The "index" intrinsics that return the indices of threads, thread groups
    /// etc. on GPU's.
    GPUIndex = 0x10,

    /// The intrinsics that will be lowered to warp-level operations on GPU's.
    GPUWarp = 0x20,

    /// The @llvm.kit.alloca intrinsic where the TTID argument in the call is a
    /// CPU-centric tapir target.
    CPUAlloca = 0x40,

    /// The @llvm.kit.alloca intrinsic where the TTID argument in the call is a
    /// CPU-centric tapir target.
    GPUAlloca = 0x80,
  };

  // Sanity check. Code elsewhere in the compiler assumes that this is the case.
  static_assert(KitIntrKind::Unknown == 0,
                "Value of KitIntrKind::Unknown must be zero");

private:
  uint64_t mask = 0;

public:
  constexpr KitIntrKinds() = default;
  constexpr KitIntrKinds(const KitIntrKinds &) = default;
  constexpr KitIntrKinds(KitIntrKind kind) : KitIntrKinds((uint64_t)kind) {}
  constexpr KitIntrKinds(uint64_t mask) : mask(mask) {}

  constexpr bool contains(KitIntrKind kind) const { return mask & kind; }

  constexpr operator bool() const { return this->mask; }

  constexpr KitIntrKinds operator|(const KitIntrKind &kind) const {
    return mask | (uint64_t)kind;
  }

  constexpr KitIntrKinds operator|(const KitIntrKinds &other) const {
    return mask | other.mask;
  }

  constexpr KitIntrKinds &operator|=(const KitIntrKind &kind) {
    this->mask |= kind;
    return *this;
  }

  constexpr KitIntrKinds &operator|=(const KitIntrKinds &other) {
    this->mask |= other.mask;
    return *this;
  }

public:
  static constexpr KitIntrKinds none() { return KitIntrKinds(0); }
  static constexpr KitIntrKinds all() { return KitIntrKinds(-1L); }
};

// Convenience typedef.
using KitIntrKind = KitIntrKinds::KitIntrKind;

/// Parse a semicolon-separated list of intrinsic kinds. This will have been
/// obtained from the options passed to a pass on opt's command line.
Expected<KitIntrKinds> parseKitIntrKindPassParams(StringRef params);

/// @}

} // namespace llvm

#endif // KITSUNE_CORE_INTRINSIC_KINDS
