//===- Serialize.h - Serialize certain tapir constructs ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Serialize certain tapir constructs.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_TRANSFORMS_SERIALIZE_H
#define KITSUNE_TRANSFORMS_SERIALIZE_H

#include "kitsune/Passes/Pass.h"

/// \addtogroup kitsune
/// @{

namespace llvm {

/// Additional options that control when unresolved loops are serialized
enum class SerializeUnresolved : uint8_t {
  /// Never serialize unresolved loops
  Never = 0,

  /// By default, unresolved loops are always serialized when the tapir target
  /// of the loop is GPU-centric
  GPU = 1,

  /// Always serialize unresolved loops
  Always = 3,
};

/// Options that control which constructs are serialized by the kit-serialize
/// pass.
class SerializeOptions {
public:
  /// If true, deep loop nests should be serialized.
  uint8_t deepLoops : 1;

  /// If true, "unresolved" loops should be serialized. In this context,
  /// "unresolved" loops are those with level > 1 in a loop nest whose trip
  /// count is variant with respect to the root of the loop nest. The root of
  /// the nest is said to have level == 1, so an unresolved loop must be a
  /// descendant of the root of a tapir loop nest.
  uint8_t unresolvedLoops : 2;

public:
  constexpr SerializeOptions()
      : deepLoops(true), unresolvedLoops((uint8_t)SerializeUnresolved::Never) {}

  void serializeDeepLoops(bool serialize) { deepLoops = serialize; }

  void serializeUnresolvedLoops(SerializeUnresolved when) {
    unresolvedLoops = (uint8_t)when;
  }
};

/// Serialize certain tapir constructs.
class SerializePass : public KitPass<SerializePass> {
protected:
  const SerializeOptions opts;

public:
  SerializePass(SerializeOptions opts = SerializeOptions()) : opts(opts) {}

  PreservedAnalyses run(Function &f, FunctionAnalysisManager &am);
};

/// Parse options for the kit-serialize pass from opt's pass pipeline.
Expected<SerializeOptions> parseSerializeOptions(StringRef params);

/// @}

} // namespace llvm

#endif // KITSUNE_TRANSFORMS_SERIALIZE_H
