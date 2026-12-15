//===- LowerIntrinsics.h - Lower Kitsune's intrinsics ----------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Private implementation to lower Kitsune's reduce intrinsics. This only
// handles a subset of the intrinsics that need to be lowered in the compiler
// middle-end. Most intrinsics are lowered during codegen.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_LIB_TRANSFORMS_LOWER_INTRINSICS_H
#define KITSUNE_LIB_TRANSFORMS_LOWER_INTRINSICS_H

#include "kitsune/Core/IntrinsicKinds.h"

namespace llvm {

class CallInst;
class Function;
class Module;
class TTOptions;

namespace detail {

/// \addtogroup kitsune
/// @{

/// Implementation class to lower Kitsune's intrinsics in the middle-end.
class LowerIntrinsicsImpl {
protected:
  const TTOptions &tto;

  /// Flags that determine the subset of intrinsics that are lowered by an
  /// instance of this class. This is a mask obtained by OR'ing the members of
  /// the \ref KitIntrKind enum.
  KitIntrKinds kindsToLower;

protected:
  bool shouldLower(KitIntrKind kind) const;

  /// Lower a call to an index intrinsic. These intrinsics correspond to the
  /// threadIdx, blockIdx, blockDim, gridSize, and gridDim builtin objects. The
  /// call will be erased from the function. Always returns true.
  bool lowerGPUIndexIntrinsic(CallInst *call);

  /// Lower a call to an intrinsic that will be lowered to an operation on a GPU
  /// warp. The call will be erased from the function. Always returns true.
  bool lowerGPUWarpIntrinsic(CallInst *call);

  /// Lower a call to Kitsune's kit.reduce intrinsic. The call will be erased
  /// from the function. Always returns true.
  bool lowerReduceIntrinsic(CallInst *call);

  /// Lower a call to the given intrinsic. The original call will be erased from
  /// the parent after lowering. Always returns true.
  bool lowerIntrinsic(CallInst *call);

public:
  /// Construct an instance of the intrinsic lowering helper class. \p flags is
  /// a bit mask where each bit corresponds to an intrinsic kind to be lowered.
  /// This is obtained by OR'ing members of \ref KitIntrKind.
  LowerIntrinsicsImpl(const TTOptions &tto, KitIntrKinds kindsToLower)
      : tto(tto), kindsToLower(kindsToLower) {}

  LowerIntrinsicsImpl(const TTOptions &tto, KitIntrKind kindToLower)
      : LowerIntrinsicsImpl(tto, KitIntrKinds(kindToLower)) {}

  /// Lower calls to Kitsune's intrinsic in the given function. Lowering an
  /// intrinsic may result in calls to other intrinsics being created. This
  /// function will iterate until there are no intrinsics to be lowered. Returns
  /// true if at least one intrinsic was lowered, false otherwise.
  bool runOn(Function &f);

  /// Lower calls to Kitsune's intrinsic in the given module. Returns true if at
  /// least one intrinsic was lowered, false otherwise.
  bool runOn(Module &m);
};

/// @}

} // namespace detail

} // namespace llvm

#endif // KITSUNE_LIB_TRANSFORMS_LOWER_INTRINSICS_H
