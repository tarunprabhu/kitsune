//===- LowerIntrinsics.h - Lower Kitsune's intrinsics ----------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Helper class to lower Kitsune's reduce intrinsics. This is shared by
// middle-end, codegen, and embedded bitcode passes.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_TRANSFORMS_LOWER_INTRINSICS_H
#define KITSUNE_TRANSFORMS_LOWER_INTRINSICS_H

#include "kitsune/Core/IntrinsicKinds.h"
#include "kitsune/Core/LibFuncs.h"
#include "kitsune/Passes/Pass.h"
#include "llvm/ADT/ArrayRef.h"

namespace llvm {

class CallInst;
class Function;
class Module;
class TTOptions;
class Value;

/// \addtogroup kitsune
/// @{

/// Implementation class to lower Kitsune's intrinsics in the middle-end.
class LowerIntrinsics {
protected:
  const TTOptions &tto;

  /// Flags that determine the subset of intrinsics that are lowered by an
  /// instance of this class. This is a mask obtained by OR'ing the members of
  /// the \ref KitIntrKind enum.
  KitIntrKinds kindsToLower;

protected:
  FunctionCallee getRuntimeFunc(Module &m, KitFunc rtFunc);

  /// Get the kitsune runtime function that will replace the intrinsic called in
  /// the given call instruction.
  FunctionCallee getRuntimeFunc(CallInst &call);

  /// Lower calls to @llvm.kit.alloca. This will insert an alloca into the block
  /// containing the call to the intrinsic. Always returns true.
  bool lowerAlloca(CallInst &call);

  /// Lower a call to kit.cpu.num.threads. Always returns true.
  bool lowerCPUNumThreads(CallInst &call);

  /// Lower a call to Kitsune's kit.gpu.memset intrinsic.
  bool lowerGPUMemset(CallInst &call);

  /// Lower a call to Kitsune's kernel launch intrinsic.
  bool lowerLaunchKernel(CallInst &call);

  /// Lower a call to Kitsune's thread launch intrinsic.
  bool lowerLaunchThreads(CallInst &call);

  /// Lower a call to Kitsune's kit.mobile.init intrinsic.
  bool lowerMobileInit(CallInst &call);

  /// Create a new call to the given function to replace an existing call. The
  /// debug info, metadata, and calling convention will be copied over from the
  /// original call. However, the attributes and tail call kind will not be
  /// copied. The new call is returned, but the original call will remain
  /// unchanged.
  ///
  /// The attributes are not copied because there are some intrinsics where the
  /// attributes cannot be copied over directly. To avoid having conditional
  /// statements in this function, we require the attributes to be copied over
  /// by callers.
  ///
  /// Because the result of the lowered intrinsic may be cast to a different
  /// type (typically this will be an address space cast), tail calls cannot be
  /// guaranteed.
  Value *createNewCallFor(CallInst &call, FunctionCallee f,
                          ArrayRef<Value *> args);

  /// Default lowering of a call to the runtime function \p rtFunc.
  bool lowerCall(CallInst &call, FunctionCallee rtFunc);

  /// Should the given be lowered. The call may not be to one of Kitsune's
  /// intrinsics.
  bool shouldLower(const CallInst &call);

  /// Delete the given call. This will be to an intrinsic whose lowering mode
  /// is `None`.
  bool lowerDelete(CallInst &call);

  /// Lower a call to an intrinsic that requires custom lowering.
  bool lowerCustom(CallInst &call);

  /// Replace the call to a Kitsune-specific intrinsic with a call to a runtime
  /// function. With the exception of the TTID, the arguments in the call will
  /// be passed to the runtime function. Always returns true.
  bool lowerToRuntimeFunc(CallInst &call);

  /// Lower a call to an index intrinsic. These intrinsics correspond to the
  /// threadIdx, blockIdx, blockDim, gridSize, and gridDim builtin objects. The
  /// call will be erased from the function. Always returns true.
  bool lowerGPUIndexIntrinsic(CallInst &call);

  /// Lower calls to Kitsnue's intrinsics that work with GPU memory.
  bool lowerGPUMemoryIntrinsic(CallInst &call);

  /// Lower a call to an intrinsic that will be lowered to an operation on a GPU
  /// warp. The call will be erased from the function. Always returns true.
  bool lowerGPUWarpIntrinsic(CallInst &call);

  /// Lower a call to one of Kitsune's launch intrinsics. This includes
  /// kit.async.gpu.kernel.launch, kit.async.cpu.threads.launch, and
  /// kit.cpu.threads.launch. The call will be erased from the function. Always
  /// returns true.
  bool lowerLaunchIntrinsic(CallInst &call);

  /// Lower Kitsune's mobile intrinsics.
  bool lowerMobileIntrinsic(CallInst &call);

  /// Lower a call to Kitsune's kit.reduce intrinsic. The call will be erased
  /// from the function. Always returns true.
  bool lowerReduceIntrinsic(CallInst &call);

  /// Lower a call to the given intrinsic. The original call will be erased from
  /// the parent after lowering. Always returns true.
  bool lowerIntrinsic(CallInst &call);

  /// Run one pass over the function to lower intrinsics. Returns true if at
  /// least one intrinsic was lowered, false otherwise.
  bool runOnce(Function &f);

public:
  /// Construct an instance of the intrinsic lowering helper class. \p flags is
  /// a bit mask where each bit corresponds to an intrinsic kind to be lowered.
  /// This is obtained by OR'ing members of \ref KitIntrKind.
  LowerIntrinsics(const TTOptions &tto, KitIntrKinds kindsToLower)
      : tto(tto), kindsToLower(kindsToLower) {}

  /// Lower calls to Kitsune's intrinsic in the given function. Lowering an
  /// intrinsic may result in calls to other intrinsics being created. This
  /// function will iterate until there are no intrinsics to be lowered. Returns
  /// true if at least one intrinsic was lowered, false otherwise.
  bool runOn(Function &f);

  /// Lower calls to Kitsune's intrinsic in the given module. Returns true if at
  /// least one intrinsic was lowered, false otherwise.
  bool runOn(Module &m);
};

/// Lower Kitsune-specific intrinsics in the host module.
class LowerIntrinsicsPass : public KitPass<LowerIntrinsicsPass> {
private:
  const TTOptions &tto;
  KitIntrKinds kindsToLower;

public:
  /// The kinds to lower by default. This is what is used when this pass is run
  /// during codegen.
  static constexpr KitIntrKinds defaultKinds = KitIntrKinds::all();

  /// The categories of intrinsics that are to be lowered during the early phase
  /// of Kitsune's pipeline
  static constexpr KitIntrKinds earlyKinds = KitIntrKind::SerialNumThreads |
                                             KitIntrKind::CPUAlloca |
                                             KitIntrKind::CPUReduce;

public:
  LowerIntrinsicsPass(const TTOptions &tto);
  LowerIntrinsicsPass(const TTOptions &tto, KitIntrKinds kindsToLower);

  PreservedAnalyses run(Function &f, FunctionAnalysisManager &am);
};

/// Parse options for the kit-lower-intrinsics pass from opt's pass pipeline.
/// The option cannot be a list. It must be a single option.
Expected<KitIntrKinds> parseLowerIntrinsicsPassParams(StringRef params);

/// @}

} // namespace llvm

#endif // KITSUNE_TRANSFORMS_LOWER_INTRINSICS_H
