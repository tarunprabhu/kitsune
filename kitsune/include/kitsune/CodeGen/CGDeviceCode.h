//===- CGDeviceCode.h - Compile embedded bitcode to device code -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Generate device code from embedded bitcode. Stash this device code in the
// "host" module in which the bitcode was embedded.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CODEGEN_CG_DEVICE_CODE_H
#define KITSUNE_CODEGEN_CG_DEVICE_CODE_H

#include "kitsune/Core/TTOptions.h"
#include "kitsune/Passes/Pass.h"

namespace llvm {

class ModulePass;
class PassRegistry;

/// \ingroup kitsune
/// @{

/// Compiles embedded bitcode in a module to device code. Updates the
/// initializers of the global variables that are to contain the device code.
/// Remove the globals containing the embedded bitcode.
class CGDeviceCodePass : public KitPass<CGDeviceCodePass> {
protected:
  const TTOptions &tto;

public:
  CGDeviceCodePass(const TTOptions &tto) : tto(tto) {}

  PreservedAnalyses run(Module &m, ModuleAnalysisManager &am);
};

/// Create a legacy pass to compile embedded bitcode in a module to device code.
/// This must always be called with a TTOptions object. The only reason a
/// default is provided is so this can be called from LinkAllPasses.h.
ModulePass *createCGDeviceCodeLegacyPass(const TTOptions &tto = TTOptions());

void initializeCGDeviceCodeLegacyPassPass(PassRegistry &);

/// @}

} // namespace llvm

#endif // KITSUNE_CODEGEN_CG_DEVICE_CODE_H
