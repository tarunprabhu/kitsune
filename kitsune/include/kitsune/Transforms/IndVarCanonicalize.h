//===- IndVarCanonicalize.h - Canonicalize tapir loop indvars ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Canonicalize the induction variable of tapir loops. The IndVarSimplify pass
// does not always canonicalize induction variables. This pass does not modify
// any existing induction variables - instead, where it can infer trip counts,
// it will add a canonical induction variable. The primary induction variable of
// the loop would now become a secondary IV, while any secondary IV's that will
// remain unchanged.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_TRANSFORMS_INDVAR_CANONICALIZE_H
#define KITSUNE_TRANSFORMS_INDVAR_CANONICALIZE_H

#include "kitsune/Passes/Pass.h"

namespace llvm {

/// \ingroup kitsune
/// Canonicalize the primary induction variable of tapir loops.
class IndVarCanonicalizePass : public KitPass<IndVarCanonicalizePass> {
public:
  PreservedAnalyses run(Function &f, FunctionAnalysisManager &am);
};

} // namespace llvm

#endif // KITSUNE_TRANSFORMS_INDVAR_CANONICALIZE_H
