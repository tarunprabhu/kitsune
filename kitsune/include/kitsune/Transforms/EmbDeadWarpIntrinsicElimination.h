//- EmbDeadWarpIntrinsicElimination.h - Erase dead wrap intrinsics -*- C++ -*-//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Eliminate dead calls to warp-level intrinsics.
//
//===----------------------------------------------------------------------===//

#ifndef EMB_DEAD_WRAP_INTRINSIC_ELIMINATION_H
#define EMB_DEAD_WRAP_INTRINSIC_ELIMINATION_H

#include "kitsune/Passes/EmbPass.h"

namespace llvm {

/// \ingroup kitsune
/// Eliminate dead calls to warp-level intrinsics.
class EmbDeadWarpIntrinsicEliminationPass
    : public EmbFunctionPass<EmbDeadWarpIntrinsicEliminationPass> {
public:
  bool run(TTID tt, Function &devF, Module &hostM,
           ModuleAnalysisManager &hostMAM);

  using EmbFunctionPass<EmbDeadWarpIntrinsicEliminationPass>::run;
};

} // namespace llvm

#endif // EMB_DEAD_WRAP_INTRINSIC_ELIMINATION_H
