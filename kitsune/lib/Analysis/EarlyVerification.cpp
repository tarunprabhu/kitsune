//===- EarlyVerification.cpp - Kitsune-specific early verification --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Kitsune-specific verification that is carried out early in the optimization
// pipeline.
//
// This is run as early in the optimization pipeline as possible. The checks
// here catch issues that really ought to be caught by the frontends, though,
// admittedly, some of these may require more effort to catch in some frontends.
// This also provides a secondary safety net in case we want to use Kitsune in
// situations where there is no "reasonable" frontend - such as in a JIT
// compilation context.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Analysis/EarlyVerification.h"
#include "kitsune/Core/Diagnostics.h"
#include "kitsune/Core/LoopAttrs.h"
#include "kitsune/Core/LoopUtils.h"
#include "kitsune/Core/Reductions.h"
#include "kitsune/Core/TTUtils.h"
#include "kitsune/Core/ValueUtils.h"
#include "kitsune/Support/ErrorHandling.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Module.h"

using namespace llvm;

namespace {

class VerifyFunction {
private:
  LoopInfo &li;

private:
  bool verifyReductions(Function &f);

public:
  VerifyFunction(LoopInfo &li) : li(li) {}

  // Return false if at least one error was found in the function, true
  // otherwise.
  bool verify(Function &f);
};

class VerifyModule {
private:
  [[maybe_unused]] ModuleAnalysisManager &mam;
  [[maybe_unused]] FunctionAnalysisManager &fam;

public:
  VerifyModule(ModuleAnalysisManager &mam, FunctionAnalysisManager &fam)
      : mam(mam), fam(fam) {}

  // Return false if at least one error was found in the module, true otherwise.
  bool verify(Module &m);
};

class VerifyReductionsInNest {
protected:
  Loop &root;

protected:
  template <typename... Args> bool emitDiag(DiagID diagID, Args &&...args) {
    // We currently require perfectly nested tapir loops. This is unlikely to
    // change, so we always use the innermost loop for diagnostics.
    Loop *loop = getInnermostTapirLoopInNest(root);
    return ::emitDiagnostic(*loop, diagID, args...);
  }

  bool verifyStrategyConsistency(const Reductions &redxns);
  bool verifyStrategy(const ReductionInfo &redxn);
  bool verifyDestUses(const ReductionInfo &redxn);

public:
  VerifyReductionsInNest(Loop &root) : root(root) {}

  bool verify(const Reductions &redxns);
};

} // namespace

bool VerifyReductionsInNest::verifyStrategyConsistency(
    const Reductions &redxns) {
  // All reductions in a tapir loop nest must have consistent strategies.
  // Currently, all strategies must be identical, though this restriction could
  // potentially be relaxed in the future.
  auto mismatch = std::adjacent_find(
      redxns.begin(), redxns.end(),
      [](const ReductionInfo &r1, const ReductionInfo &r2) -> bool {
        return r1.strategy != r2.strategy;
      });
  if (mismatch != redxns.end())
    return emitDiag(DiagID::ErrInconsistentReduceStrategies);
  return true;
}

bool VerifyReductionsInNest::verifyStrategy(const ReductionInfo &redxn) {
  ReduceStrategy strategy = redxn.strategy;
  TTID tt = redxn.tt;
  if (isCPUTT(tt)) {
    if (!isCPUStrategy(strategy))
      return emitDiag(DiagID::ErrInvalidReduceStrategyForTT, strategy, tt);
  } else if (isGPUTT(tt)) {
    if (!isGPUStrategy(strategy))
      return emitDiag(DiagID::ErrInvalidReduceStrategyForTT, strategy, tt);
  } else if (tt != TTID::Custom) {
    // We ignore the custom tapir target because it is not clear what we ought
    // to do in that case.
    llvm_unreachable("Unknown tapir target category");
  }
  return true;
}

bool VerifyReductionsInNest::verifyDestUses(const ReductionInfo &redxn) {
  ArrayRef<BasicBlock *> bbv = root.getBlocks();
  SmallSet<BasicBlock *, 4> bbs;
  bbs.insert(bbv.begin(), bbv.end());
  Value *dest = redxn.getDest();

  SmallVector<Instruction *, 1> uses;
  for (Use &u : dest->uses())
    if (auto *inst = dyn_cast<Instruction>(u.getUser()))
      if (bbs.contains(inst->getParent()))
        uses.push_back(inst);

  if (uses.size() > 1)
    return emitDiag(DiagID::ErrReduceDestUsedInLoop, getName(*dest));
  return true;
}

bool VerifyReductionsInNest::verify(const Reductions &redxns) {
  bool ok = true;
  ok &= verifyStrategyConsistency(redxns);
  for (const ReductionInfo &redxn : redxns) {
    ok &= verifyStrategy(redxn);
    ok &= verifyDestUses(redxn);
  }
  return ok;
}

bool VerifyFunction::verifyReductions(Function &f) {
  bool ok = true;
  for (Loop *root : getTopLevelTapirLoops(li)) {
    Reductions redxns = getReductions(*root);
    if (!redxns.empty())
      ok &= VerifyReductionsInNest(*root).verify(redxns);
  }
  return ok;
}

bool VerifyFunction::verify(Function &f) {
  bool ok = true;

  ok &= verifyReductions(f);

  return ok;
}

bool VerifyModule::verify(Module &m) {
  bool ok = true;

  // At this time, the only early verifications to be performed are on
  // functions. If we ever need to verify global variables or other module-level
  // entities, do those here.

  for (Function &f : m) {
    if (f.size()) {
      LoopInfo &li = fam.getResult<LoopAnalysis>(f);

      ok &= VerifyFunction(li).verify(f);
    }
  }
  return ok;
}

PreservedAnalyses EarlyVerificationPass::run(Module &m,
                                             ModuleAnalysisManager &mam) {
  FunctionAnalysisManager &fam =
      mam.getResult<FunctionAnalysisManagerModuleProxy>(m).getManager();

  bool ok = VerifyModule(mam, fam).verify(m);
  if (!ok && exitIfError)
    exitOnError();

  return PreservedAnalyses::all();
}
