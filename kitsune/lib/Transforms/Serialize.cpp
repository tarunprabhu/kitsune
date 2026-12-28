//===- Serialize.cpp - Serialize certain tapir constructs -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass serializes certain tapir constructs.
//
// Currently, it only serializes certain tapir loops. These either cannot be
// lowered using a certain tapir target, or may degrade performance if lowered
// using the tapir target.
//
// In the future, it may also be used with standalone tapir tasks that are not
// currently supported.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Transforms/Serialize.h"
#include "kitsune/Core/Diagnostics.h"
#include "kitsune/Core/LoopAttrs.h"
#include "kitsune/Core/LoopUtils.h"
#include "kitsune/Core/TTUtils.h"
#include "kitsune/Shared/RTNestUtils.h"
#include "kitsune/Support/CommandLineOptions.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Transforms/Utils/TapirUtils.h"

#define DEBUG_TYPE "kit-serialize"

using namespace llvm;

// Verbose mode for this pass. It is probably not worth promoting this to a
// frontend option. If this option is provided, a message will be emitted when
// a loop is serialized.
//
// FIXME: The current default is to emit remarks. This is not how LLVM generally
// operates. However, as Kitsune is under heavy development and is being used
// with more complex codes, it is useful for this pass to be verbose by default.
static cl::opt<bool> clVerbose(
    "serialize-verbose", cl::init(true), cl::Hidden,
    cl::cat(cl::catKitClDevOpts),
    cl::desc(
        "The verbosity level of the kit-serialize pass. Must be one of [0,1]"));

namespace {

class SerializeImpl {
protected:
  const SerializeOptions &opts;
  LoopInfo &li;
  ScalarEvolution &se;

protected:
  void removeSyncRegionAndSync(Value *syncRegion);
  Loop *getRoot(Loop *loop);
  bool serializeLoop(Loop &loop);
  bool serializeDeepLoops();
  bool serializeUnresolvedLoops();

public:
  SerializeImpl(const SerializeOptions &opts, LoopInfo &li, ScalarEvolution &se)
      : opts(opts), li(li), se(se) {}

  bool runOn(Function &f);
};

} // namespace

// If the given syncregion has only a single use, and the user is a sync
// instruction, remove both the sync instruction and the syncregion. Returns
// true if the syncregion was removed, false otherwise.
void SerializeImpl::removeSyncRegionAndSync(Value *syncRegion) {
  if (syncRegion->hasOneUse()) {
    User *user = syncRegion->use_begin()->getUser();
    if (auto *syncInst = dyn_cast<SyncInst>(user)) {
      assert(syncInst->getNumSuccessors() == 1 &&
             "Sync instruction must have a single successor");
      BasicBlock *succ = syncInst->getSuccessor(0);
      UncondBrInst::Create(succ, syncInst->getIterator());
      syncInst->eraseFromParent();

      assert(isa<CallBase>(syncRegion) &&
             "syncregion in detach instruction must be a call");
      cast<CallBase>(syncRegion)->eraseFromParent();
    }
  }
}

// Get the root of the tapir loop nest of which loop is a constituent.
Loop *SerializeImpl::getRoot(Loop *loop) {
  if (!loop)
    return nullptr;
  else if (*getPerfectLevelAttr(*loop) == 1)
    return loop;
  else
    return getRoot(loop->getParentLoop());
}

// Serialize the loop depending on the loop level. Always returns true.
//
// TODO: This currently serializes tapir loops whose depth is greater than 3.
// For deep loop nests like this, we should consider serializing one or more
// outer loops instead of the inner ones.
bool SerializeImpl::serializeLoop(Loop &loop) {
  Value *syncRegion = getTapirLoopSyncRegion(loop);
  unsigned level = *getPerfectLevelAttr(loop);

  if (clVerbose)
    emitDiagnostic(loop, DiagID::RemarkSerializedLoop);

  // TODO: Once there is better multi-target support, we may be able to just set
  // the tapir loop target to `serial` and let kit-loop-spawning deal with it.
  serializeTapirLoop(loop);
  removeSyncRegionAndSync(syncRegion);

  // Adjust the depth annotation at the root of the loop nest. We start looking
  // at the parent because the loop itself will no longer contain any tapir loop
  // annotations. We know that the innermost loops in a nest will be serialized
  // before a loop at a higher level in the same nest. Therefore, we can use the
  // level of the loop that was just serialized to determine the new depth of
  // the nest.
  if (Loop *root = getRoot(loop.getParentLoop()))
    addPerfectDepthAttr(*root, level - 1);

  return true;
}

// We currently do not allow interleaving serial loops between two tapir
// loops. For instance, the following is not allowed:
//
//   forall (i ...)
//     for (j ...)
//       forall (k ...)
//
// We are, therefore, guaranteed to only have situations like the following
//
//   forall (i ...)            forall (i ...)          forall (i ...)
//     forall (j ...)            forall (j ...)          forall (j ...)
//       forall (k ...)            forall (k ...)
//         forall (l ...)
//
// We do not support lowering of tapir loop nests with depth greater than
// NEST_MAX_DEPTH. This will serialize the innermost loops in nests with depth
// greater than NEST_MAX_DEPTH.
//
// TODO: In some cases, serializing the outermost loops may result in better
// performance. We should analyze the loop nest and determine whether to
// serialize the outer loops instead of the inner ones.
bool SerializeImpl::serializeDeepLoops() {
  bool changed = false;
  for (Loop *loop : getTopLevelTapirLoops(li)) {
    SmallVector<Loop *, 0> nest = getTapirLoopsInNest(*loop);
    if (nest.size() > NEST_MAX_DEPTH)
      for (unsigned j = nest.size(); j > NEST_MAX_DEPTH; --j)
        changed |= serializeLoop(*nest[j - 1]);
  }
  return changed;
}

// Unresolved loops are tapir loops whose trip count cannot be determined
// without entering the root of the nest of which it is a part. In other words,
// it is loop-variant with respect to the root of the nest. An example of an
// unresolved loop is the inner `j` loop in the example below:
//
//     forall (int i : [0, n])
//       forall (int j : [0, i])
//         ...
//
// GPU kernels must be launched with known trip counts along each dimension.
// This requires knowing the trip counts of all loops in the nest. Clearly, this
// is not possible for unresolved loops such as the inner loop in the example
// above. One way this could be done is to determine the maximum possible trip
// count of the 'j' loop - but this cannot always be determined.
//
// Currently, we handle this case by serializing any unresolved loops in a nest.
// This is only done for unresolved loops with a GPU-centric tapir target.
//
// There are special cases that must be handled. Consider the parallel loop nest
// below:
//
//     forall (int i : [0, n])
//       forall (int j : [0, i])
//         forall (int k : [0, n])
//           ...
//
// In this case, the 'j' loop at depth 2 is unresolved, but the 'k' loop at
// depth 3 is resolved. However, we must serialize both the 'j' and 'k' loops in
// this case since a non-tapir loop cannot be sandwiched between two tapir
// loops.
bool SerializeImpl::serializeUnresolvedLoops() {
  auto shouldSerializeUnresolved = [this](const Loop &loop) -> bool {
    switch (SerializeUnresolved(this->opts.unresolvedLoops)) {
    case SerializeUnresolved::Never: return false;
    case SerializeUnresolved::Always: return true;
    case SerializeUnresolved::GPU: return isGPUTT(*getTargetAttr(loop));
    }
    llvm_unreachable("SerializeUnresolved not handled");
  };

  bool changed = false;
  for (Loop *loop : getTopLevelTapirLoops(li)) {
    if (shouldSerializeUnresolved(*loop)) {
      SmallVector<Loop *, 4> nest = getTapirLoopsInNest(*loop);
      for (unsigned i = 1, e = nest.size(); i < e; ++i) {
        std::optional<Loop::LoopBounds> bounds = nest[i]->getBounds(se);
        if (!bounds.has_value() ||
            !nest[0]->isLoopInvariant(&bounds->getFinalIVValue())) {
          for (unsigned j = nest.size(); j > i; --j)
            changed |= serializeLoop(*nest[j - 1]);
          break;
        }
      }
    }
  }
  return changed;
}

bool SerializeImpl::runOn(Function &f) {
  bool changed = false;

  if (opts.deepLoops)
    changed |= serializeDeepLoops();

  if (opts.unresolvedLoops)
    changed |= serializeUnresolvedLoops();

  return changed;
}

Expected<SerializeOptions> llvm::parseSerializeOptions(StringRef params) {
  SerializeOptions opts;
  while (!params.empty()) {
    StringRef param;
    std::tie(param, params) = params.split(';');

    if (param == "deep")
      opts.serializeDeepLoops(true);
    else if (param == "no-deep")
      opts.serializeDeepLoops(false);
    else if (param == "unresolved-never")
      opts.serializeUnresolvedLoops(SerializeUnresolved::Never);
    else if (param == "unresolved-gpu")
      opts.serializeUnresolvedLoops(SerializeUnresolved::GPU);
    else if (param == "unresolved-always")
      opts.serializeUnresolvedLoops(SerializeUnresolved::Always);
    else
      return make_error<StringError>(
          formatv("invalid kit-serialize pass parameter '{}'", param).str(),
          inconvertibleErrorCode());
  }
  return opts;
}

PreservedAnalyses SerializePass::run(Function &f, FunctionAnalysisManager &am) {
  LoopInfo &li = am.getResult<LoopAnalysis>(f);
  ScalarEvolution &se = am.getResult<ScalarEvolutionAnalysis>(f);

  if (SerializeImpl(opts, li, se).runOn(f))
    return PreservedAnalyses::none();
  return PreservedAnalyses::all();
}
