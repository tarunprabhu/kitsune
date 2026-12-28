//===- LoopSpawning.cpp - Lower tapir loops -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower tapir loops.
//
// The implementation here is largely taken from the original tapir loop
// spawning pass implemented in llvm/lib/Transforms/LoopSpawningTI.cpp, but with
// Kitsune-specific changes.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Transforms/LoopSpawning.h"
#include "kitsune/Analysis/TTObjectsAnalysis.h"
#include "kitsune/Core/Diagnostics.h"
#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/LoopAttrs.h"
#include "kitsune/Core/LoopUtils.h"
#include "kitsune/Core/ModuleAttrs.h"
#include "kitsune/Core/Outlining.h"
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Targets/DivideAndConquerLoop.h"
#include "kitsune/Targets/LoopOutlineProcessor.h"
#include "kitsune/Transforms/LoweringUtils.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/OptimizationRemarkEmitter.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Transforms/Tapir/TapirLoopInfo.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/EscapeEnumerator.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/TapirUtils.h"

#define DEBUG_TYPE "kit-loop-spawning"

using namespace llvm;

namespace {

// ValueMaterializer to manage remapping uses of the tripcount in the helper
// function for the loop, when the only uses of tripcount occur in the
// condition for the loop backedge and, possibly, in metadata.
class ArgEndMaterializer final : public KitOutlineMaterializer {
private:
  Value *tc;
  Value *argEnd;

public:
  ArgEndMaterializer(const Value *syncRegion, Value *tc, Value *argEnd)
      : KitOutlineMaterializer(syncRegion), tc(tc), argEnd(argEnd) {}

  Value *materialize(Value *v) final {
    // If we're materializing metadata for the trip count, materialize empty
    // metadata instead.
    LLVMContext &ctx = v->getContext();
    if (auto *mdv = dyn_cast<MetadataAsValue>(v))
      if (auto *lam = dyn_cast<LocalAsMetadata>(mdv->getMetadata()))
        if (lam->getValue() == tc)
          return MetadataAsValue::get(ctx, MDTuple::get(ctx, {}));

    // Materialize TripCount with ArgEnd.  This should only occur in the loop
    // latch, and we'll overwrite the use of ArgEnd later.
    if (v == tc)
      return argEnd;

    // Otherwise go with the default behavior.
    return KitOutlineMaterializer::materialize(v);
  }
};

// The default loop-outline processor leaves the outlined Tapir loop as is.
class DefaultLoopProcessor : public KitLoopProcessor {
public:
  DefaultLoopProcessor(Module &m, const SpawningAnalyses &spawnAnalyses,
                       const TTOptions &ttOpts)
      : KitLoopProcessor(m, spawnAnalyses, ttOpts) {}

  void postProcessOutline(TapirLoopInfo &tapirLoop, TaskOutlineInfo &toi,
                          ValueToValueMapTy &vmap) override final {
    KitLoopProcessor::postProcessOutline(tapirLoop, toi, vmap);
    addSyncToOutlineReturns(tapirLoop, toi, vmap);
  }
};

// Process Tapir loops within the given function for loop spawning.
class LoopSpawningImpl {
private:
  using LoopCtrlsTy = DenseMap<Loop *, SmallVector<Value *, 3>>;
  using LoopInputSetsTy = DenseMap<Loop *, ValueSet>;
  using LoopInputsTy = DenseMap<Loop *, SmallVector<Value *>>;

private:
  AAResults &aa;
  AssumptionCache &ac;
  DominatorTree &dt;
  LoopInfo &li;
  OptimizationRemarkEmitter &ore;
  ScalarEvolution &se;
  TaskInfo &ti;
  TargetTransformInfo &tti;
  const TTObjects &ttObjs;
  const TTOptions &ttOpts;

  OutlineAnalyses outlineAnalyses;
  SpawningAnalyses spawnAnalyses;

  SmallVector<TapirLoopInfo *> tapirLoops;
  DenseMap<Task *, TapirLoopInfo *> taskToTapirLoop;
  DenseMap<Loop *, TapirLoopInfo *> loopToTapirLoop;
  DenseMap<TapirLoopInfo *, std::unique_ptr<LoopOutlineProcessor>>
      outlineProcessors;

private:
  // Record a Tapir loop defined by loop \p loop and task \p task.
  TapirLoopInfo *createTapirLoop(Loop *loop, Task *task);

  // Get the LoopOutlineProcessor for handling Tapir loop \p tapirLoop.
  std::unique_ptr<LoopOutlineProcessor> getOutlineProcessor(TapirLoopInfo *tl);

  // For all recorded Tapir loops, determine the function arguments and inputs
  // for the outlined helper functions for those loops.
  //
  // The \p loopArgs map will store the function arguments for the outlined
  // loop helper function. The \p loopInputs map will store the values passed to
  // the corresponding arguments of the outlined helper from the callsite.
  void populateTapirLoopInputs(Function &f, LoopInputSetsTy &loopInputSets,
                               LoopCtrlsTy &loopArgs, LoopCtrlsTy &loopInputs);

  // Associate tasks with Tapir loops that enclose them.
  void associateTasksToTapirLoops();

  // Get the set of basic blocks within the task of Tapir loop \p TL.  The \p
  // TaskBlocks vector stores all of these basic blocks.  The \p ReattachBlocks
  // set identifies which blocks are terminated by a reattach instruction that
  // terminates the task.  The \p DetachedRethrowBlocks set identifies which
  // blocks are terminated by detached-rethrow instructions that terminate the
  // task.  Entry points to shared exception-handling code is stored in the
  // \p SharedEHEntries set.
  //
  // This method relies on being executed on the Tapir loops in a function in
  // post order.
  void
  getTapirLoopTaskBlocks(TapirLoopInfo *tapirLoop,
                         SmallVectorImpl<BasicBlock *> &taskBlocks,
                         SmallPtrSetImpl<BasicBlock *> &reattachBlocks,
                         SmallPtrSetImpl<BasicBlock *> &detachedRethrowBlocks,
                         SmallPtrSetImpl<BasicBlock *> &sharedEHEntries,
                         SmallPtrSetImpl<BasicBlock *> &unreachableExits);

  // Outline Tapir loop \p tapirLoop into a helper function. The \p args set
  // specified the arguments to that helper function. The map \p vmap will
  // store the mapping of values in the original function to values in the
  // outlined helper. \p loopBlocks are all the blocks in the tapir loop. The
  // other sets of basic blocks are those that may require special handling.
  Function *createHelperForTapirLoop(
      TapirLoopInfo *tapirLoop, ValueSet &args, unsigned tcArgIndex,
      const SmallVectorImpl<BasicBlock *> &loopBlocks,
      const SmallPtrSetImpl<BasicBlock *> &detachedRethrowBlocks,
      const SmallPtrSetImpl<BasicBlock *> &sharedEHEntries,
      const SmallPtrSetImpl<BasicBlock *> &unreachableExits, Module *destM,
      ValueToValueMapTy &vmap);

  // Outline Tapir loop \p tapirLoop into a helper function. The \p args set
  // specified the arguments to that helper function. The map \p vmap will
  // store the mapping of values in the original function to values in the
  // outlined helper.
  Function *createHelperForTapirLoop(TapirLoopInfo *tapirLoop, ValueSet &args,
                                     unsigned ivArgIndex, unsigned tcArgIndex,
                                     Module *destM, ValueToValueMapTy &vmap,
                                     ValueToValueMapTy &inputMap);

  // Outline a tapir loop.
  void outlineTapirLoop(TapirLoopInfo *tapirLoop,
                        LoopInputSetsTy &loopInputSets,
                        LoopCtrlsTy &loopCtlArgs, LoopCtrlsTy &loopCtlInputs,
                        LoopInputSetsTy &loopArgs, LoopInputsTy &loopInputs,
                        DenseMap<Loop *, Instruction *> &loopArgStarts,
                        TaskOutlineMapTy &taskToOutline);

  // Outline all recorded Tapir loops in the function.
  TaskOutlineMapTy outlineAllTapirLoops(Function &f);

  // If loop \p loop defines a recorded tapir loop, returns the tapir loop info
  // for that tapir loop. Otherwise, return nullptr.
  TapirLoopInfo *getTapirLoop(Loop *loop);

  // If task \p task defines a recorded tapir loop, returns the tapir loop info
  // for that tapir loop. Otherwise, return nullptr.
  TapirLoopInfo *getTapirLoop(Task *task);

  // Check the loop \p loop can be lowered by this pass. If it cannot, for any
  // reason, emit a diagnostic and return false. Otherwise, return true.
  bool check(Loop &loop);

public:
  LoopSpawningImpl(AAResults &aa, AssumptionCache &ac, DominatorTree &dt,
                   LoopInfo &li, OptimizationRemarkEmitter &ore,
                   ScalarEvolution &se, TaskInfo &ti, TargetLibraryInfo &tli,
                   TargetTransformInfo &tti, const TTObjects &ttObjs,
                   const TTOptions &ttOpts)
      : aa(aa), ac(ac), dt(dt), li(li), ore(ore), se(se), ti(ti), tti(tti),
        ttObjs(ttObjs), ttOpts(ttOpts), outlineAnalyses(aa, ac, dt),
        spawnAnalyses(ac, dt, li, ore, se, tli, tti, ti) {}

  bool run(Function &f);
};

} // namespace

// Record a Tapir loop defined by loop \p loop and task \p task.
TapirLoopInfo *LoopSpawningImpl::createTapirLoop(Loop *loop, Task *task) {
  if (!check(*loop))
    exitOnError();

  PredicatedScalarEvolution pse(se, *loop);
  TapirLoopInfo *tapirLoop = new TapirLoopInfo(loop, task, ore);
  tapirLoop->collectIVs(pse, DEBUG_TYPE, &ore);
  Value *tc = tapirLoop->getOrCreateTripCount(pse, DEBUG_TYPE, &ore);
  llvm::errs() << *loop->getLoopLatch() << "\n";
  if (!tc)
    emitDiagExit(*loop, DiagID::ErrTapirLoopNoFiniteTripCount);

  tapirLoops.push_back(tapirLoop);
  taskToTapirLoop[task] = tapirLoop;
  loopToTapirLoop[loop] = tapirLoop;
  outlineProcessors[tapirLoop] = getOutlineProcessor(tapirLoop);

  return tapirLoop;
}

TapirLoopInfo *LoopSpawningImpl::getTapirLoop(Loop *loop) {
  return loopToTapirLoop.lookup_or(loop, nullptr);
}

TapirLoopInfo *LoopSpawningImpl::getTapirLoop(Task *task) {
  return taskToTapirLoop.lookup_or(task, nullptr);
}

// Get the LoopOutlineProcessor for handling tapir loop \p tapirLoop.
std::unique_ptr<LoopOutlineProcessor>
LoopSpawningImpl::getOutlineProcessor(TapirLoopInfo *tapirLoop) {
  Loop *loop = tapirLoop->getLoop();
  TTID tt = *getTargetAttr(*loop);

  // Support for multiple targets is currently broken. Some of the frontend
  // elements have been implemented but the middle-end support is not yet there.
  // For now, we require that the target on the loop is the same as the primary
  // tapir target.
  assert(tt == ttOpts.getTTID() &&
         "NOT YET IMPLEMENTED: Multi-target support. Loop target metadata must "
         "match the primary tapir target");

  // Allow the Tapir target to define a custom loop-outline processor.
  if (LoopOutlineProcessor *loopProcessor =
          ttObjs.getTT(tt)->getLoopOutlineProcessor(tapirLoop, spawnAnalyses))
    return std::unique_ptr<LoopOutlineProcessor>(loopProcessor);

  Module &m = *getModule(*loop);
  switch (*getSpawnStrategyAttr(*loop)) {
  case TapirSpawnStrategy::DivideAndConquer:
    return std::make_unique<DivideAndConquerLoopProcessor>(m, spawnAnalyses,
                                                           ttOpts);
  case TapirSpawnStrategy::Sequential:
  case TapirSpawnStrategy::GPU:
  case TapirSpawnStrategy::Basic:
    return std::make_unique<DefaultLoopProcessor>(m, spawnAnalyses, ttOpts);
  }
  llvm_unreachable("getOutlineProcessor: TapirSpawnStrategy not handled");
}

// Associate tasks with the tapir loops that enclose them.
void LoopSpawningImpl::associateTasksToTapirLoops() {
  SmallVector<Task *, 4> unassocTasks;
  // Traverse the tasks in post order, queueing up tasks that are not roots of
  // Tapir loops.
  for (Task *task : post_order(ti.getRootTask())) {
    TapirLoopInfo *tapirLoop = getTapirLoop(task);
    if (!tapirLoop) {
      unassocTasks.push_back(task);
      continue;
    }

    // When we find a Task T at the root of a Tapir loop TL, associate
    // previously traversed tasks that are enclosed in T with TL.
    while (!unassocTasks.empty()) {
      Task *ut = unassocTasks.back();
      if (!ti.encloses(task, ut))
        break;
      tapirLoop->addDescendantTask(ut);
      unassocTasks.pop_back();
    }
  }
}

// Helper test to see if the given basic block is the placeholder normal
// destination of a detached.rethrow or taskframe.resume intrinsic.
static bool isUnreachablePlaceholder(const BasicBlock *bb) {
  for (const BasicBlock *pred : predecessors(bb)) {
    if (!isDetachedRethrow(pred->getTerminator()) &&
        !isTaskFrameResume(pred->getTerminator()))
      return false;
    if (bb != cast<InvokeInst>(pred->getTerminator())->getNormalDest())
      return false;
  }
  return true;
}

// Get the set of basic blocks within the task of Tapir loop \p TL.  The \p
// TaskBlocks vector stores all of these basic blocks.  The \p ReattachBlocks
// set identifies which blocks are terminated by a reattach instruction that
// terminates the task.  The \p DetachedRethrowBlocks set identifies which
// blocks are terminated by detached-rethrow instructions that terminate the
// task.  Entry points to shared exception-handling code is stored in the
// \p SharedEHEntries set.
//
// This method relies on being executed on the Tapir loops in a function in
// post order.
void LoopSpawningImpl::getTapirLoopTaskBlocks(
    TapirLoopInfo *tapirLoop, SmallVectorImpl<BasicBlock *> &taskBlocks,
    SmallPtrSetImpl<BasicBlock *> &reattachBlocks,
    SmallPtrSetImpl<BasicBlock *> &detachedRethrowBlocks,
    SmallPtrSetImpl<BasicBlock *> &sharedEHEntries,
    SmallPtrSetImpl<BasicBlock *> &unreachableExits) {
  SmallVector<Task *, 4> enclosedTasks;
  tapirLoop->getEnclosedTasks(enclosedTasks);

  // Get the header and loop-latch blocks of all Tapir subloops.
  SmallPtrSet<BasicBlock *, 4> subLoopCtrlToExclude;
  for (Task *enclTask : enclosedTasks) {
    for (Task *subTask : enclTask->subtasks()) {
      if (TapirLoopInfo *subTapirLoop = getTapirLoop(subTask)) {
        Loop *subLoop = subTapirLoop->getLoop();
        BasicBlock *subHeader = subLoop->getHeader();
        BasicBlock *subLatch = subLoop->getLoopLatch();

        subLoopCtrlToExclude.insert(subHeader);
        subLoopCtrlToExclude.insert(subLatch);

        // Mark the unwind destination of this subloop's detach as a
        // "SharedEHEntry", meaning it needs its Phi nodes updated after cloning
        DetachInst *subDI = cast<DetachInst>(subHeader->getTerminator());
        if (subDI->hasUnwindDest())
          sharedEHEntries.insert(subDI->getUnwindDest());
      }
    }
  }

  Task *task = tapirLoop->getTask();
  SmallPtrSet<Spindle *, 4> visitedSharedEH;
  for (Task *enclTask : enclosedTasks) {
    for (Spindle *spindle :
         depth_first<InTask<Spindle *>>(enclTask->getEntrySpindle())) {
      // Record the entry blocks of any shared-EH spindles.
      if (spindle->isSharedEH()) {
        sharedEHEntries.insert(spindle->getEntry());
        if (!visitedSharedEH.insert(spindle).second)
          continue;
      }

      bool topLevelTaskSpindle =
          task->contains(spindle) || task->isSharedEHExit(spindle);
      for (BasicBlock *bb : spindle->blocks()) {
        // Don't clone header and loop-latch blocks for Tapir subloops.
        if (subLoopCtrlToExclude.count(bb))
          continue;

        // Skip basic blocks that are successors of detached rethrows in T.
        // They're dead anyway.
        if (topLevelTaskSpindle && isSuccessorOfDetachedRethrow(bb))
          continue;

        // Skip unreachable placeholder blocks, namely, the normal destinations
        //  of detached.rethrow and taskframe.resume instructions.
        if (isUnreachablePlaceholder(bb))
          continue;

        LLVM_DEBUG(dbgs() << "Adding block " << bb->getName() << "\n");
        taskBlocks.push_back(bb);

        Instruction *term = bb->getTerminator();
        if (topLevelTaskSpindle) {
          if (isa<ReattachInst>(term))
            reattachBlocks.insert(bb);
          if (isDetachedRethrow(term))
            detachedRethrowBlocks.insert(bb);
          if (isTaskFrameResume(term))
            unreachableExits.insert(cast<InvokeInst>(term)->getNormalDest());
        } else if (isDetachedRethrow(term) || isTaskFrameResume(term)) {
          unreachableExits.insert(cast<InvokeInst>(term)->getNormalDest());
        }
      }
    }
  }
}

// For all recorded Tapir loops, determine the function arguments and inputs
// for the outlined helper functions for those loops.
//
// The \p loopArgs map will store the function arguments for these outlined
// loop helpers. The \p loopInputs map will store the corresponding arguments
// for calling those outlined helpers from the parent function. The
// \p loopArgStarts map will store the instruction in the parent where new code
// for computing these outlined-helper-call arguments is first inserted.
void LoopSpawningImpl::populateTapirLoopInputs(Function &f,
                                               LoopInputSetsTy &loopInputSets,
                                               LoopCtrlsTy &loopCtlArgs,
                                               LoopCtrlsTy &loopCtlInputs) {
  // Determine the inputs for all tasks.
  TaskValueSetMap taskInputs = findAllTaskInputs(f, dt, ti);

  // Combine these sets of inputs to determine inputs for each tapir loop.
  for (Task *task : post_order(ti.getRootTask())) {
    if (TapirLoopInfo *tapirLoop = getTapirLoop(task)) {
      Loop *loop = tapirLoop->getLoop();

      // Convert inputs for task T to Tapir-loop inputs.
      loopInputSets[loop] = getTapirLoopInputs(tapirLoop, taskInputs[task]);
      LLVM_DEBUG({
        dbgs() << "TLInputs\n";
        for (Value *v : loopInputSets.at(loop))
          dbgs() << "\t" << *v << "\n";
      });

      // Determine loop-control inputs.
      outlineProcessors[tapirLoop]->setupLoopControlArgs(
          tapirLoop, loopCtlArgs[loop], loopCtlInputs[loop]);

      LLVM_DEBUG({
        dbgs() << "LoopCtlArgs:\n";
        for (Value *v : loopCtlArgs[loop])
          dbgs() << "\t" << *v << "\n";
        dbgs() << "LoopCtlInputs:\n";
        for (Value *v : loopCtlInputs[loop])
          dbgs() << "\t" << *v << "\n";
      });
    }
  }
}

// Remove tapir loop attributes from the cloned loop. We don't actually have the
// cloned loop object. Instead, we look for the loop ID (which is really a list
// of attributes) in the terminator of the latch of the cloned loop since we
// know that that is where it will be. We remove attributes from this list by
// directly using the implementation functions.
//
// FIXME: We deliberately declare the private implementation function as an
// indicator that we should find another way of doing this.
namespace llvm {
namespace detail {
MDNode *getAttrListWithout(StringRef attrName, MDNode *attrList);
} // namespace detail
} // namespace llvm
static void removeAttrsFromClonedLoop(const Loop *L, ValueToValueMapTy &VMap) {
  auto *clonedLatch = cast_or_null<BasicBlock>(VMap[L->getLoopLatch()]);
  assert(clonedLatch && "Cloned Tapir loop does not have a single latch.");

  Instruction *term = clonedLatch->getTerminator();
  if (MDNode *loopMD = term->getMetadata(LLVMContext::MD_loop)) {
    LoopAttrKind attrsToRemove[] = {LoopAttrKind::SpawnStrategy,
                                    LoopAttrKind::Target};
    for (LoopAttrKind attr : attrsToRemove)
      loopMD = detail::getAttrListWithout(getAttrName(attr), loopMD);

    term->setMetadata(LLVMContext::MD_loop, loopMD);
  }
}

static void updateClonedTripCount(TapirLoopInfo *tapirLoop, ValueSet &args,
                                  unsigned tcArgIndex, ValueToValueMapTy &vmap,
                                  ValueToValueMapTy &inputMap) {
  Loop *loop = tapirLoop->getLoop();
  assert(tapirLoop->getTripCount() && "Loop has finite trip count");
  assert(loop->getLoopLatch() && "Loop has a unique latch");
  assert(loop->getLatchCmpInst() &&
         "Loop has a unique latch compare instruction");

  ICmpInst *latchCmp = loop->getLatchCmpInst();
  Value *tc = tapirLoop->getTripCount();

  Value *newTC = tc;
  if (inputMap.count(tc))
    newTC = inputMap[tc];

  int tcOpIdx = getOperandIndex(*latchCmp, newTC);
  assert(tcOpIdx != -1 && "Trip count used in condition");

  ICmpInst *newLatchCmp = cast<ICmpInst>(vmap[latchCmp]);
  newLatchCmp->setOperand(tcOpIdx, vmap[args[tcArgIndex]]);

  // If the trip count is variable and we're not passing the trip count as an
  // argument, undo the earlier temporarily mapping.
  if (!isa<Constant>(tc) && !args.count(tc))
    vmap.erase(tc);
}

static void updateClonedIVs(TapirLoopInfo *tapirLoop, ValueSet &args,
                            const ValueToValueMapTy &vmap,
                            unsigned ivArgIndex) {
  Loop *loop = tapirLoop->getLoop();
  assert(loop->getLoopPreheader() && "Loop has a preheader");
  assert(loop->getCanonicalInductionVariable() &&
         "Loop has a canonical induction variable");
  // assert(getNumIndVars(*loop) == 1 && "Loop has a single induction
  // variable");

  BasicBlock *ph = loop->getLoopPreheader();
  PHINode *iv = loop->getCanonicalInductionVariable();
  PHINode *newIV = cast<PHINode>(vmap.lookup(iv));
  BasicBlock *newPh = cast<BasicBlock>(vmap.lookup(ph));

  newIV->setIncomingValueForBlock(newPh, vmap.lookup(args[ivArgIndex]));
}

static void
moveClonedAllocas(TapirLoopInfo *tapirLoop,
                  const SmallPtrSetImpl<BasicBlock *> &reattachBlocks,
                  const SmallPtrSetImpl<BasicBlock *> &detachedRethrowBlocks,
                  Function &helper, ValueToValueMapTy &vmap) {
  Task *task = tapirLoop->getTask();

  // First, collect the end instructions of the tasks.
  SmallVector<Instruction *, 4> taskEnds;
  for (BasicBlock *reattachBB : reattachBlocks)
    taskEnds.push_back(cast<BasicBlock>(vmap[reattachBB])->getTerminator());
  for (BasicBlock *dtRethrowBB : detachedRethrowBlocks)
    taskEnds.push_back(cast<BasicBlock>(vmap[dtRethrowBB])->getTerminator());

  // Move allocas in cloned detached block to entry of helper function.
  BasicBlock *newTaskEntry = cast<BasicBlock>(vmap[task->getEntry()]);
  bool containsDynamicAllocas =
      MoveStaticAllocasInBlock(&helper.getEntryBlock(), newTaskEntry, taskEnds);

  // If this task uses a taskframe, move allocas in cloned taskframe entry to
  // entry of helper function.
  if (Spindle *tfCreate = task->getTaskFrameCreateSpindle()) {
    BasicBlock *newTFEntry = cast<BasicBlock>(vmap[tfCreate->getEntry()]);
    containsDynamicAllocas |=
        MoveStaticAllocasInBlock(&helper.getEntryBlock(), newTFEntry, taskEnds);
  }

  // If the cloned loop contained dynamic alloca instructions, wrap the cloned
  // loop with llvm.stacksave/llvm.stackrestore intrinsics.
  if (containsDynamicAllocas) {
    IRBuilder<> builder(newTaskEntry, newTaskEntry->begin());
    Value *savedPtr = builder.CreateIntrinsic(Intrinsic::stacksave, {});
    for (Instruction *exitPoint : taskEnds) {
      builder.SetInsertPoint(exitPoint);
      builder.CreateIntrinsic(Intrinsic::stackrestore, {savedPtr});
    }
  }
}

static void
serializeClonedLoop(TapirLoopInfo *tapirLoop,
                    const SmallPtrSetImpl<BasicBlock *> &reattachBlocks,
                    Function &helper, ValueToValueMapTy &vmap) {
  Task *task = tapirLoop->getTask();
  DetachInst *di = task->getDetach();

  DetachInst *newDI = cast<DetachInst>(vmap[di]);
  BasicBlock *newDetacher = newDI->getParent();
  BasicBlock *newContinue = newDI->getContinue();
  for (BasicBlock *reattachBlock : reattachBlocks) {
    ReattachInst *newReattach =
        cast<ReattachInst>(vmap[reattachBlock->getTerminator()]);
    ReplaceInstWithInst(newReattach, UncondBrInst::Create(newContinue));
  }
  newContinue->removePredecessor(newDetacher);
  UncondBrInst *detachRepl = UncondBrInst::Create(newDI->getDetached());
  ReplaceInstWithInst(newDI, detachRepl);
  vmap[di] = detachRepl;
}

Function *LoopSpawningImpl::createHelperForTapirLoop(
    TapirLoopInfo *tapirLoop, ValueSet &args, unsigned tcArgIndex,
    const SmallVectorImpl<BasicBlock *> &loopBlocks,
    const SmallPtrSetImpl<BasicBlock *> &detachedRethrowBlocks,
    const SmallPtrSetImpl<BasicBlock *> &sharedEHEntries,
    const SmallPtrSetImpl<BasicBlock *> &unreachableExits, Module *destM,
    ValueToValueMapTy &vmap) {
  Loop *loop = tapirLoop->getLoop();
  assert(loop->getLoopPreheader() && "Loop has a preheader");
  assert(tapirLoop->getExitBlock() &&
         "Loop has a unique non-dead-end exit block");

  Function &f = *getFunction(*loop);
  BasicBlock *header = loop->getHeader();
  BasicBlock *ph = loop->getLoopPreheader();
  BasicBlock *exit = tapirLoop->getExitBlock();
  BasicBlock *unwindDest = tapirLoop->getUnwindDest();
  Value *tc = tapirLoop->getTripCount();

  Task *task = tapirLoop->getTask();
  DetachInst *di = task->getDetach();
  const Value *syncRegion = di->getSyncRegion();

  std::unique_ptr<KitOutlineMaterializer> materializer = nullptr;
  if (!isa<Constant>(tc) && !args.count(tc))
    materializer =
        std::make_unique<ArgEndMaterializer>(syncRegion, tc, args[tcArgIndex]);
  else
    materializer = std::make_unique<KitOutlineMaterializer>(syncRegion);

  Twine nameSuffix = ".ls" + Twine(loop->getLoopDepth());
  ValueSet outputs;
  Function *helper = createHelper(
      args, outputs, loopBlocks, *header, *ph, *exit, outlineAnalyses, vmap,
      *destM, nameSuffix.str(), /*reattachBlocks=*/SmallBBSet(),
      detachedRethrowBlocks, sharedEHEntries, unwindDest, unreachableExits,
      materializer.get());

  // If the tapir loop has no unwind destination, then the outlined function
  // cannot throw.
  if (f.doesNotThrow() && !unwindDest)
    helper->setDoesNotThrow();

  // Don't inherit the noreturn attribute from the caller.
  // TODO: Is there a reason that this is not done unconditionally?
  if (f.doesNotReturn())
    helper->removeFnAttr(Attribute::NoReturn);

  return helper;
}

// Outline Tapir loop \p TL into a helper function.  The \p Args set specified
// the arguments to that helper function.  The map \p VMap will store the
// mapping of values in the original function to values in the outlined helper.
Function *LoopSpawningImpl::createHelperForTapirLoop(
    TapirLoopInfo *tapirLoop, ValueSet &args, unsigned ivArgIndex,
    unsigned tcArgIndex, Module *destM, ValueToValueMapTy &vmap,
    ValueToValueMapTy &inputMap) {
  Loop *loop = tapirLoop->getLoop();
  assert(loop->getLoopPreheader() && "Loop has a preheader");
  assert(loop->getLoopLatch() && "Loop has a unique latch");
  assert(loop->getLatchCmpInst() && "Loop latch has a unique condition");

  BasicBlock *header = loop->getHeader();
  BasicBlock *latch = loop->getLoopLatch();

  // Collect all basic blocks in the Tapir loop. Entry blocks of shared-EH
  // spindles may contain PHI nodes that need to be rewritten in the cloned
  // helper. Reattach instructions and detached rethrows in this task might need
  // special handling.
  SmallVector<BasicBlock *> loopBlocks;
  SmallPtrSet<BasicBlock *, 4> sharedEHEntries;
  SmallPtrSet<BasicBlock *, 4> detachedRethrowBlocks;
  SmallPtrSet<BasicBlock *, 4> unreachableExits;
  SmallPtrSet<BasicBlock *, 4> reattachBlocks;

  loopBlocks.push_back(header);
  getTapirLoopTaskBlocks(tapirLoop, loopBlocks, reattachBlocks,
                         detachedRethrowBlocks, sharedEHEntries,
                         unreachableExits);
  loopBlocks.push_back(latch);

  Function *helper = createHelperForTapirLoop(
      tapirLoop, args, tcArgIndex, loopBlocks, detachedRethrowBlocks,
      sharedEHEntries, unreachableExits, destM, vmap);

  // Update cloned loop condition to use the end-iteration argument.
  updateClonedTripCount(tapirLoop, args, tcArgIndex, vmap, inputMap);

  // Rewrite cloned IV's to start at their start-iteration arguments.
  updateClonedIVs(tapirLoop, args, vmap, ivArgIndex);

  // createHelper partially serializes the cloned copy of the loop by converting
  // detached-rethrows into resumes. We now finish the job of serializing the
  // cloned Tapir loop.

  // Move allocas in the newly cloned detached CFG to the entry block of the
  // helper.
  moveClonedAllocas(tapirLoop, reattachBlocks, detachedRethrowBlocks, *helper,
                    vmap);

  // Convert the cloned detach and reattaches into unconditional branches.
  serializeClonedLoop(tapirLoop, reattachBlocks, *helper, vmap);

  return helper;
}

void LoopSpawningImpl::outlineTapirLoop(
    TapirLoopInfo *tapirLoop, LoopInputSetsTy &loopInputSets,
    LoopCtrlsTy &loopCtlArgs, LoopCtrlsTy &loopCtlInputs,
    LoopInputSetsTy &loopArgs, LoopInputsTy &loopInputs,
    DenseMap<Loop *, Instruction *> &loopArgStarts,
    TaskOutlineMapTy &taskToOutline) {
  Loop *loop = tapirLoop->getLoop();
  LLVM_DEBUG(dbgs() << "Outlining Tapir " << *loop << "\n");

  Task *task = tapirLoop->getTask();
  BasicBlock *header = loop->getHeader();
  BasicBlock *ph = loop->getLoopPreheader();
  Function &f = *getFunction(*loop);

  LoopOutlineProcessor &loopProcessor = *outlineProcessors[tapirLoop];

  // Convert the inputs of the Tapir loop to inputs to the helper.
  ValueSet tlInputsFixed;
  ValueToValueMapTy inputMap;
  Instruction *argStart =
      fixupHelperInputs(f, task, loopInputSets[loop], tlInputsFixed,
                        ph->getTerminator(), &*header->getFirstInsertionPt(),
                        loopProcessor.getArgStructMode(), inputMap, loop);

  ValueSet helperArgs;
  SmallVector<Value *, 8> helperInputs;
  loopProcessor.setupLoopOutlineArgs(f, helperArgs, helperInputs,
                                     loopInputSets[loop], loopCtlArgs[loop],
                                     loopCtlInputs[loop], tlInputsFixed);

  loopArgs[loop] = helperArgs;
  loopInputs[loop].append(helperInputs.begin(), helperInputs.end());
  loopArgStarts[loop] = argStart;

  LLVM_DEBUG({
    dbgs() << "HelperArgs:\n";
    for (Value *v : helperArgs)
      dbgs() << "\t" << *v << "\n";

    dbgs() << "HelperInputs:\n";
    for (Value *v : helperInputs)
      dbgs() << "\t" << *v << "\n";

    dbgs() << "LoopInputs[L]:\n";
    for (Value *v : loopInputs[loop])
      dbgs() << "\t" << *v << "\n";
  });

  ValueToValueMapTy vmap;

  // Run a pre-processing step before we create the helper function.
  loopProcessor.preProcessTapirLoop(*tapirLoop, vmap);

  // Create the helper function.
  Function *outline = createHelperForTapirLoop(
      tapirLoop, loopArgs[loop], loopProcessor.getIVArgIndex(f, loopArgs[loop]),
      loopProcessor.getLimitArgIndex(f, loopArgs[loop]),
      &loopProcessor.getDestinationModule(), vmap, inputMap);

  BasicBlock *entry = task->getEntry();
  DetachInst *di = task->getDetach();
  Value *syncRegion = di->getSyncRegion();
  BasicBlock *exit = tapirLoop->getExitBlock();
  BasicBlock *unwindDest = tapirLoop->getUnwindDest();

  taskToOutline[task] = TaskOutlineInfo(
      outline, entry, cast<Instruction>(vmap[di]),
      dyn_cast_or_null<Instruction>(vmap[task->getTaskFrameUsed()]),
      loopInputSets[loop], loopArgStarts[loop], ph->getTerminator(), syncRegion,
      exit, unwindDest);

  // Do ABI-dependent processing of each outlined tapir loop.
  loopProcessor.postProcessOutline(*tapirLoop, taskToOutline[task], vmap);

  removeAttrsFromClonedLoop(loop, vmap);
  removeSpawnStrategyAttr(*loop);

  // Update subtask outline info to reflect the fact that their spawner was
  // outlined.
  LLVM_DEBUG(dbgs() << "Remapping subloop outline info.\n");
  for (Loop *subLoop : *loop) {
    if (TapirLoopInfo *subTapirLoop = getTapirLoop(subLoop)) {
      Task *subTask = subTapirLoop->getTask();
      if (taskToOutline.count(subTask)) {
        taskToOutline[subTask].remapOutlineInfo(vmap, inputMap);
        outlineProcessors[subTapirLoop]->remapData(vmap);
      }
    }
  }

  Instruction *call = replaceLoopWithCallToOutline(
      tapirLoop, taskToOutline[task], loopInputs[loop]);
  taskToOutline[task].replaceReplCall(call);
}

// Outline all recorded Tapir loops in the function.
TaskOutlineMapTy LoopSpawningImpl::outlineAllTapirLoops(Function &f) {
  TaskOutlineMapTy taskToOutline;
  if (tapirLoops.empty())
    return taskToOutline;

  LoopInputSetsTy loopInputSets;
  LoopCtrlsTy loopCtlArgs;
  LoopCtrlsTy loopCtlInputs;

  LoopInputSetsTy loopArgs;
  LoopInputsTy loopInputs;
  DenseMap<Loop *, Instruction *> loopArgStarts;

  populateTapirLoopInputs(f, loopInputSets, loopCtlArgs, loopCtlInputs);
  associateTasksToTapirLoops();

  for (Task *task : post_order(ti.getRootTask())) {
    LLVM_DEBUG(dbgs() << "Examining task@" << task->getEntry()->getName()
                      << " for outlining\n");
    // // If any subtasks were outlined as Tapir loops, replace these loops with
    // // calls to the outlined functions.
    // for (Task *subTask : task->subtasks()) {
    //   if (TapirLoopInfo *tapirLoop = getTapirLoop(subTask)) {
    //     Loop *loop = tapirLoop->getLoop();
    //     taskToOutline[subTask].replaceReplCall(replaceLoopWithCallToOutline(
    //         tapirLoop, taskToOutline[subTask], loopInputs[loop]));
    //   }
    // }

    TapirLoopInfo *tapirLoop = getTapirLoop(task);
    if (!tapirLoop)
      continue;

    outlineTapirLoop(tapirLoop, loopInputSets, loopCtlArgs, loopCtlInputs,
                     loopArgs, loopInputs, loopArgStarts, taskToOutline);
  }

  return taskToOutline;
}

bool LoopSpawningImpl::check(Loop &loop) {
  if (!loop.isLoopSimplifyForm())
    return emitDiagnostic(loop, DiagID::ErrLoopNotSimplifyForm);

  BasicBlock *ph = loop.getLoopPreheader();
  if (!isa<UncondBrInst>(ph->getTerminator()))
    return emitDiagnostic(loop, DiagID::ErrTapirLoopBlockTerminator,
                          "preheader", "unconditional branch");

  BasicBlock *latch = loop.getLoopLatch();
  if (!isa<CondBrInst>(latch->getTerminator()))
    return emitDiagnostic(loop, DiagID::ErrTapirLoopBlockTerminator, "latch",
                          "conditional branch");

  if (!loop.getCanonicalInductionVariable())
    return emitDiagnostic(loop, DiagID::ErrTapirLoopIVNotCanonical);

  if (!getTaskIfTapirLoop(&loop, &ti))
    return emitDiagnostic(loop, DiagID::ErrTapirLoopNoTask);

  return true;
}

static bool shouldOutline(const Loop &loop) {
  if (std::optional<TapirSpawnStrategy> strategy = getSpawnStrategyAttr(loop)) {
    switch (*strategy) {
    case TapirSpawnStrategy::Basic:
    case TapirSpawnStrategy::DivideAndConquer:
    case TapirSpawnStrategy::GPU: return true;
    case TapirSpawnStrategy::Sequential: return false;
    }
    llvm_unreachable("shouldOutlineTapirLoop: TapirSpawnStrategy not handled");
  }
  emitDiagExit(loop, DiagID::ErrAttrMissing, LoopAttrKind::SpawnStrategy);
}

bool LoopSpawningImpl::run(Function &f) {
  if (ti.isSerial())
    return false;

  for (Loop *root : li)
    for (Loop *loop : post_order(root))
      if (isTapirLoop(*loop) && hasLoweringEnabledAttr(*loop) &&
          shouldOutline(*loop))
        createTapirLoop(loop, getTaskIfTapirLoop(loop, &ti));

  // FIXME: The loop over the required TTID's is a remnant from an early attempt
  // at enabling multi-target execution. Multi-target execution is not currently
  // allowed - an error will be raised elsewhere in the code if the tapir target
  // on a loop is not the same as the primary tapir target.
  //
  // Iterating over all required tapir targets and calling preProcessFunction
  // on each in turn is not a good idea. The way a given target pre-processes a
  // function may conflict with another leading to failures during the actual
  // lowering, or, worse, silent miscompilation. A better approach may be to
  // compute an order in which the targets ought to be processed, though there
  // is no guarantee that any such order exists. Realistically, we are likely to
  // have a situation where certain tapir targets are known to be "safe" to
  // interoperate with a different set of tapir targets. This analysis should
  // have been done well before this pass is run. An alternative may be to use
  // a custom callback for the _combination_ of tapir targets being used.
  //
  // Perform any Target-dependent preprocessing of F.
  for (TTID tt : ttObjs.getRequiredTTs(f))
    ttObjs.getTT(tt)->preProcessFunction(f, ti, true);

  // Outline all Tapir loops.
  TaskOutlineMapTy tapirLoopOutlines = outlineAllTapirLoops(f);

  // Perform target-specific processing of the outlined-loop calls.
  for (Task *task : post_order(ti.getRootTask()))
    if (TapirLoopInfo *tapirLoop = getTapirLoop(task))
      outlineProcessors[tapirLoop]->processOutlinedLoopCall(
          *tapirLoop, tapirLoopOutlines[task], dt);

  // FIXME: The loop over the required TTID's is a remnant from an early attempt
  // at enabling multi-target execution. Multi-target execution is not currently
  // allowed - an error will be raised elsewhere in the code if the tapir target
  // on a loop is not the same as the primary tapir target.
  //
  // See the comment associated with the call to preProcessFunction earlier in
  // this code for more detailed discussion. Some of the alternatives described
  // there may be used for this post-processing as well.
  //
  // Perform any Target-dependent postprocessing of F.
  for (TTID tt : ttObjs.getRequiredTTs(f))
    ttObjs.getTT(tt)->postProcessFunction(f, true);

  return true;
}

PreservedAnalyses LoopSpawningPass::run(Module &m, ModuleAnalysisManager &am) {
  FunctionAnalysisManager &fam =
      am.getResult<FunctionAnalysisManagerModuleProxy>(m).getManager();

  const TTObjects &ttObjs = am.getResult<TTObjectsAnalysis>(m);

  // We have to collect the functions in the module first because the lowering
  // process will introduce new functions that should not be processed.
  SmallVector<Function *> wl;
  for (Function &f : m.functions())
    if (f.size())
      wl.push_back(&f);

  // FIXME: This code is a remnant from an initial attempt at multi-target
  // support. It is badly broken and is unlikely to work properly. It may not be
  // a bad idea to get rid of this and switch back to single-target execution.
  for (TTID tt : ttObjs.getRequiredTTs(m))
    ttObjs.getTT(tt)->preProcessModule();

  // Now process each loop.
  bool changed = false;
  for (Function *f : wl) {
    AAResults &aa = fam.getResult<AAManager>(*f);
    AssumptionCache &ac = fam.getResult<AssumptionAnalysis>(*f);
    DominatorTree &dt = fam.getResult<DominatorTreeAnalysis>(*f);
    LoopInfo &li = fam.getResult<LoopAnalysis>(*f);
    OptimizationRemarkEmitter &ore =
        fam.getResult<OptimizationRemarkEmitterAnalysis>(*f);
    ScalarEvolution &se = fam.getResult<ScalarEvolutionAnalysis>(*f);
    TaskInfo &ti = fam.getResult<TaskAnalysis>(*f);
    TargetLibraryInfo &tli = fam.getResult<TargetLibraryAnalysis>(*f);
    TargetTransformInfo &tti = fam.getResult<TargetIRAnalysis>(*f);

    changed |=
        LoopSpawningImpl(aa, ac, dt, li, ore, se, ti, tli, tti, ttObjs, ttOpts)
            .run(*f);
  }

  // FIXME: This code is a remnant from an initial attempt at multi-target
  // support. It is badly broken and is unlikely to work properly. It may not be
  // a bad idea to get rid of this and switch back to single-target execution.
  for (TTID tt : ttObjs.getRequiredTTs(m))
    ttObjs.getTT(tt)->postProcessModule();

  // Add the TTID's that are required by the module to the module itself. This
  // allows later passes to determine which TT's were used. Since there may not
  // be any tapir loops available beyond this point, this is not always easy.
  // Once cannot rely on the presence of any specific intrinsics since not all
  // tapir targets use them - opencilk, for instance, does not, and neither does
  // the serial tapir target.
  for (TTID tt : ttObjs.getRequiredTTs(m))
    addToTTsAttr(m, tt);

  if (changed)
    return PreservedAnalyses::none();
  return PreservedAnalyses::all();
}
