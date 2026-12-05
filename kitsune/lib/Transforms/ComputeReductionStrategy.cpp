//===- ComputeReductionStrategy.cpp - Compute reduction strategy ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compute the strategy to use for reductions.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Transforms/ComputeReductionStrategy.h"
#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/LoopAttrs.h"
#include "kitsune/Core/LoopUtils.h"
#include "kitsune/Core/Reductions.h"
#include "kitsune/Core/TTUtils.h"
#include "kitsune/Support/CommandLineOptions.h"
#include "llvm/Analysis/LoopInfo.h"

#define DEBUG_TYPE "kit-reduce-strategy"

using namespace llvm;

// The default strategy to use when reducing into the final result.
static ReduceStrategy defaultStrategyCPU = ReduceStrategy::Direct;
static ReduceStrategy defaultStrategyGPU = ReduceStrategy::GPUWarpShuffle;

static cl::opt<ReduceStrategy> clStrategyCPU(
    "kit-cpu-reduce-strategy",
    cl::desc("The strategy to use for tapir reduction loops on the CPU"),
    cl::init(defaultStrategyGPU), cl::value_desc("strategy"),
    cl::cat(cl::catKitClOpts),
    cl::values(clEnumValN(ReduceStrategy::Direct, "direct", "")));

static cl::opt<ReduceStrategy> clStrategyGPU(
    "kit-gpu-reduce-strategy",
    cl::desc("The strategy to use for tapir reduction loops on the GPU"),
    cl::init(defaultStrategyCPU), cl::value_desc("strategy"),
    cl::cat(cl::catKitClOpts),
    cl::values(clEnumValN(ReduceStrategy::Direct, "direct", ""),
               clEnumValN(ReduceStrategy::GPUSharedMemory, "shmem", ""),
               clEnumValN(ReduceStrategy::GPUWarpShuffle, "wshfl", ""),
               clEnumValN(ReduceStrategy::GPUWarpShuffleWithSharedMemory,
                          "wshflshmem", "")));

namespace {

class ComputeStrategy {
protected:
  LoopInfo &li;

protected:
  ReduceStrategy computeStrategyCPU(const ReductionInfo &redxn,
                                    const Loop &loop);
  ReduceStrategy computeStrategyGPU(const ReductionInfo &redxn,
                                    const Loop &loop);
  ReduceStrategy computeStrategy(const ReductionInfo &redxn, const Loop &loop);
  bool updateStrategy(const ReductionInfo &redxn, ReduceStrategy strategy);

public:
  ComputeStrategy(LoopInfo &li) : li(li) {}

  bool runOn(Function &f);
};

} // namespace

ReduceStrategy ComputeStrategy::computeStrategyCPU(const ReductionInfo &redxn,
                                                   const Loop &loop) {
  // At this time, the only reduction strategy available on a CPU is "direct".
  // Even so, for consistency with the GPU implementation, we pretend as if we
  // actually have options.
  if (!loop.isLoopInvariant(redxn.getDest()))
    return ReduceStrategy::Direct;
  else if (clStrategyCPU.getNumOccurrences())
    return clStrategyCPU;
  else
    return defaultStrategyCPU;
}

ReduceStrategy ComputeStrategy::computeStrategyGPU(const ReductionInfo &redxn,
                                                   const Loop &loop) {
  // TODO: We should analyze the loop to calculate a suitable reduction strategy
  // to reduce the partial reductions computed by each warp/block into the final
  // result. For now, we just use the default, or the explicit strategy, if one
  // has been provided.
  if (!loop.isLoopInvariant(redxn.getDest()))
    return ReduceStrategy::Direct;
  else if (clStrategyGPU.getNumOccurrences())
    return clStrategyGPU;
  else
    return defaultStrategyGPU;
}

ReduceStrategy ComputeStrategy::computeStrategy(const ReductionInfo &redxn,
                                                   const Loop &loop) {
  TTID tt = redxn.tt;
  if (tt == TTID::Serial)
    return ReduceStrategy::Naive;
  else if (isCPUTT(tt))
    return computeStrategyCPU(redxn, loop);
  else if (isGPUTT(tt))
    return computeStrategyGPU(redxn, loop);
  else if (tt == TTID::Custom)
    return ReduceStrategy::Direct;
  llvm_unreachable("computeStrategy: Unknown TTID kind");
}

bool ComputeStrategy::updateStrategy(const ReductionInfo &redxn,
                                     ReduceStrategy strategy) {
  if (redxn.strategy != ReduceStrategy::Auto)
    return false;

  CallInst *call = redxn.call;
  LLVMContext &ctx = call->getContext();

  call->setArgOperand(ReductionInfo::argNumStrategy, toConstant(strategy, ctx));

  return true;
}

bool ComputeStrategy::runOn(Function &f) {
  bool changed = false;
  for (Loop *loop : li.getLoopsInPreorder())
    if (isTopLevelTapirLoop(*loop) && hasReductionAttr(*loop))
      for (const ReductionInfo &redxn : getReductions(*loop))
        changed |= updateStrategy(redxn, computeStrategy(redxn, *loop));
  return changed;
}

PreservedAnalyses
ComputeReductionStrategyPass::run(Function &f, FunctionAnalysisManager &am) {
  LoopInfo &li = am.getResult<LoopAnalysis>(f);

  ComputeStrategy(li).runOn(f);

  // At most, this will only have changed an argument in a call to Kitsune's
  // reduce intrinsic.
  return PreservedAnalyses::all();
}
