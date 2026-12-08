//===- PipelineUtils.cpp - Utilities to populate pass pipelines -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities to construct Kitsune's pass pipelines.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Passes/PipelineUtils.h"
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Passes/Passes.h"
#include "kitsune/Support/CommandLineOptions.h"
#include "llvm/IR/Verifier.h"
#include "llvm/InitializePasses.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/ADCE.h"
#include "llvm/Transforms/Scalar/BDCE.h"
#include "llvm/Transforms/Scalar/DeadStoreElimination.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/IndVarSimplify.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Scalar/LoopSimplifyCFG.h"
#include "llvm/Transforms/Scalar/SCCP.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Tapir/LoopSpawningTI.h"
#include "llvm/Transforms/Utils/LCSSA.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/TaskSimplify.h"

using namespace llvm;

namespace {

// We can add a verification pass at various points in the pipeline. This enum
// covers the supported cases.
enum class Verify : uint32_t {
  // Don't add any verification passes to Kitsune's pipeline.
  Never = 0,

  // Add a verification pass after each Kitsune-specific pass, including the
  // embedded bitcode passes
  AfterPasses = 1,

  // Add a verification pass after all Kitsune-specific pipeline end points.
  // For instance, the kit-prepare pipeline runs as part of LLVM's function
  // simplification pipeline, and is where the main tapir loop transformation
  // passes are run. Similarly, the pre-spawning pipeline runs just before
  // the loop and task spawning passes are run
  AfterPipelines,

  // Add a verification pass after the kit-early pipeline
  AfterEarlyPipeline,

  // Add a verification pass after the kit-prepare pipeline
  AfterPreparePipeline,

  // Add a verification pass after the kit-pre-vectorize pipeline
  AfterPreVectorizePipeline,

  // Add a verification pass after the kit-pre-tapir pipeline
  AfterPreTapirPipeline,

  // Add a verification pass after the kit-pre-spawning pipeline
  AfterPreSpawningPipeline,

  // Add a verification pass after the kit-spawning pipeline
  AfterSpawningPipeline,

  // Add a verification pass after the kit-post-spawning pipeline
  AfterPostSpawningPipeline,

  // Add a verification pass before the kit-post-tapir pipeline. This is here
  // because Tapir runs some cleanup passes after the spawning passes that are
  // not visible here. Running a verification pass before the post-tapir
  // pipeline allows us to verify a "clean" module just before running the
  // embedded bitcode passes
  BeforePostTapirPipeline,

  // Add a verification pass after the kit-post-tapir pipeline.
  AfterPostTapirPipeline,

  // Add a verification pass after Kitsune's codegen passes.
  AfterCodeGenPipeline,
};

} // namespace

static cl::opt<bool>
    clPrintTTOptions("print-tt-options", cl::init(false),
                     cl::desc("Write the tapir target options to stdout"),
                     cl::Hidden, cl::cat(cl::catKitClOpts));

static cl::opt<Verify> clVerify(
    "kit-verify", cl::init(Verify::Never),
    cl::desc("Add verification passes to the pass pipeline"),
    cl::value_desc("when"),
    cl::values(clEnumValN(Verify::AfterPasses, "passes",
                          "After Kitsune-specific passes"),
               clEnumValN(Verify::AfterPipelines, "pipelines",
                          "After Kitsune-specific pipelines"),
               clEnumValN(Verify::AfterEarlyPipeline, "early",
                          "After the kit-early pipeline"),
               clEnumValN(Verify::AfterPreparePipeline, "prepare",
                          "After the kit-prepare pipeline"),
               clEnumValN(Verify::AfterPreVectorizePipeline, "pre-vectorize",
                          "After the kit-pre-vectorize pipeline"),
               clEnumValN(Verify::AfterPreTapirPipeline, "pre-tapir",
                          "After the kit-pre-tapir pipeline"),
               clEnumValN(Verify::AfterPreSpawningPipeline, "pre-spawning",
                          "After the kit-pre-spawning pipeline"),
               clEnumValN(Verify::AfterSpawningPipeline, "spawning",
                          "After the kit-spawning pipeline"),
               clEnumValN(Verify::AfterPostSpawningPipeline, "post-spawning",
                          "After the kit-post-spawning pipeline"),
               clEnumValN(Verify::BeforePostTapirPipeline, "before-post-tapir",
                          "Before the kit-post-tapir pipeline"),
               clEnumValN(Verify::AfterPostTapirPipeline, "post-tapir",
                          "After the kit-post-tapir pipeline"),
               clEnumValN(Verify::AfterCodeGenPipeline, "codegen",
                          "After Kitsune's codegen passes have run")),
    cl::Hidden, cl::cat(cl::catKitClOpts));

bool llvm::isKitsuneOrTapirPipelineAlias(StringRef name) {
  // The tapir and kitsune pipeline aliases are parameterized i.e. they take
  // arguments. These are attached to the name of the pipeline itself e.g.
  // 'kit-lowering<O1>', 'tapir-lowering-loops<O2>' etc. This function may be
  // called with just the name, or it may be called with the parameters
  // attached. Do the right thing in both cases.
  StringRef baseName = name.take_while([](char c) { return c != '<'; });
  return baseName == "kit-lowering" || baseName == "tapir-lowering" ||
         baseName == "tapir-lowering-loops";
}

bool llvm::runKitEarlyVerificationPasses(ThinOrFullLTOPhase phase,
                                         const PipelineTuningOptions &pto) {
  return pto.TTOpts.hasTTID();
}

bool llvm::runKitPreparePasses(ThinOrFullLTOPhase phase,
                               const PipelineTuningOptions &pto) {
  // Kitsune's early transform passes should only be run during the pre-link
  // LTO phase since these passes generally prepare tapir loops for lowering,
  // but do not perform the actual lowering.
  if (not pto.TTOpts.hasTTID())
    return false;
  else if (phase == ThinOrFullLTOPhase::None or
           phase == ThinOrFullLTOPhase::FullLTOPreLink or
           phase == ThinOrFullLTOPhase::ThinLTOPreLink)
    return true;
  else
    return false;
}

bool llvm::runTapirLoweringPasses(ThinOrFullLTOPhase phase,
                                  const PipelineTuningOptions &pto) {
  // The tapir lowering passes should only be run as part of the post-link
  // pipeline.
  //
  // One big reason to use LTO with tapir is to resolve cross-translation-unit
  // references, especially with GPU tapir targets. Functions defined in a
  // different translation unit have to be added to the embedded bitcode modules
  // before it is compiled to GPU code.
  //
  if (not pto.TTOpts.hasTTID())
    return false;
  else if (pto.TTOpts.getTTID() == TTID::Nolo)
    return false;
  else if (phase == ThinOrFullLTOPhase::FullLTOPreLink or
           phase == ThinOrFullLTOPhase::ThinLTOPreLink)
    return false;
  else
    return true;
}

template <typename Pass, typename PassManager>
static void addVerifierIf(PassManager &pm) {
  if (is_kitsune_pass<Pass> && clVerify == Verify::AfterPasses)
    pm.addPass(VerifierPass());
}

template <typename Pass, typename... Args>
static void addModulePass(ModulePassManager &mpm, Args &&...args) {
  mpm.addPass(Pass(args...));
  addVerifierIf<Pass>(mpm);
}

template <typename Pass, typename... Args>
static void addFunctionPass(ModulePassManager &mpm, Args &&...args) {
  FunctionPassManager fpm;

  fpm.addPass(Pass(args...));
  addVerifierIf<Pass>(fpm);
  mpm.addPass(createModuleToFunctionPassAdaptor(std::move(fpm)));
}

template <typename Pass, typename... Args>
static void addLoopPass(ModulePassManager &mpm, Args &&...args) {
  LoopPassManager lpm;
  FunctionPassManager fpm;

  lpm.addPass(Pass(args...));
  fpm.addPass(
      createFunctionToLoopPassAdaptor(std::move(lpm), /*useMemorySSA=*/false));
  addVerifierIf<Pass>(fpm);
  mpm.addPass(createModuleToFunctionPassAdaptor(std::move(fpm)));
}

template <typename Pass, typename... Args>
static void addLoopPassMSSA(ModulePassManager &mpm, Args &&...args) {
  LoopPassManager lpm;
  FunctionPassManager fpm;

  lpm.addPass(Pass(args...));
  fpm.addPass(
      createFunctionToLoopPassAdaptor(std::move(lpm), /*useMemorySSA=*/true));
  addVerifierIf<Pass>(fpm);
  mpm.addPass(createModuleToFunctionPassAdaptor(std::move(fpm)));
}

template <typename Pass, typename... Args>
static void addFunctionPass(FunctionPassManager &fpm, Args &&...args) {
  fpm.addPass(Pass(args...));
  addVerifierIf<Pass>(fpm);
}

template <typename Pass, typename... Args>
static void addLoopPass(FunctionPassManager &fpm, Args &&...args) {
  LoopPassManager lpm;

  lpm.addPass(Pass(args...));
  fpm.addPass(
      createFunctionToLoopPassAdaptor(std::move(lpm), /*UseMemorySSA=*/false));
  addVerifierIf<Pass>(fpm);
}

template <typename Pass, typename... Args>
static void addLoopPassMSSA(FunctionPassManager &fpm, Args &&...args) {
  LoopPassManager lpm;

  lpm.addPass(Pass(args...));
  fpm.addPass(
      createFunctionToLoopPassAdaptor(std::move(lpm), /*useMemorySSA=*/true));
  addVerifierIf<Pass>(fpm);
}

static void addPass(legacy::PassManager &pm, Pass *pass) {
  pm.add(pass);
  if (clVerify == Verify::AfterPasses)
    pm.add(createVerifierPass());
}

ModulePassManager
llvm::populateKitPreTapirPasses(PassBuilder &pb, OptimizationLevel optLevel,
                                ThinOrFullLTOPhase ltoPhase,
                                const PipelineTuningOptions &pto) {
  ModulePassManager mpm;

  pb.invokeKitsunePreTapirEarlyEPCallbacks(mpm, optLevel);

  // There are currently no standard passes that are run before the tapir
  // lowering pipeline.

  pb.invokeKitsunePreTapirLateEPCallbacks(mpm, optLevel);
  if (clVerify == Verify::AfterPipelines ||
      clVerify == Verify::AfterPreTapirPipeline)
    addModulePass<VerifierPass>(mpm);

  return mpm;
}

static void populateSimplifyPasses(FunctionPassManager &fpm,
                                   const PipelineTuningOptions &pto) {
  // The kit-prepare pass may not leave the IR in as clean a state as we would
  // like.
  //
  // FIXME: Some of these passes were added because an initial cut of the
  // implementation used Tapir's loop stripmining pass, and comments in the code
  // suggested that these would be useful. We have since used a totally new
  // approach, so it is not clear how many of these are actually needed.
  //
  addFunctionPass<EarlyCSEPass>(fpm, /*UseMemorySSA=*/true);
  addLoopPass<LoopSimplifyCFGPass>(fpm);
  addFunctionPass<SimplifyCFGPass>(fpm);
  addFunctionPass<InstCombinePass>(fpm);
  addFunctionPass<SCCPPass>(fpm);
  addFunctionPass<BDCEPass>(fpm);
  addFunctionPass<InstCombinePass>(fpm);
  addFunctionPass<DSEPass>(fpm);
  addFunctionPass<ADCEPass>(fpm);
  addLoopPassMSSA<LICMPass>(fpm, pto.LicmMssaOptCap,
                            pto.LicmMssaNoAccForPromotionCap,
                            /*AllowSpeculation=*/true);
}

ModulePassManager
llvm::populateKitEarlyPrinterPasses(PassBuilder &pb, OptimizationLevel level,
                                    ThinOrFullLTOPhase ltoPhase,
                                    const PipelineTuningOptions &pto) {
  ModulePassManager mpm;

  if (clPrintTTOptions)
    addModulePass<TTOptionsPrinterPass>(mpm, pto.TTOpts);

  return mpm;
}

ModulePassManager
llvm::populateKitLatePrinterPasses(PassBuilder &pb, OptimizationLevel optLevel,
                                   ThinOrFullLTOPhase ltoPhase,
                                   const PipelineTuningOptions &pto) {
  ModulePassManager mpm;

  // There are currently no late printer passes.

  return mpm;
}

FunctionPassManager
llvm::populateKitEarlyPasses(PassBuilder &pb, OptimizationLevel optLevel,
                             ThinOrFullLTOPhase ltoPhase,
                             const PipelineTuningOptions &pto) {
  FunctionPassManager fpm;

  if (optLevel != OptimizationLevel::O0) {
    // TODO: Add a pipeline extension point to add passes early and late in
    // this pipeline.
    addFunctionPass<AnnotateEarlyPass>(fpm);

    if (clVerify == Verify::AfterPipelines ||
        clVerify == Verify::AfterEarlyPipeline)
      addFunctionPass<VerifierPass>(fpm);
  }

  return fpm;
}

ModulePassManager llvm::populateKitEarlyVerificationPasses(
    PassBuilder &pb, OptimizationLevel optLevel, ThinOrFullLTOPhase ltoPhase,
    const PipelineTuningOptions &pto) {
  ModulePassManager mpm;

  if (optLevel != OptimizationLevel::O0) {
    // TODO: Do we want to add custom pipeline extension points here?
    addModulePass<EarlyVerificationPass>(mpm);
  }

  return mpm;
}

FunctionPassManager
llvm::populateKitPreparePasses(PassBuilder &pb, OptimizationLevel optLevel,
                               ThinOrFullLTOPhase ltoPhase,
                               const PipelineTuningOptions &pto) {
  FunctionPassManager fpm;

  if (optLevel != OptimizationLevel::O0) {
    // These passes are run soon after loop-rotate is run for the first time,
    // at which point, not too many passes will have run. We need the predicate
    // in the latch compare instruction to be equals so the trip count can be
    // computed. instcombine needs to be run at least once to ensure that this
    // is the case.
    addFunctionPass<InstCombinePass>(fpm);

    // Tapir loops must have at least one canonical induction variable. This
    // requires indvars to be run after instcombine.
    addLoopPass<IndVarSimplifyPass>(fpm, /*WidenIndVars=*/true,
                                    /*TapirLoopsOnly=*/true);

    // Here, only deep loop nests will be serialized. We generally want more
    // optimization passes to have run before we check for other loops that must
    // e serialized, such as "unresolved" loops. Loops may appear to be
    // "unresolved" early in the pipeline because LICM has not had a chance to
    // hoist a trip count calculation. Later in the pipeline, it may be able to
    // do so, in which case the loop would "resolved".
    SerializeOptions serializeOpts;
    serializeOpts.serializeDeepLoops(true);
    serializeOpts.serializeUnresolvedLoops(SerializeUnresolved::Never);
    addFunctionPass<SerializePass>(fpm, serializeOpts);

    // We run the secondary induction variable elimination pass because the
    // GuardLoop pass requires loops to have a single induction variable.
    addLoopPass<SecondaryIVEliminationPass>(fpm);
    addFunctionPass<ADCEPass>(fpm);

    // The tapir loops must be guarded before they can be prepared.
    addLoopPassMSSA<GuardLoopPass>(fpm);
    addFunctionPass<PrepareTapirLoopsPass>(fpm);

    // Localize the reductions immediately after the tapir loop has been
    // prepared so we know the structure will not have been mangled by any
    // intervening optimization passes.
    addFunctionPass<LocalizeReductionsPass>(fpm);

    // We might as well compute the reduction strategy soon after we have
    // localized the reduction.
    addFunctionPass<ComputeReductionStrategyPass>(fpm);

    // Reduction localization may have created opportunities for the CFG to be
    // simplified. Do so before we run the early intrinsic lowering because
    // that might modify the CFG as well. Might as well make things easier for
    // that pass.
    addFunctionPass<SimplifyCFGPass>(fpm);
    addFunctionPass<LowerIntrinsicsEarlyPass>(fpm, pto.TTOpts);

    // Intrinsic lowering may have broken the loop simplify structure.
    // Re-simplify the loops because the instrumentation pass (if enabled)
    // requires it.
    addFunctionPass<LoopSimplifyPass>(fpm);

    if (pto.KitInstrOpts.enabled()) {
      // FIXME: The instrument pass should be fixed so it doesn't depend on the
      // loop being in simplify form.
      addFunctionPass<InstrumentPass>(fpm, pto.KitInstrOpts);
      addFunctionPass<SimplifyCFGPass>(fpm);
    }

    if (clVerify == Verify::AfterPipelines ||
        clVerify == Verify::AfterPreparePipeline)
      addFunctionPass<VerifierPass>(fpm);
  }

  return fpm;
}

ModulePassManager
llvm::populateKitPreVectorizePasses(PassBuilder &pb, OptimizationLevel optLevel,
                                    ThinOrFullLTOPhase ltoPhase,
                                    const PipelineTuningOptions &pto) {
  ModulePassManager mpm;

  if (optLevel != OptimizationLevel::O0) {
    addFunctionPass<LoopSimplifyPass>(mpm);
    addLoopPass<LoopRotatePass>(mpm);
    addLoopPass<IndVarSimplifyPass>(mpm, /*WidenIndVars=*/true,
                                    /*TapirLoopsOnly=*/true);
    addFunctionPass<TaskSimplifyPass>(mpm);
    addLoopPass<SecondaryIVEliminationPass>(mpm);

    FunctionPassManager fpm;
    populateSimplifyPasses(fpm, pto);
    mpm.addPass(createModuleToFunctionPassAdaptor(std::move(fpm)));

    if (clVerify == Verify::AfterPipelines ||
        clVerify == Verify::AfterPreVectorizePipeline)
      addModulePass<VerifierPass>(mpm);
  }

  return mpm;
}

ModulePassManager
llvm::populateKitPreSpawningPasses(PassBuilder &pb, OptimizationLevel optLevel,
                                   ThinOrFullLTOPhase ltoPhase,
                                   const PipelineTuningOptions &pto) {
  ModulePassManager mpm;

  // At optimization level O0, loop spawning will not be run, so there is no
  // point in running the other Kitsune-specific passes.
  if (optLevel != OptimizationLevel::O0) {
    addLoopPass<SecondaryIVEliminationPass>(mpm);

    // The secondary induction variable elimination pass may have left some
    // cruft around, so clean it up right away.
    FunctionPassManager fpm;
    populateSimplifyPasses(fpm, pto);
    mpm.addPass(createModuleToFunctionPassAdaptor(std::move(fpm)));

    // At this point, we should not have any deep tapir loop nests. We could
    // check for them anyway, but it is not clear that there is any point in
    // doing so. We definitely need to serialize unresolved loops before we
    // spawn - otherwise we risk generating an invalid module. By default, we
    // only serialize unresolved loops with the GPU-centric tapir target since
    // lowering for the GPU requires trip counts to be known for all tapir loops
    // in a nest. If -kit-serialize-unresolved is given, all unresolved loops
    // will be serialized, regardless of the tapir target.
    SerializeOptions serializeOpts;
    serializeOpts.serializeDeepLoops(false);
    serializeOpts.serializeUnresolvedLoops(SerializeUnresolved::GPU);
    addFunctionPass<SerializePass>(mpm, serializeOpts);

    addModulePass<PreLowerVerificationPass>(mpm);
    addFunctionPass<AnnotatePreLowerPass>(mpm);
    addFunctionPass<TapirLoopNormalizePass>(mpm);

    if (clVerify == Verify::AfterPipelines ||
        clVerify == Verify::AfterPreSpawningPipeline)
      addModulePass<VerifierPass>(mpm);
  }

  return mpm;
}

ModulePassManager
llvm::populateKitSpawningPasses(PassBuilder &pb, OptimizationLevel optLevel,
                                ThinOrFullLTOPhase ltoPhase,
                                const PipelineTuningOptions &pto) {
  ModulePassManager mpm;

  if (optLevel != OptimizationLevel::O0) {
    addModulePass<TaskSpawningPass>(mpm);
    addModulePass<LoopSpawningPass>(mpm, pto.TTOpts);

    if (clVerify == Verify::AfterPipelines ||
        clVerify == Verify::AfterSpawningPipeline)
      addModulePass<VerifierPass>(mpm);
  }

  return mpm;
}

ModulePassManager
llvm::populateKitPostSpawningPasses(PassBuilder &pb, OptimizationLevel optLevel,
                                    ThinOrFullLTOPhase ltoPhase,
                                    const PipelineTuningOptions &pto) {
  ModulePassManager mpm;

  // At optimization level O0, loop spawning will not be run, so there is no
  // point in running the other Kitsune-specific passes.
  if (optLevel != OptimizationLevel::O0) {
    addFunctionPass<HoistAllocasPass>(mpm);
    addModulePass<EmbHoistAllocasPass>(mpm);

    if (clVerify == Verify::AfterPipelines ||
        clVerify == Verify::AfterPostSpawningPipeline)
      addModulePass<VerifierPass>(mpm);
  }

  return mpm;
}

ModulePassManager
llvm::populateKitPostTapirPasses(PassBuilder &pb, OptimizationLevel optLevel,
                                 ThinOrFullLTOPhase ltoPhase,
                                 const PipelineTuningOptions &pto) {
  ModulePassManager mpm;

  // At optimization level O0, loop spawning will not have been run, so there
  // is no reason to run the passes that operate on the code generated by it.
  if (optLevel != OptimizationLevel::O0) {
    const TTOptions &tto = pto.TTOpts;

    if (clVerify == Verify::BeforePostTapirPipeline)
      addModulePass<VerifierPass>(mpm);

    pb.invokeKitsunePostTapirEarlyEPCallbacks(mpm, optLevel);

    addModulePass<PrefetchForDevicePass>(mpm, tto);
    addModulePass<EmbSimplifyPass>(mpm);
    addModulePass<EmbFinalizeReductionsPass>(mpm);
    addModulePass<EmbLowerIntrinsicsPass>(mpm, tto);
    addModulePass<EmbResolveLibDeviceCallsPass>(mpm, tto);
    addModulePass<EmbPreparePass>(mpm, tto);
    addModulePass<EmbLinkLibDeviceBitcodePass>(mpm, tto);
    addModulePass<EmbOptimizePass>(mpm, tto);

    pb.invokeKitsunePostTapirLateEPCallbacks(mpm, optLevel);

    addModulePass<RecomputeKernelPropertiesPass>(mpm);
    addModulePass<GenerateCtorsPass>(mpm, tto);

    pb.invokeKitsunePostTapirLastEPCallbacks(mpm, optLevel);

    if (clVerify == Verify::AfterPipelines ||
        clVerify == Verify::AfterPostTapirPipeline)
      addModulePass<VerifierPass>(mpm);
  }

  return mpm;
}

void llvm::populateKitCodeGenPasses(legacy::PassManager &pm,
                                    const TTOptions &tto) {
  if (tto.hasTTID()) {
    // Initialize some legacy passes. This is because we run some "middle-end"
    // passes as part of the codegen pipeline and we would like the names of the
    // passes to be printed correctly when we debug the pass manager.
    PassRegistry *registry = PassRegistry::getPassRegistry();
    initializeCore(*registry);
    initializeIPO(*registry);

    addPass(pm, createLowerIntrinsicsLegacyPass());
    pm.add(createGlobalDCEPass());
    addPass(pm, createStripKitAddrSpacesLegacyPass());
    addPass(pm, createCodeGenFatBinariesLegacyPass(tto));

    if (clVerify == Verify::AfterPipelines ||
        clVerify == Verify::AfterCodeGenPipeline)
      pm.add(createVerifierPass());
  }
}
