//===- CodeGenFatBinaries.cpp - Compile embedded bitcode to device code ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compiles the embedded bitcode found in the module. The initializers of the
// global variables containing device code will be updated with the result of
// the compilation. The globals containing embedded bitcode will be removed.
//
//===----------------------------------------------------------------------===//

#include "kitsune/CodeGen/CodeGenFatBinaries.h"
#include "CGFB.h"
#include "kitsune/Config/Config.h"
#include "kitsune/Core/EmbUtils.h"
#include "kitsune/Core/OptimizationLevelUtils.h"
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Support/CommandLineOptions.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/Pass.h"

using namespace llvm;

static cl::opt<detail::CGOptions::Format> clFormat(
    "cgfb-format", cl::init(detail::CGOptions::Default), cl::Hidden,
    cl::desc("Embedded device code format"), cl::value_desc("format"),
    cl::values(clEnumValN(detail::CGOptions::Default, "default",
                          "The default format for the device"),
               clEnumValN(detail::CGOptions::Bin, "bin",
                          "Single-architecture device code"),
               clEnumValN(detail::CGOptions::PTX, "ptx",
                          "Architecture-independent NVIDIA PTX"),
               clEnumValN(detail::CGOptions::Fatbin, "fb",
                          "Single architecture \"fat\" binary"),
               clEnumValN(detail::CGOptions::FatbinCompressed, "fbc",
                          "Compressed single architecture \"fat\" binary"),
               clEnumValN(detail::CGOptions::FatbinPTX, "fbptx",
                          "\"Fat\" binary containing PTX and SASS"),
               clEnumValN(detail::CGOptions::FatbinPTXCompressed, "fbptxc",
                          "Compressed \"fat\" binary containing PTX and SASS")),
    cl::cat(cl::catKitClOpts));

static cl::opt<bool>
    clKeepFiles("cgfb-keep-files", cl::init(false), cl::Hidden,
                cl::desc("Do not delete intermediate files created during "
                         "device code generation"),
                cl::cat(cl::catKitClDevOpts));

// Override the optimization level used by the target machine. If this is not
// explicitly set, it will use the optimization level set in the TTOptions,
// which is usually whatever was passed to the frontend.
static cl::opt<CodeGenOptLevel> clCGOptLevel(
    cl::init(CodeGenOptLevel::Default), cl::Hidden,
    cl::values(clEnumValN(CodeGenOptLevel::None, "cgfb-O0", ""),
               clEnumValN(CodeGenOptLevel::Less, "cgfb-O1", ""),
               clEnumValN(CodeGenOptLevel::Default, "cgfb-O2", ""),
               clEnumValN(CodeGenOptLevel::Aggressive, "cgfb-O3", "")),
    cl::desc("Override the optimization level used by the target machine"),
    cl::cat(cl::catKitClDevOpts));

// Override the optimization level used by ptxas when generating GPU code. If
// this is not explicitly set, it will use the optimization level set in the
// TTOptions, which is usually whatever was passed to the frontend.
static cl::opt<OptimizationLevel> clPtxasOptLevel(
    cl::init(OptimizationLevel::O3), cl::Hidden,
    cl::values(
        clEnumValN(OptimizationLevel::O0, "cgfb-ptxas-O0", "Pass O0 to ptxas"),
        clEnumValN(OptimizationLevel::O1, "cgfb-ptxas-O1", "Pass O1 to ptxas"),
        clEnumValN(OptimizationLevel::O2, "cgfb-ptxas-O2", "Pass O2 to ptxas"),
        clEnumValN(OptimizationLevel::O3, "cgfb-ptxas-O3", "Pass O3 to ptxas")),
    cl::desc("Override the optimization level used by ptxas"),
    cl::cat(cl::catKitClDevOpts));

static cl::opt<bool> clDebugCommandLines(
    "cgfb-###", cl::init(false), cl::Hidden,
    cl::desc("Print command lines invoking external tools to stderr"),
    cl::cat(cl::catKitClDevOpts));

static cl::opt<bool>
    clDebugMCTargetOptions("cgfb-debug-mc-target-options", cl::init(false),
                           cl::Hidden,
                           cl::desc("Print machine target options to stderr"),
                           cl::cat(cl::catKitClDevOpts));

static cl::opt<bool> clDebugTargetMachine(
    "cgfb-debug-target-machine", cl::init(false), cl::Hidden,
    cl::desc("Print some properties of the target machine to stderr"),
    cl::cat(cl::catKitClDevOpts));

static cl::opt<bool>
    clDebugTargetOptions("cgfb-debug-target-options", cl::init(false),
                         cl::Hidden, cl::desc("Print target options to stderr"),
                         cl::cat(cl::catKitClDevOpts));

namespace {

class CodeGenFatBinaries {
private:
  const TTOptions &tto;
  detail::CGOptions cgo;

private:
  void initializeCGOptions(const Module &m) {
    cgo.cgOptLevel = createCodeGenOptLevelFrom(tto.getOptLevel());
    if (clCGOptLevel.getNumOccurrences())
      cgo.cgOptLevel = clCGOptLevel;

    // ptxas does not support "optimized debugging". This is where one provides
    // both -O<N> and -g to ptxas, where <N> is greater than 0. If the module
    // contains debug information, always set the ptxas optimization level to
    // 0, otherwise ptxas will crash. If using the clang/flang frontends, a
    // warning message to this effect should have been printed.
    //
    // If the ptxas optimization level is overridden using the developer option,
    // that takes precedence. Since that is a developer option, and normally
    // hidden, it is reasonable to assume that the developer used it
    // intentionally. If that results in ptxas crashing, then so be it.
    //
    // FIXME: Ideally, this should have been prevented "at the source" i.e.
    // compiling with -g and -O<N> for <N> greater than 0 should be disallowed
    // in the frontend. Currently, any use of --tapir=cuda requires
    // optimizations. There are several ways around this issue, but until we
    // decide on an approach, we will just override the optimization level here.
    cgo.ptxasOptLevel = tto.getOptLevel();
    if (clPtxasOptLevel.getNumOccurrences())
      cgo.ptxasOptLevel = clPtxasOptLevel;
    else if (m.getNamedMetadata("llvm.dbg.cu"))
      cgo.ptxasOptLevel = OptimizationLevel::O0;

    cgo.cgFmt = clFormat;
    cgo.keepFiles = clKeepFiles;
    cgo.debugCommandLines = clDebugCommandLines;
    cgo.debugMCTargetOptions = clDebugMCTargetOptions;
    cgo.debugTargetMachine = clDebugTargetMachine;
    cgo.debugTargetOptions = clDebugTargetOptions;
  }

  bool cgfb(GlobalVariable &gdc, const GlobalVariable &gbc, TTID tt) {
    switch (tt) {
    case TTID::Cuda: return detail::cgNV(gdc, gbc, tto, cgo);
    case TTID::Hip: return detail::cgAMD(gdc, gbc, tto, cgo);
    default: llvm_unreachable("CodeGenFatBinaries::run: TTID not handled");
    }
  }

public:
  CodeGenFatBinaries(const TTOptions &tto) : tto(tto) {}

  bool run(Module &m) {
    // If a primary tapir target ID has not been set, then tapir lowering was
    // not enabled and there is nothing to be done.
    if (!tto.hasTTID())
      return false;

    initializeCGOptions(m);

    bool changed = false;
    for (TTID tt : kitKnownEmbBCTTs()) {
      GlobalVariable *bc = getEmbBCGlobal(tt, m);
      GlobalVariable *dc = getEmbDCGlobal(tt, m);
      if (bc and dc) {
        changed |= cgfb(*dc, *bc, tt);
        bc->eraseFromParent();
      }
    }

    return changed;
  }
};

/// Legacy pass to compile the embedded bitcode to device code.
class CodeGenFatBinariesLegacyPass : public ModulePass {
protected:
  const TTOptions &tto;

public:
  CodeGenFatBinariesLegacyPass(const TTOptions &tto)
      : ModulePass(ID), tto(tto) {
    initializeCodeGenFatBinariesLegacyPassPass(
        *PassRegistry::getPassRegistry());
  }

  StringRef getPassName() const override {
    return "Compile embedded bitcode (Kitsune)";
  }

  void getAnalysisUsage(AnalysisUsage &au) const override {}

  bool runOnModule(Module &m) override {
    return CodeGenFatBinaries(tto).run(m);
  }

public:
  static char ID;
};

} // namespace

char CodeGenFatBinariesLegacyPass::ID = 0;
INITIALIZE_PASS_BEGIN(CodeGenFatBinariesLegacyPass, DEBUG_TYPE,
                      "Compile Kitsune embedded bitcode", false, false)
INITIALIZE_PASS_END(CodeGenFatBinariesLegacyPass, DEBUG_TYPE,
                    "Compile Kitsune embedded bitcode", false, false)

ModulePass *llvm::createCodeGenFatBinariesLegacyPass(const TTOptions &tto) {
  return new CodeGenFatBinariesLegacyPass(tto);
}

PreservedAnalyses CodeGenFatBinariesPass::run(Module &m,
                                              ModuleAnalysisManager &mam) {
  CodeGenFatBinaries(tto).run(m);

  // This does not invalidate any analyses, since, at most, only the
  // initializers of global variables will have been modified.
  return PreservedAnalyses::all();
}
