//===- CGFBCuda.cpp - Compile embedded bitcode for NVIDIA GPUs ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compiles embedded bitcode for NVIDIA GPUs.
//
//===----------------------------------------------------------------------===//

#include "CGFB.h"
#include "kitsune/Config/Config.h"
#include "kitsune/Core/EmbUtils.h"
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Support/ErrorHandling.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"

using namespace llvm;

namespace {

class CGFBCuda : public detail::CGFBBase {
private:
  /// Generate PTX from the device module \p devM. \p devM is obtained from the
  /// embedded bitcode in the host module.
  std::unique_ptr<ToolOutputFile> generatePTX(Module &devM);

  /// Generate NVIDIA GPU machine code from a PTX file. The result will be a
  /// fully linked DSO (Dynamic Shared Object).
  std::unique_ptr<ToolOutputFile> generateMachineCode(ToolOutputFile &ptxFile);

  /// Generate a "fat" binary from NVIDIA GPU machine code.
  std::unique_ptr<ToolOutputFile> generateFatBinary(ToolOutputFile &mcFile);

public:
  CGFBCuda(const TTOptions &tto, const detail::CGFBOptions &cgfbOpts)
      : CGFBBase(TTID::Cuda, tto, cgfbOpts) {}

  bool run(GlobalVariable &gdc, const GlobalVariable &gbc);
};

} // namespace

std::unique_ptr<ToolOutputFile> CGFBCuda::generatePTX(Module &devM) {
  LLVM_DEBUG(dbgs() << "Generating PTX\n");
  auto outFile = compileDeviceModule(devM);
  LLVM_DEBUG(dbgs() << "Finished generating PTX\n");
  return outFile;
}

std::unique_ptr<ToolOutputFile>
CGFBCuda::generateMachineCode(ToolOutputFile &ptxFile) {
  LLVM_DEBUG(dbgs() << "Generating cubin\n");

  SmallString<255> mcFilename(ptxFile.getFilename());
  sys::path::replace_extension(mcFilename, ".cubin");
  LLVM_DEBUG(dbgs() << "  cubin file: " << mcFilename << "\n");

  std::error_code ec;
  auto mcFile = std::make_unique<ToolOutputFile>(mcFilename, ec,
                                                 sys::fs::OpenFlags::OF_None);
  if (ec)
    report_fatal_error(Twine("Error creating cubin file: ") + ec.message());

  // Build the command line for ptxas.
  SmallVector<StringRef, 8> args;

  StringRef ptxas = kitCudaPtxas();
  args.push_back(ptxas);

  // TODO: Do we need/want to add support for generating relocatable code? It
  // may be useful to allow deferring symbol resolution to link time. That may
  // be necessary if we ever support separate compilation with device functions
  // spread across translation units. That would entail adding the --compile
  // option here.

  // The gpu architecture (e.g., sm_86)
  args.push_back("--gpu-name");
  args.push_back(tto.getCudaArch());

  // Warn if we spill registers and provide feedback on kernel stats.
  args.push_back("--warn-on-spills");

  LLVM_DEBUG(args.push_back("--verbose"));

  std::string optLevel = std::to_string(unsigned(cgfbOpts.ptxasOptLevel));
  args.push_back("--opt-level");
  args.push_back(optLevel);

  args.push_back("--output-file");
  args.push_back(mcFilename.str());

  args.push_back(ptxFile.getFilename());

  LLVM_DEBUG({
    dbgs() << "\n\t- ptxas command line:\n";
    dbgs() << "\t\t" << ptxas << "\n";
    unsigned i = 1;
    for (StringRef arg : args)
      dbgs() << "\t\t" << i++ << ": " << arg << "\n";
    dbgs() << "\n\n";
  });
  if (cgfbOpts.debugCommandLines)
    errs() << join(args, " ") << "\n";

  std::string errMsg;
  if (sys::ExecuteAndWait(ptxas, args,
                          /*Env=*/std::nullopt,
                          /*Redirects=*/{},
                          /*SecondsToWait=*/0, /* 0 => unlimited */
                          /*MemoryLimit=*/0,   /* 0 => unlimited */
                          &errMsg))
    report_fatal_error(Twine("Error running ptxas: ") + errMsg);

  LLVM_DEBUG(dbgs() << "Finished generating cubin\n");
  return mcFile;
}

std::unique_ptr<ToolOutputFile>
CGFBCuda::generateFatBinary(ToolOutputFile &mcFile) {
  LLVM_DEBUG(dbgs() << "Generating fatbin\n");

  SmallString<255> fatbinFilename(mcFile.getFilename());
  sys::path::replace_extension(fatbinFilename, ".cufatbin");
  LLVM_DEBUG(dbgs() << "  fatbin file: " << fatbinFilename << "\n");

  std::error_code ec;
  auto fatbinFile = std::make_unique<ToolOutputFile>(
      fatbinFilename, ec, sys::fs::OpenFlags::OF_None);

  StringRef fatbin = kitCudaFatbinary();
  std::vector<StringRef> args;
  args.push_back(fatbin);
  args.push_back("--64");
  args.push_back("--create");
  args.push_back(fatbinFilename);

  // args is a vector of StringRef's, so we need the underlying string to live
  // at least as long as args itself. The value of the sm parameter in the
  // command below is expected to only be the architecture number without the
  // leading 'sm_'.
  assert(tto.getCudaArch().starts_with("sm_") &&
         "cuda architecture starts with sm_");
  std::string imgArgs =
      join_items("", "--image3=kind=elf,sm=", tto.getCudaArch().substr(3),
                 ",file=", mcFile.getFilename());
  args.push_back(imgArgs);

  LLVM_DEBUG({
    dbgs() << "\n\tfatbinary command line:\n";
    unsigned i = 0;
    for (StringRef arg : args)
      dbgs() << "\t\t" << i++ << ": " << arg << "\n";
    dbgs() << "\n";
  });
  if (cgfbOpts.debugCommandLines)
    errs() << join(args, " ") << "\n";

  std::string errMsg;
  if (sys::ExecuteAndWait(/*Program=*/fatbin,
                          /*Args=*/args,
                          /*Env=*/std::nullopt,
                          /*Redirects=*/{},
                          /*SecondsToWait=*/0, /* 0 => unlimited */
                          /*MemoryLimit=*/0,   /* 0 => unlimited */
                          /*ErrMsg=*/&errMsg))
    // TODO: Need to check what sort of actual state 'fatbinary' returns to
    // the environment -- currently assuming it matches standard practices
    report_fatal_error(Twine("Error running fatbinary: ") + errMsg);

  LLVM_DEBUG(dbgs() << "Finished generating fatbin\n");
  return fatbinFile;
}

bool CGFBCuda::run(GlobalVariable &gdc, const GlobalVariable &gbc) {
  Expected<std::unique_ptr<Module>> devMOrErr = parseEmbBCGlobal(gbc);
  if (not devMOrErr)
    exitOnError(devMOrErr.takeError());

  std::unique_ptr<Module> devM = std::move(devMOrErr.get());
  std::unique_ptr<ToolOutputFile> ptxFile = generatePTX(*devM);
  std::unique_ptr<ToolOutputFile> mcFile = generateMachineCode(*ptxFile);
  std::unique_ptr<ToolOutputFile> fatbinFile = generateFatBinary(*mcFile);
  embedDeviceCode(*fatbinFile, gdc);

  if (cgfbOpts.keepFiles) {
    ptxFile->keep();
    mcFile->keep();
    fatbinFile->keep();
  }
  return true;
}

bool llvm::detail::cgfbCuda(GlobalVariable &gdc, const GlobalVariable &gbc,
                            const TTOptions &tto,
                            const detail::CGFBOptions &cgfbOpts) {
  return CGFBCuda(tto, cgfbOpts).run(gdc, gbc);
}
