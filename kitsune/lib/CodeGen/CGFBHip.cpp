//===- CGFBHip.cpp - Compile embedded bitcode for AMD GPUs ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compile embedded bitcode for AMD GPUs.
//
//===----------------------------------------------------------------------===//

#include "CGFB.h"
#include "kitsune/Core/EmbUtils.h"
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Support/ErrorHandling.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"

using namespace llvm;

namespace {

class CGFBHip : public detail::CGFBBase {
private:
  /// Generate AMD GPU machine code from the device module \p devM. \p devM is
  /// obtained from the embedded bitcode in the host module. This will generate
  /// a relocatable object file.
  std::unique_ptr<ToolOutputFile> generateMachineCode(Module &devM);

  /// Generate a fully-linked DSO (Dynamic Shared Object) from a file containing
  /// machine code.
  std::unique_ptr<ToolOutputFile> generateDSO(ToolOutputFile &objFile);

public:
  CGFBHip(const TTOptions &tto, const detail::CGFBOptions &cgfbOpts)
      : CGFBBase(TTID::Hip, tto, cgfbOpts) {}

  bool run(GlobalVariable &gdc, const GlobalVariable &gbc);
};

} // namespace

static StringRef getSRAMECCFeature(const TTOptions &tto) {
  switch (tto.getHipSRAMECC()) {
  case MaybeBool::On: return ":sramecc+";
  case MaybeBool::Off: return ":sramecc-";
  default: return "";
  }
}

static StringRef getXnackFeature(const TTOptions &tto) {
  switch (tto.getHipXnack()) {
  case MaybeBool::On: return ":xnack+";
  case MaybeBool::Off: return ":xnack-";
  default: return "";
  }
}

std::unique_ptr<ToolOutputFile> CGFBHip::generateDSO(ToolOutputFile &mcFile) {
  LLVM_DEBUG(dbgs() << "\t- generating amdgpu shared object...\n");

  SmallString<255> soFilename(mcFile.getFilename());
  sys::path::replace_extension(soFilename, ".amdgpu.so");
  LLVM_DEBUG(dbgs() << "\t- amdgpu shared object file: '" << soFilename
                    << "'.\n");

  std::error_code ec;
  auto soFile = std::make_unique<ToolOutputFile>(soFilename, ec,
                                                 sys::fs::OpenFlags::OF_None);
  if (ec)
    report_fatal_error(Twine("Could not create amdgpu shared object file: ") +
                       ec.message());

  // FIXME: This only works on ELF-based systems.
  //
  // We currently send the "top-level" lld binary down from clang. Instead, we
  // could use the driver to compute the right lld variant and send that down
  // instead. That should obviate the need for the flavor argument since the
  // name with which lld is invoked will allow it to internally determine the
  // object file format.
  //
  // Once we do that, would we even need "-m elf64_amdgpu"? What does that do?
  std::vector<StringRef> args;

  StringRef lld = tto.getLLD();
  args.push_back(lld);

  args.push_back("-flavor");
  args.push_back("gnu");
  args.push_back("-m");
  args.push_back("elf64_amdgpu");
  args.push_back("--no-undefined");
  args.push_back("-shared");
  args.push_back("--eh-frame-hdr");
  args.push_back("--plugin-opt=-amdgpu-internalize-symbols");

  std::string mcpu = join_items("", "--plugin-opt=-mcpu=", tto.getHipArch(),
                                getSRAMECCFeature(tto), getXnackFeature(tto));
  args.push_back(mcpu);

  std::string optLevel = "-" + toString(tto.getOptLevel());
  args.push_back(optLevel);

  args.push_back("-o");
  args.push_back(soFile->getFilename());

  args.push_back(mcFile.getFilename());

  LLVM_DEBUG({
    dbgs() << "\t- lld command line:\n";
    dbgs() << "\t\t" << lld << "\n";
    unsigned i = 1;
    for (StringRef arg : args)
      dbgs() << "\t\t" << i++ << ": " << arg << "\n";
    dbgs() << "\n\n";
  });
  if (cgfbOpts.debugCommandLines)
    outs() << join(args, " ") << "\n";

  std::string errMsg;
  if (sys::ExecuteAndWait(lld, args,
                          /*Env=*/std::nullopt,
                          /*Redirects=*/{},
                          /*SecondsToWait=*/0, /* 0 => unlimited */
                          /*MemoryLimit=*/0,   /* 0 => unlimited */
                          &errMsg))
    report_fatal_error(Twine("Error running lld: ") + errMsg);

  LLVM_DEBUG(dbgs() << "AMDGPU shared object file generation complete.\n\n");
  return soFile;
}

bool CGFBHip::run(GlobalVariable &gdc, const GlobalVariable &gbc) {
  Expected<std::unique_ptr<Module>> devMOrErr = parseEmbBCGlobal(gbc);
  if (not devMOrErr)
    exitOnError(devMOrErr.takeError());

  std::unique_ptr<Module> devM = std::move(devMOrErr.get());
  std::unique_ptr<ToolOutputFile> mcFile = compileDeviceModule(*devM);
  std::unique_ptr<ToolOutputFile> soFile = generateDSO(*mcFile);
  embedDeviceCode(*soFile, gdc);

  if (cgfbOpts.keepFiles) {
    mcFile->keep();
    soFile->keep();
  }
  return false;
}

bool llvm::detail::cgfbHip(GlobalVariable &gdc, const GlobalVariable &gbc,
                           const TTOptions &tto,
                           const detail::CGFBOptions &cgfbOpts) {
  return CGFBHip(tto, cgfbOpts).run(gdc, gbc);
}
