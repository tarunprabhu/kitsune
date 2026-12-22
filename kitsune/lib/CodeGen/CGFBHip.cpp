//===- CGAMD.cpp - Generate embedded device code for AMD GPUs -------------===//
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
#include "kitsune/Core/Diagnostics.h"
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Support/ErrorHandling.h"
#include "llvm/ADT/StringExtras.h"

using namespace llvm;
using namespace llvm::detail;

namespace {

class CGAMD : public CGBase {
private:
  /// Generate AMD GPU machine code from the device module \p devM. \p devM is
  /// obtained from the embedded bitcode in the host module. This will generate
  /// a relocatable object file.
  std::unique_ptr<ToolOutputFile> generateMachineCode(Module &devM);

  /// Generate a fully-linked DSO (Dynamic Shared Object) from a file containing
  /// machine code.
  std::unique_ptr<ToolOutputFile> generateDSO(ToolOutputFile &objFile);

protected:
  virtual CGOptions::Format getDefaultFormat() const override;
  virtual bool runOn(Module &devM, GlobalVariable &gdc) override;

public:
  CGAMD(const TTOptions &tto, const CGOptions &cgo)
      : CGBase(TTID::Hip, tto, cgo) {}
  virtual ~CGAMD() = default;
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

std::unique_ptr<ToolOutputFile> CGAMD::generateDSO(ToolOutputFile &mcFile) {
  LLVM_DEBUG(dbgs() << "Generating AMDGPU DSO\n");

  std::unique_ptr<ToolOutputFile> soFile = createTempFile(".amdgpu.so");

  // FIXME: This only works on ELF-based systems.
  //
  // We currently send the "top-level" lld binary down from clang. Instead, we
  // could use the driver to compute the right lld variant and send that down
  // instead. That should obviate the need for the flavor argument since the
  // name with which lld is invoked will allow it to internally determine the
  // object file format.
  //
  // Once we do that, would we even need "-m elf64_amdgpu"? What does that do?

  StringRef lld = tto.getLLD();
  SmallVector<StringRef, 16> args = {lld};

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

  runExternalCommand(args);

  LLVM_DEBUG(dbgs() << "Finished generating AMDGPU DSO\n\n");
  return soFile;
}

CGOptions::Format CGAMD::getDefaultFormat() const { return CGOptions::Bin; }

bool CGAMD::runOn(Module &devM, GlobalVariable &gdc) {
  if (getFormat() != CGOptions::Bin) {
    StringRef fmtStr = llvm::toString(getFormat());
    emitDiagnostic(DiagID::ErrUnsupportedDeviceCodeFormat, fmtStr, TTID::Hip);
    exitOnError();
  }

  std::unique_ptr<ToolOutputFile> mcFile = compileDeviceModule(devM);
  std::unique_ptr<ToolOutputFile> soFile = generateDSO(*mcFile);
  embedDeviceCode(*soFile, gdc);

  if (cgo.keepFiles) {
    mcFile->keep();
    soFile->keep();
  }

  return true;
}

bool llvm::detail::cgAMD(GlobalVariable &gdc, const GlobalVariable &gbc,
                         const TTOptions &tto, const CGOptions &cgo) {
  return CGAMD(tto, cgo).run(gbc, gdc);
}
