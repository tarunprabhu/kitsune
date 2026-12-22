//===- CGNV.cpp - Generate embedded device code for NVIDIA GPUs -----------===//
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
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Support/ErrorHandling.h"
#include "llvm/ADT/StringExtras.h"

using namespace llvm;
using namespace llvm::detail;

namespace {

class CGNV : public CGBase {
private:
  // If the intermediate files must not be discarded, this will keep them.
  // Any one of \p mcFile and \p fatbinFile may be NULL.
  void maybeKeepFiles(ToolOutputFile &ptxFile, ToolOutputFile *mcFile,
                      ToolOutputFile *fatbinFile);

  // Generate PTX code from the device module \p devM. Embed the compressed PTX
  // code wrapped in a "fat binary" bundle into the global variable \p gdc.
  bool embedPTX(Module &devM, GlobalVariable &gdc);

  // Generate SASS code for the GPU architecture specified in the TTOptions
  // from the device module \p devM. Embed this code into the global variable
  // \p gdc.
  bool embedSASS(Module &devM, GlobalVariable &gdc);

  // Embed a "fat binary" generated from the device module \p devM. The contents
  // of the binary are determined by \p embedFmt. Embed this into the global
  // variable \p gdb
  bool embedFatbin(Module &devM, GlobalVariable &gdc);

  // Generate PTX from the device module \p devM. \p devM is obtained from the
  // embedded bitcode in the host module.
  std::unique_ptr<ToolOutputFile> generatePTX(Module &devM);

  // Generate NVIDIA GPU machine code from a PTX file. The result will be a
  // fully linked DSO (Dynamic Shared Object).
  std::unique_ptr<ToolOutputFile> generateMachineCode(ToolOutputFile &ptxFile);

  // Generate a "fat" binary. This may contain only PTX, only SASS for a single
  // architecture, or both. Either of \p ptxFile, and \p mcFile may be NULL, but
  // both cannot be NULL.
  std::unique_ptr<ToolOutputFile> generateFatBinary(ToolOutputFile *ptxFile,
                                                    ToolOutputFile *mcFile);

protected:
  virtual CGOptions::Format getDefaultFormat() const override;
  virtual bool runOn(Module &devM, GlobalVariable &gdc) override;

public:
  CGNV(const TTOptions &tto, const CGOptions &cgo)
      : CGBase(TTID::Cuda, tto, cgo) {}
  virtual ~CGNV() = default;
};

} // namespace

std::unique_ptr<ToolOutputFile> CGNV::generatePTX(Module &devM) {
  LLVM_DEBUG(dbgs() << "Generating PTX\n");
  auto ptxFile = compileDeviceModule(devM);
  LLVM_DEBUG(dbgs() << "Finished generating PTX\n");

  return ptxFile;
}

std::unique_ptr<ToolOutputFile>
CGNV::generateMachineCode(ToolOutputFile &ptxFile) {
  LLVM_DEBUG(dbgs() << "Generating cubin\n");

  std::unique_ptr<ToolOutputFile> mcFile = createTempFile(".cubin");

  // Build the command line for ptxas.
  //
  // TODO: Since we don't currently support separate compilation, this call to
  // ptxas must generate fully-linked SASS code. Once we support separate
  // compilation of device code, the --compile-only option should be added to
  // this.
  //
  // TODO: Add an option to pass "--verbose" to ptxas.
  SmallVector<StringRef, 8> args = {kitCudaPtxas()};

  // Warn if we spill registers and provide feedback on kernel stats. We always
  // add this because Kitsune is still being heavily developed, and this can be
  // helpful in understanding performance of the generated code.
  args.push_back("--warn-on-spills");

  // The gpu architecture (e.g., sm_86)
  args.push_back("--gpu-name");
  args.push_back(tto.getCudaArch());

  std::string optLevel = std::to_string(unsigned(cgo.ptxasOptLevel));
  args.push_back("--opt-level");
  args.push_back(optLevel);

  args.push_back("--output-file");
  args.push_back(mcFile->getFilename());

  args.push_back(ptxFile.getFilename());

  runExternalCommand(args);

  LLVM_DEBUG(dbgs() << "Finished generating cubin\n");
  return mcFile;
}

std::unique_ptr<ToolOutputFile>
CGNV::generateFatBinary(ToolOutputFile *ptxFile, ToolOutputFile *mcFile) {
  LLVM_DEBUG(dbgs() << "Generating fatbin\n");

  std::unique_ptr<ToolOutputFile> fbFile = createTempFile(".cufatbin");

  StringRef fatbinary = kitCudaFatbinary();
  SmallVector<StringRef> args = {fatbinary};
  args.push_back("--64");
  args.push_back("--create");
  args.push_back(fbFile->getFilename());

  // The value of the sm parameter in the image specifications below is
  // expected to only be the architecture number without the leading 'sm_'.
  StringRef arch = tto.getCudaArch();
  assert(arch.starts_with("sm_") && "cuda architecture starts with sm_");
  StringRef archNum = arch.substr(3);

  std::string ptxArgs;
  switch (getFormat()) {
  default: break;
  case CGOptions::PTX:
  case CGOptions::FatbinPTX:
  case CGOptions::FatbinPTXCompressed:
    ptxArgs = join_items("", "--image3=kind=ptx,sm=", archNum,
                         ",file=", ptxFile->getFilename());
    args.push_back(ptxArgs);
    break;
  }

  std::string sassArgs;
  switch (getFormat()) {
  default: break;
  case CGOptions::Fatbin:
  case CGOptions::FatbinCompressed:
  case CGOptions::FatbinPTX:
  case CGOptions::FatbinPTXCompressed:
    sassArgs = join_items("", "--image3=kind=elf,sm=", archNum,
                          ",file=", mcFile->getFilename());
    args.push_back(sassArgs);
    break;
  }

  switch (getFormat()) {
  default: break;
  case CGOptions::PTX:
  case CGOptions::FatbinCompressed:
  case CGOptions::FatbinPTXCompressed: //
    args.push_back("--compress-all");
    break;
  }

  runExternalCommand(args);

  LLVM_DEBUG(dbgs() << "Finished generating fatbin\n");
  return fbFile;
}

void CGNV::maybeKeepFiles(ToolOutputFile &ptx, ToolOutputFile *cubin,
                          ToolOutputFile *fb) {
  if (cgo.keepFiles) {
    ptx.keep();
    if (cubin)
      cubin->keep();
    if (fb)
      fb->keep();
  }
}

bool CGNV::embedPTX(Module &devM, GlobalVariable &gdc) {
  std::unique_ptr<ToolOutputFile> ptx = generatePTX(devM);
  std::unique_ptr<ToolOutputFile> fb = generateFatBinary(ptx.get(), nullptr);

  embedDeviceCode(*fb, gdc);
  maybeKeepFiles(*ptx, nullptr, fb.get());

  return true;
}

bool CGNV::embedSASS(Module &devM, GlobalVariable &gdc) {
  std::unique_ptr<ToolOutputFile> ptx = generatePTX(devM);
  std::unique_ptr<ToolOutputFile> mc = generateMachineCode(*ptx);

  embedDeviceCode(*mc, gdc);
  maybeKeepFiles(*ptx, mc.get(), nullptr);

  return true;
}

bool CGNV::embedFatbin(Module &devM, GlobalVariable &gdc) {
  std::unique_ptr<ToolOutputFile> ptx = generatePTX(devM);
  std::unique_ptr<ToolOutputFile> mc = generateMachineCode(*ptx);
  std::unique_ptr<ToolOutputFile> fb = generateFatBinary(ptx.get(), mc.get());

  embedDeviceCode(*fb, gdc);
  maybeKeepFiles(*ptx, mc.get(), fb.get());

  return true;
}

CGOptions::Format CGNV::getDefaultFormat() const { return CGOptions::Fatbin; }

bool CGNV::runOn(Module &devM, GlobalVariable &gdc) {
  switch (getFormat()) {
  case CGOptions::Default: break;
  case CGOptions::Bin: return embedSASS(devM, gdc);
  case CGOptions::PTX: return embedPTX(devM, gdc);
  case CGOptions::Fatbin:
  case CGOptions::FatbinCompressed:
  case CGOptions::FatbinPTX:
  case CGOptions::FatbinPTXCompressed: return embedFatbin(devM, gdc);
  }
  llvm_unreachable("CGNV::runOn: CGOptions::Format not handled");
}

bool llvm::detail::cgNV(GlobalVariable &gdc, const GlobalVariable &gbc,
                        const TTOptions &tto, const CGOptions &cgo) {
  return CGNV(tto, cgo).run(gbc, gdc);
}
