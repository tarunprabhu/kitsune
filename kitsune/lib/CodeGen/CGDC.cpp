//===- CGDC.cpp - Generate device code from embedded bitcode --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Private implementation to compile embedded bitcode.
//
//===----------------------------------------------------------------------===//

#include "CGDC.h"
#include "kitsune/Core/EmbUtils.h"
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Core/TTUtils.h"
#include "kitsune/Core/TargetUtils.h"
#include "kitsune/Support/ErrorHandling.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/IOSandbox.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Target/TargetMachine.h"

using namespace llvm;
using namespace llvm::detail;

template <> std::string llvm::toString(const CGOptions::Format &fmt) {
  switch (fmt) {
  case CGOptions::Default: return "default";
  case CGOptions::Bin: return "bin";
  case CGOptions::PTX: return "ptx";
  case CGOptions::Fatbin: return "fb";
  case CGOptions::FatbinCompressed: return "fbc";
  case CGOptions::FatbinPTX: return "fbptx";
  case CGOptions::FatbinPTXCompressed: return "fbptxc";
  }
  llvm_unreachable("toString: CGOptions::Format not handled");
}

static void debugTargetMachine(const TargetMachine &tm, raw_ostream &os) {
  const Target &tgt = tm.getTarget();
  os << "Target Machine:\n";
  os << "  Name: " << tgt.getName() << "\n";
  os << "  Description: " << tgt.getShortDescription() << "\n";
  os << "  Backend: " << tgt.getBackendName() << "\n";
  os << "  Triple: " << tm.getTargetTriple().str() << "\n";
  os << "  CPU: " << tm.getTargetCPU() << "\n";
  os << "  Features: " << tm.getTargetFeatureString() << "\n";
  os << "  Code model: " << toString(tm.getCodeModel()) << "\n";
  os << "  Relocation model: " << toString(tm.getRelocationModel()) << "\n";
  os << "  Optimization level: " << toString(tm.getOptLevel()) << "\n";
}

static CodeGenFileType getCompiledFileType(TTID tt) {
  switch (tt) {
  case TTID::Cuda: return CodeGenFileType::AssemblyFile;
  case TTID::Hip: return CodeGenFileType::ObjectFile;
  default: break;
  }
  llvm_unreachable("getCompiledFileType: TTID not handled");
}

static std::string getCompiledFileExt(TTID tt) {
  switch (tt) {
  case TTID::Cuda: return ".ptx";
  case TTID::Hip: return ".o";
  default: break;
  }
  llvm_unreachable("getCompiledFileExt: TTID not handled");
}

CGBase::CGBase(TTID tt, const TTOptions &tto, const CGOptions &cgo)
    : tt(tt), tto(tto), cgo(cgo) {
  SmallString<256> filename;
  std::string model = join_items("-", "kit", toString(tt), "%%%%%%%%%%");
  sys::fs::createUniquePath(model, filename, true);
  tempFileBase = filename.str();
}

CGOptions::Format CGBase::getFormat() const {
  if (cgo.cgFmt == CGOptions::Default)
    return getDefaultFormat();
  return cgo.cgFmt;
}

void CGBase::runExternalCommand(const SmallVectorImpl<StringRef> &args) {
  assert(!args.empty() && "External command provided");
  if (cgo.debugCommandLines)
    errs() << join(args, " ") << "\n";

  std::string errMsg;
  if (sys::ExecuteAndWait(/*Program=*/args[0],
                          /*Args=*/args,
                          /*Env=*/std::nullopt,
                          /*Redirects=*/{},
                          /*SecondsToWait=*/0, /* 0 => unlimited */
                          /*MemoryLimit=*/0,   /* 0 => unlimited */
                          &errMsg)) {
    StringRef program = sys::path::filename(args[0]);
    if (errMsg.size())
      exitOnError(join_items("", "Error running ", program, ": ", errMsg));
    exitOnError();
  }
}

std::unique_ptr<ToolOutputFile> CGBase::createTempFile(StringRef ext) {
  SmallString<256> filename(tempFileBase);
  sys::path::replace_extension(filename, ext);
  LLVM_DEBUG(dbgs() << "  temp file: " << filename << "\n");

  std::error_code ec;
  auto file = std::make_unique<ToolOutputFile>(filename, ec, sys::fs::OF_None);
  if (ec)
    exitOnError(
        join_items("", "Error creating temporary file: ", ec.message()));

  return file;
}

std::unique_ptr<ToolOutputFile>
detail::CGBase::compileDeviceModule(Module &devM) {
  LLVM_DEBUG(dbgs() << "Compiling device module\n");

  std::string ext = getCompiledFileExt(tt);
  std::unique_ptr<ToolOutputFile> compiledFile = createTempFile(ext);

  // The build system should have ensured that the corresponding LLVM target is
  // available.
  TargetMachine *tm = createTargetMachine(tt, tto, cgo.cgOptLevel);
  assert(tm && "Could not create target machine");

  if (cgo.debugTargetMachine)
    debugTargetMachine(*tm, errs());
  if (cgo.debugTargetOptions)
    dump(tm->Options, errs());
  if (cgo.debugMCTargetOptions)
    dump(tm->Options.MCOptions, errs());

  // Setup the passes and request that the output goes to the specified output
  // file.
  CodeGenFileType compiledFileType = getCompiledFileType(tt);
  legacy::PassManager passMgr;
  if (tm->addPassesToEmitFile(passMgr, compiledFile->os(),
                              /*DwoOut=*/nullptr, compiledFileType,
                              /*DisableVerify=*/false))
    exitOnError("Error compiling embedded module");
  passMgr.run(devM);

  LLVM_DEBUG(dbgs() << "Finished compiling device module\n");
  return compiledFile;
}

void detail::CGBase::embedDeviceCode(ToolOutputFile &deviceCode,
                                     GlobalVariable &g) {
  sys::sandbox::ScopedSetting disableSandbox = sys::sandbox::scopedDisable();
  ErrorOr<std::unique_ptr<MemoryBuffer>> bufOrErr =
      MemoryBuffer::getFile(deviceCode.getFilename());
  if (std::error_code ec = bufOrErr.getError())
    exitOnError(join_items(" ", "Failed to load device code:", ec.message()));

  std::unique_ptr<MemoryBuffer> dc = std::move(bufOrErr.get());
  resetEmbDCGlobal(*dc, g);
}

bool detail::CGBase::run(const GlobalVariable &gbc, GlobalVariable &gdc) {
  Expected<std::unique_ptr<Module>> devMOrErr = parseEmbBCGlobal(gbc);
  if (not devMOrErr)
    exitOnError(devMOrErr.takeError());

  std::unique_ptr<Module> devM = std::move(devMOrErr.get());
  return runOn(*devM, gdc);
}
