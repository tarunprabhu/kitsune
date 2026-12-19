//===- CGFB.cpp - Compile embedded bitcode --------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Private implementation to compile embedded bitcode
//
//===----------------------------------------------------------------------===//

#include "CGFB.h"
#include "kitsune/Core/EmbUtils.h"
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Core/TTUtils.h"
#include "kitsune/Core/TargetUtils.h"
#include "kitsune/Support/ToString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/IOSandbox.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Target/TargetMachine.h"

using namespace llvm;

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

static SmallString<1024> generateCompiledFileName(Module &devM, TTID tt) {
  SmallString<1024> res;
  std::string model = join_items("-", "kit", toString(tt), "%%%%%%%%",
                                 sys::path::filename(devM.getName()));
  sys::fs::createUniquePath(model.c_str(), res, true);
  sys::path::replace_extension(res, getCompiledFileExt(tt));

  LLVM_DEBUG(dbgs() << "\t- compiled file: '" << res << "'.\n");
  return res;
}

std::unique_ptr<ToolOutputFile>
detail::CGFBBase::compileDeviceModule(Module &devM) {
  LLVM_DEBUG(dbgs() << "Compiling device module\n");
  std::error_code ec;
  SmallString<1024> compiledFileName = generateCompiledFileName(devM, tt);
  auto compiledFile = std::make_unique<ToolOutputFile>(
      compiledFileName, ec, sys::fs::OpenFlags::OF_None);
  if (ec)
    report_fatal_error(Twine("Error creating compiled output file: ") +
                       ec.message());

  // The build system should have ensured that the corresponding LLVM target is
  // available.
  TargetMachine *tm = createTargetMachine(tt, tto, cgfbOpts.cgOptLevel);
  assert(tm && "Could not create target machine");

  if (cgfbOpts.debugTargetMachine)
    debugTargetMachine(*tm, errs());
  if (cgfbOpts.debugTargetOptions)
    dump(tm->Options, errs());
  if (cgfbOpts.debugMCTargetOptions)
    dump(tm->Options.MCOptions, errs());

  // Setup the passes and request that the output goes to the specified output
  // file.
  CodeGenFileType compiledFileType = getCompiledFileType(tt);
  legacy::PassManager passMgr;
  if (tm->addPassesToEmitFile(passMgr, compiledFile->os(),
                              /*DwoOut=*/nullptr, compiledFileType,
                              /*DisableVerify=*/false))
    report_fatal_error(Twine("Error generating compiled output file: ") +
                       ec.message());
  passMgr.run(devM);

  LLVM_DEBUG(dbgs() << "Finished compiling device module\n");
  return compiledFile;
}

void detail::CGFBBase::embedDeviceCode(ToolOutputFile &deviceCode,
                                       GlobalVariable &g) {
  sys::sandbox::ScopedSetting disableSandbox = sys::sandbox::scopedDisable();
  ErrorOr<std::unique_ptr<MemoryBuffer>> bufOrErr =
      MemoryBuffer::getFile(deviceCode.getFilename());
  if (std::error_code ec = bufOrErr.getError())
    report_fatal_error(Twine("failed to load device code:") + ec.message());

  std::unique_ptr<MemoryBuffer> fb = std::move(bufOrErr.get());
  resetEmbFBGlobal(*fb, g);
}
