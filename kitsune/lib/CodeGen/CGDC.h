//===- CGDC.h - Private header to compile embedded bitcode ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Private header to compile embedded bitcode.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_LIB_CODEGEN_CGDC_H
#define KITSUNE_LIB_CODEGEN_CGDC_H

#include "kitsune/Core/TTID.h"
#include "kitsune/Support/ToString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/ToolOutputFile.h"

#define DEBUG_TYPE "kit-cgdc"

namespace llvm {

class GlobalVariable;
class Module;
class TTOptions;

namespace detail {

/// Options to control generation of device code. These are specific to the way
/// the kit-cgdc pass operates. Target-specific options will be set in LLVM's
/// TargetOptions object from the \ref TTOptions.
struct CGOptions {
  /// The format of the device code embedded within the main "host" executable.
  /// Some formats are only relevant for certain tapir targets.
  enum Format {
    /// Use the default format for the device.
    Default = 0,

    /// Fully-linked single-architecture device code.
    Bin,

    /// Human-readable PTX. This is generally forward-compatible, so it is
    /// suitable when one wishes to run the same executable on machines with a
    /// range of different GPU architectures. Note that this will require JIT
    /// (Just In Time) compilation, which will incur runtime overheads, and also
    /// potentially disk space overhead if caching of JIT'ed code is enabled in
    /// the cuda driver. The PTX code is always compressed. (NVIDIA only)
    PTX,

    /// Fully-linked single-architecture SASS code, but bundled into a NVIDIA's
    /// "fat binary" format. This format allows SASS for multiple architectures
    /// to be bundled together, but Kitsune doesn't yet support compiling for
    /// multiple architectures in the same invocation. (NVIDIA only)
    Fatbin,

    /// Similar to \ref Fatbin, but the device code is compressed. This can
    /// reduce the size of the embedded code, and therefore also that of the
    /// host executable, but will incur runtime decompression overheads. (NVIDIA
    /// only)
    FatbinCompressed,

    /// NVIDIA's "fat binary" bundle consisting of both SASS code and PTX. The
    /// SASS code will be for a single architecture. This will allow the
    /// executable to be run on machines with a different GPU architecture, at
    /// the expense of the overheads described in the documentation for \ref
    /// PTX. But if the SASS code is compiled for the detected GPU, that will be
    /// used without incurring the PTX JIT overhead. The PTX code will be
    /// compressed. (NVIDIA only)
    FatbinPTX,

    /// Similar to \ref FatbinPTX, but both the PTX code, and the SASS code will
    /// be compressed. This will reduce the size of the bundle, but incur
    /// runtime decompression overhead. (NVIDIA only)
    FatbinPTXCompressed,
  };

  /// The optimization level to use with the target machine. This will be set to
  /// the value in \ref TTOptions if the -cgdc-O\<N\> option is not
  /// provided. If it is, that values takes precedence.
  CodeGenOptLevel cgOptLevel;

  /// The optimization level to use for ptxas. This will be set to the value in
  /// TTOptions if the -cgdc-ptxas-O\<N\> option is not used. If it is, that
  /// value takes precedence.
  OptimizationLevel ptxasOptLevel;

  /// The format to embed.
  Format cgFmt : 4;

  /// Don't delete any intermediate files that were generated in the course of
  /// device code generation.
  unsigned keepFiles : 1;

  /// Prints, to stderr,  the command lines for any external tools that are
  /// called during device code generation.
  unsigned debugCommandLines : 1;

  /// Print the MCTargetOptions to stderr.
  unsigned debugMCTargetOptions : 1;

  /// Print some properties of the TargetMachine to stderr.
  unsigned debugTargetMachine : 1;

  /// Print the TargetOptions to stderr.
  unsigned debugTargetOptions : 1;
};

/// Helper class to compiled embedded bitcode.
class CGBase {
private:
  // The base name from which the temporary files that will be used during
  // device code generation will be derived.
  std::string tempFileBase;

protected:
  TTID tt;
  const TTOptions &tto;
  const CGOptions &cgo;

protected:
  CGBase(TTID tt, const TTOptions &tto, const CGOptions &cgo);

  /// Run the external command with command-line arguments given by \p args.
  /// The first element of \p args is the path to the external command to be
  /// launched. If the command fails for any reason, a fatal error is emitted.
  void runExternalCommand(const SmallVectorImpl<StringRef> &args);

  /// Create a temporary file that will be written to by an external command
  /// line tool that is invoked.
  std::unique_ptr<ToolOutputFile> createTempFile(StringRef ext);

  /// Compile the device module \p devM generated by the tapir target \ref tt.
  /// The resulting file type, \p outType, will be written to the file whose
  /// path is given by \p outFilename. The table below result of the compilation
  /// for the various tapir targets.
  ///
  ///     Tapir target | Output file type
  ///     ---------------------------------------------------------------------
  ///     `TTID::Cuda` | Human-readable PTX
  ///     `TTID::Hip`  | Relocatable object file containing AMDGPU machine code
  ///
  std::unique_ptr<ToolOutputFile> compileDeviceModule(Module &devM);

  /// Copy the bytes in the file pointed to by \p deviceCode into the
  /// initializer of the global variable \g. \p deviceCode usually contains GPU
  /// machine code, but may also contain human-readable formats such as PTX.
  void embedDeviceCode(ToolOutputFile &deviceCode, GlobalVariable &g);

  /// Get the device code format to embed. If \ref CGOptions::cgFmt is
  /// \ref CGOptions::Default, returns returns the result of
  /// \ref CGOptions::getDefaultFormat. Otherwise, returns \ref CGOptions::cgFmt
  virtual CGOptions::Format getFormat() const;

  /// Get the default format to embed into the host module. This will be used
  /// when \ref CGOptions::cgFmt is `CGOptions::Default`.
  virtual CGOptions::Format getDefaultFormat() const = 0;

  /// Generate device code from the embedded module \p devM and save it in the
  /// global variable \p gdc.
  virtual bool runOn(Module &devM, GlobalVariable &gdc) = 0;

public:
  virtual ~CGBase() = default;

  /// Read the embedded module from the serialized bitcode in the initializer of
  /// the global variable \p gbc, generate device code from it, and save that
  /// device code into the global variable \p gdc.
  bool run(const GlobalVariable &gbc, GlobalVariable &gdc);
};

/// Generate device code for NVIDIA GPU's. \p gfb is the global variable into
/// which the device code will be saved. \p gbc is the global variable
/// containing bitcode from which the device code will be generated.
bool cgNV(GlobalVariable &gfb, const GlobalVariable &gbc, const TTOptions &tto,
          const CGOptions &cgo);

/// Generate device code for AMD GPU's. \p gdc is the global variable whose
/// initializer will contain the generated device code. \p gbc is the global
/// variable containing the bitcode to be compiled to device code.
bool cgAMD(GlobalVariable &gdc, const GlobalVariable &gbc, const TTOptions &tto,
           const CGOptions &cgo);

} // namespace detail

} // namespace llvm

#endif // KITSUNE_LIB_CODEGEN_CGDC_H
