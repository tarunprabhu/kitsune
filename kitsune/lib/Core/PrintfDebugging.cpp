//===- PrintfDebugging.cpp - Utilities for printf-debugging ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities to support "printf-debugging" of Kitsune's transformation passes.
// These make it easy to add printf calls to LLVM-IR. They are intended to be
// useful during development of passes - it is unlikely that one will ever find
// uses of these utilities in code that is not being actively developed or
// debugged.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/PrintfDebugging.h"
#include "kitsune/Core/BasicBlockUtils.h"
#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/IRBuilderUtils.h"
#include "llvm/IR/Module.h"

using namespace llvm;

// Get or insert a declaration for a suitable print function. If \p stderr is
// true, this will be fprintf, otherwise it will be printf.
static FunctionCallee getOrInsertXPrintfDecl(Module &m, bool stderr) {
  LLVMContext &ctx = m.getContext();
  Type *i32 = Type::getInt32Ty(ctx);
  Type *ptr = PointerType::getUnqual(ctx);

  if (stderr) {
    FunctionType *fty = FunctionType::get(i32, {ptr, ptr}, /*IsVarArg=*/true);
    return m.getOrInsertFunction("fprintf", fty);
  } else {
    FunctionType *fty = FunctionType::get(i32, {ptr}, /*IsVarArg=*/true);
    return m.getOrInsertFunction("printf", fty);
  }
}

// Get or insert a declaration for a libc stream variable for stderr.
static GlobalVariable *getOrInsertStderrStreamDecl(Module &m) {
  StringRef name = "stderr";
  if (GlobalVariable *g = m.getGlobalVariable(name))
    return g;

  LLVMContext &ctx = m.getContext();
  Type *ptr = PointerType::getUnqual(ctx);
  return new GlobalVariable(m, ptr, /*isConstant=*/false,
                            GlobalValue::ExternalLinkage,
                            /*Initializer=*/nullptr, name);
}

static Value *insertXPrintfImpl(IRBuilder<> &builder, StringRef fmt,
                                ArrayRef<Value *> args, StringRef name,
                                bool stderr) {
  Module *m = getModule(builder);
  assert(m && "Builder must be set to a basic block in a module");

  LLVMContext &ctx = m->getContext();
  PointerType *ptr = PointerType::getUnqual(ctx);

  FunctionCallee printFunc = getOrInsertXPrintfDecl(*m, stderr);
  SmallVector<Value *, 4> printArgs;

  // When writing to stdout, we just use printf, so we don't need to pass it a
  // stream object. Otherwise, we need to create an external decl for stderr
  // and add that to the arguments that will be passed to fprintf.
  if (stderr) {
    GlobalVariable *strmDecl = getOrInsertStderrStreamDecl(*m);
    LoadInst *strm = builder.CreateLoad(ptr, strmDecl);
    printArgs.push_back(strm);
  }

  // The global variable with the string literal may be in a non-default address
  // address space if it is created in an embedded bitcode module to be compiled
  // for a GPU. The *printf functions require the pointers to be in the default
  // address space.
  GlobalVariable *gPrintFmt = createConstString(fmt, *m);
  Value *printFmt = builder.CreateAddrSpaceCast(gPrintFmt, ptr);
  printArgs.push_back(printFmt);

  printArgs.append(args.begin(), args.end());
  return builder.CreateCall(printFunc, printArgs, name);
}

Value *llvm::insertPrintStdout(IRBuilder<> &builder, StringRef fmt,
                               ArrayRef<Value *> args, StringRef name) {
  return insertXPrintfImpl(builder, fmt, args, name, /*stderr=*/false);
}

Value *llvm::insertPrintStderr(IRBuilder<> &builder, StringRef fmt,
                               ArrayRef<Value *> args, StringRef name) {
  return insertXPrintfImpl(builder, fmt, args, name, /*stderr=*/true);
}

Value *llvm::insertPrintStdout(InsertPosition insertPt, StringRef fmt,
                               ArrayRef<Value *> args, StringRef name) {
  IRBuilder<> builder(&*(BasicBlock::iterator)insertPt);
  return insertXPrintfImpl(builder, fmt, args, name, /*stderr=*/false);
}

Value *llvm::insertPrintStderr(InsertPosition insertPt, StringRef fmt,
                               ArrayRef<Value *> args, StringRef name) {
  IRBuilder<> builder(&*(BasicBlock::iterator)insertPt);
  return insertXPrintfImpl(builder, fmt, args, name, /*stderr=*/true);
}
