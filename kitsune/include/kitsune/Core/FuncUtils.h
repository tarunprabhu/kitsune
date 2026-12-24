//===- FuncUtils.h - Utilities for LLVM functions --------------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities for LLVM Function's.
//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_FUNC_UTILS_H
#define KITSUNE_CORE_FUNC_UTILS_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"

namespace llvm {

class Argument;
class BasicBlock;
class CallInst;
class Function;
class LLVMContext;
class Module;

/// \addtogroup kitsune
/// @{

/// Get the LLVM context from a function. This is useful when generating code
/// from tablegen macros.
LLVMContext &getContext(const Function &f);

/// Get the module containing a function, or nullptr, if the function is not in
/// a module.
Module *getModule(Function &f);
const Module *getModule(const Function &f);

/// Get the name of a function. If the function is unnamed, a string of the form
/// `@<N>` will be returned. This is how the function name would appear in
/// human-readable LLVM-IR.
std::string getName(const Function &f);

/// Copy function attributes and other properties from the function \p src to
/// the function \p dst. This will *NOT* copy attributes on function arguments.
/// In order to copy those, use the copyAttributesFrom() method on a Function.
///
///  - calling convention
///  - garbage collection algorithm
///  - personality function
///  - prefix data
///  - prolog data
///
/// NOTE: This will *NOT* copy Kitsune-specific attributes.
void copyAttrs(Function &dst, const Function &src);

/// Copy attributes from the argument \p src to the argument \p dst.
/// NOTE: This will *NOT* copy Kitsune-specific attributes.
void copyAttrs(Argument &dst, const Argument &src);

/// Get the value of the attribute named \p attrName in function \p f. This
/// returns std::nullpot if any of the following is true:
///
///   - The attribute has not been set on \p f
///   - The attribute does not have a value (i.e. it is a flag attribute)
///   - The attribute is not a string-valued attribute.
///
/// This is only intended to be used with LLVM's built-in attributes. This
/// *cannot* be used with Kitsune-specific attributes.
std::optional<StringRef> getAttrAsString(const Function &f, StringRef attrName);

/// Get the argument named \p name in function \p f, or nullptr if such an
/// argument does not exist.
Argument *getArgNamed(StringRef name, Function &f);

/// Get the basic block with the name \p name in function \f, or nullptr if such
/// a block does not exist.
BasicBlock *getBlockNamed(StringRef name, Function &f);

/// Sort the basic blocks in the function so they are in some "reasonable"
/// order, usually something that resembles "program order". In most cases,
/// this is just reverse postorder, but it may be some other hybrid ordering.
///
/// This is mainly useful when printing the function during testing/debugging.
/// A particular case is when Tapir's loop outliner runs. Since it treats all
/// nested tapir loops as subtasks of the outermost loop, it moves basic blocks
/// based on the spindles to which they belong. This complicates testing for
/// the non-opencilk tapir targets since they would prefer the blocks to be in
/// the order in which they were in the original tapir loop.
///
/// Returns true if sorting was attempted. This will return true even if the
/// basic blocks were already sorted. Essentially, this will only return false
/// if \p f does not contain any basic blocks.
bool sortBasicBlocks(Function &f);

/// Get all calls to the intrinsic \p int in a function.
SmallVector<CallInst *, 0> getCalls(Function &f, Intrinsic::ID intr);

/// Get the unique call to the intrinsic \p intr in the function \p f. If a
/// unique call is not present, i.e. if the intrinsic is never called, or if
/// there is more than one call to the intrinsic, return nullptr.
std::optional<CallInst *> getUniqueCall(Function &f, Intrinsic::ID intr);

/// Erase all instructions in the function for which the predicate \p predicate
/// is true. Returns true if at least one instruction was erased, false
/// otherwise.
bool eraseInstsIf(Function &f,
                  std::function<bool(const Instruction &)> predicate);

/// Get a unique instruction of type \tparam InstType in a function, or nullptr
/// if one does not exist.
template <typename InstType> static InstType *getUniqueInstIn(Function &f) {
  InstType *uniq = nullptr;
  for (BasicBlock &bb : f) {
    for (Instruction &inst : bb) {
      if (auto *asType = dyn_cast<InstType>(&inst)) {
        if (uniq)
          return nullptr;
        uniq = asType;
      }
    }
  }

  // If no instructions of the given type were seen, this will be nullptr.
  // Otherwise, this will contain the unique instruction. If more than one
  // instruction of the given type was seen, the loop will have returned early -
  // control will never reach here.
  return uniq;
}

/// @}

} // namespace llvm

#endif // KITSUNE_CORE_FUNC_UTILS_H
