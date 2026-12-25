//===- Outlining.h - Kitsune-specific outlining utilities ------*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Kitsune-specific outlining utilities.
//
// These are based on the outlining utilities in Tapir, which are in turn
// modifications of the outlining utilities in LLVM, but with Tapir-specific
// functionality. This is a slightly reworked implementation that is a bit
// "cleaner", in that it uses some of the newer API functions provided by LLVM,

//
//===----------------------------------------------------------------------===//

#ifndef KITSUNE_CORE_OUTLINING_H
#define KITSUNE_CORE_OUTLINING_H

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

namespace llvm {

class AssumptionCache;
class BasicBlock;
class DominatorTree;
class Function;
class Instruction;
class Module;
class Type;
class Value;

/// \addtogroup kitsune
/// @{

using ValueSetVector = SetVector<Value *>;

/// Value materializer for Tapir outlining. This is used when outlining a tapir
/// loop and outlines the syncregion associated with the loop. When
/// materializing these, the syncregion will be cloned into the entry block of
/// the function into which the loop is being outlined. This does nothing to
/// the sync regions defined within the loop body.
///
/// The main purpose of this class is to ensure that sync regions are not
/// treated as "arguments" that are to be passed to the cloned function. Since
/// syncregion's are of type "token", they are not allowed to be passed as
/// arguments to functions.
class KitOutlineMaterializer : public ValueMaterializer {
private:
  // The sync region of the tapir loop being outlined.
  const Instruction *syncReg = nullptr;

  // The blocks to be remapped. This will contain any blocks to which new
  // instructions have been added during the course of value materialization.
  SetVector<BasicBlock *> blocksToRemap;

public:
  KitOutlineMaterializer(const Value *syncReg = nullptr)
      : syncReg(cast_or_null<Instruction>(syncReg)) {}

  virtual ~KitOutlineMaterializer() = default;

  /// Returns true if there are any blocks to be remapped.
  bool hasBlocksToRemap() const { return !blocksToRemap.empty(); }

  /// Pop a block to remap from the back of the list of blocks to be remapped.
  BasicBlock *popBlockToRemap() { return blocksToRemap.pop_back_val(); }

  /// The main callback function that will be called whenever this class is
  /// used to materialize a value.
  Value *materialize(Value *V) override;
};

/// Create a function that into which a tapir task will be outlined. The task
/// may, or may not, correspond to a tapir loop. The resulting function will
/// have the following signature:
///
///     TYPE f(in0, ..., inN, out0, ..., outN)
///
/// Here, `in0`, ..., `inN` will have the types of the corresponding values from
/// \p inputs, `out0`, ..., `outN` will have the types of the corresponding
/// values from \p outputs, while TYPE is \p returnType.
///
/// \param inputs SSA values from the original function that are inputs to the
///               task. These are created outside the task and read within it.
/// \param outputs SSA values from the original function that are, effectively,
///                "outputs" from the task. These are created by the task and
///                consumed outside
/// \param blocks The basic blocks from the original function that constitute
///               the task body. These will be cloned into the function that is
///               created here.
/// \param header The task entry block
/// \param oldEntry The "effective" entry block for the task. For tapir loops,
///                 this will be the loop preheader.
/// \param oldExit The "effective" exit block for thetask. For tapir loops, this
///                will be the unique loop exit block.
/// \param vmap Map from entities in the original function to corresponding
///             entities in the outlined function. This includes instructions,
///             values, and basic blocks.
/// \param destM The module into which the task is being outlined. This may be
///              same as the module that originally contained the tapir task.
/// \param changeType The "change type". This describes whether we are cloning
///                   into the same module, or to a different module. This is
///                   required by the underlying LLVM utilities that do most of
///                   the work. While the \ref CloneFunctionChangeType enum has
///                   several members, this utility will only be called with a
///                   subset of them.
/// \param returns Output parameter that will contain the return instructions
///                from the function that will be created here.
/// \param nameSuffix Suffix to add to the names of the function that will be
///                   created here.
/// \param reattachBlocks If provided, the blocks whose terminators should be
///                       replaced with unconditional branches in the cloned
///                       function.
/// \param taskResumeBlocks If provided, the blocks whose terminators should be
///                         replaced with resume instructions in the cloned
///                         function.
/// \param sharedEHEntries If provided, exception handling entry blocks
///                        (Kitsune doesn't support exceptions, so this is only
///                        present because tapir originally had it)
/// \param oldUnwind The unwind block. Unlike Tapir, Kitsune does not support
///                  exceptions, so this will nearly always be null. We keep it
///                  in case we ever do support exceptions.
/// \param unreachableExits Since Kitsune does not support exceptions, this will
///                         always be null. But it would be nice to figure out
///                         what it would otherwise contain
/// \param returnType The return type of the created function. It is not clear
///                   why this will ever be anything other than `void`, but we
///                   provide that flexibility if needed.
/// \param info If non-null, pointer to an object that will contain some
///             information about the created function. The parameter type
///             alludes to cloning because the implementation of this function
///             uses LLVM's cloning utilities.
/// \param typeMapper An optional mapper for types of the values being outlined.
/// \param materializer An optional Kitsune-specific value materializer. This
///                     will nearly always be an instance of
///                     \ref KitOutlineMaterializer that handles sync regions
///                     correctly.
Function *createHelper(
    const ValueSetVector &inputs, const ValueSetVector &outputs,
    const SmallVectorImpl<BasicBlock *> &blocks, BasicBlock *header,
    const BasicBlock *oldEntry, const BasicBlock *oldExit,
    ValueToValueMapTy &vmap, Module *destM, CloneFunctionChangeType changeType,
    SmallVectorImpl<ReturnInst *> &returns, const StringRef nameSuffix = "",
    SmallPtrSetImpl<BasicBlock *> *reattachBlocks = nullptr,
    SmallPtrSetImpl<BasicBlock *> *taskResumeBlocks = nullptr,
    SmallPtrSetImpl<BasicBlock *> *sharedEHEntries = nullptr,
    const BasicBlock *oldUnwind = nullptr,
    SmallPtrSetImpl<BasicBlock *> *unreachableExits = nullptr,
    Type *returnType = nullptr, ClonedCodeInfo *info = nullptr,
    ValueMapTypeRemapper *typeMapper = nullptr,
    KitOutlineMaterializer *materializer = nullptr);

/// Add alignment assumptions to parameters of outlined function, based on known
/// alignment data in the caller.
void addAlignmentAssumptions(const Function *caller, const ValueSetVector &args,
                             ValueToValueMapTy &vmap, const Instruction *call,
                             AssumptionCache *ac, DominatorTree *dt);

/// @}

} // namespace llvm

#endif // KITSUNE_CORE_OUTLINING_H
