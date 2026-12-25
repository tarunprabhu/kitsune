//===- Outlining.cpp - Kitsune-specific outlining utilities ---------------===//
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
// functionality.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/Outlining.h"
#include "kitsune/Core/Functional.h"
#include "kitsune/Core/UserUtils.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/TapirUtils.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#define DEBUG_TYPE "outlining"

using namespace llvm;

Value *KitOutlineMaterializer::materialize(Value *v) {
  if (v != syncReg)
    return nullptr;

  // Add a new syncregion to the entry block of the destination function
  Function *dstFunc = getFunction(**v->materialized_user_begin());
  BasicBlock *entryBlock = &dstFunc->getEntryBlock();
  Instruction *newSyncReg = syncReg->clone();
  newSyncReg->insertInto(entryBlock, entryBlock->end());

  // Record the entry block as needing remapping
  blocksToRemap.insert(entryBlock);
  return newSyncReg;
}

//==------------------------------------------------------------------------==//

// Clone basic blocks into the body of a function.
//
// This logic is based on CloneFunctionBodyInto, defined in
// Transforms/Utils/CloneFunction.cpp, but with additional functionality
// specific to tapir outlining.
static void cloneBasicBlocksInto(
    Function *newFunc, const Function *oldFunc, ArrayRef<BasicBlock *> blocks,
    ValueToValueMapTy &vmap, RemapFlags remapFlag,
    SmallVectorImpl<ReturnInst *> &returns, StringRef nameSuffix,
    SmallPtrSetImpl<BasicBlock *> *reattachBlocks,
    SmallPtrSetImpl<BasicBlock *> *taskResumeBlocks,
    SmallPtrSetImpl<BasicBlock *> *sharedEHEntries, ClonedCodeInfo *codeInfo,
    ValueMapTypeRemapper *typeMapper, KitOutlineMaterializer *materializer,
    const MetadataPredicate *shouldNotCloneMD) {
  // Get the predecessors of any abnormal exit blocks
  SmallPtrSet<const BasicBlock *, 4> ehEntryPreds, clonedEHEntryPreds;
  if (sharedEHEntries)
    for (BasicBlock *ehEntry : *sharedEHEntries)
      for (BasicBlock *pred : predecessors(ehEntry))
        ehEntryPreds.insert(pred);

  // Clone the basic blocks that are to be outlined.
  for (const BasicBlock *bb : blocks) {
    // Record all exit block predecessors that are cloned.
    if (ehEntryPreds.count(bb))
      clonedEHEntryPreds.insert(bb);

    BasicBlock *newBB =
        CloneBasicBlock(bb, vmap, nameSuffix, newFunc, codeInfo);
    vmap[bb] = newBB;

    // It is only legal to clone a function if a block address within that
    // function is never referenced outside of the function. Given that, we
    // want to map block addresses from the old function to block addresses in
    // the clone. This is different from the generic ValueMapper implementation,
    // which generates an invalid blockaddress when cloning a function.
    if (bb->hasAddressTaken()) {
      Constant *oldBBAddr = BlockAddress::get(const_cast<Function *>(oldFunc),
                                              const_cast<BasicBlock *>(bb));
      vmap[oldBBAddr] = BlockAddress::get(newFunc, newBB);
    }
  }

  // For each exit block, clean up its phi nodes to exclude predecessors that
  // were not cloned. Also replace detached_rethrow invokes with resumes.
  if (sharedEHEntries) {
    for (BasicBlock *ehEntry : *sharedEHEntries) {
      if (!vmap[ehEntry])
        continue;

      // Get the predecessors of this exit block that were not cloned.
      SmallVector<BasicBlock *, 4> predsNotCloned;
      for (BasicBlock *pred : predecessors(ehEntry))
        if (!clonedEHEntryPreds.count(pred))
          predsNotCloned.push_back(pred);

      // Iterate over the phi nodes in the cloned exit block and remove incoming
      // values from predecessors that were not cloned.
      BasicBlock *newEHEntry = cast<BasicBlock>(vmap[ehEntry]);
      for (PHINode &newPHI : newEHEntry->phis())
        for (BasicBlock *deadPred : predsNotCloned)
          if (newPHI.getBasicBlockIndex(deadPred) > -1)
            newPHI.removeIncomingValue(deadPred);
    }
  }

  if (reattachBlocks) {
    for (BasicBlock *reattachBlock : *reattachBlocks) {
      BasicBlock *newReattachBlock = cast<BasicBlock>(vmap[reattachBlock]);
      BasicBlock *newSucc = newReattachBlock->getSingleSuccessor();
      ReplaceInstWithInst(newReattachBlock->getTerminator(),
                          UncondBrInst::Create(newSucc));
    }
  }

  if (taskResumeBlocks) {
    for (BasicBlock *resumeBlock : *taskResumeBlocks) {
      // If the exit block terminates in a detached.rethrow or taskframe.resume,
      // replace the terminator with a resume.
      Instruction *term = resumeBlock->getTerminator();
      if (isDetachedRethrow(term) || isTaskFrameResume(term)) {
        BasicBlock *newResumeBlock = cast<BasicBlock>(vmap[resumeBlock]);
        Instruction *newTerm = newResumeBlock->getTerminator();
        InvokeInst *newInvoke = cast<InvokeInst>(newTerm);
        Value *newRethrow = newInvoke->getArgOperand(1);
        ReplaceInstWithInst(newTerm, ResumeInst::Create(newRethrow));
      }
    }
  }

  // Loop over all of the instructions in the blocks that have been outlined,
  // fixing up operand references and debug-info records. This uses vmap to do
  // all the hard work.
  for (const BasicBlock *bb : blocks) {
    BasicBlock *newBB = cast<BasicBlock>(vmap[bb]);
    LLVM_DEBUG(dbgs() << "In block " << newBB->getName() << "\n");
    for (Instruction &newInst : *newBB) {
      LLVM_DEBUG(dbgs() << "  Remapping " << newInst << "\n");
      RemapInstruction(&newInst, vmap, remapFlag, typeMapper, materializer,
                       shouldNotCloneMD);
      RemapDbgRecordRange(newInst.getModule(), newInst.getDbgRecordRange(),
                          vmap, remapFlag, typeMapper, materializer,
                          shouldNotCloneMD);
    }
  }

  // Remapping instructions could cause the Materializer to insert new
  // instructions in the entry block. Remap the instructions in the entry block.
  if (materializer) {
    while (materializer->hasBlocksToRemap()) {
      BasicBlock *bb = materializer->popBlockToRemap();
      for (Instruction &inst : *bb) {
        LLVM_DEBUG(dbgs() << "  Remapping " << inst << "\n");
        RemapInstruction(&inst, vmap, remapFlag, typeMapper, materializer,
                         shouldNotCloneMD);
        RemapDbgRecordRange(inst.getModule(), inst.getDbgRecordRange(), vmap,
                            remapFlag, typeMapper, materializer,
                            shouldNotCloneMD);
      }
    }
  }
}

// Create a predicate that matches the metadata that should be identity-mapped,
// i.e. *NOT* cloned during function cloning. This returns a lambda that takes a
// single argument and returns a bool. The argument is a Metadata*. The lambda
// returns false if the metadata should be cloned, true otherwise.
static MetadataPredicate
createShouldNotCloneMDPredicate(const Function &f,
                                CloneFunctionChangeType changeType) {
  // If we are outlining into a different module, we must clone all metadata,
  // including debug info. Therefore, return a lambda that always returns false.
  if (changeType >= CloneFunctionChangeType::DifferentModule)
    return [](const Metadata *md) { return false; };

  // Otherwise, we are cloning into the same module. In this case, we always
  // clone non-debug-info metadata. For debug info, we are a bit more selective.
  DISubprogram *srcFuncSP = f.getSubprogram();
  return [srcFuncSP](const Metadata *md) {
    // Types and compile units are not cloned.
    if (isa<DICompileUnit>(md) || isa<DIType>(md))
      return true;

    // Since we are outlining a single function, any subprograms that we
    // encounter will be from inlined functions. Those should not be cloned.
    if (auto *sp = dyn_cast<DISubprogram>(md))
      return sp != srcFuncSP;

    // Similarly, any local scopes that are not from the function being outlined
    // will be from inlined functions. Those should not be cloned either.
    if (auto *scope = dyn_cast<DILocalScope>(md))
      return scope->getSubprogram() != srcFuncSP;

    // The same goes for local variables that are not from the function being
    // outlined.
    if (auto *var = dyn_cast<DILocalVariable>(md))
      if (auto *scope = dyn_cast_or_null<DILocalScope>(var->getScope()))
        return scope->getSubprogram() != srcFuncSP;

    // At this point, any debug info metadata will be directly related to the
    // function being outlined. Those should be cloned. All non-debug-info
    // metadata must be cloned anyway, so just return false.
    return false;
  };
}

static void collectDebugInfoFromInstructions(const Function &f,
                                             DebugInfoFinder &diFinder) {
  if (const Module *m = f.getParent())
    for (const Instruction &inst : instructions(f))
      diFinder.processInstruction(*m, inst);
}

// Clone Blocks into NewFunc, transforming the old arguments into references to
// vmap values.
//
// This logic is based on CloneFunctionInto, defined in
// Transforms/Utils/CloneFunction, but with additional functionality specific
// to Tapir outlining.
static void cloneFunctionBlocksInto(
    Function *newFunc, const Function *oldFunc, ArrayRef<BasicBlock *> blocks,
    ValueToValueMapTy &vmap, CloneFunctionChangeType changeType,
    SmallVectorImpl<ReturnInst *> &returns, const StringRef nameSuffix,
    SmallPtrSetImpl<BasicBlock *> *reattachBlocks,
    SmallPtrSetImpl<BasicBlock *> *taskResumeBlocks,
    SmallPtrSetImpl<BasicBlock *> *sharedEHEntries, ClonedCodeInfo *codeInfo,
    ValueMapTypeRemapper *typeMapper, KitOutlineMaterializer *materializer) {
  const Module *oldM = oldFunc->getParent();
  Module *newM = newFunc->getParent();
  if (changeType < CloneFunctionChangeType::DifferentModule) {
    assert((!newM || newM == oldM) &&
           "Outlined function is in the same module as the source");
  } else if (changeType == CloneFunctionChangeType::DifferentModule) {
    assert(newM && "Outlined function is in a module");
    assert((newM != oldM) &&
           "Outlined function is not in the same module as the source");
  } else {
    llvm_unreachable("Unexpected CloneFunctionChangeType");
  }

  // FIXME: This is quite wrong!
  //
  // For the purposes of handling debug info metadata, we pretend as if are
  // cloning into the same module. This results in the debug info metadata in
  // the new module pointing to debug info metadata in the old module. This is
  // absolute *NOT* what we want. However, cloning only the metadata that we
  // need into a different module is a bit of a fiddly process. Details follow.
  //
  // If a function contains a tapir loop, some of the "global" metadata i.e. the
  // DICompileUnit, DIType's etc. will need to be cloned into the module that
  // will contain the outlined tapir loop. If the function contains more than
  // one tapir than one tapir loop, we need to ensure that this debug info is
  // *not* cloned more than once. This is a bit difficult to do currently since
  // \ref vmap is created per tapir-loop.
  //
  // A similar problem occurs if more than one function in the module contains a
  // tapir loop.
  //
  // While we could clone this "top-global" debug info nodes (compile-unit,
  // types, scopes etc.), the DILocation nodes used in the !dbg metadata in
  // instructions continue to be a problem. These would have to be modified to
  // point to the clone which would involve maintaining an appropriate map,
  // which, as has been discussed is not straightforward.
  //
  // In the interest of getting something working, we simply pretend as if we
  // are cloning within a module to ensure that we get some metadata setup that
  // the verifier will not complain about. As a part-processing step, callers
  // are required to ensure that the debug info nodes are cloned into the
  // destination module instead of sharing nodes with the source module.
  //
  // This works (for now) because the verifier does not check if the metadata
  // nodes are used in more than one module. We cannot reuse the DISubprogram
  // debug info node, but this seems to be handled correctly with this hacky
  // method.
  //
  // 13-Jun-2025.
  //
  MetadataPredicate shouldNotCloneMD =
      createShouldNotCloneMDPredicate(*oldFunc, changeType);

  CloneFunctionMetadataInto(*newFunc, *oldFunc, vmap, RF_None, typeMapper,
                            materializer, &shouldNotCloneMD);

  cloneBasicBlocksInto(newFunc, oldFunc, blocks, vmap, RF_None, returns,
                       nameSuffix, reattachBlocks, taskResumeBlocks,
                       sharedEHEntries, codeInfo, typeMapper, materializer,
                       &shouldNotCloneMD);

  // If we are cloning into the same module, there is no need to update the
  // debug info. The top-level debug info units will still be valid.
  if (changeType != CloneFunctionChangeType::DifferentModule)
    return;

  // Update !llvm.dbg.cu with compile units added to the new module if this
  // function is being cloned in isolation.
  //
  // This should only be done if a corresponding llvm.dbg.cu node exists in the
  // source module, otherwise, we end up with an empty llvm.dbg.cu metadata node
  // that causes the compiler to emit a warning about debug info being ignored.
  //
  // FIXME: This is making global / module-level changes, which doesn't seem
  // like the right encapsulation  Consider dropping the requirement to update
  // !llvm.dbg.cu (either obsoleting the node, or restricting it to
  // non-discardable compile units) instead of discovering compile units by
  // visiting the metadata attached to global values, which would allow this
  // code to be deleted. Alternatively, perhaps give responsibility for this
  // update to CloneFunctionInto's callers.
  if (oldM && oldM->getNamedMetadata("llvm.dbg.cu")) {
    NamedMDNode *nmd = newM->getOrInsertNamedMetadata("llvm.dbg.cu");

    // Avoid multiple insertions of the same DICompileUnit to nmd.
    SmallPtrSet<MDNode *, 8> visited;
    for (MDNode *op : nmd->operands())
      visited.insert(op);

    // When we remap instructions within the same module, we want to avoid
    // duplicating inlined DISubprograms, so record all subprograms we find as
    // we duplicate instructions and then freeze them in the MD map. We also
    // record information about dbg.value and dbg.declare to avoid duplicating
    // the types.
    DebugInfoFinder diFinder;
    collectDebugInfoFromInstructions(*oldFunc, diFinder);

    for (DICompileUnit *unit : diFinder.compile_units()) {
      MDNode *mUnit =
          MapMetadata(unit, vmap, RF_None, typeMapper, materializer);
      if (visited.insert(mUnit).second)
        nmd->addOperand(mUnit);
    }
  }
}

// Setup the attributes in \p newFunc by copying over relevant attributes from
// the source function, \p oldFunc.
static void cloneAttributesFrom(Function *newFunc, const Function *oldFunc,
                                ValueToValueMapTy &vmap,
                                CloneFunctionChangeType changeType,
                                ValueMapTypeRemapper *typeMapper,
                                KitOutlineMaterializer *materializer) {
  LLVMContext &ctx = newFunc->getContext();

  // This logic is similar to what is in CloneFunctionAttributesInto().
  // Function::getAttributes() gets the attributes of the parameter and return
  // types that are recorded in an attribute list. We then restore
  AttributeList tmpNewAttrs = newFunc->getAttributes();

  // Function::copyAttributesFrom copies these, as well as other properties of
  // the source function, such as the personality function, GC algorithm to use,
  // visibility, dso_local specification and others. Once this is called, the
  // argument and return type attributes of the new function are likely to be
  // invalid - since we are not actually cloning the source function, there is
  // no reason to expect the signatures of the source and new functions to match
  newFunc->copyAttributesFrom(oldFunc);

  // Restore the previously saved attributes. Now, the argument and return type
  // attributes will be "correct", in the sense that they will be what they were
  // when the function was created. Next, we copy the actual attributes over
  newFunc->setAttributes(tmpNewAttrs);

  // Fix up the personality function and any prefix and prologue data that got
  // copied over.
  const RemapFlags funcDataRemapFlag =
      (changeType > CloneFunctionChangeType::LocalChangesOnly)
          ? RF_None
          : RF_NoModuleLevelChanges;

  if (oldFunc->hasPersonalityFn())
    newFunc->setPersonalityFn(MapValue(oldFunc->getPersonalityFn(), vmap,
                                       funcDataRemapFlag, typeMapper,
                                       materializer));

  if (oldFunc->hasPrefixData())
    newFunc->setPrefixData(MapValue(oldFunc->getPrefixData(), vmap,
                                    funcDataRemapFlag, typeMapper,
                                    materializer));

  // TODO: We cannot preserve prologue data, so just delete it for now. Once we
  // know that we can, it should be mapped similar to the personality function
  // and prefix data above.
  if (oldFunc->hasPrologueData())
    newFunc->setPrologueData(nullptr);

  // Now, we have to setup the function, attributes and return type attributes.
  // We start with the attributes in oldFunc and strip away/modify any that are
  // not relevant/incorrect for newFunc.
  AttributeList oldAttrs = oldFunc->getAttributes();

  // It is not clear why the new function should inherit all the attributes
  // from the source function. But it's probably not wrong to do so.
  AttributeSet newFnAttrs = oldAttrs.getFnAttrs();

  // If the outlined function has pointer arguments its memory effects are
  // unknown. Otherwise it inherits the memory effects of its parent. The caller
  // can improve on this if desired.
  for (Argument &arg : newFunc->args()) {
    if (arg.getType()->isPointerTy()) {
      newFnAttrs = newFnAttrs.removeAttribute(ctx, Attribute::Memory);
      break;
    }
  }

  SmallVector<AttributeSet> newArgAttrs(newFunc->arg_size());
  for (const Argument &oldArg : oldFunc->args()) {
    // Check if we're passing this argument to the helper. If we are, we might
    // as well propagate any attributes from there to the new function. We check
    // inputs here instead of the vmap to avoid potentially populating the vmap
    // with a null entry for the old argument.
    if (Argument *newArg = dyn_cast_or_null<Argument>(vmap.lookup(&oldArg))) {
      unsigned newArgNum = newArg->getArgNo();
      unsigned oldArgNum = oldArg.getArgNo();

      AttributeSet attrs = oldAttrs.getParamAttrs(oldArgNum);

      // We currently require the function to return void, so we are not going
      // to return any argument that was passed in.
      attrs = attrs.removeAttribute(ctx, Attribute::Returned);

      newArgAttrs[newArgNum] = attrs;
    }
  }

  // The outlined function always returns void, so there should not be any
  // return attributes.
  AttributeSet newRetAttrs;

  // Now that we have gathered all the attributes, we can set then on the
  // function.
  newFunc->setAttributes(
      AttributeList::get(ctx, newFnAttrs, newRetAttrs, newArgAttrs));
}

// Get the maximum vector width of inputs to the wrapper function. If none of
// the inputs have vector type, return std::nullopt. If at least one of the
// inputs is a scalable vector, return INT32_MAX.
static std::optional<unsigned>
getWrapperMaxVecWidth(const ValueSetVector &inputs) {
  std::optional<unsigned> maxVecWidth = std::nullopt;
  for (Value *v : inputs) {
    if (VectorType *vty = dyn_cast<VectorType>(v->getType())) {
      ElementCount ec = vty->getElementCount();
      if (ec.isScalable()) {
        maxVecWidth = std::numeric_limits<unsigned>::max();
      } else {
        unsigned vecWidth = ec.getKnownMinValue() * vty->getScalarSizeInBits();
        maxVecWidth = std::max(maxVecWidth.value_or(0), vecWidth);
      }
    }
  }
  return maxVecWidth;
}

// Get the type of the function into which the task will be outlined.
static FunctionType *getFunctionType(LLVMContext &ctx,
                                     const ValueSetVector &inputs,
                                     const ValueSetVector &outputs,
                                     Type *returnType) {
  LLVM_DEBUG({
    dbgs() << "inputs: " << inputs.size();
    for (Value *v : inputs)
      dbgs() << "\n  " << *v << "\n";
    dbgs() << "\n";

    dbgs() << "outputs: " << inputs.size();
    for (Value *v : outputs)
      dbgs() << "\n  " << *v << "\n";
    dbgs() << "\n";
  });

  Type *ptrTy = PointerType::getUnqual(ctx);
  Type *voidTy = Type::getVoidTy(ctx);

  // Add the types of the input and output values to the function's argument
  // list.
  SmallVector<Type *> paramTys;
  for (Value *v : inputs)
    paramTys.push_back(v->getType());

  // The output values are always returned by pointer, so the types of the
  // corresponding parameters will always be ptr.
  paramTys.append(outputs.size(), ptrTy);

  Type *retTy = func::Or(returnType, voidTy);
  FunctionType *newFuncTy =
      FunctionType::get(retTy, paramTys, /*IsVarArg=*/false);

  LLVM_DEBUG(dbgs() << "Function type: " << *newFuncTy << "\n");
  return newFuncTy;
}

// Create the function into which the task will be outlined.
static Function *createFunction(FunctionType *newFuncTy,
                                const ValueSetVector &inputs,
                                const ValueSetVector &outputs,
                                ValueToValueMapTy &vmap, Module *destM,
                                BasicBlock *header, StringRef nameSuffix) {
  const Function *oldFunc = header->getParent();
  StringRef oldName = oldFunc->getName();
  Twine newName = oldName + ".outline_" + header->getName() + nameSuffix;

  GlobalValue::LinkageTypes newLinkage = oldFunc->getLinkage();

  Function *newFunc = Function::Create(newFuncTy, newLinkage, newName, destM);

  // Setup the names of the function arguments, and update the vmap with
  // mappings from the original inputs/outputs to the new function arguments.
  const unsigned numInputs = inputs.size();
  for (unsigned i = 0, e = numInputs; i < e; ++i) {
    Value *v = inputs[i];
    assert(vmap.count(v) == 0 && "Input is not added more than once");

    Argument *newArg = newFunc->getArg(i);
    newArg->setName(v->getName() + nameSuffix);

    // The normal Tapir lowering process should never add a constant to the
    // input list for a helper function, because the input list is determined by
    // uses within the outlined blocks of SSA values defined outside of those
    // outlined blocks. Specific Tapir targets can add constant inputs to the
    // list, however. Don't add these constant inputs to the vmap. If we do,
    // other instances of this constant will get remapped to this function
    // argument, which would be quite unpleasant.
    if (!isa<Constant>(v))
      vmap[v] = newArg;
  }

  for (unsigned i = 0, e = outputs.size(); i < e; ++i) {
    Value *v = outputs[i];
    assert(vmap.count(v) == 0 && "Output is not added more than once");

    Argument *newArg = newFunc->getArg(i + numInputs);
    newArg->setName(v->getName() + nameSuffix);
    vmap[v] = newArg;
  }

  return newFunc;
}

Function *llvm::createHelper(
    const ValueSetVector &inputs, const ValueSetVector &outputs,
    const SmallVectorImpl<BasicBlock *> &blocks, BasicBlock *header,
    const BasicBlock *oldEntry, const BasicBlock *oldExit,
    ValueToValueMapTy &vmap, Module *destM, CloneFunctionChangeType changeType,
    SmallVectorImpl<ReturnInst *> &returns, const StringRef nameSuffix,
    SmallPtrSetImpl<BasicBlock *> *reattachBlocks,
    SmallPtrSetImpl<BasicBlock *> *detachRethrowBlocks,
    SmallPtrSetImpl<BasicBlock *> *sharedEHEntries, const BasicBlock *oldUnwind,
    SmallPtrSetImpl<BasicBlock *> *unreachableExits, Type *returnType,
    ClonedCodeInfo *codeInfo, ValueMapTypeRemapper *typeMapper,
    KitOutlineMaterializer *materializer) {
  // We currently don't require the function into which tapir tasks are outlined
  // to be return void. It is not clear what advantage there is to allowing this
  // function to return a value.
  assert((!returnType || returnType->isVoidTy()) &&
         "Outlined task function must return void");

  // This is not intended to be used to clone a module.
  // TODO: Ideally, we should not be passing a CloneFunctionChangeType value
  // here at all. We should infer it from the source and destination modules,
  // but we don't fix that just yet.
  // TODO: We probably also should not have a case where we have to make global
  // changes in the same module. But that needs to be investigated more
  // carefully before we can add it to this list.
  assert(changeType <= CloneFunctionChangeType::ClonedModule &&
         "Change type within expected range");

  LLVMContext &ctx = header->getContext();

  Function *oldFunc = header->getParent();
  FunctionType *newFuncTy = getFunctionType(ctx, inputs, outputs, returnType);
  Function *newFunc = createFunction(newFuncTy, inputs, outputs, vmap, destM,
                                     header, nameSuffix);

  // Setup the attributes in newFunc from those in oldFunc.
  cloneAttributesFrom(newFunc, oldFunc, vmap, changeType, typeMapper,
                      materializer);

  // Update vector-related attributes in the caller and new function. Per the
  // language reference, the min-legal-vector-width must match on both callers
  // and callees.
  if (std::optional<unsigned> maxVecWidth = getWrapperMaxVecWidth(inputs)) {
    if (*maxVecWidth == std::numeric_limits<unsigned>::max()) {
      oldFunc->removeFnAttr("min-legal-vector-width");
      newFunc->removeFnAttr("min-legal-vector-width");
    } else {
      AttributeFuncs::updateMinLegalVectorWidthAttr(*oldFunc, *maxVecWidth);
      AttributeFuncs::updateMinLegalVectorWidthAttr(*newFunc, *maxVecWidth);
    }
  }

  // The new function needs a root node because other nodes can branch to the
  // head of the region, but the entry node of a function cannot have preds. It
  // also needs an exit node. The function body currently has no basic blocks,
  // so this is the right time to do this.
  BasicBlock *newEntry =
      BasicBlock::Create(ctx, oldEntry->getName() + nameSuffix, newFunc);
  vmap[oldEntry] = newEntry;

  // We have created a new exit block, but not yet added it to the function.
  // We do this after we clone the blocks that will constitute the main function
  // body. This is just so the ordering of the blocks will be sane if we have to
  // dump the function and stare at the IR. The vmap must contain an entry for
  // this before we clone the other blcoks.
  BasicBlock *newExit =
      BasicBlock::Create(ctx, oldExit->getName() + nameSuffix);
  vmap[oldExit] = newExit;

  // Create a new unwind destination for the cloned blocks if it's needed.
  BasicBlock *newUnwind = nullptr;
  if (oldUnwind) {
    newUnwind = BasicBlock::Create(ctx, oldUnwind->getName() + nameSuffix);
    vmap[oldUnwind] = newUnwind;
  }

  // Create a new unreachable exit block, if needed.
  BasicBlock *newUnreachable = nullptr;
  if (unreachableExits && !unreachableExits->empty()) {
    newUnreachable = BasicBlock::Create(ctx, "unreachable" + nameSuffix);
    (void)new UnreachableInst(ctx, newUnreachable);
    for (BasicBlock *unreachableExit : *unreachableExits)
      vmap[unreachableExit] = newUnreachable;
  }

  // Clone blocks into the new function.
  cloneFunctionBlocksInto(newFunc, oldFunc, blocks, vmap, changeType, returns,
                          nameSuffix, reattachBlocks, detachRethrowBlocks,
                          sharedEHEntries, codeInfo, typeMapper, materializer);

  // Add a branch in the new function to the cloned header. Set the debug
  // location of this branch to match the first debug location in the cloned
  // header. Why? Because that's as good a location as any.
  BasicBlock *newHeader = cast<BasicBlock>(vmap[header]);
  UncondBrInst *entryBr = UncondBrInst::Create(newHeader, newEntry);
  for (const Instruction &inst : *newHeader) {
    if (const DebugLoc &loc = inst.getDebugLoc()) {
      entryBr->setDebugLoc(loc);
      break;
    }
  }

  // Insert the new exit block. We do this now, so we can examine the
  // predecessors when creating the terminator for this block.
  newExit->insertInto(newFunc);

  // We currently require the return type to be void, so we just need a simple
  // return. Set the debug location of the ret to match the debug location of
  // some corresponding reattach. Because of the way we have outlined this,
  // it will be the terminator of the predecessor of the exit block.
  assert(newFuncTy->getReturnType()->isVoidTy() &&
         "Return type of outlined task function is void");
  ReturnInst *newRet = ReturnInst::Create(ctx, newExit);
  for (const BasicBlock *pred : predecessors(newExit)) {
    if (const DebugLoc &loc = pred->getTerminator()->getDebugLoc()) {
      newRet->setDebugLoc(loc);
      break;
    }
  }

  // If needed, create a landingpad and resume for the unwind destination in the
  // new function.
  if (oldUnwind) {
    newUnwind->insertInto(newFunc);

    Type *landingPadType = oldUnwind->getLandingPadInst()->getType();
    LandingPadInst *newLandingPad =
        LandingPadInst::Create(landingPadType, 0, "lpadval", newUnwind);
    newLandingPad->setCleanup(true);

    // Set the debug location of the resume to match the debug location of some
    // corresponding detached_rethrow.
    ResumeInst *newResume = ResumeInst::Create(newLandingPad, newUnwind);
    for (const BasicBlock *pred : predecessors(newUnwind)) {
      if (const DebugLoc &loc = pred->getTerminator()->getDebugLoc()) {
        newResume->setDebugLoc(loc);
        break;
      }
    }
  }

  // If needed, add the new unreachable destination.
  if (newUnreachable)
    newUnreachable->insertInto(newFunc);

  return newFunc;
}

void llvm::addAlignmentAssumptions(const Function *caller,
                                   const ValueSetVector &args,
                                   ValueToValueMapTy &vmap,
                                   const Instruction *call, AssumptionCache *ac,
                                   DominatorTree *dt) {
  LLVMContext &ctx = caller->getContext();
  const DataLayout &dl = caller->getDataLayout();
  for (Value *argVal : args) {
    // Alignment attributes are not relevant for non-pointer arguments.
    if (!argVal->getType()->isPointerTy())
      continue;

    // Ignore constant pointer arguments. The normal Tapir lowering process
    // should never add a constant to the input list for a helper function,
    // because the input list is determined by uses within the outlined blocks
    // of SSA values defined outside of those outlined blocks. Specific Tapir
    // targets can add constant inputs to the list, however. We'll rely on the
    // tapir target to supply appropriate alignment information for this pointer
    // argument.
    if (isa<Constant>(argVal))
      continue;

    Argument *arg = cast<Argument>(vmap[argVal]);

    // If the argument already has an alignment attribute, skip it.
    if (arg->getParamAlign())
      continue;

    // Add any known alignment information for this argument's value to the
    // outlined function's parameter.
    Align align = getKnownAlignment(argVal, dl, call, ac, dt);
    if (align >= 1)
      arg->addAttr(Attribute::getWithAlignment(ctx, align));
  }
}
