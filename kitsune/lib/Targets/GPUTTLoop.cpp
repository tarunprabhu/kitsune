//===- GPUTTLoop.cpp - GPU-centric loop outline processors ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Base classes for loop outline processors used by the 'cuda' and 'hip' tapir
// targets.
//
//===----------------------------------------------------------------------===//

#include "GPUTTLoop.h"
#include "kitsune/Core/BasicBlockUtils.h"
#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/EmbUtils.h"
#include "kitsune/Core/FuncAttrs.h"
#include "kitsune/Core/FuncUtils.h"
#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/IntrinsicUtils.h"
#include "kitsune/Core/KernelProperties.h"
#include "kitsune/Core/LoopAttrs.h"
#include "kitsune/Core/LoopUtils.h"
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Core/ValueUtils.h"
#include "kitsune/Transforms/LoweringUtils.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/Transforms/Tapir/TapirLoopInfo.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

#define DEBUG_TYPE "kit-loop-spawning"

using namespace llvm;

static const StringRef suffixes[3] = {".x", ".y", ".z"};

GPUTTLoopBase::GPUTTLoopBase(Module &hostM, Module &devM,
                             const SpawningAnalyses &analyses,
                             const TTOptions &tto, const TapirLoopInfo &tl,
                             TTID tt, StringRef name)
    : KitLoopProcessor(hostM, devM, analyses, tto), devM(devM), hostM(hostM),
      loops({tl.getLoop()}), tt(tt), kernelName(name) {
  Loop *root = tl.getLoop();
  unsigned depth = getPerfectDepthAttr(*root).value_or(0);
  assert(depth >= 1 && depth <= 3 &&
         "Depth of loop lowered by GPU must be in the range [1,3]");

  // We have already added the root of the loop nest being lowered to the
  // loops member. Now, add the children. Only after this loop is it safe to use
  // the getDepth() method.
  for (unsigned i = 1; i < depth; ++i)
    loops.push_back(loops.back()->getSubLoops().front());

  // Sanity check the loops. These should have been enforced before we get here,
  // but check again in case something changes upstream.
  for (unsigned i = 0; i < depth; ++i) {
    Loop *loop = loops[i];
    assert(loop->isLoopSimplifyForm() &&
           "All loops in a tapir loop nest must be in simplify form");
    assert(loop->getCanonicalInductionVariable() &&
           "All loops in a tapir loop nest must be canonical");
    assert(loop->getLatchCmpInst() &&
           "Could not get loop latch compare instruction");

    // The loop nest lowered using this tapir target is expected to be perfect.
    // Each loop being lowered should have exactly one child. The innermost loop
    // in the nest may have more than one subloops because those will not be
    // lowered.
    if (i < depth - 1)
      assert(loop->getSubLoops().size() == 1 && "Expecting only 1 subloop");
  }
}

void GPUTTLoopBase::populateUsedGlobalValues(GlobalVariable &g) {
  usedGlobalValues.insert(&g);
  if (g.hasInitializer())
    populateUsedGlobalValues(*g.getInitializer());
}

void GPUTTLoopBase::populateUsedGlobalValues(GlobalIFunc &g) {
  usedGlobalValues.insert(&g);
  llvm_unreachable("populateUsedGlobalValues: GNU IFUNC not yet supported");
}

void GPUTTLoopBase::populateUsedGlobalValues(GlobalAlias &g) {
  usedGlobalValues.insert(&g);
  llvm_unreachable("populateUsedGlobalValues: GlobalAlias not yet supported");
}

void GPUTTLoopBase::populateUsedGlobalValues(BlockAddress &blkAddr) {
  if (Function *f = blkAddr.getFunction())
    populateUsedGlobalValues(*f);
  if (BasicBlock *bb = blkAddr.getBasicBlock())
    populateUsedGlobalValues(*bb);
}

void GPUTTLoopBase::populateUsedGlobalValues(Constant &c) {
  if (GlobalValue *g = dyn_cast<GlobalValue>(&c))
    if (usedGlobalValues.find(g) != usedGlobalValues.end())
      return;

  if (auto *f = dyn_cast<Function>(&c))
    return populateUsedGlobalValues(*f);
  else if (auto *g = dyn_cast<GlobalVariable>(&c))
    return populateUsedGlobalValues(*g);
  else if (auto *g = dyn_cast<GlobalAlias>(&c))
    return populateUsedGlobalValues(*g);
  else if (auto *g = dyn_cast<GlobalIFunc>(&c))
    return populateUsedGlobalValues(*g);
  else if (auto *blkAddr = dyn_cast<BlockAddress>(&c))
    return populateUsedGlobalValues(*blkAddr);
  else
    for (Use &op : c.operands())
      if (auto *cop = dyn_cast<Constant>(op))
        populateUsedGlobalValues(*cop);
}

void GPUTTLoopBase::populateUsedGlobalValues(BasicBlock &bb) {
  for (Instruction &inst : bb)
    for (Use &op : inst.operands())
      if (auto *c = dyn_cast<Constant>(&op))
        populateUsedGlobalValues(*c);
}

void GPUTTLoopBase::populateUsedGlobalValues(Function &f) {
  usedGlobalValues.insert(&f);
  for (BasicBlock &bb : f)
    populateUsedGlobalValues(bb);
}

void GPUTTLoopBase::populateUsedGlobalValues(Loop &loop) {
  // Collect the globals used in any subloops.
  for (Loop *subLoop : loop)
    for (BasicBlock *bb : subLoop->blocks())
      populateUsedGlobalValues(*bb);

  // Collect the globals used within the loop itself.
  for (BasicBlock *bb : loop.blocks())
    populateUsedGlobalValues(*bb);
}

void GPUTTLoopBase::copyNonConstGlobals(IRBuilder<> &builder,
                                        Intrinsic::ID copyFn) {
  const DataLayout &dl = hostM.getDataLayout();
  LLVMContext &ctx = hostM.getContext();
  Type *i64Ty = Type::getInt64Ty(ctx);
  Type *voidTy = Type::getVoidTy(ctx);
  PointerType *ptrTy = PointerType::getUnqual(ctx);

  GlobalVariable *dc = getEmbDCGlobal(tt, hostM);
  assert(dc && "Embedded device code global variable exists");

  Constant *ctt = toConstant(tt, ctx);
  for (GlobalValue *gv : usedGlobalValues) {
    if (auto *g = dyn_cast<GlobalVariable>(gv)) {
      if (g->isConstant())
        continue;

      GlobalVariable *name = createConstString(g->getName(), hostM);
      Type *type = g->getValueType();
      size_t size = dl.getTypeAllocSize(type);
      Constant *bytes = ConstantInt::get(i64Ty, size);

      Value *devPtr = builder.CreateIntrinsic(
          ptrTy, Intrinsic::kit_gpu_symbol_address, {ctt, dc, name});
      if (copyFn == Intrinsic::kit_gpu_memcpy_dtoh)
        (void)builder.CreateIntrinsic(voidTy, copyFn, {ctt, g, devPtr, bytes});
      else if (copyFn == Intrinsic::kit_gpu_memcpy_htod)
        (void)builder.CreateIntrinsic(voidTy, copyFn, {ctt, devPtr, g, bytes});
      else
        llvm_unreachable("copyNonConstGlobals: Invalid intrinsic");
    }
  }
}

void GPUTTLoopBase::copyNonConstGlobalsDToH(IRBuilder<> &builder) {
  copyNonConstGlobals(builder, Intrinsic::kit_gpu_memcpy_dtoh);
}

void GPUTTLoopBase::copyNonConstGlobalsHToD(IRBuilder<> &builder) {
  copyNonConstGlobals(builder, Intrinsic::kit_gpu_memcpy_htod);
}

void GPUTTLoopBase::cloneUsedGlobalAliases(ValueToValueMapTy &vmap) {
  // FIXME: At some point, we should support global aliases, but right now,
  // there are a number of other features that need to be supported.
  for (GlobalValue *v : usedGlobalValues)
    if (isa<GlobalAlias>(v))
      llvm_unreachable("cloneUsedGlobalAliasesInto: not yet implemented");
}

void GPUTTLoopBase::cloneReachableFuncs(ValueToValueMapTy &vmap) {
  // Functions that are called from the tapir loop must be cloned into the
  // device module, especially if they contain a body. This is a two-step
  // process - first we create a declaration for the functions since these may
  // be called by the other reachable functions. The vmap already contains
  // mappings for the global variables that may be needed.
  for (GlobalValue *g : usedGlobalValues) {
    if (auto *f = dyn_cast<Function>(g)) {
      StringRef fname = f->getName();
      if (!devM.getFunction(fname)) {
        FunctionType *fty = f->getFunctionType();
        GlobalValue::LinkageTypes linkage = f->getLinkage();
        Function *devf = Function::Create(fty, linkage, fname, devM);
        for (unsigned i = 0; i < f->arg_size(); ++i) {
          Argument *a = f->getArg(i);
          Argument *deva = devf->getArg(i);
          deva->setName(a->getName());
          vmap[a] = deva;
        }
      }
      vmap[f] = devM.getFunction(fname);
    }
  }

  // The vmap now contains mappings from all functions in the source module to
  // their counterparts in the device module. It is now safe to clone the bodies
  // of the functions.
  for (GlobalValue *g : usedGlobalValues) {
    if (auto *f = dyn_cast<Function>(g)) {
      if (f->size() and not f->isIntrinsic()) {
        Function *devf = cast<Function>(vmap[f]);
        if (not devf->size()) {
          SmallVector<ReturnInst *, 8> returns;
          CloneFunctionInto(devf, f, vmap,
                            CloneFunctionChangeType::DifferentModule, returns);
          addDeviceAttr(*devf);
        }
      }
    }
  }
}

GlobalVariable *GPUTTLoopBase::cloneGlobalVariable(GlobalVariable &g) {
  StringRef name = g.getName();
  bool isConst = g.isConstant();
  Type *type = g.getValueType();
  MaybeAlign align = g.getAlign();
  GlobalValue::ThreadLocalMode threadLocalMode = g.getThreadLocalMode();
  GlobalValue::LinkageTypes linkage = GlobalValue::ExternalLinkage;
  Constant *init = Constant::getNullValue(type);
  unsigned addrSpace = getNonConstAddrSpace();

  if (isConst) {
    linkage = GlobalValue::InternalLinkage;
    init = g.getInitializer();
    addrSpace = getConstAddrSpace();
  }

  GlobalVariable *newg =
      new GlobalVariable(devM, type, isConst, linkage, init, name,
                         /*InsertBefore=*/nullptr, threadLocalMode, addrSpace);
  newg->setDSOLocal(true);
  newg->setAlignment(align);

  return newg;
}

void GPUTTLoopBase::cloneUsedGlobalVariables(ValueToValueMapTy &vmap) {
  for (GlobalValue *v : usedGlobalValues) {
    auto *g = dyn_cast<GlobalVariable>(v);
    if (not g)
      continue;

    assert(g->getType()->getAddressSpace() == 0 &&
           "Global variables must be in default address space");

    // If a global with the name is already present in the kernel module,
    // another outlined loop in the host module used the same global.
    StringRef name = g->getName();
    GlobalVariable *newg = devM.getGlobalVariable(name, /*AllowLocal=*/true);
    if (!newg)
      newg = cloneGlobalVariable(*g);

    // This is really just a sanity check in case the code above changes and
    // someone makes a silly mistake.
    assert(newg && "All global variables must have a corresponding global "
                   "in the kernel module");

    // The global variables are assumed to be in the default address space when
    // outlining. All uses of the global expect them to be in the default
    // address space. If they are not, cast them in the vmap so when we clone
    // any entities that use them, we do not have type mismatches.
    if (newg->getType()->getAddressSpace()) {
      LLVMContext &ctx = devM.getContext();
      PointerType *ptrTy = PointerType::getUnqual(ctx);
      vmap[g] = ConstantExpr::getAddrSpaceCast(newg, ptrTy);
    } else {
      vmap[g] = newg;
    }
  }
}

void GPUTTLoopBase::cloneReachableIFuncs(ValueToValueMapTy &vmap) {
  // IFunc's are a GNU extension, and it is unlikely that we will ever compile
  // code that uses them.
  for (GlobalValue *v : usedGlobalValues)
    if (isa<GlobalIFunc>(v))
      llvm_unreachable("cloneReachableIFuncsInto: not yet implemented");
}

void GPUTTLoopBase::updateTripCount(Loop *loop, PHINode *iv, Value *newTC,
                                    const ValueToValueMapTy &vmap) {
  // For the outermost loop in a nest that is being lowered, we know what the
  // expected trip count is because it will be passed in as an argument to the
  // generated kernel function. However, because tapir does not know about the
  // inner loops in the nest, the trip counts on those will not have been
  // wired up to the corresponding kernel function arguments (in effect, we
  // have generated a function with unused arguments). As a result, we do not
  // know what the expected trip count is in compare instruction in the loop
  // latch.
  //
  // Therefore, assume that the operand of the latch that is *not* the updated
  // loop induction variable is the trip count.
  BasicBlock *be = getUniqueBackEdge(*loop);
  BasicBlock *backEdge = cast<BasicBlock>(vmap.lookup(be));
  Value *incr = iv->getIncomingValueForBlock(backEdge);
  ICmpInst *latchCmp = cast<ICmpInst>(vmap.lookup(loop->getLatchCmpInst()));

  replaceNonMatchingOperands(*latchCmp, incr, newTC);
}

GlobalVariable *GPUTTLoopBase::getDevGlobal(GlobalVariable *g,
                                            const ValueToValueMapTy &vmap) {
  return cast<GlobalVariable>(stripCasts(cast<Constant>(vmap.lookup(g))));
}

unsigned GPUTTLoopBase::getDepth() const { return loops.size(); }

void GPUTTLoopBase::setKernelFuncLinkage(Function &f) {
  f.setLinkage(GlobalValue::ExternalLinkage);
}

void GPUTTLoopBase::setupLoopControlArgs(TapirLoopInfo *tl,
                                         SmallVectorImpl<Value *> &lcArgs,
                                         SmallVectorImpl<Value *> &lcInputs) {
  // The kit-loop-normalize pass will have ensured that one operand of the
  // compare instruction in the loop latch is the increment of the loop
  // induction variable, and the other is the trip count.
  auto getTripCount = [](ICmpInst *cmp, PHINode *iv) -> Value * {
    Value *op0 = cmp->getOperand(0);
    Value *op1 = cmp->getOperand(1);
    if (isCanonicalIVIncr(*op0, *iv))
      return op1;
    else if (isCanonicalIVIncr(*op1, *iv))
      return op0;
    llvm_unreachable("getTripCount: Didn't find induction variable");
  };

  Loop *root = tl->getLoop();
  assert(getNumIndVars(*root) == 1 && "Loop has a single induction variable");

  // Iterate over the loops in reverse order because the arguments to the
  // kernel function are always in order from innermost to outermost.
  for (unsigned i = 0; i < getDepth(); ++i) {
    Loop *loop = loops[i];
    BasicBlock *ph = loop->getLoopPreheader();
    ICmpInst *cmp = loop->getLatchCmpInst();
    PHINode *iv = loop->getCanonicalInductionVariable();
    Dirxn dirxn = dirxns[getDepth() - i - 1];
    StringRef sfx = suffixes[int(dirxn)];

    // Since the start value is 0, we don't strictly need this. However, not
    // passing this causes issues in loop spawning since that assumes that this
    // value will be passed. The fixes needed to make this work in loop spawning
    // are not particularly difficult, but it does feel messy. For now, we just
    // pass it since the fix to loop spawning will likely require some more
    // thought.
    Value *ivBeg = iv->getIncomingValueForBlock(ph);
    Type *ivBegTy = ivBeg->getType();
    std::string ivBegName = join_items("", "zero", sfx);
    Argument *ivBegArg = new Argument(ivBegTy, ivBegName);
    lcArgs.push_back(ivBegArg);
    lcInputs.push_back(ivBeg);

    Value *ivEnd = getTripCount(cmp, iv);
    Type *ivEndTy = ivEnd->getType();
    std::string ivEndName = join_items("", "tc", sfx);
    Argument *ivEndArg = new Argument(ivEndTy, ivEndName);
    lcArgs.push_back(ivEndArg);
    lcInputs.push_back(ivEnd);

    assert(isZero(ivBeg) &&
           "Initial value of the loop induction variable is zero");
    assert(ivBegTy == ivEndTy &&
           "Loop induction variable and trip count have the same type");
    assert(loops[0]->isLoopInvariant(ivEnd) &&
           "Trip count is invariant in the root of the nest");

    LoopCtlArgs.append({ivBegArg, ivEndArg});
  }
}

void GPUTTLoopBase::preProcessTapirLoop(TapirLoopInfo &tl,
                                        ValueToValueMapTy &vmap) {
  // Collect the top-level entities (Function, GlobalVariable, GlobalAlias
  // and GlobalIFunc) that are used in the outlined loop. Since the outlined
  // loop will live in the device module, any GlobalValue's used in it must be
  // be cloned into the device Module. They may also have to be registered with
  // the GPU's runtime, but that will be done in a later pass.
  populateUsedGlobalValues(*tl.getLoop());

  // The global variables have to be cloned first because they may be used in
  // the bodies of the the functions to be cloned. Global aliases must be cloned
  // last because the aliasees must already be in the vmap before they can be
  // cloned.
  cloneUsedGlobalVariables(vmap);
  cloneReachableFuncs(vmap);
  cloneReachableIFuncs(vmap);
  cloneUsedGlobalAliases(vmap);
}

void GPUTTLoopBase::emitIndexCalculation(IRBuilder<> &builder, PHINode *iv,
                                         Dirxn dirxn,
                                         SmallVector<IVRange, 4> &ivRanges) {
  auto getThreadIdFn = [&dirxn]() -> Intrinsic::ID {
    switch (dirxn) {
    case Dirxn::X: return Intrinsic::kit_gpu_thread_id_x;
    case Dirxn::Y: return Intrinsic::kit_gpu_thread_id_y;
    case Dirxn::Z: return Intrinsic::kit_gpu_thread_id_z;
    }
    llvm_unreachable("getThreadIdFn: Dirxn not handled");
  };

  auto getBlockIdFn = [&dirxn]() -> Intrinsic::ID {
    switch (dirxn) {
    case Dirxn::X: return Intrinsic::kit_gpu_block_id_x;
    case Dirxn::Y: return Intrinsic::kit_gpu_block_id_y;
    case Dirxn::Z: return Intrinsic::kit_gpu_block_id_z;
    }
    llvm_unreachable("getBlockIdFn: Dirxn not handled");
  };

  auto getBlockSizeFn = [&dirxn]() -> Intrinsic::ID {
    switch (dirxn) {
    case Dirxn::X: return Intrinsic::kit_gpu_block_size_x;
    case Dirxn::Y: return Intrinsic::kit_gpu_block_size_y;
    case Dirxn::Z: return Intrinsic::kit_gpu_block_size_z;
    }
    llvm_unreachable("getBlockSizeFn: Dirxn not handled");
  };

  // Construct a name with the given base and suffixing the direction. These are
  // only intended for convenience if we ever have to read the IR.
  auto n = [&dirxn](StringRef base) -> std::string {
    return join_items("", base, suffixes[int(dirxn)]);
  };

  LLVMContext &ctx = builder.getContext();

  // The outlined loop runs from [iv0, tc] where iv0 and tc are bounds passed to
  // the kernel function. Convert these to use threadIdx, blockIdx, blockDim
  // etc.
  //
  // This is the classic calculation for the induction variable i:
  //
  //     i = blockDim.[[D]] * blockIdx.[[D]] + threadId.[[D]]
  //
  // where [[D]] must be one of 'x', 'y', or 'z'.
  //
  // The calculation below assumes that iv0.[[D]] == 0.This is enforced earlier
  // in the lowering process and is unlikely to ever change. If this is ever
  // non-zero, it will likely cause a lot of problems everywhere.
  //
  Value *ctt = toConstant(tt, ctx);
  Value *tid = builder.CreateIntrinsic(getThreadIdFn(), {ctt}, /*FMFSource=*/{},
                                       n("tid"));
  Value *bid = builder.CreateIntrinsic(getBlockIdFn(), {ctt}, /*FMFSource=*/{},
                                       n("bid"));
  Value *bsz = builder.CreateIntrinsic(getBlockSizeFn(), {ctt},
                                       /*FMFSource=*/{}, n("bsz"));
  Value *bdxbi = builder.CreateMul(bsz, bid);
  Value *bdxbipti = builder.CreateAdd(bdxbi, tid, n(".ivb"));

  // This is the computed initial value of the induction variable for the GPU
  // thread on which this being run.
  Type *ivType = iv->getType();
  Value *ivBeg =
      builder.CreateIntCast(bdxbipti, ivType, /*isSigned=*/false, n("ivb"));

  // The final value of the induction variable will just be `ivBeg + 1`. We
  // execute a single iteration of the parallel loop per GPU thread. This may
  // not necessarily correspond to one iteration of the parallel loop in the
  // source code since an earlier pass may have blocked the loop. In this case,
  // multiple iterations of the original loop being executed on each GPU thread.
  Value *one = ConstantInt::get(ivType, 1, /*isSigned=*/false);
  Value *ivEnd = builder.CreateAdd(ivBeg, one, n("ive"));

  ivRanges.push_back({iv, ivBeg, ivEnd});
}

// Consider the tapir loop nest shown below:
//
//     parallel_for (i : {0, ni})
//       parallel_for (j : {0, nj})
//         parallel_for (k : {0, nk})
//           f(i, j, k);
//
// The loop outliner will have pulled the loop as is into the kernel function.
// For the loop nest of depth 3, this function will be roughly as follows:
//
//     void kernel(i64 zz, i64 tcz, i64 zy, i64 tcy, i64 zx, i64 tcx, ...) {
//       parallel_for (i : {0, ni})
//         parallel_for (j : {0, nj})
//           parallel_for (k : {0, nk})
//             f(i, j, k);
//     }
//
// With the current lowering, each GPU thread is responsible for computing
// exactly one iteration of the loop nest shown above. We therefore have to
// determine the ranges of the induction variables of loop in the nest for the
// current thread.
//
// The initial values of the induction variables are computed using the classic
// thread index calculation for GPU's:
//
//    tid.d = blockIdx.d * blockDim.d + threadIdx.d
//
// where d is one of x, y, or z. This computation is inserted into the kernel
// above:
//
//     void kernel(i64 zz, i64 tcz, i64 zy, i64 tcy, i64 zx, i64 tcx, ...) {
//       t_x = blockIdx.x * blockDim.x + threadIdx.x;
//       t_y = blockIdx.y * blockDim.y + threadIdx.y;
//       t_z = blockIdx.z * blockDim.z + threadIdx.z;
//       parallel_for (i : {t_z, ni})
//         parallel_for (j : {t_y, nj})
//           parallel_for (k : {t_x, nk})
//             f(i, j, k);
//     }
//
// Note that we have updated the start values of the induction variables, but
// not the end. Currently each thread computes exactly one iteration of the
// original loop nest. Therefore, the trip counts of each loop in the nest will
// be 1. Essentially, the kernel function must be transformed so it is as shown
// below:
//
//     void kernel(i64 zz, i64 tcz, i64 zy, i64 tcy, i64 zx, i64 tcx, ...) {
//       t_x = blockIdx.x * blockDim.x + threadIdx.x;
//       t_y = blockIdx.y * blockDim.y + threadIdx.y;
//       t_z = blockIdx.z * blockDim.z + threadIdx.z;
//       parallel_for (i : {t_z, t_z + 1})
//         parallel_for (j : {t_y, t_y + 1})
//           parallel_for (k : {t_x, t_x + 1})
//             f(i, j, k);
//     }
//
// Since we know that the trip count of the loop is one, we could remove the
// loops and replace all uses of i, j, and k with t_z, t_y, and t_x
// respectively. However, we do not do so here. We prefer to adjust the
// incoming values of the canonical IV's of each loop, and the compare
// instruction in the loop latch and allow later runs of instcombine,
// simplifycfg, and other optimization passes to remove the loops.
//
// This function carries out the transformation described above.
void GPUTTLoopBase::processOutlinedIVs(Function &f, TapirLoopInfo &tl,
                                       const ValueToValueMapTy &vmap) {
  Loop *root = loops.front();
  BasicBlock *bbEntry = cast<BasicBlock>(vmap.lookup(root->getLoopPreheader()));
  IRBuilder<> builder(bbEntry->getTerminator());

  // Collect the trip counts for all loops in the next. These are passed in as
  // arguments to the kernel function. The argument lists for nests with
  // various depths are summarized below:
  //
  //  .----------------------------------------------------------------------.
  //  | Depth |                      Arguments                               |
  //  |----------------------------------------------------------------------|
  //  |   1   | i64 z.x, i64 tc.x, ...                                       |
  //  |   2   | i64 z.y, i64 tc.y, i64 z.x, i64 tc.x, ...                    |
  //  |   3   | i64 z.z, i64 tc.z, i64 z.y, i64 tc.y, i64 z.x, i64 tc.x, ... |
  //  '----------------------------------------------------------------------'
  //
  // Here, z.x, z.y, and z.z are all expected to be 0. The argument names
  // suffixed with .x are intended for the innermost loop, .y for the parent
  // of the innermost loop, and .z for the grandparent of the innermost loop.
  //
  SmallVector<Argument *> tcs;
  for (unsigned i = 0; i < getDepth(); ++i)
    tcs.push_back(f.getArg(2 * i + 1));

  // Compute the initial value of the induction variables. This emits the index
  // calculation described in the function-level comment above. For the loop
  // at level i in the original nest, it saves the index in ivRanges[i].
  SmallVector<IVRange, 4> ivRanges;
  for (unsigned i = 0; i < getDepth(); ++i) {
    Loop *loop = loops[i];
    PHINode *iv =
        cast<PHINode>(vmap.lookup(loop->getCanonicalInductionVariable()));
    Dirxn dirxn = dirxns[getDepth() - i - 1];

    emitIndexCalculation(builder, iv, dirxn, ivRanges);
  }

  // The number of blocks launched by Kitsune's runtime is not guaranteed to be
  // an integer multiple of the linearized iteration space of the loop nest. In
  // other words, there may be some threads that do not have any work to do.
  // This will manifest as their starting index being greater than or equal to
  // the original trip count.
  //
  // Compare the initial values of the induction variables that were computed
  // earlier with the corresponding original trip count.
  SmallVector<Value *, 4> cmps;
  for (unsigned i = 0; i < getDepth(); ++i) {
    const IVRange &ivRange = ivRanges[i];
    Value *ivBeg = ivRange.beg;
    Value *tc = tcs[i];
    Value *cmp = builder.CreateICmpULT(ivBeg, tc);

    cmps.push_back(cmp);
  }

  // If all the induction variables are in range, enter the loop, otherwise,
  // bypass it altogether.
  Value *allInRange = builder.CreateAnd(cmps);
  BasicBlock *bbHeader = cast<BasicBlock>(vmap.lookup(root->getHeader()));
  BasicBlock *bbExit = cast<BasicBlock>(vmap.lookup(tl.getExitBlock()));
  ReplaceInstWithInst(bbEntry->getTerminator(),
                      CondBrInst::Create(allInRange, bbHeader, bbExit));

  // First, adjust the incoming values of the induction variables in the nest.
  for (unsigned i = 0; i < getDepth(); ++i) {
    const IVRange &ivRange = ivRanges[i];
    PHINode *iv = ivRange.iv;
    Value *ivBeg = ivRange.beg;
    Loop *loop = loops[i];
    BasicBlock *ph = cast<BasicBlock>(vmap.lookup(loop->getLoopPreheader()));

    iv->setIncomingValueForBlock(ph, ivBeg);
  }

  // Then change the loop compare instruction.
  for (unsigned i = 0; i < getDepth(); ++i) {
    Loop *loop = loops[i];
    PHINode *iv = ivRanges[i].iv;
    Value *ivEnd = ivRanges[i].end;

    updateTripCount(loop, iv, ivEnd, vmap);
  }
}

void GPUTTLoopBase::addBallotCall(Function &f) {
  // At this point, the structure of the kernel function, for a 3D kernel, is
  // expected to be as follows (1D and 2D kernels will have fewer index
  // computations, trip counts, etc.):
  //
  //     void kernel(...) {
  //       int tid_x = ...;
  //       int tid_y = ...;
  //       int tid_z = ...;
  //       if (tid_x < tc_x && tid_y < tc_y && tid_z < tc_z) {
  //         // original loop nest with adjusted trip counts here
  //       }
  //     }
  //
  // The ballot call will be inserted before before the conditional statement to
  // ensure that all threads in the warp participate in it.
  //
  // NOTE: This is not a particularly clean way of doing things. The result of
  // the ballot will only be used by warp-level intrinsics, and these will only
  // be present if the loop is a reduction. If we did not insert this call here,
  // a number of other passes would have to check for an insert a call to this
  // intrinsic if they were ever to use a warp-level intrinsic. With this
  // approach, they can instead have sanity checks that expect to find a call
  // to this intrinsic in the function entry block.
  assert(isa<CondBrInst>(f.getEntryBlock().getTerminator()) &&
         "Terminator of entry block is a conditional branch");
  assert(getCalls(f.getEntryBlock(), Intrinsic::kit_gpu_warp_ballot).empty() &&
         "No existing call to kit.gpu.warp.ballot in kernel function");

  LLVMContext &ctx = f.getContext();
  BasicBlock &entry = f.getEntryBlock();
  CondBrInst *br = cast<CondBrInst>(entry.getTerminator());
  Value *predicate = br->getCondition();
  Value *mask = toConstant(-1L, ctx);
  Value *ctt = toConstant(tt, ctx);
  (void)createCall(br->getIterator(), Intrinsic::kit_gpu_warp_ballot,
                   {ctt, mask, predicate});
}

// kit-loop-spawning only operates on the root of a tapir loop nest. The
// outliner will have serialized the outermost loop, but any inner loops will
// contain detach, reattach and sync instructions. This means that the original
// tapir loop nest on the left will now look something like the nest on the
// right:
//
//    forall (...)           for (...)
//      forall (...)           forall (...)
//        forall (...)           forall (...)
//
// The serialization utilities and passes may not work because the root of
// the original nest may no longer "look" like a tapir loop while the inner
// loops do. We could just treat the loop at level 2 as the root of a nest, but
// that is still a workaround for the fact that the code at this point is in
// in some intermediate partially serialized state.
//
// Instead, it's just easier to implement a custom serialization here that is
// more complicated but guaranteed to work. This also removes all syncregions.
static void serializeTapirLoops(Function &f) {
  for (BasicBlock &bb : f) {
    Instruction *term = bb.getTerminator();
    if (auto *detach = dyn_cast<DetachInst>(term))
      ReplaceInstWithInst(detach, UncondBrInst::Create(detach->getDetached()));
    else if (auto *reattach = dyn_cast<ReattachInst>(term))
      ReplaceInstWithInst(reattach,
                          UncondBrInst::Create(reattach->getDetachContinue()));
    else if (auto *sync = dyn_cast<SyncInst>(term))
      ReplaceInstWithInst(sync, UncondBrInst::Create(sync->getSuccessor(0)));
  }

  eraseInstsIf(f, [](const Instruction &inst) -> bool {
    return isIntrinsicCall(inst, Intrinsic::syncregion_start);
  });
}

void GPUTTLoopBase::postProcessOutline(TapirLoopInfo &tl, TaskOutlineInfo &toi,
                                       ValueToValueMapTy &vmap) {
  Function *kernelF = toi.Outline;
  kernelF->setName(kernelName);
  addKernelAttr(*kernelF, getDepth());

  setKernelFuncAttrs(*kernelF);
  setKernelFuncCallingConv(*kernelF);
  setKernelFuncLinkage(*kernelF);
  setKernelFuncVisibility(*kernelF);
  setModuleAttrsForKernelFunc(*kernelF);

  serializeTapirLoops(*kernelF);

  processOutlinedIVs(*kernelF, tl, vmap);
  addBallotCall(*kernelF);
}

void GPUTTLoopBase::processOutlinedLoopCall(TapirLoopInfo &tl,
                                            TaskOutlineInfo &toi,
                                            DominatorTree &dt) {
  LLVMContext &ctx = hostM.getContext();
  Type *i32 = Type::getInt32Ty(ctx);
  Type *i64 = Type::getInt64Ty(ctx);

  CallBase *call = cast<CallBase>(toi.ReplCall);
  Constant *ctt = toConstant(tt, ctx);

  // The embedded device code global variable will have been created already. It
  // will not have been initialized, but we only need the address here.
  GlobalVariable *embDC = getEmbDCGlobal(tt, hostM);
  assert(embDC && "Found global variable for embedded device code");

  // The name of the kernel function must be passed as a string to the runtime.
  Value *kName = createConstString(kernelName, hostM);

  // At this point we need a threads-per-block value for the launch call. If the
  // tapir loop has an explicit value attached to it, use that, otherwise, set
  // it to zero. This tells the runtime to compute a value to use.
  Loop *loop = tl.getLoop();
  Value *tpb = ConstantInt::get(i32, getThreadsPerBlockAttr(*loop).value_or(0));

  // The trip counts will be the second, fourth and sixth arguments to the
  // outlined functions (depending on the depth of the tapir loop).
  Constant *zero = ConstantInt::get(i64, 0);
  Value *argX = zero;
  Value *argY = zero;
  Value *argZ = zero;
  switch (getDepth()) {
  case 1: //
    argX = call->getArgOperand(1);
    break;
  case 2:
    argY = call->getArgOperand(1);
    argX = call->getArgOperand(3);
    break;
  case 3:
    argZ = call->getArgOperand(1);
    argY = call->getArgOperand(3);
    argX = call->getArgOperand(5);
    break;
  default: llvm_unreachable("Unexpected depth of tapir loop nest");
  }

  // Create a kernel properties global variable. This will be initialized in a
  // later pass. But for now, we only need it to exist.
  GlobalVariable *kProps = createKernelPropertiesGlobal(kernelName, tt, hostM);

  BasicBlock *bbNew = call->getParent()->splitBasicBlock(call);
  IRBuilder<> builder(&bbNew->front());

  // We need to explicitly sync non-const globals that are used in the kernel
  // before the kernel is launched.
  copyNonConstGlobalsHToD(builder);

  // The trip counts may be an argument or zero.
  Value *tcX = builder.CreateIntCast(argX, i64, /*isSigned=*/false);
  Value *tcY = builder.CreateIntCast(argY, i64, /*isSigned=*/false);
  Value *tcZ = builder.CreateIntCast(argZ, i64, /*isSigned=*/false);

  // Get or create a stream.
  Value *stream = builder.CreateIntrinsic(Intrinsic::kit_gpu_stream_new, {ctt});

  SmallVector<Value *, 16> args = {
      ctt, embDC, kName, tcZ, tcY, tcX, tpb, kProps, stream,
  };
  for (Value *inp : call->args())
    args.push_back(inp);

  // TODO: We should probably have the launch and sync kitsune intrinsics take
  // a sync region as an argument This may make it easier to do post-outlining
  // analyses to eliminate/delay device synchronization calls instead of
  // always synchronizing immediately after the kernel launch.
  (void)builder.CreateIntrinsic(Intrinsic::kit_async_gpu_kernel_launch, args);

  // We explicitly add a sync here because the kit-loop-spawning pass that
  // drives this tapir target does not call the lowerSync callback. If it did,
  // this could, correctly, be moved there.
  (void)builder.CreateIntrinsic(Intrinsic::kit_gpu_stream_sync, {ctt, stream});

  // After the kernel is done, copy the non-const globals back to the host. This
  // is done here to keep this part of the code generation simple. A subsequent
  // pass will attempt to move this call to the point where the global is
  // actually used on the host (or perhaps even delete it if the host never uses
  // the global again).
  copyNonConstGlobalsDToH(builder);

  call->eraseFromParent();
}
