//===- LowerIntrinsics.cpp - Lower Kitsune's intrinsics in the middle-end -===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Private implementation to lower Kitsune's reduce intrinsics. This only
// handles a subset of the intrinsics that need to be lowered in the compiler
// middle-end. Most intrinsics are lowered during codegen.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Transforms/LowerIntrinsics.h"
#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/IntrinsicUtils.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

#include <map>

#define DEBUG_TYPE "kit-lower-intrinsics"

using namespace llvm;

using LibFuncMap = std::map<TTID, KitFunc>;
using KitIntrLibFuncMap = std::map<Intrinsic::ID, LibFuncMap>;
#define GET_INTR_LIBFUNC_MAP
#include "kitsune/Core/IntrLibFuncMap.inc"
static const KitIntrLibFuncMap intrLibFuncMap = INTR_LIBFUNC_MAP;

static bool allowParamCast(const CallInst &call) {
  switch (call.getIntrinsicID()) {
#define GET_INTR_LOWERING_SPEC
#define INTR(NAME, LOWER_MODE, ALLOW_PARAM_CAST, ALLOW_RETURN_CAST)            \
  case Intrinsic::NAME: return ALLOW_PARAM_CAST;
#include "kitsune/Core/IntrLibFuncMap.inc"
  }
  llvm_unreachable("allowParamCast: Intrinsic ID not handled");
}

static bool allowReturnCast(const CallInst &call) {
  switch (call.getIntrinsicID()) {
#define GET_INTR_LOWERING_SPEC
#define INTR(NAME, LOWER_MODE, ALLOW_PARAM_CAST, ALLOW_RETURN_CAST)            \
  case Intrinsic::NAME: return ALLOW_RETURN_CAST;
#include "kitsune/Core/IntrLibFuncMap.inc"
  }
  llvm_unreachable("allowReturnCast: Intrinsic ID not handled");
}

// If the type of \p v does not match \p dstTy, insert a cast using the given
// builder and return the casted value. Otherwise, simply return v.
static Value *maybeCast(Value *v, Type *dstTy, IRBuilder<> &builder) {
  Type *srcTy = v->getType();
  if (srcTy == dstTy)
    return v;
  else if (srcTy->isPointerTy() && dstTy->isPointerTy())
    return builder.CreatePointerBitCastOrAddrSpaceCast(v, dstTy);
  else if (srcTy->isIntegerTy(1) && dstTy->isIntegerTy())
    return builder.CreateIntCast(v, dstTy, /*isSigned=*/false);
  else if (srcTy->isIntegerTy() && dstTy->isIntegerTy())
    return builder.CreateIntCast(v, dstTy, /*isSigned=*/true);
  else if (srcTy->isFloatingPointTy() && dstTy->isFloatingPointTy())
    return builder.CreateFPCast(v, dstTy);
  else if (srcTy->isPointerTy() && dstTy->isIntegerTy())
    return builder.CreatePtrToInt(v, dstTy);
  else if (srcTy->isIntegerTy() && srcTy->isPointerTy())
    return builder.CreateIntToPtr(v, dstTy);
  llvm_unreachable("maybeCast: Cast kind not yet implemented");
}

// Get the arguments that must be passed to the runtime function \p rtFunc in a
// default lowering. Since the first argument of the intrinsic will be the TTID,
// that will be skipped. All the other arguments will be returned in order. If
// the type of some argument does not match that of the corresponding parameter
// of \p rtFunc, and casting is permitted, a cast will be inserted using the
// given builder and the casted value will be added to the returned list.
static SmallVector<Value *, 4> getDefaultLoweringArgs(CallInst &call,
                                                      FunctionCallee rtFunc) {
  IRBuilder<> builder(&call);
  SmallVector<Value *, 4> args;
  FunctionType *funcTy = rtFunc.getFunctionType();
  for (unsigned i = 1; i < call.arg_size(); ++i) {
    Value *arg = call.getArgOperand(i);
    if (allowParamCast(call))
      arg = maybeCast(arg, funcTy->getParamType(i - 1), builder);
    args.push_back(arg);
  }
  return args;
}

// Return a new attribute list which is exactly the same as the given
// attribute list \ref attrs except that the attributes at index \ref src of
// \ref call's attribute list are added to index \ref dst of \ref attrs. The
// newly created attribute list is returned.
static AttributeList addAttrsFrom(AttributeList attrs, unsigned dst,
                                  const CallInst &call, unsigned src) {
  LLVMContext &ctx = call.getContext();
  AttributeList callAttrs = call.getAttributes();
  for (const Attribute &attr : callAttrs.getAttributes(src))
    attrs = attrs.addAttributeAtIndex(ctx, dst, attr);
  return attrs;
}

// Return a new attribute list which is exactly the same as the given attribute
// list \ref attrs except that the attributes at index \ref src of \ref call's
// attribute list are added to index \ref src of \ref attrs. The newly created
// attribute list is returned.
static AttributeList addAttrsFrom(AttributeList attrs, const CallInst &call,
                                  unsigned src) {
  return addAttrsFrom(attrs, src, call, src);
}

// Create a new attribute list that will eventually be applied to the
// replacement of \p call. \p call is expected to be a direct call to a
// Kitsune-specific intrinsic. Since the first argument to such intrinsics will
// always be a TTID, that is skipped. The remaining non-variadic arguments are
// assumed to be passed as-is to the new call, so their attributes are copied.
static AttributeList createNewAttrList(const CallInst &call) {
  AttributeList attrs;
  attrs = addAttrsFrom(attrs, call, AttributeList::FunctionIndex);
  attrs = addAttrsFrom(attrs, call, AttributeList::ReturnIndex);
  for (size_t i = 1; i < getNumNonVariadicArgs(call); ++i) {
    unsigned src = AttributeList::FirstArgIndex + i;
    unsigned dst = AttributeList::FirstArgIndex + i - 1;
    attrs = addAttrsFrom(attrs, dst, call, src);
  }
  return attrs;
}

// Create a new call to the given function to replace an existing call. The
// debug info, metadata, and calling convention will be copied over from the
// original call. However, the attributes and tail call kind will not be copied.
// The new call is returned, but the original call will remain unchanged.
//
// The attributes are not copied because there are some intrinsics where the
// attributes cannot be copied over directly. To avoid having conditional
// statements in this function, we require the attributes to be copied over by
// callers.
//
// Because the result of the lowered intrinsic may be cast to a different type
// (typically this will be an address space cast), tail calls cannot be
// guaranteed.
Value *LowerIntrinsics::createNewCallFor(CallInst &call, FunctionCallee f,
                                         ArrayRef<Value *> args) {
  IRBuilder<> builder(&call);

  CallInst *newCall = builder.CreateCall(f, args);
  newCall->cloneDebugInfoFrom(&call);
  newCall->copyMetadata(call);
  newCall->setCallingConv(call.getCallingConv());
  newCall->takeName(&call);
  newCall->setAttributes(createNewAttrList(call));

  CallInst::TailCallKind tck = call.getTailCallKind();
  if (tck == CallInst::TCK_MustTail)
    newCall->setTailCallKind(CallInst::TCK_Tail);
  else
    newCall->setTailCallKind(tck);

  Value *newInst = newCall;
  if (allowReturnCast(call))
    newInst = maybeCast(newCall, call.getType(), builder);

  call.replaceAllUsesWith(newInst);
  call.eraseFromParent();

  return newInst;
}

// Default lowering of a call to the runtime function \p rtFunc.
bool LowerIntrinsics::lowerCall(CallInst &call, FunctionCallee rtFunc) {
  SmallVector<Value *, 4> args = getDefaultLoweringArgs(call, rtFunc);
  (void)createNewCallFor(call, rtFunc, args);

  return true;
}

FunctionCallee LowerIntrinsics::getRuntimeFunc(Module &m, KitFunc rtFunc) {
  return getOrInsertLibFunc(m, rtFunc);
}

// Get the kitsune runtime function that will replace the intrinsic called in
// the given call instruction.
FunctionCallee LowerIntrinsics::getRuntimeFunc(CallInst &call) {
  Intrinsic::ID id = call.getIntrinsicID();
  const LibFuncMap &libFuncMap = intrLibFuncMap.at(id);

  TTID tt = *getTTIDFromKitIntrCall(call);
  assert(libFuncMap.find(tt) != libFuncMap.end() &&
         "Library function exists for tapir target");

  Module &m = *call.getModule();
  return getRuntimeFunc(m, libFuncMap.at(tt));
}

bool LowerIntrinsics::lowerCustom(CallInst &call) {
  switch (call.getIntrinsicID()) {
  case Intrinsic::kit_alloca: return lowerAlloca(call);
  case Intrinsic::kit_cpu_num_threads: return lowerCPUNumThreads(call);
  case Intrinsic::kit_gpu_memset: return lowerGPUMemset(call);
  case Intrinsic::kit_gpu_thread_id_x:
  case Intrinsic::kit_gpu_thread_id_y:
  case Intrinsic::kit_gpu_thread_id_z:
  case Intrinsic::kit_gpu_block_id_x:
  case Intrinsic::kit_gpu_block_id_y:
  case Intrinsic::kit_gpu_block_id_z:
  case Intrinsic::kit_gpu_block_size_x:
  case Intrinsic::kit_gpu_block_size_y:
  case Intrinsic::kit_gpu_block_size_z:
  case Intrinsic::kit_gpu_grid_size_x:
  case Intrinsic::kit_gpu_grid_size_y:
  case Intrinsic::kit_gpu_grid_size_z: return lowerGPUIndexIntrinsic(call);
  case Intrinsic::kit_mobile_init: return lowerMobileInit(call);
  case Intrinsic::kit_reduce: return lowerReduceIntrinsic(call);
  case Intrinsic::kit_gpu_warp_id:
  case Intrinsic::kit_gpu_warp_lane:
  case Intrinsic::kit_gpu_warp_size:
  case Intrinsic::kit_gpu_warp_active:
  case Intrinsic::kit_gpu_warp_ballot:
  case Intrinsic::kit_gpu_warp_shfl_down:
  case Intrinsic::kit_gpu_warp_sync: return lowerGPUWarpIntrinsic(call);
  case Intrinsic::kit_async_gpu_kernel_launch:
  case Intrinsic::kit_async_cpu_threads_launch:
  case Intrinsic::kit_cpu_threads_launch: return lowerLaunchIntrinsic(call);
  default: break;
  }
  llvm_unreachable(
      "lowerIntrinsic: Intrinsic requiring custom lowering not handled");
}

bool LowerIntrinsics::lowerToRuntimeFunc(CallInst &call) {
  FunctionCallee rtFunc = getRuntimeFunc(call);
  return lowerCall(call, rtFunc);
}

bool LowerIntrinsics::lowerDelete(CallInst &call) {
  call.eraseFromParent();
  return true;
}

bool LowerIntrinsics::shouldLower(const CallInst &call) {
  if (!isKitIntrinsic(call.getIntrinsicID()))
    return false;

  TTID tt = *getTTIDFromKitIntrCall(call);
  if (tt == TTID::Nolo)
    return false;

  KitIntrKind kind = getKitIntrKind(call);
  return kindsToLower.contains(kind);
}

bool LowerIntrinsics::lowerIntrinsic(CallInst &call) {
  switch (getKitIntrLowerMode(call.getIntrinsicID())) {
  case KitIntrLowerMode::Custom: return lowerCustom(call);
  case KitIntrLowerMode::Delete: return lowerDelete(call);
  case KitIntrLowerMode::Runtime: return lowerToRuntimeFunc(call);
  case KitIntrLowerMode::Unspecified: break;
  }
  llvm_unreachable("lowerIntrinsic: Intrinsic with unspecified lowering");
}

bool LowerIntrinsics::runOnce(Function &f) {
  SmallVector<CallInst *, 0> calls;
  for (BasicBlock &bb : f)
    for (Instruction &inst : bb)
      if (auto *call = dyn_cast<CallInst>(&inst))
        if (shouldLower(*call))
          calls.push_back(call);

  bool changed = false;
  for (CallInst *call : calls)
    changed |= lowerIntrinsic(*call);
  return changed;
}

bool LowerIntrinsics::runOn(Function &f) {
  // The lowering of an intrinsic may introduce calls to other intrinsics that
  // may in turn have to be lowered. Iterate until no new intrinsics that
  // require lowering are generated.
  bool changed = false;
  while (runOnce(f))
    changed |= true;
  return changed;
}

bool LowerIntrinsics::runOn(Module &m) {
  bool changed = false;
  for (Function &f : m)
    if (f.size())
      changed |= runOn(f);
  return changed;
}

//==------------------------------------------------------------------------==//

Expected<KitIntrKinds> llvm::parseLowerIntrinsicsPassParams(StringRef params) {
  if (params.empty())
    return LowerIntrinsicsPass::defaultKinds;
  else if (params == "all")
    return KitIntrKinds::all();
  else if (params == "early")
    return LowerIntrinsicsPass::earlyKinds;
  else if (params == "other")
    return KitIntrKind::Other;

  return make_error<StringError>(
      formatv("invalid kit-lower-intrinsics pass parameter '{}'", params).str(),
      inconvertibleErrorCode());
}

LowerIntrinsicsPass::LowerIntrinsicsPass(const TTOptions &tto)
    : LowerIntrinsicsPass(tto, defaultKinds) {}

LowerIntrinsicsPass::LowerIntrinsicsPass(const TTOptions &tto,
                                         KitIntrKinds kindsToLower)
    : tto(tto), kindsToLower(kindsToLower) {}

PreservedAnalyses LowerIntrinsicsPass::run(Function &f,
                                           FunctionAnalysisManager &am) {
  if (LowerIntrinsics(tto, kindsToLower).runOn(f))
    return PreservedAnalyses::none();
  return PreservedAnalyses::all();
}
