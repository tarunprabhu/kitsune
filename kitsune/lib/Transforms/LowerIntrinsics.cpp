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

#include "LowerIntrinsics.h"
#include "kitsune/Core/AddrSpace.h"
#include "kitsune/Core/BasicBlockUtils.h"
#include "kitsune/Core/IntrinsicUtils.h"
#include "kitsune/Core/TTUtils.h"
#include "kitsune/Core/TypeUtils.h"
#include "kitsune/Core/ValueUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"

using namespace llvm;

// Lower calls to @llvm.kit.alloca. This will insert an alloca into the block
// containing the call to the intrinsic.
static bool lowerAllocaIntrinsic(CallInst *call) {
  // Get the type of the alloca to create. In general, this tries to generate
  // somewhat readable IR by looking at the type of the initializer. If the
  // initializer is a scalar, it returns that type, otherwise, it returns a
  // byte array with the given size.
  auto getAllocaType = [](Value *size, Value *init) -> Type * {
    LLVMContext &ctx = size->getContext();
    switch (init->getType()->getTypeID()) {
    case Type::IntegerTyID:
    case Type::ByteTyID:
    case Type::FloatTyID:
    case Type::DoubleTyID: //
      return init->getType();
    case Type::PointerTyID:
      return getByteArrayType(ctx, *fromValue<unsigned>(*size));
    default: break;
    }
    llvm_unreachable("lowerAllocaIntrinsic: Unexpected initializer type");
  };

  assert(call->getIntrinsicID() == Intrinsic::kit_alloca &&
         "Calls the kit.alloca intrinsic");

  LLVMContext &ctx = call->getContext();
  Value *size = call->getArgOperand(1);
  Value *init = call->getArgOperand(2);
  BasicBlock &bb = *getBasicBlock(*call);

  Type *allocaType = getAllocaType(size, init);

  IRBuilder<> builder(ctx);

  // Add a call at the first available insertion point in the block containing
  // the call. We force the alloca to be created in the default address space,
  // otherwise, the builder will create the alloca in the correct address space
  // for the module. This may make it impossible to do a replaceAllUsesWith
  // since the type of the alloca will no longer match that of the uses it is
  // trying to replace. We have an embedded bitcode pass that runs late in the
  // pipeline that fixes the address spaces for all entities in the module
  // anyway, so we might as well let it do the hard work.
  builder.SetInsertPoint(getFirstNonPHIOrAlloca(bb));
  AllocaInst *alloca = builder.CreateAlloca(allocaType, KitAS::Default);

  // The initialization is added just before the original call. This is because
  // the initializer argument may not be a compile-time constant, and could
  // instead by the result of an instruction that dominates the call.
  builder.SetInsertPoint(call);
  if (isa<PointerType>(init->getType()))
    builder.CreateMemCpy(alloca, MaybeAlign(), init, MaybeAlign(), size);
  else
    builder.CreateStore(init, alloca);

  alloca->takeName(call);
  call->replaceAllUsesWith(alloca);
  call->eraseFromParent();

  return true;
}

// This only lowers calls to @llvm.kit.cpu.num.threads with the serial tapir
// target. Calls to this intrinsic with other tapir targets will be lowered
// in a codegen pass.
static bool lowerNumThreadsIntrinsicSerial(CallInst *call) {
  assert(call->getIntrinsicID() == Intrinsic::kit_cpu_num_threads &&
         "Calls the CPU num threads intrinsic");
  assert(getTTIDFromKitIntrCall(*call) == TTID::Serial &&
         "Call to CPU num threads intrinsic with the serial tapir target");

  Type *ty = call->getType();
  Constant *one = ConstantInt::get(ty, 1, /*isSigned=*/false);

  call->replaceAllUsesWith(one);
  call->eraseFromParent();

  return true;
}

static detail::IntrinsicKind getIntrinsicKind(const CallInst &call) {
  std::optional<TTID> tt = getTTIDFromKitIntrCall(call);
  bool gpu = isGPUTT(*tt);
  switch (call.getIntrinsicID()) {
  case Intrinsic::kit_cpu_num_threads:
    if (tt == TTID::Serial)
      return detail::IntrinsicKind::SerialNumThreads;
    break;
  case Intrinsic::kit_alloca:
    return gpu ? detail::IntrinsicKind::GPUAlloca
               : detail::IntrinsicKind::CPUAlloca;
  case Intrinsic::kit_reduce:
    return gpu ? detail::IntrinsicKind::GPUReduce
               : detail::IntrinsicKind::CPUReduce;
  case Intrinsic::kit_gpu_warp_id:
  case Intrinsic::kit_gpu_warp_lane:
  case Intrinsic::kit_gpu_warp_size:
  case Intrinsic::kit_gpu_warp_active:
  case Intrinsic::kit_gpu_warp_ballot:
  case Intrinsic::kit_gpu_warp_shfl_down:
  case Intrinsic::kit_gpu_warp_sync: //
    return detail::IntrinsicKind::GPUWarp;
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
  case Intrinsic::kit_gpu_grid_size_z: //
    return detail::IntrinsicKind::GPUIndex;
  default: break;
  }
  return detail::IntrinsicKind::Unknown;
}

bool detail::LowerIntrinsicsImpl::shouldLower(IntrinsicKind kind) const {
  return (kindsToLower & IntrinsicKinds(kind)) == IntrinsicKinds(kind);
}

bool detail::LowerIntrinsicsImpl::lowerIntrinsic(CallInst *call) {
  IntrinsicKind kind = getIntrinsicKind(*call);
  if (shouldLower(kind)) {
    switch (kind) {
    case detail::IntrinsicKind::SerialNumThreads:
      return lowerNumThreadsIntrinsicSerial(call);
    case detail::IntrinsicKind::CPUAlloca:
    case detail::IntrinsicKind::GPUAlloca: return lowerAllocaIntrinsic(call);
    case detail::IntrinsicKind::CPUReduce:
    case detail::IntrinsicKind::GPUReduce: return lowerReduceIntrinsic(call);
    case detail::IntrinsicKind::GPUIndex: return lowerGPUIndexIntrinsic(call);
    case detail::IntrinsicKind::GPUWarp: return lowerGPUWarpIntrinsic(call);
    default: break;
    }
  }
  return false;
}

bool detail::LowerIntrinsicsImpl::runOn(Function &f) {
  bool result = false;
  bool changed = false;
  do {
    // The lowering of some intrinsics introduces calls to other intrinsics that
    // are to be lowered by this pass. Iterate until no new intrinsics are
    // generated.
    SmallVector<CallInst *, 0> calls;
    for (BasicBlock &bb : f)
      for (Instruction &inst : bb)
        if (auto *call = dyn_cast<CallInst>(&inst))
          if (Intrinsic::ID intr = call->getIntrinsicID())
            if (isKitIntrinsic(intr))
              calls.push_back(call);

    changed = false;
    for (CallInst *call : calls)
      changed |= lowerIntrinsic(call);

    result |= changed;
  } while (changed);
  return result;
}

bool detail::LowerIntrinsicsImpl::runOn(Module &m) {
  bool changed = false;
  for (Function &f : m)
    if (f.size())
      changed |= runOn(f);
  return changed;
}
