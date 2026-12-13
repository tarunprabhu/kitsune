//===- LowerGPUWarpIntrinsics.cpp - Lower GPU warp intrinsics -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower Kitsune-specific GPU warp intrinsics.
//
//===----------------------------------------------------------------------===//

#include "LowerIntrinsics.h"
#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/IRBuilderUtils.h"
#include "kitsune/Core/IntrinsicUtils.h"
#include "kitsune/Core/ModuleUtils.h"
#include "kitsune/Core/TTID.h"
#include "kitsune/Core/TTOptions.h"
#include "kitsune/Core/TypeUtils.h"
#include "kitsune/Core/ValueUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"
#include "llvm/TargetParser/TargetParser.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

using namespace llvm;

namespace {

//==------------------------ LowerWarpIntrinsicBase ------------------------==//

// Base class to replace a warp intrinsic.
class LowerWarpIntrinsicBase {
protected:
  const TTOptions &tto;

private:
  Value *replaceImpl(CallInst *call);
  unsigned getHipWavefrontSize() const;
  unsigned getCudaWarpSize() const;

protected:
  template <typename... Args>
  Function *addImplFunc(Module &m, StringRef name, Type *ret, Args &&...args) {
    Function *f = getOrInsertFunction(m, name, ret, args...);
    f->setLinkage(GlobalValue::LinkOnceODRLinkage);
    f->addFnAttr(Attribute::Convergent);
    f->addFnAttr(Attribute::MustProgress);
    f->addFnAttr(Attribute::NoFree);
    f->addFnAttr(Attribute::NoRecurse);
    f->addFnAttr(Attribute::NoUnwind);
    f->addFnAttr(Attribute::WillReturn);
    f->setMemoryEffects(MemoryEffects::none());

    return f;
  }

  template <typename... T>
  std::string makeImplName(TTID tt, StringRef base, T &&...rest) {
    return join_items(".", "__kit", toString(tt), "warp", base, rest...);
  }

  // We only support codegen for a specific GPU, so we can determine the warp
  // size, either from the model, or from the tapir target options.
  unsigned getWarpSize(TTID tt) const;

protected:
  LowerWarpIntrinsicBase(const TTOptions &tto) : tto(tto) {}

protected:
  virtual Value *replaceIntrCuda(CallInst *call) = 0;
  virtual Value *replaceIntrHip(CallInst *call) = 0;

public:
  bool run(CallInst *call);
};

} // namespace

unsigned LowerWarpIntrinsicBase::getHipWavefrontSize() const {
  // Dealing with the warp size on AMDGPU is tricky. Some devices only support a
  // warp size of 32, others only support 64. But a few support both. To
  // determine which to use, we first check the hip features set in the
  // compiler.
  //
  //   - If either "+wavefrontsize32", or "+wavefrontsize64" are present in
  //     target features for the architecture, set the wavefront depending on
  //     which of the two is present. We check the features in the hip target
  //     features set in the tapir target options object. If the intrinsic is
  //     called in a function generated during lowering of a different
  //     intrinsic, the target features may not be set on the function.
  //
  //   - Otherwise, check the device architecture set in the hip tapir target
  //     options and use the default wavefront size for that architecture.
  //
  // At this point, if we have been unable to determine a wavefrontsize for
  // whatever reason, raise an error. We do not revert to a default because
  // there is no guarantee that the chosen default will work across devices.
  StringRef arch = tto.getHipArch();
  StringRef features = tto.getHipTargetFeatures();
  bool hasFeature32 = features.contains("+wavefrontsize32");
  bool hasFeature64 = features.contains("+wavefrontsize64");
  if (hasFeature32 && !hasFeature64) {
    return 32;
  } else if (hasFeature64 && !hasFeature32) {
    return 64;
  } else if (AMDGPU::GPUKind kind = AMDGPU::parseArchAMDGCN(arch)) {
    const unsigned archAttrs = AMDGPU::getArchAttrAMDGCN(kind);
    const bool hasWave32 = (archAttrs & AMDGPU::FEATURE_WAVE32);
    return hasWave32 ? 32 : 64;
  }
  llvm_unreachable("Could not determine wavefront size");
}

unsigned LowerWarpIntrinsicBase::getCudaWarpSize() const {
  // The warp size on all NVIDIA GPU's is always 32.
  return 32;
}

unsigned LowerWarpIntrinsicBase::getWarpSize(TTID tt) const {
  switch (tt) {
  case TTID::Cuda: return getCudaWarpSize();
  case TTID::Hip: return getHipWavefrontSize();
  default: break;
  }
  llvm_unreachable("getWarpSize: TTID not handled");
}

Value *LowerWarpIntrinsicBase::replaceImpl(CallInst *call) {
  switch (*getTTIDFromKitIntrCall(*call)) {
  case TTID::Cuda: return replaceIntrCuda(call);
  case TTID::Hip: return replaceIntrHip(call);
  default: break;
  }
  llvm_unreachable("replaceImpl: TTID not handled!");
}

bool LowerWarpIntrinsicBase::run(CallInst *call) {
  BasicBlock::iterator pos = call->getIterator();
  if (Value *repl = replaceImpl(call))
    ReplaceInstWithValue(pos, repl);
  else
    call->eraseFromParent();
  return true;
}

//==---------------------------- LowerWarpSize -----------------------------==//

namespace {

class LowerWarpSize : public LowerWarpIntrinsicBase {
private:
  Value *replaceIntr(const CallInst &call);

protected:
  virtual Value *replaceIntrCuda(CallInst *call) override;
  virtual Value *replaceIntrHip(CallInst *call) override;

public:
  LowerWarpSize(const TTOptions &tto) : LowerWarpIntrinsicBase(tto) {}
};

} // namespace

Value *LowerWarpSize::replaceIntr(const CallInst &call) {
  LLVMContext &ctx = call.getContext();
  TTID tt = *getTTIDFromKitIntrCall(call);
  return toConstant(getWarpSize(tt), ctx);
}

Value *LowerWarpSize::replaceIntrCuda(CallInst *call) {
  return replaceIntr(*call);
}

Value *LowerWarpSize::replaceIntrHip(CallInst *call) {
  return replaceIntr(*call);
}

//==-------------------------- LowerWarpIdOrLane ---------------------------==//

namespace {

template <Instruction::BinaryOps Op,
          std::enable_if_t<Op == Instruction::UDiv || Op == Instruction::URem,
                           int> = 0>
class LowerWarpIdOrLane : public LowerWarpIntrinsicBase {
protected:
  // Calculate the offset based on the threadIdx and blockIdx in all three
  // dimensions. This is the general calculation:
  //
  //   tid = threadIdx.x
  //           + threadIdx.y * blockDim.x
  //           + threadIdx.z * blockDim.x * blockDim.y
  //
  // This will be correct even if some dimensions are not used since the
  // threadIdx and blockDim values in those dimensions will be 0. This is not
  // wasteful because the functions is guaranteed to be called with compile-time
  // constants. Between inlining and the standard function simplification passes
  // that will definitely be run after this has been generated, any unnecessary
  // calculations will be optimized away.
  Value *genOffset(IRBuilder<> &builder, Value *tt) {
    LLVMContext &ctx = builder.getContext();
    Type *i32 = Type::getInt32Ty(ctx);
    Constant *zero = ConstantInt::get(i32, 0, /*isSigned=*/false);
    Constant *one = ConstantInt::get(i32, 1, /*isSigned=*/false);
    Constant *two = ConstantInt::get(i32, 2, /*isSigned=*/false);

    // Calculate the offset in the Z-dimension. This is the calculation:
    //
    //     offz = threadIdx.z * blockDim.x * blockDim.y
    //
    Value *bszx = builder.CreateIntrinsic(Intrinsic::kit_gpu_block_size_x, {tt},
                                          /*FMFSource=*/{}, "bszx");
    Value *bszy = builder.CreateIntrinsic(Intrinsic::kit_gpu_block_size_y, {tt},
                                          /*FMFSource=*/{}, "bszy");
    Value *bszxy = builder.CreateMul(bszx, bszy, "bszxy");
    Value *tidz = builder.CreateIntrinsic(Intrinsic::kit_gpu_thread_id_z, {tt},
                                          /*FMFSource=*/{}, "tidz");
    Value *offz = builder.CreateMul(tidz, bszxy, "offz");

    // Calculate the offset in the Y-dimension. This is the calculation
    //
    //     offy = threadIdx.y * blockDim.x
    //
    Value *tidy = builder.CreateIntrinsic(Intrinsic::kit_gpu_thread_id_y, {tt},
                                          /*FMFSource=*/{}, "tidy");
    Value *offy = builder.CreateMul(tidy, bszx, "offy");

    // The offset in the X-dimension is just the thread index in that dimension.
    //
    //     offx = threadIdx.x
    //
    // This essentially sets the final offset to offx i.e.
    //
    //     off = offx
    //
    Value *off = builder.CreateIntrinsic(Intrinsic::kit_gpu_thread_id_x, {tt},
                                         /*FMFSource=*/{}, "x");

    Function *f = getFunction(builder);
    Value *dims = f->getArg(0);

    // Conditionally add the offset in the Y-dimension. This gives the optimizer
    // a chance to eliminate the computation since the dimension argument is
    // known at compile-time.
    //
    //     off += (dims > 1) ? offy : 0
    //
    Value *hasy = builder.CreateICmpUGT(dims, one, "hasy");
    Value *y = builder.CreateSelect(hasy, offy, zero, "y");
    off = builder.CreateAdd(off, y, "offxy");

    // Conditionally add the offset in the Z-dimension. This gives the optimizer
    // a chance to eliminate the computation since the dimension argument is
    // known at compile-time.
    //
    //     off += (dims > 2) ? offz : 0;
    //
    Value *hasz = builder.CreateICmpUGT(dims, two, "hasz");
    Value *z = builder.CreateSelect(hasz, offz, zero, "z");
    off = builder.CreateAdd(off, z, "offxyz");

    return off;
  }

  // The implementation function returns a 32-bit integer since the warp index
  // and lane are guaranteed to be 32 bits, and takes a 32-bit integer as the
  // sole argument. This argument is a hint about the number of dimensions in
  // the computation.
  Function *getOrInsertImplFunc(Module &m, CallInst &call) {
    auto makeImplName = [this](TTID tt) -> std::string {
      switch (Op) {
      case Instruction::UDiv: return this->makeImplName(tt, "id");
      case Instruction::URem: return this->makeImplName(tt, "lane");
      default: break;
      }
      llvm_unreachable(
          "Unexpected operator in LowerWarpIdOrLane::makeImplName");
    };

    Value *ttV = call.getArgOperand(0);
    TTID tt = *fromValue<TTID>(*ttV);

    // The name of the implementation function of these intrinsics only depends
    // on the TTID. We pass the number of dimensions as an argument to it. Since
    // that argument is guaranteed to be a compile-time constant, the optimizer
    // will get rid of any unnecessary calculations. As a result, there is no
    // need to specialize this for the various dimensions.
    std::string implName = makeImplName(tt);
    if (Function *repl = m.getFunction(implName))
      return repl;

    LLVMContext &ctx = m.getContext();
    Type *i32 = Type::getInt32Ty(ctx);
    Function *f = this->addImplFunc(m, implName, i32, i32);
    f->getArg(0)->setName("dims");

    BasicBlock *entry = BasicBlock::Create(ctx, "", f);
    IRBuilder<> builder(entry);
    Value *offset = genOffset(builder, ttV);
    Value *warpSize = toConstant(getWarpSize(tt), ctx);
    Value *res = builder.CreateBinOp(Op, offset, warpSize);
    builder.CreateRet(res);

    return f;
  }

  Value *replaceIntr(CallInst *call) {
    Function *replF = getOrInsertImplFunc(*call->getModule(), *call);
    FunctionType *replTy = replF->getFunctionType();

    Value *dims = call->getArgOperand(1);
    InsertPosition insertPt = call->getIterator();
    CallInst *newCall = CallInst::Create(replTy, replF, {dims}, "", insertPt);

    return newCall;
  }

  LowerWarpIdOrLane(const TTOptions &tto) : LowerWarpIntrinsicBase(tto) {}

protected:
  virtual Value *replaceIntrCuda(CallInst *call) override {
    return replaceIntr(call);
  }

  virtual Value *replaceIntrHip(CallInst *call) override {
    return replaceIntr(call);
  }
};

} // namespace

//==----------------------------- LowerWarpId ------------------------------==//

namespace {

class LowerWarpId : public LowerWarpIdOrLane<Instruction::UDiv> {
public:
  LowerWarpId(const TTOptions &tto) : LowerWarpIdOrLane(tto) {}
};

} // namespace

//==---------------------------- LowerWarpLane -----------------------------==//

namespace {

class LowerWarpLane : public LowerWarpIdOrLane<Instruction::URem> {
public:
  LowerWarpLane(const TTOptions &tto) : LowerWarpIdOrLane(tto) {}
};

} // namespace

//==--------------------------- LowerWarpBallot ----------------------------==//

namespace {

class LowerWarpActive : public LowerWarpIntrinsicBase {
private:
  Value *replaceIntr(CallInst *call);

protected:
  virtual Value *replaceIntrCuda(CallInst *call) override;
  virtual Value *replaceIntrHip(CallInst *call) override;

public:
  LowerWarpActive(const TTOptions &tto) : LowerWarpIntrinsicBase(tto) {}
};

} // namespace

Value *LowerWarpActive::replaceIntr(CallInst *call) {
  Value *mask = call->getArgOperand(1);
  TTID tt = *getTTIDFromKitIntrCall(*call);
  unsigned warpSize = getWarpSize(tt);

  IRBuilder<> b(call);
  Type *i32 = b.getInt32Ty();
  Type *i64 = b.getInt64Ty();
  Value *active = nullptr;
  if (warpSize == 32) {
    Value *mask32 = b.CreateIntCast(mask, i32, /*isSigned=*/false);
    active = b.CreateIntrinsic(Intrinsic::ctpop, {i32}, {mask32});
  } else if (warpSize == 64) {
    Value *active64 = b.CreateIntrinsic(Intrinsic::ctpop, {i64}, mask);
    active = b.CreateIntCast(active64, i32, /*isSigned=*/false);
  } else {
    llvm_unreachable("LowerWarpActive: Unexpected warp size");
  }
  return active;
}

Value *LowerWarpActive::replaceIntrCuda(CallInst *call) {
  return replaceIntr(call);
}

Value *LowerWarpActive::replaceIntrHip(CallInst *call) {
  return replaceIntr(call);
}

//==--------------------------- LowerWarpBallot ----------------------------==//

namespace {

class LowerWarpBallot : public LowerWarpIntrinsicBase {
protected:
  virtual Value *replaceIntrCuda(CallInst *call) override;
  virtual Value *replaceIntrHip(CallInst *call) override;

public:
  LowerWarpBallot(const TTOptions &tto) : LowerWarpIntrinsicBase(tto) {}
};

} // namespace

Value *LowerWarpBallot::replaceIntrCuda(CallInst *call) {
  Value *mask = call->getArgOperand(1);
  Value *predicate = call->getArgOperand(2);

  IRBuilder<> b(call);
  Type *i32 = b.getInt32Ty();
  Type *i64 = b.getInt64Ty();

  Value *mask32 = b.CreateIntCast(mask, i32, /*isSigned=*/false);
  Value *res32 =
      b.CreateIntrinsic(Intrinsic::nvvm_vote_ballot_sync, {mask32, predicate});
  Value *res64 = b.CreateIntCast(res32, i64, /*isSigned=*/false);

  return res64;
}

Value *LowerWarpBallot::replaceIntrHip(CallInst *call) {
  Value *predicate = call->getArgOperand(2);

  IRBuilder<> b(call);
  Type *i32 = b.getInt32Ty();
  Type *i64 = b.getInt64Ty();
  unsigned wavefrontSize = getWarpSize(TTID::Hip);

  if (wavefrontSize == 32) {
    Value *r32 =
        b.CreateIntrinsic(Intrinsic::amdgcn_ballot, {i32}, {predicate});
    return b.CreateIntCast(r32, i64, /*isSigned=*/false);
  } else if (wavefrontSize == 64) {
    return b.CreateIntrinsic(Intrinsic::amdgcn_ballot, {i64}, {predicate});
  }
  llvm_unreachable("LowerWarpBallot: unexpected wavefront size");
}

//==------------------------- LowerWarpShuffleDown -------------------------==//

namespace {

class LowerWarpShuffleDown : public LowerWarpIntrinsicBase {
protected:
  std::string getCoreImplName(TTID tt);
  Function *getOrInsertCoreImplHip(Module &m);
  Function *getOrInsertCoreImplCuda(Module &m);
  Function *getOrInsertPiecewiseImpl(Module &m, TTID tt, Function *coreImpl,
                                     Type *ty);
  Value *genPiecewise32(IRBuilder<> &builder, TTID tt, Function *coreImpl,
                        Value *mask, Value *val, Value *offset);
  Value *genPiecewise64(IRBuilder<> &builder, TTID tt, Function *coreImpl,
                        Value *mask, Value *val, Value *offset);
  Value *replaceIntr(CallInst *call, TTID tt, Function *coreImpl);

protected:
  virtual Value *replaceIntrCuda(CallInst *call) override;
  virtual Value *replaceIntrHip(CallInst *call) override;

public:
  LowerWarpShuffleDown(const TTOptions &tto) : LowerWarpIntrinsicBase(tto) {}
};

} // namespace

std::string LowerWarpShuffleDown::getCoreImplName(TTID tt) {
  return makeImplName(tt, "shfl.down.core");
}

Function *LowerWarpShuffleDown::getOrInsertCoreImplCuda(Module &m) {
  std::string fname = getCoreImplName(TTID::Cuda);
  if (Function *f = m.getFunction(fname))
    return f;

  LLVMContext &ctx = m.getContext();
  Type *i32 = Type::getInt32Ty(ctx);
  Type *i64 = Type::getInt64Ty(ctx);

  Function *f = addImplFunc(m, fname, i32, i64, i32, i32);
  f->getArg(0)->setName("mask");
  f->getArg(1)->setName("val");
  f->getArg(2)->setName("offset");

  BasicBlock *entry = BasicBlock::Create(ctx, "", f);
  IRBuilder<> builder(entry);

  // This implementation calls the @llvm.nvvm.shfl.down.sync intrinsic. The
  // default NVIDIA implementation is something like this:
  //
  //     c = ((warpSize - width) << 8) | 0x1f;
  //     __nvvm_shfl_down_sync(mask, val, offset, c)
  //
  // Here `mask` is a bitmask indicating which threads are participate in the
  // warp shuffle. `offset` is the "distance" of the neighboring thread from
  // which to retrieve the value of the register `val`. If the calling thread is
  // at lane `N`, the value of `val` will be retrieved from the thread at
  // `N + offset`. Since we only use this when lowering reductions, and we do
  // not support conditional reductions,
  //
  // We never split a warp, so `width` is always `warpSize`. As a result, `c` is
  // always 0x1f.
  //
  // The implementation of this function then simply becomes a call to the
  // intrinsic.
  Value *maskThrds = f->getArg(0);
  Value *val = f->getArg(1);
  Value *offset = f->getArg(2);
  Value *maskLanes = toConstant(0x1fU, ctx);
  Value *mask32 = builder.CreateIntCast(maskThrds, i32, /*isSigned=*/false);
  Value *result = builder.CreateIntrinsic(Intrinsic::nvvm_shfl_sync_down_i32,
                                          {mask32, val, offset, maskLanes});
  builder.CreateRet(result);

  return f;
}

Function *LowerWarpShuffleDown::getOrInsertCoreImplHip(Module &m) {
  std::string fname = getCoreImplName(TTID::Hip);
  if (Function *f = m.getFunction(fname))
    return f;

  LLVMContext &ctx = m.getContext();
  Type *i32 = Type::getInt32Ty(ctx);
  Type *i64 = Type::getInt64Ty(ctx);

  Value *neg1 = toConstant(-1, ctx);
  Value *zero = toConstant(0, ctx);
  unsigned wavefrontSize = getWarpSize(TTID::Hip);

  Function *f = addImplFunc(m, fname, i32, i64, i32, i32);
  f->getArg(0)->setName("mask");
  f->getArg(1)->setName("val");
  f->getArg(2)->setName("offset");

  BasicBlock *entry = BasicBlock::Create(ctx, "", f);
  IRBuilder<> b(entry);

  Value *v = f->getArg(1);
  Value *offset = f->getArg(2);

  // This implementation does not perform any error checking. It assumes that,
  // when the offset is added to the current lane, the resulting lane is valid.
  // The basic implementation here is:
  //
  //     ngbr = (lane_id & (width - 1)) + offset.
  //
  // Here `width` is the warp size. It is not clear why we need to mask the lane
  // id, but the implementation in AMD's implementation does so.
  //
  Value *laneId = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_lo, {neg1, zero});
  if (wavefrontSize != 32)
    laneId = b.CreateIntrinsic(Intrinsic::amdgcn_mbcnt_hi, {neg1, laneId});
  Value *mask = toConstant(wavefrontSize - 1, ctx);
  Value *lane = b.CreateAnd(laneId, mask, "lane");
  Value *ngbr = b.CreateAdd(lane, offset, "ngbr");
  Value *index = b.CreateShl(ngbr, 2, "index");
  Value *result = b.CreateIntrinsic(Intrinsic::amdgcn_ds_bpermute, {index, v});
  b.CreateRet(result);

  return f;
}

Value *LowerWarpShuffleDown::genPiecewise32(IRBuilder<> &builder, TTID tt,
                                            Function *coreImpl, Value *mask,
                                            Value *val, Value *offset) {
  Type *ty = val->getType();

  LLVMContext &ctx = builder.getContext();
  Type *i32 = Type::getInt32Ty(ctx);

  Value *v32 = builder.CreateBitCast(val, i32, "v32");
  Value *r32 = builder.CreateCall(coreImpl, {mask, v32, offset});
  Value *res = builder.CreateBitCast(r32, ty, "res");

  return res;
}

Value *LowerWarpShuffleDown::genPiecewise64(IRBuilder<> &builder, TTID tt,
                                            Function *coreImpl, Value *mask,
                                            Value *val, Value *offset) {
  LLVMContext &ctx = builder.getContext();
  Type *i64 = Type::getInt64Ty(ctx);
  Type *i32 = Type::getInt32Ty(ctx);
  Type *ty = val->getType();

  // The 64-bit value must be split into 2 32-bit pieces.
  Value *v64 = builder.CreateBitCast(val, i64, "v64");

  // Truncate so we are left with the lower 32-bits. The core implementation
  // will return a 32-bit result which is then zero-extended to get the lower
  // 32-bits of the result.
  Value *l32 = builder.CreateTrunc(v64, i32, "l32");
  Value *resL32 = builder.CreateCall(coreImpl, {mask, l32, offset}, "rl32");
  Value *resL64 = builder.CreateZExt(resL32, i64, "rl64");

  // Shift right by 32 bits and obtain the upper 32 bits of the result.
  // Zero-extend it to 64 bits and shift it left to get the final upper 32 bits.
  Value *u64 = builder.CreateLShr(v64, 32);
  Value *u32 = builder.CreateTrunc(u64, i32, "u32", /*nuw=*/true);
  Value *resU32 = builder.CreateCall(coreImpl, {mask, u32, offset}, "ru32");
  Value *resU64Tmp = builder.CreateZExt(resU32, i64);
  Value *resU64 =
      builder.CreateShl(resU64Tmp, 32, "ru64", /*nuw=*/false, /*nsw=*/true);

  // Bitwise OR the bits to get the final result, and cast it back to the
  // correct type.
  Value *res64 = builder.CreateOr(resU64, resL64, "res64", /*disjoint=*/true);
  Value *res = builder.CreateBitCast(res64, ty, "res");

  return res;
}

Function *LowerWarpShuffleDown::getOrInsertPiecewiseImpl(Module &m, TTID tt,
                                                         Function *coreImpl,
                                                         Type *ty) {
  std::string fname = makeImplName(tt, "shfl.down", getShortName(ty));
  if (Function *f = m.getFunction(fname))
    return f;

  LLVMContext &ctx = m.getContext();
  Type *i32 = Type::getInt32Ty(ctx);
  Type *i64 = Type::getInt64Ty(ctx);

  Function *f = addImplFunc(m, fname, ty, i64, ty, i32);
  Value *mask = f->getArg(0);
  Value *val = f->getArg(1);
  Value *offset = f->getArg(2);

  mask->setName("mask");
  val->setName("val");
  offset->setName("offset");
  unsigned size = ty->getPrimitiveSizeInBits();

  BasicBlock *entry = BasicBlock::Create(ctx, "", f);
  IRBuilder<> builder(entry);
  Value *result = nullptr;
  if (size == 32)
    result = genPiecewise32(builder, tt, coreImpl, mask, val, offset);
  else if (size == 64)
    result = genPiecewise64(builder, tt, coreImpl, mask, val, offset);
  else
    llvm_unreachable("getPiecewiseImpl: Unsupported type size");
  builder.CreateRet(result);

  return f;
}

Value *LowerWarpShuffleDown::replaceIntr(CallInst *call, TTID tt,
                                         Function *coreImpl) {
  Module &m = *call->getModule();
  Value *mask = call->getArgOperand(1);
  Value *val = call->getArgOperand(2);
  Value *offset = call->getArgOperand(3);
  Type *ty = val->getType();
  Function *impl = getOrInsertPiecewiseImpl(m, tt, coreImpl, ty);
  FunctionType *implTy = impl->getFunctionType();
  InsertPosition insertPt = call->getIterator();
  CallInst *newCall =
      CallInst::Create(implTy, impl, {mask, val, offset}, "", insertPt);

  return newCall;
}

Value *LowerWarpShuffleDown::replaceIntrCuda(CallInst *call) {
  // There is a single core implementation for a given TTID, so generate it
  // right away.
  Function *coreImpl = getOrInsertCoreImplCuda(*call->getModule());
  return replaceIntr(call, TTID::Cuda, coreImpl);
}

Value *LowerWarpShuffleDown::replaceIntrHip(CallInst *call) {
  // Some core implementation functions are not specialized by type. We might
  // as well generate those early.
  Function *coreImpl = getOrInsertCoreImplHip(*call->getModule());
  return replaceIntr(call, TTID::Hip, coreImpl);
}

//==---------------------------- LowerWarpSync -----------------------------==//

namespace {

class LowerWarpSync : public LowerWarpIntrinsicBase {
protected:
  virtual Value *replaceIntrCuda(CallInst *call) override;
  virtual Value *replaceIntrHip(CallInst *call) override;

public:
  LowerWarpSync(const TTOptions &tto) : LowerWarpIntrinsicBase(tto) {}
};

} // namespace

Value *LowerWarpSync::replaceIntrCuda(CallInst *call) {
  LLVMContext &ctx = call->getContext();
  Type *i32 = Type::getInt32Ty(ctx);

  IRBuilder<> builder(call);
  Value *mask = call->getArgOperand(1);
  Value *mask32 = builder.CreateIntCast(mask, i32, /*isSigned=*/false);
  Value *res = builder.CreateIntrinsic(Intrinsic::nvvm_bar_warp_sync, {mask32});

  return res;
}

Value *LowerWarpSync::replaceIntrHip(CallInst *call) {
  LLVMContext &ctx = call->getContext();
  IRBuilder<> builder(call);
  SyncScope::ID scope = ctx.getOrInsertSyncScopeID("wavefront");
  builder.CreateFence(AtomicOrdering::Release, scope);
  builder.CreateIntrinsic(Intrinsic::amdgcn_wave_barrier, {});
  builder.CreateFence(AtomicOrdering::Acquire, scope);

  return nullptr;
}

//==------------------------------------------------------------------------==//

bool detail::LowerIntrinsicsImpl::lowerGPUWarpIntrinsic(CallInst *call) {
  switch (call->getIntrinsicID()) {
  case Intrinsic::kit_gpu_warp_active: return LowerWarpActive(tto).run(call);
  case Intrinsic::kit_gpu_warp_ballot: return LowerWarpBallot(tto).run(call);
  case Intrinsic::kit_gpu_warp_id: return LowerWarpId(tto).run(call);
  case Intrinsic::kit_gpu_warp_lane: return LowerWarpLane(tto).run(call);
  case Intrinsic::kit_gpu_warp_size: return LowerWarpSize(tto).run(call);
  case Intrinsic::kit_gpu_warp_shfl_down:
    return LowerWarpShuffleDown(tto).run(call);
  case Intrinsic::kit_gpu_warp_sync: return LowerWarpSync(tto).run(call);
  default: break;
  }
  llvm_unreachable("lowerGPUWarpIntrinsic: Warp intrinsic not handled");
}
