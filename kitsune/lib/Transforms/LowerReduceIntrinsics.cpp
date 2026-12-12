//===- LowerReduceIntrinsics.cpp - Lower Kitsune's reduce intrinsics ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lower Kitsune's reduce intrinsics.
//
//===----------------------------------------------------------------------===//

#include "LowerIntrinsics.h"
#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/FuncAttrs.h"
#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/ModuleUtils.h"
#include "kitsune/Core/Reductions.h"
#include "kitsune/Core/TypeUtils.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

using namespace llvm;

namespace {

// Base class to lower Kitsune's reduce intrinsic for execution on a GPU.
class LowerGPUBase {
protected:
  LLVMContext &ctx;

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

    return f;
  }

  std::string makeImplName(StringRef base, unsigned dims,
                           const ReductionInfo &redxn) {
    TTID tt = redxn.tt;
    ReduceOp op = redxn.op;
    Type *type = redxn.getType();
    return join_items(".", "__kit.reduce", base, std::to_string(dims),
                      toString(tt), toString(op), getShortName(type));
  }

protected:
  virtual void lower(const ReductionInfo &redxn) = 0;

protected:
  LowerGPUBase(LLVMContext &ctx) : ctx(ctx) {}

public:
  bool run(const ReductionInfo &redxn) {
    CallInst *call = redxn.call;
    lower(call);
    call->eraseFromParent();
    return true;
  }
};

} // namespace

//===----------------------------- LowerNaive -----------------------------===//

namespace {

// Lower the reduction to a standard operation (arithmetic, or min-max intrinsic
// call), or a call to a custom reducer.
class LowerNaive : public LowerGPUBase {
protected:
  IRBuilder<> builder;

protected:
  Value *emitIntr(Value *curr, Value *v, Intrinsic::ID intr, bool nsz = false);
  Value *emitRHS(Value *curr, Value *v, ReduceOp op);
  void lowerCustom(const ReductionInfo &redxn);
  void lowerBuiltin(const ReductionInfo &redxn);
  void lower(const ReductionInfo &redxn) override;

public:
  LowerNaive(LLVMContext &ctx) : LowerGPUBase(ctx), builder(ctx) {}
};

} // namespace

void LowerNaive::lowerCustom(const ReductionInfo &redxn) {
  Value *reducer = redxn.getCustomReducer();
  FunctionType *reducerTy = redxn.getCustomReducerType();
  SmallVector<Value *, 2> reducerArgs = {redxn.getDest(), redxn.getValue()};
  reducerArgs.append(redxn.getCustomReducerArgs());

  (void)builder.CreateCall(reducerTy, reducer, reducerArgs);
}

Value *LowerNaive::emitIntr(Value *l, Value *r, Intrinsic::ID intr, bool nsz) {
  Type *ty = r->getType();
  auto *inst = cast<Instruction>(builder.CreateIntrinsic(intr, {ty}, {l, r}));
  if (nsz)
    inst->setHasNoSignedZeros(nsz);
  return inst;
}

Value *LowerNaive::emitRHS(Value *l, Value *r, ReduceOp op) {
  switch (op) {
  case ReduceOp::And: return builder.CreateAnd(l, r);
  case ReduceOp::Or: return builder.CreateOr(l, r);
  case ReduceOp::Xor: return builder.CreateXor(l, r);
  case ReduceOp::Add: return builder.CreateAdd(l, r);
  case ReduceOp::FAdd: return builder.CreateFAdd(l, r);
  case ReduceOp::Mul: return builder.CreateMul(l, r);
  case ReduceOp::FMul: return builder.CreateFMul(l, r);
  case ReduceOp::Sub: return builder.CreateSub(l, r);
  case ReduceOp::FSub: return builder.CreateFSub(l, r);
  case ReduceOp::FMax: return emitIntr(l, r, Intrinsic::maxnum, /*nsz=*/true);
  case ReduceOp::FMaximum: return emitIntr(l, r, Intrinsic::maximum);
  case ReduceOp::FMaximumNum: return emitIntr(l, r, Intrinsic::maximumnum);
  case ReduceOp::SMax: return emitIntr(l, r, Intrinsic::smax);
  case ReduceOp::UMax: return emitIntr(l, r, Intrinsic::umax);
  case ReduceOp::FMin: return emitIntr(l, r, Intrinsic::minnum, /*nsz=*/true);
  case ReduceOp::FMinimum: return emitIntr(l, r, Intrinsic::minimum);
  case ReduceOp::FMinimumNum: return emitIntr(l, r, Intrinsic::minimumnum);
  case ReduceOp::SMin: return emitIntr(l, r, Intrinsic::smin);
  case ReduceOp::UMin: return emitIntr(l, r, Intrinsic::umin);
  case ReduceOp::Custom:
    llvm_unreachable("emitRHS: ReduceOp::Custom not expected");
  }
  llvm_unreachable("emitRHS: ReduceOp not handled");
}

void LowerNaive::lowerBuiltin(const ReductionInfo &redxn) {
  Value *dest = redxn.getDest();
  Value *v = redxn.getValue();
  Type *type = redxn.getType();
  ReduceOp op = redxn.op;

  Value *curr = builder.CreateLoad(type, dest);
  Value *nw = emitRHS(curr, v, op);
  builder.CreateStore(nw, dest);
}

void LowerNaive::lower(const ReductionInfo &redxn) {
  builder.SetInsertPoint(redxn.call);
  if (redxn.op == ReduceOp::Custom)
    lowerCustom(redxn);
  else
    lowerBuiltin(redxn);
}

//===----------------------------- LowerDirect ----------------------------===//

namespace {

// The reduction intrinsic is replaced with an atomic operation.
class LowerDirect : public LowerGPUBase {
protected:
  void lower(const ReductionInfo &redxn) override;

public:
  LowerDirect(LLVMContext &ctx) : LowerGPUBase(ctx) {}
};

} // namespace

void LowerDirect::lower(const ReductionInfo &redxn) {
  ReduceOp reduceOp = redxn.op;
  Value *result = redxn.getDest();
  Value *value = redxn.getValue();
  CallInst *call = redxn.call;

  Module &m = *call->getModule();
  Function &f = *call->getFunction();

  if (reduceOp == ReduceOp::Custom) {
    emitDiagExit(f, DiagID::ErrNYI,
                 "Custom reductions with the 'Direct' strategy");
  } else {
    std::optional<AtomicRMWInst::BinOp> atomicOp = getAtomicOp(reduceOp);
    if (!atomicOp)
      emitDiagExit(f, DiagID::ErrNYI,
                   "Reduction operator not supported by AtomicRMWInst");

    Align align = getPointerAlignment(m);
    (void)new AtomicRMWInst(*atomicOp, result, value, align,
                            AtomicOrdering::Monotonic, SyncScope::System,
                            /*ElementWise=*/false, call->getIterator());
  }
}

//===-------------------------- LowerWarpShuffle --------------------------===//

namespace {

// The contributions of each thread in a warp will be reduced to a warp-level
// contribution using the warp shuffle technique. A single thread in a each
// warp will write accumulate this contribution directly into the global result
// using an atomic operation.
class LowerWarpShuffle : public LowerGPUBase {
protected:
  Function *getOrInsertFinalReduceImpl(Module &m, unsigned dims,
                                       const ReductionInfo &redxn);
  Function *getOrInsertShuffleImpl(Module &m, unsigned dims,
                                   const ReductionInfo &redxn);
  void lower(const ReductionInfo &redxn) override;

public:
  LowerWarpShuffle(LLVMContext &ctx) : LowerGPUBase(ctx) {}
};

} // namespace

// Generate the implementation that performs final reduction into the global
// result. This function takes two arguments - a pointer to the variable into
// which to perform the final reduction, and the value to accumulate into it.
// The code below is how this function might be written in high-level source:
//
//     void __kit.reduce.warp.shuffle.final.TT.OP.V(V *dest, V v) {
//       unsigned lane = __kit_gpu_warp_lane();
//       if (lane == 0)
//         __kit_reduce(dest, OP, v);
//     }
//
// Note that only the first lane in each warp writes the final result. The
// implementation also results in the introduction of other intrinsic calls that
// have to be lowered.
Function *
LowerWarpShuffle::getOrInsertFinalReduceImpl(Module &m, unsigned dims,
                                             const ReductionInfo &redxn) {
  std::string implName = makeImplName("warp.shuffle.final", dims, redxn);
  if (Function *f = m.getFunction(implName))
    return f;

  LLVMContext &ctx = m.getContext();
  Type *voidTy = Type::getVoidTy(ctx);
  PointerType *ptr = PointerType::getUnqual(ctx);
  Type *i32 = Type::getInt32Ty(ctx);

  Constant *cdims = ConstantInt::get(i32, dims, /*isSigned=*/false);
  Constant *zero = ConstantInt::get(i32, 0, /*isSigned=*/false);

  Value *tt = redxn.getTTV();
  Value *op = redxn.getOpV();
  Value *elemSize = redxn.getElemSizeV();
  Value *unit = redxn.getUnit();
  Type *ty = redxn.getType();

  Function *f = addImplFunc(m, implName, voidTy, ptr, ty);
  f->getArg(0)->setName("result");
  f->getArg(1)->setName("val");

  BasicBlock *bbEntry = BasicBlock::Create(ctx, "entry", f);
  BasicBlock *bbReduce = BasicBlock::Create(ctx, "reduce", f);
  BasicBlock *bbExit = BasicBlock::Create(ctx, "exit", f);

  Value *dest = f->getArg(0);
  Value *val = f->getArg(1);

  IRBuilder<> builder(ctx);

  builder.SetInsertPoint(bbEntry);
  Value *lane =
      builder.CreateIntrinsic(Intrinsic::kit_gpu_warp_lane, {tt, cdims});
  Value *is0 = builder.CreateICmpEQ(lane, zero);
  builder.CreateCondBr(is0, bbReduce, bbExit);

  builder.SetInsertPoint(bbReduce);
  Constant *strategy = toConstant(ReduceStrategy::Direct, ctx);
  SmallVector<Type *, 2> overloadTys = redxn.getOverloadTypes();
  SmallVector<Value *, 8> args = {tt, op, dest, val, strategy, elemSize, unit};
  args.append(getVariadicArgs(*redxn.call));
  builder.CreateIntrinsic(Intrinsic::kit_reduce, overloadTys, args);
  builder.CreateBr(bbExit);

  builder.SetInsertPoint(bbExit);
  builder.CreateRetVoid();

  return f;
}

// Generate the core warp shuffle implementation. This function takes a single
// argument and returns a value of the same type. The argument is the value
// contribution of the calling thread to the final result. The code below is how
// this function might be written in high-level source:
//
//     V __kit.reduce.warp.shuffle.DIMS.TT.OP.V(V v) {
//       unsigned warpSize = __kit_gpu_warp_size();
//       for (unsigned offset = warpSize / 2; offset > 0; offset /= 2) {
//         V ngbr = __kit_gpu_warp_shuf_down(val, offset);
//         __kit_reduce(&v, OP, ngbr);
//       }
//       return v;
//     }
//
// Here,
//
//     DIMS: The number of dimensions in the kernel that calls this intrinsic
//     OP:   The reduction operator
//     TT:   Name of the tapir target
//     V:    Type of the value being reduced
//
// Note that this introduces additional intrinsics that must themselves be
// lowered in a later step. Using the `shfl_down_sync` intrinsic, each thread
// obtains the value of the register containing `val` from a neighboring thread.
// If the thread calling the intrinsic is at lane N in the warp, the neighboring
// thread from which the value is obtained will be at lane `N + offset`. Once
// control leaves the `offset` loop, the first thread in the warp will have a
// value that is the warp's contribution to the final reduction. Although every
// thread will return some calculated value, only the one returned by the call
// on this first thread should be accumulated into the final result.
Function *LowerWarpShuffle::getOrInsertShuffleImpl(Module &m, unsigned dims,
                                                   const ReductionInfo &redxn) {
  std::string implName = makeImplName("warp.shuffle", dims, redxn);
  if (Function *f = m.getFunction(implName))
    return f;

  LLVMContext &ctx = m.getContext();
  PointerType *ptr = PointerType::getUnqual(ctx);
  Type *i32 = Type::getInt32Ty(ctx);
  Type *i64 = Type::getInt64Ty(ctx);

  Value *tt = redxn.getTTV();
  Value *op = redxn.getOpV();
  Value *size = redxn.getElemSizeV();
  Value *unit = redxn.getUnit();
  Type *ty = redxn.getType();
  Constant *zero = ConstantInt::get(i32, 0, /*isSigned=*/false);
  Constant *two = ConstantInt::get(i32, 2, /*isSigned=*/false);

  Function *f = addImplFunc(m, implName, ty, i64, ty);
  f->getArg(0)->setName("mask");
  f->getArg(1)->setName("val");

  Value *mask = f->getArg(0);
  Value *argVal = f->getArg(1);
  BasicBlock *bbEntry = BasicBlock::Create(ctx, "entry", f);
  BasicBlock *bbLoop = BasicBlock::Create(ctx, "loop", f);
  BasicBlock *bbExit = BasicBlock::Create(ctx, "exit", f);

  IRBuilder<> builder(ctx);

  builder.SetInsertPoint(bbEntry);
  AllocaInst *res = builder.CreateAlloca(ty, /*ArraySize=*/nullptr, "res");
  builder.CreateStore(argVal, res);
  Value *warpSize = builder.CreateIntrinsic(Intrinsic::kit_gpu_warp_size, {tt});
  Value *off0 = builder.CreateUDiv(warpSize, two, "off0");
  builder.CreateBr(bbLoop);

  builder.SetInsertPoint(bbLoop);
  PHINode *off = builder.CreatePHI(i32, /*Reserved=*/2, "offset");
  off->addIncoming(off0, bbEntry);
  Value *val = builder.CreateLoad(ty, res);

  // At this time, we require all threads in the warp to participate in the
  // shuffle, so we pass a mask of -1 as the second argument to the
  // kit.gpu.warp.shfl.down intrinsic.
  Value *newVal =
      builder.CreateIntrinsic(Intrinsic::kit_gpu_warp_shfl_down, {ty},
                              {tt, mask, val, off}, /*FMFSource=*/{}, "v");

  Value *naive = toConstant(ReduceStrategy::Naive, ctx);
  Value *res0 = builder.CreateAddrSpaceCast(res, ptr);
  SmallVector<Type *, 2> overloadTys = redxn.getOverloadTypes();
  SmallVector<Value *, 8> args = {tt};
  args.push_back(getLocalReduceOpFor(*op));
  args.append({res0, newVal, naive, size, unit});
  args.append(getVariadicArgs(*redxn.call));
  builder.CreateIntrinsic(Intrinsic::kit_reduce, overloadTys, args);

  Value *newOff = builder.CreateUDiv(off, two, "offset.next");
  Value *is0 = builder.CreateICmpEQ(newOff, zero, "offset.cmp");
  off->addIncoming(newOff, bbLoop);
  builder.CreateCondBr(is0, bbExit, bbLoop);

  builder.SetInsertPoint(bbExit);
  Value *ret = builder.CreateLoad(ty, res);
  builder.CreateRet(ret);

  return f;
}

void LowerWarpShuffle::lower(const ReductionInfo &redxn) {
  auto sanityCheck = [](CallInst *call) -> void {
    assert(hasKernelAttr(*call->getFunction()) &&
           "Function containing warp shuffle intrinsic must be a kernel");
  };

  sanityCheck(redxn.call);

  LLVMContext &ctx = redxn.getContext();
  Constant *neg1 = toConstant(-1L, ctx);

  Value *value = redxn.getValue();
  Value *dest = redxn.getDest();
  CallInst *call = redxn.call;

  Module &m = *call->getModule();
  Function &f = *call->getFunction();
  unsigned dims = *getKernelAttr(f);

  Function *implShuffle = getOrInsertShuffleImpl(m, dims, redxn);
  Function *implReduce = getOrInsertFinalReduceImpl(m, dims, redxn);

  IRBuilder<> builder(call);
  Value *reduced = builder.CreateCall(implShuffle, {neg1, value});
  (void)builder.CreateCall(implReduce, {dest, reduced});
}

//===-------------------------- LowerSharedMemory -------------------------===//

namespace {

// Every thread in a block will write its contribution to the final result into
// a dedicated location in shared memory. All of these elements will then be
// reduced into a single value for the block. This value will be accumulated
// into the global result using an atomic operation.
class LowerSharedMemory : public LowerGPUBase {
protected:
  void lower(const ReductionInfo &redxn) override {
    llvm_unreachable("NOT YET IMPLEMENTED: ReduceSharedMemory");
  }

public:
  LowerSharedMemory(LLVMContext &ctx) : LowerGPUBase(ctx) {}
};

} // namespace

//===------------------ LowerWarpShuffleWithSharedMemory ------------------===//

namespace {

// The contributions of each thread in a warp will be reduced to a warp-level
// contribution using the warp shuffle technique. A single thread in a each
// warp will write this contribution to a dedicated location in shared memory.
// The values will then be reduced to into a single value for the block. This
// value will be accumulated into the global result using an atomic operation.
class LowerWarpShuffleWithSharedMemory : public LowerGPUBase {
protected:
  void lower(const ReductionInfo &redxn) override {
    llvm_unreachable("NOT YET IMPLEMENTED: ReduceWarpShuffleWithSharedMemory");
  }

public:
  LowerWarpShuffleWithSharedMemory(LLVMContext &ctx) : LowerGPUBase(ctx) {}
};

}; // namespace

//===----------------------------------------------------------------------===//

template <typename C> static bool run(const ReductionInfo &redxn) {
  LLVMContext &ctx = redxn.getContext();
  return C(ctx).run(redxn);
}

bool detail::LowerIntrinsicsImpl::lowerReduceIntrinsic(CallInst *call) {
  ReductionInfo redxn(call);
  switch (redxn.strategy) {
  case ReduceStrategy::Auto:
    llvm_unreachable("Unexpected reduction strategy: 'auto'");
  case ReduceStrategy::Naive: return run<LowerNaive>(redxn);
  case ReduceStrategy::Direct: return run<LowerDirect>(redxn);
  case ReduceStrategy::GPUSharedMemory: return run<LowerSharedMemory>(redxn);
  case ReduceStrategy::GPUWarpShuffle: return run<LowerWarpShuffle>(redxn);
  case ReduceStrategy::GPUWarpShuffleWithSharedMemory:
    return run<LowerWarpShuffleWithSharedMemory>(redxn);
  }
  llvm_unreachable("lowerReduceIntrinsic: ReduceStrategy not handled");
}
