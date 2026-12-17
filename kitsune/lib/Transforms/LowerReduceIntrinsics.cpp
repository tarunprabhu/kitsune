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

#include "kitsune/Core/BasicBlockUtils.h"
#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/FuncAttrs.h"
#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/ModuleUtils.h"
#include "kitsune/Core/Reductions.h"
#include "kitsune/Core/TypeUtils.h"
#include "kitsune/Transforms/LowerIntrinsics.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

#define DEBUG_TYPE "kit-lower-intrinsics"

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
  virtual ~LowerGPUBase() = default;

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
  virtual ~LowerNaive() = default;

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
  virtual ~LowerDirect() = default;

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
  Function *getOrInsertShuffleFullImpl(Module &m, unsigned dims,
                                       const ReductionInfo &redxn);
  Function *getOrInsertShufflePartialImpl(Module &m, unsigned dims,
                                          const ReductionInfo &redxn);
  void lower(const ReductionInfo &redxn) override;

public:
  virtual ~LowerWarpShuffle() = default;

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

// Generate the core warp shuffle implementation when all threads in a warp
// participate in the shuffle. This function takes a single argument, the value
// being reduced across the threads in the warp, and returns the reduced result.
// The code below is how this function might be written in high-level source:
//
//     V __kit.reduce.warp.shuffle.full.DIMS.TT.OP.V(V v) {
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
// Using the `kit_gpu_warp_shuf_down` intrinsic, each thread obtains the value
// of the register containing `val` from a neighboring thread. If the thread
// calling the intrinsic is at lane N in the warp, the neighboring thread will
// be at lane `N + offset`. Once control leaves the `offset` loop, the first
// thread in the warp will have a value that is the warp's contribution to the
// final reduction. Although every thread will return some calculated value,
// only the one returned by the call on this first thread should be accumulated
// into the final result.
Function *
LowerWarpShuffle::getOrInsertShuffleFullImpl(Module &m, unsigned dims,
                                             const ReductionInfo &redxn) {
  std::string implName = makeImplName("warp.shuffle.full", dims, redxn);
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
  Constant *neg1 = ConstantInt::get(i64, -1L, /*isSigned=*/true);

  Function *f = addImplFunc(m, implName, ty, ty);
  f->getArg(0)->setName("v");

  Value *v = f->getArg(0);
  BasicBlock *bbEntry = BasicBlock::Create(ctx, "entry", f);
  BasicBlock *bbLoop = BasicBlock::Create(ctx, "loop", f);
  BasicBlock *bbExit = BasicBlock::Create(ctx, "exit", f);

  IRBuilder<> b(ctx);

  b.SetInsertPoint(bbEntry);
  AllocaInst *res = b.CreateAlloca(ty, /*ArraySize=*/nullptr, "res");
  b.CreateStore(v, res);
  Value *warpSize = b.CreateIntrinsic(Intrinsic::kit_gpu_warp_size, {tt});
  Value *offInit = b.CreateUDiv(warpSize, two, "off.init");
  b.CreateBr(bbLoop);

  b.SetInsertPoint(bbLoop);
  PHINode *off = b.CreatePHI(i32, /*Reserved=*/2, "offset");
  Value *vCurr = b.CreateLoad(ty, res, "currv");
  Value *vNew =
      b.CreateIntrinsic(Intrinsic::kit_gpu_warp_shfl_down, {ty},
                        {tt, neg1, vCurr, off}, /*FMFSource=*/{}, "newv");

  Value *naive = toConstant(ReduceStrategy::Naive, ctx);
  Value *res0 = b.CreateAddrSpaceCast(res, ptr, "res0");
  SmallVector<Type *, 2> overloadTys = redxn.getOverloadTypes();
  SmallVector<Value *, 8> args = {tt};
  args.push_back(getLocalReduceOpFor(*op));
  args.append({res0, vNew, naive, size, unit});
  args.append(getVariadicArgs(*redxn.call));
  b.CreateIntrinsic(Intrinsic::kit_reduce, overloadTys, args);

  Value *offNext = b.CreateUDiv(off, two, "offset.next");
  Value *offCmp = b.CreateICmpEQ(offNext, zero, "offset.cmp");
  b.CreateCondBr(offCmp, bbExit, bbLoop);

  off->addIncoming(offInit, bbEntry);
  off->addIncoming(offNext, bbLoop);

  b.SetInsertPoint(bbExit);
  Value *ret = b.CreateLoad(ty, res);
  b.CreateRet(ret);

  return f;
}

// Generate the core warp shuffle implementation when only some of the threads
// in a warp participate in the shuffle. This function takes two arguments. The
// first is a bit mask where a set bit indicates that the corresponding thread
// in the warp is active. The second argument is the value being reduced across
// the threads in the warp. The reduced result is returned. The code below is
// how this function might be written in high-level source:
//
//     V __kit.reduce.warp.shuffle.partial.DIMS.TT.OP.V(uint64_t mask, V v) {
//       unsigned lane = __kit_gpu_warp_lane();
//       for (unsigned offset = warpSize / 2; offset > 0; offset /= 2) {
//         V t = __kit_gpu_warp_shuf_down(val, offset);
//         unsigned ngbr = 1 << (lane + offset);
//         V newv = mask & ngbr != 0 ? t : UNIT;
//         __kit_reduce(&v, OP, newv);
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
//     UNIT: The identity for the reduction operator OP
//
// Using the `kit_gpu_warp_shuf_down` intrinsic, each thread obtains the value
// of the register containing `val` from a neighboring thread. If the thread
// calling the intrinsic is at lane N in the warp, the neighboring thread will
// be at lane `N + offset`. Since only a subset of threads in the warp are
// active, we may end up reading a value from an inactive thread. Obviously,
// this value must not be used, which is why we check the lane and offset and
// reduce with the identity for the reduction if the neighboring thread is
// determined to be inactive.
//
// Once control leaves the `offset` loop, the first thread in the warp will have
// a value that is the warp's contribution to the final reduction. Although
// every thread will return some calculated value, only the one returned by the
// call on this first thread should be accumulated into the final result.
Function *
LowerWarpShuffle::getOrInsertShufflePartialImpl(Module &m, unsigned dims,
                                                const ReductionInfo &redxn) {
  std::string implName = makeImplName("warp.shuffle.partial", dims, redxn);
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
  Constant *one = ConstantInt::get(i64, 1, /*isSigned=*/false);
  Constant *two = ConstantInt::get(i32, 2, /*isSigned=*/false);
  Constant *cdims = ConstantInt::get(i32, dims, /*isSigned=*/false);

  Function *f = addImplFunc(m, implName, ty, i64, ty);
  f->getArg(0)->setName("mask");
  f->getArg(1)->setName("v");

  Value *mask = f->getArg(0);
  Value *v = f->getArg(1);
  BasicBlock *bbEntry = BasicBlock::Create(ctx, "entry", f);
  BasicBlock *bbLoop = BasicBlock::Create(ctx, "loop", f);
  BasicBlock *bbExit = BasicBlock::Create(ctx, "exit", f);

  IRBuilder<> b(ctx);

  b.SetInsertPoint(bbEntry);
  AllocaInst *res = b.CreateAlloca(ty, /*ArraySize=*/nullptr, "res");
  b.CreateStore(v, res);
  Value *lane = b.CreateIntrinsic(Intrinsic::kit_gpu_warp_lane, {tt, cdims});
  Value *warpSize = b.CreateIntrinsic(Intrinsic::kit_gpu_warp_size, {tt});
  Value *offInit = b.CreateUDiv(warpSize, two, "off.init");
  b.CreateBr(bbLoop);

  b.SetInsertPoint(bbLoop);
  PHINode *off = b.CreatePHI(i32, /*Reserved=*/2, "offset");
  Value *vCurr = b.CreateLoad(ty, res, "currv");
  Value *vNgbr =
      b.CreateIntrinsic(Intrinsic::kit_gpu_warp_shfl_down, {ty},
                        {tt, mask, vCurr, off}, /*FMFSource=*/{}, "ngbrv");
  Value *ngbr = b.CreateAdd(lane, off, "ngbr", /*HasNUW=*/true);
  Value *ngbr64 = b.CreateIntCast(ngbr, i64, /*isSigned=*/false);
  Value *ngbrMask = b.CreateShl(one, ngbr64, "ngbrmask");
  Value *ngbrAnd = b.CreateAnd(ngbrMask, mask);
  Value *isActive = b.CreateICmpNE(ngbrAnd, b.getInt64(0), "isactive");
  Value *vNew = b.CreateSelect(isActive, vNgbr, unit, "newv");

  Value *naive = toConstant(ReduceStrategy::Naive, ctx);
  Value *res0 = b.CreateAddrSpaceCast(res, ptr, "res0");
  SmallVector<Type *, 2> overloadTys = redxn.getOverloadTypes();
  SmallVector<Value *, 8> args = {tt};
  args.push_back(getLocalReduceOpFor(*op));
  args.append({res0, vNew, naive, size, unit});
  args.append(getVariadicArgs(*redxn.call));
  b.CreateIntrinsic(Intrinsic::kit_reduce, overloadTys, args);

  Value *offNext = b.CreateUDiv(off, two, "offset.next");
  Value *offCmp = b.CreateICmpEQ(offNext, zero, "offset.cmp");
  b.CreateCondBr(offCmp, bbExit, bbLoop);

  off->addIncoming(offInit, bbEntry);
  off->addIncoming(offNext, bbLoop);

  b.SetInsertPoint(bbExit);
  Value *ret = b.CreateLoad(ty, res);
  b.CreateRet(ret);

  return f;
}

// Generate the core warp shuffle implementation. This function takes two
// arguments. The first is a mask which indicates which threads in the warp
// participate in the warp shuffle. The second is the contribution of the
// calling thread to the final result. The result of the shuffle across the
// participating threads is returned. This will be the warp's contribution to
// the final reduction. The code below is how this function might
// be written in high-level source:
//
//     V __kit.reduce.warp.shuffle.DIMS.TT.OP.V(uint64_t mask, V v) {
//       unsigned numOnes = __popcnt(mask);
//       unsigned warpSize = __kit_gpu_warp_size();
//       if (numOnes == warpSize)
//         return __kit.reduce.warp.shuffle.full.DIMS.TT.OP.V(v);
//       else
//         return __kit.reduce.warp.shuffle.partial.DIMS.TT.OP.V(mask, v);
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
// lowered in a later step.
Function *LowerWarpShuffle::getOrInsertShuffleImpl(Module &m, unsigned dims,
                                                   const ReductionInfo &redxn) {
  std::string implName = makeImplName("warp.shuffle", dims, redxn);
  if (Function *f = m.getFunction(implName))
    return f;

  LLVMContext &ctx = m.getContext();
  Type *i64 = Type::getInt64Ty(ctx);

  Value *tt = redxn.getTTV();
  Type *ty = redxn.getType();

  Function *f = addImplFunc(m, implName, ty, i64, ty);
  f->getArg(0)->setName("mask");
  f->getArg(1)->setName("val");

  Value *mask = f->getArg(0);
  Value *val = f->getArg(1);
  BasicBlock *bbEntry = BasicBlock::Create(ctx, "entry", f);
  BasicBlock *bbFull = BasicBlock::Create(ctx, "full", f);
  BasicBlock *bbPartial = BasicBlock::Create(ctx, "partial", f);
  BasicBlock *bbExit = BasicBlock::Create(ctx, "exit", f);

  IRBuilder<> b(ctx);

  b.SetInsertPoint(bbEntry);
  Value *active = b.CreateIntrinsic(Intrinsic::kit_gpu_warp_active, {tt, mask},
                                    /*FMFSource=*/{}, "active");
  Value *warpSize = b.CreateIntrinsic(Intrinsic::kit_gpu_warp_size, {tt});
  Value *isFull = b.CreateICmpEQ(active, warpSize, "isfull");
  b.CreateCondBr(isFull, bbFull, bbPartial);

  b.SetInsertPoint(bbFull);
  Function *implFull = getOrInsertShuffleFullImpl(m, dims, redxn);
  Value *resFull = b.CreateCall(implFull, {val});
  b.CreateBr(bbExit);

  b.SetInsertPoint(bbPartial);
  Function *implPartial = getOrInsertShufflePartialImpl(m, dims, redxn);
  Value *resPartial = b.CreateCall(implPartial, {mask, val});
  b.CreateBr(bbExit);

  b.SetInsertPoint(bbExit);
  PHINode *res = b.CreatePHI(ty, /*Reserved=*/2, "res");
  res->addIncoming(resFull, bbFull);
  res->addIncoming(resPartial, bbPartial);
  b.CreateRet(res);

  return f;
}

void LowerWarpShuffle::lower(const ReductionInfo &redxn) {
  auto sanityCheck = [](CallInst *call) -> void {
    [[maybe_unused]] Function *f = call->getFunction();
    assert(hasKernelAttr(*f) &&
           "Function containing warp shuffle intrinsic must be a kernel");

    [[maybe_unused]] BasicBlock &entry = f->getEntryBlock();
    assert(getUniqueCall(entry, Intrinsic::kit_gpu_warp_ballot).has_value() &&
           "Entry block contains a single call to kit.gpu.warp.ballot");
  };

  sanityCheck(redxn.call);

  Value *value = redxn.getValue();
  Value *dest = redxn.getDest();
  CallInst *call = redxn.call;

  Module &m = *call->getModule();
  Function &f = *call->getFunction();
  BasicBlock &entry = f.getEntryBlock();
  unsigned dims = *getKernelAttr(f);
  Value *mask = *getUniqueCall(entry, Intrinsic::kit_gpu_warp_ballot);

  Function *implShuffle = getOrInsertShuffleImpl(m, dims, redxn);
  Function *implReduce = getOrInsertFinalReduceImpl(m, dims, redxn);

  IRBuilder<> b(call);
  Value *reduced = b.CreateCall(implShuffle, {mask, value});
  (void)b.CreateCall(implReduce, {dest, reduced});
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
  virtual ~LowerSharedMemory() = default;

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
  virtual ~LowerWarpShuffleWithSharedMemory() = default;

  LowerWarpShuffleWithSharedMemory(LLVMContext &ctx) : LowerGPUBase(ctx) {}
};

} // namespace

//===----------------------------------------------------------------------===//

template <typename C> static bool run(const ReductionInfo &redxn) {
  LLVMContext &ctx = redxn.getContext();
  return C(ctx).run(redxn);
}

bool LowerIntrinsics::lowerReduceIntrinsic(CallInst &call) {
  ReductionInfo redxn(&call);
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
