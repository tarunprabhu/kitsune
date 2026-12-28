//===- InstUtils.cpp - Utilities for LLVM instructions --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities for LLVM instructions.
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/InstUtils.h"
#include "kitsune/Core/ConstantUtils.h"
#include "kitsune/Core/IntrinsicUtils.h"
#include "kitsune/Core/TTUtils.h"
#include "kitsune/Core/ValueUtils.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/IR/Instructions.h"

using namespace llvm;

LLVMContext &llvm::getContext(const Instruction &inst) {
  return inst.getContext();
}

template <
    typename M, typename I,
    std::enable_if_t<std::is_same_v<std::remove_cv_t<I>, Instruction>, int> = 0>
static M *getModuleImpl(I &inst) {
  if (auto *f = getFunction(inst))
    return f->getParent();
  return nullptr;
}

Module *llvm::getModule(Instruction &inst) {
  return getModuleImpl<Module>(inst);
}

const Module *llvm::getModule(const Instruction &inst) {
  return getModuleImpl<const Module>(inst);
}

template <
    typename F, typename I,
    std::enable_if_t<std::is_same_v<std::remove_cv_t<I>, Instruction>, int> = 0>
static F *getFunctionImpl(I &inst) {
  if (auto *bb = getBasicBlock(inst))
    return bb->getParent();
  return nullptr;
}

Function *llvm::getFunction(Instruction &inst) {
  return getFunctionImpl<Function>(inst);
}

const Function *llvm::getFunction(const Instruction &inst) {
  return getFunctionImpl<const Function>(inst);
}

BasicBlock *llvm::getBasicBlock(Instruction &inst) { return inst.getParent(); }

const BasicBlock *llvm::getBasicBlock(const Instruction &inst) {
  return inst.getParent();
}

std::string llvm::getName(const Instruction &inst) {
  auto toString = [](const Instruction &inst) -> std::string {
    SmallString<32> buf;
    raw_svector_ostream os(buf);

    os << inst;
    return buf.str().ltrim().str();
  };

  if (inst.hasName())
    return inst.getName().str();

  std::string buf;
  raw_string_ostream os(buf);

  if (inst.getType()->isVoidTy()) {
    if (const auto *call = dyn_cast<CallBase>(&inst))
      os << "<call " << getName(*call->getCalledOperand()) << ">";
    else
      os << "<" << toString(inst) << ">";
  } else {
    inst.printAsOperand(os, /*PrintType=*/false, inst.getModule());
  }

  return buf;
}

StringRef llvm::getInstClassName(const Instruction &inst) {
  switch (inst.getOpcode()) {
#define HANDLE_INST(OPCODE, CLASS)                                             \
  case Instruction::OPCODE: return #CLASS;
#define HANDLE_TERM_INST(NUM, OPCODE, CLASS) HANDLE_INST(OPCODE, CLASS)
#define HANDLE_UNARY_INST(NUM, OPCODE, CLASS) HANDLE_INST(OPCODE, CLASS)
#define HANDLE_BINARY_INST(NUM, OPCODE, CLASS) HANDLE_INST(OPCODE, CLASS)
#define HANDLE_MEMORY_INST(NUM, OPCODE, CLASS) HANDLE_INST(OPCODE, CLASS)
#define HANDLE_CAST_INST(NUM, OPCODE, CLASS) HANDLE_INST(OPCODE, CLASS)
#define HANDLE_FUNCLETPAD_INST(NUM, OPCODE, CLASS) HANDLE_INST(OPCODE, CLASS)
#define HANDLE_OTHER_INST(NUM, OPCODE, CLASS) HANDLE_INST(OPCODE, CLASS)
#include "llvm/IR/Instruction.def"
  }
  llvm_unreachable("getClassName: Instruction opcode not handled");
}

Value *llvm::getArgOperandOrNull(const CallBase &call, unsigned i) {
  if (call.arg_size() > i)
    return call.getArgOperand(i);
  return nullptr;
}

unsigned llvm::getNumNonVariadicArgs(const CallBase &call) {
  assert(call.getCalledFunction() && "Call must be a direct call");

  // The last parameter of the function type of the callee is the "vararg type".
  // By definition, this is also the argument number of the first variadic
  // argument in the call. This, along with all subsequent arguments in the call
  // are the arguments to the kernel function being launched.
  Function *callee = call.getCalledFunction();
  FunctionType *calleeTy = callee->getFunctionType();

  return calleeTy->getNumParams();
}

SmallVector<Value *, 0> llvm::getVariadicArgs(const CallBase &call) {
  SmallVector<Value *, 0> args;
  for (unsigned i = getNumNonVariadicArgs(call); i < call.arg_size(); ++i)
    args.push_back(call.getArgOperand(i));
  return args;
}

int llvm::getOperandIndex(const Instruction &inst, Value *v) {
  for (int i = 0, e = inst.getNumOperands(); i != e; ++i)
    if (inst.getOperand(i) == v)
      return i;
  return -1;
}

static bool replaceOperand(Instruction &inst, unsigned i, Value *v) {
  assert(inst.getOperand(i)->getType() == v->getType() &&
         "Type mismatch between exiting and new operands");

  bool isSame = inst.getOperand(i) == v;
  inst.setOperand(i, v);

  return !isSame;
}

static bool canReplaceOperands(Instruction &inst) {
  return isa<BinaryOperator>(inst) || isa<CmpInst>(inst) ||
         isa<ReturnInst>(inst) || isa<SelectInst>(inst) ||
         isa<UnaryOperator>(inst);
}

bool llvm::replaceNonMatchingOperands(Instruction &inst, Value *match,
                                      Value *v) {
  // For now, we limit this to instructions where we know that this is safe.
  assert(canReplaceOperands(inst) &&
         "replaceOtherOperands not tested with instruction type");

  bool changed = false;
  for (unsigned i = 0; i < inst.getNumOperands(); ++i)
    if (inst.getOperand(i) != match)
      changed |= replaceOperand(inst, i, v);
  return changed;
}

bool llvm::replaceMatchingOperands(Instruction &inst, Value *match, Value *v) {
  // For now, we limit this to instructions where we know that this is safe.
  assert(canReplaceOperands(inst) &&
         "replaceOtherOperands not tested with instruction type");

  bool changed = false;
  for (unsigned i = 0; i < inst.getNumOperands(); ++i)
    if (inst.getOperand(i) == match)
      changed |= replaceOperand(inst, i, v);
  return changed;
}

Value *llvm::getNonMatchingOperand(BinaryOperator &binOp, Value *match) {
  Value *op0 = binOp.getOperand(0);
  Value *op1 = binOp.getOperand(1);
  if (op0 == match && op1 != match)
    return op1;
  else if (op1 == match && op0 != match)
    return op0;
  return nullptr;
}

BasicBlock *llvm::getNonMatchingSuccessor(Instruction &inst, BasicBlock *bb) {
  if (!inst.isTerminator() || inst.getNumSuccessors() != 2)
    return nullptr;
  else if (inst.getSuccessor(0) == bb)
    return inst.getSuccessor(1);
  else
    return inst.getSuccessor(0);
}

bool llvm::replaceStrategy(Instruction &inst, ReduceStrategy newStrategy) {
  assert(isa<CallInst>(inst) && "Instruction is a call instruction");
  assert(cast<CallInst>(inst).getIntrinsicID() == Intrinsic::kit_reduce &&
         "Instruction is a call to Kitsune's reduce intrinsic");

  LLVMContext &ctx = inst.getContext();
  CallInst &call = cast<CallInst>(inst);
  Value *strategy = toConstant(newStrategy, ctx);
  call.setArgOperand(ReductionInfo::argNumStrategy, strategy);

  return true;
}

bool llvm::isIntrinsicCall(const Instruction &inst, Intrinsic::ID id) {
  if (const auto *call = dyn_cast<CallBase>(&inst))
    if (call->getIntrinsicID() == id)
      return true;
  return false;
}

KitIntrKind llvm::getKitIntrKind(const CallInst &call) {
  Intrinsic::ID id = call.getIntrinsicID();
  if (!isKitIntrinsic(id))
    return KitIntrKind::Unknown;

  TTID tt = *getTTIDFromKitIntrCall(call);
  bool gpu = isGPUTT(tt);
  switch (id) {
  case Intrinsic::kit_cpu_num_threads:
    if (tt == TTID::Serial)
      return KitIntrKind::SerialNumThreads;
    break;
  case Intrinsic::kit_alloca:
    return gpu ? KitIntrKind::GPUAlloca : KitIntrKind::CPUAlloca;
  case Intrinsic::kit_reduce:
    return gpu ? KitIntrKind::GPUReduce : KitIntrKind::CPUReduce;
  case Intrinsic::kit_gpu_warp_id:
  case Intrinsic::kit_gpu_warp_lane:
  case Intrinsic::kit_gpu_warp_size:
  case Intrinsic::kit_gpu_warp_active:
  case Intrinsic::kit_gpu_warp_ballot:
  case Intrinsic::kit_gpu_warp_shfl_down:
  case Intrinsic::kit_gpu_warp_sync: //
    return KitIntrKind::GPUWarp;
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
    return KitIntrKind::GPUIndex;
  default: break;
  }
  return KitIntrKind::Other;
}
