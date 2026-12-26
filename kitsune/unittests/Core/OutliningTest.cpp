//===- OutliningTest.cpp - Tests for Kitsune's outlining utilities --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kitsune/Core/Outlining.h"
#include "TestUtils.h"
#include "kitsune/Core/FuncUtils.h"
#include "kitsune/Support/FromString.h"
#include "kitsune/Transforms/LoweringUtils.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

#include "gtest/gtest.h"

using namespace llvm;

namespace {

class KitOutlining : public ::testing::Test {
protected:
  LLVMContext ctx;
  Type *i64 = nullptr;
  Constant *c0 = nullptr;
  std::unique_ptr<Module> m = nullptr;
  Function *f = nullptr;
  BasicBlock *bbEntry = nullptr;
  BasicBlock *bbHeader = nullptr;
  BasicBlock *bbBody = nullptr;
  BasicBlock *bbLatch = nullptr;
  BasicBlock *bbExit = nullptr;
  Value *sr = nullptr;
  Value *n = nullptr;
  ValueSetVector inputs;
  ValueSetVector outputs;
  SmallVector<BasicBlock *> blocks;
  ValueToValueMapTy vmap;
  std::unique_ptr<KitOutlineMaterializer> mat = nullptr;
  std::unique_ptr<AAResults> aa = nullptr;
  std::unique_ptr<AssumptionCache> ac = nullptr;
  std::unique_ptr<DominatorTree> dt = nullptr;
  std::unique_ptr<OutlineAnalyses> oa = nullptr;
  std::unique_ptr<TargetLibraryInfoImpl> tlii = nullptr;
  std::unique_ptr<TargetLibraryInfo> tli = nullptr;
  std::unique_ptr<Triple> triple = nullptr;

protected:
  void setup(StringRef ll) {
    i64 = Type::getInt64Ty(ctx);

    c0 = ConstantInt::get(i64, 0);

    m = parseIR(ctx, ll);
    f = m->getFunction("f");

    bbEntry = getBlockNamed("entry", *f);
    bbHeader = getBlockNamed("header", *f);
    bbBody = getBlockNamed("body", *f);
    bbLatch = getBlockNamed("latch", *f);
    bbExit = getBlockNamed("exit", *f);

    sr = &*bbEntry->begin();

    blocks = {bbHeader, bbBody, bbLatch};
    mat = std::make_unique<KitOutlineMaterializer>(sr);

    triple = std::make_unique<Triple>("x86_64-pc-linux-gnu");
    tlii = std::make_unique<TargetLibraryInfoImpl>(*triple);
    tli = std::make_unique<TargetLibraryInfo>(*tlii);
    aa = std::make_unique<AAResults>(*tli);
    ac = std::make_unique<AssumptionCache>(*f);
    dt = std::make_unique<DominatorTree>(*f);
    oa = std::make_unique<OutlineAnalyses>(*aa, *ac, *dt);
  }
};

const StringRef basicInp = R"(
define void @f(i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  %out = add i64 %i, 1
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %header, !llvm.loop !0

exit:
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"tapir.loop.target", i32 512}
)";

TEST_F(KitOutlining, args) {
  setup(basicInp);

  Value *n = f->getArg(0);
  Value *out = &*bbBody->begin();

  inputs.insert(c0);
  inputs.insert(n);
  outputs.insert(out);

  Function *wrapper = createHelper(
      inputs, outputs, blocks, *bbHeader, *bbEntry, *bbExit, *oa, vmap, *m,
      ".test", /*reattachBlocks=*/SmallBBSet(),
      /*taskResumeBlocks=*/SmallBBSet(), /*sharedEHEntries=*/SmallBBSet(),
      /*oldUnwind=*/nullptr, /*unreachableExits=*/SmallBBSet(),
      /*typeMapper=*/nullptr, mat.get());

  EXPECT_EQ(wrapper->getName(), "f.outline_header.test");
  EXPECT_EQ(wrapper->getReturnType(), Type::getVoidTy(ctx));
  EXPECT_EQ(wrapper->arg_size(), 3U);
  EXPECT_EQ(wrapper->getArg(0)->getName(), "");
  EXPECT_EQ(wrapper->getArg(1)->getName(), "n");
  EXPECT_EQ(wrapper->getArg(2)->getName(), "out");

  // One of the inputs to the function is a constant. It must not map to an
  // argument. It may get mapped to itself since it will be used in the blocks
  // being outlined.
  EXPECT_EQ(vmap.lookup(c0), c0);

  // We don't support exceptions in Kitsune, so we don't test that functionality
  // which has been inherited from tapir.
}

const StringRef funcPropsInp = R"(
define dso_local protected coldcc void @f(i64 %n) #0 section "customsec" {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %header, !llvm.loop !0

exit:
  ret void
}

attributes #0 = { noreturn nounwind optnone }

!0 = distinct !{!0, !1}
!1 = !{!"tapir.loop.target", i32 512}
)";

TEST_F(KitOutlining, funcProps) {
  setup(funcPropsInp);

  Value *n = f->getArg(0);

  inputs.insert(c0);
  inputs.insert(n);

  Function *wrapper = createHelper(
      inputs, outputs, blocks, *bbHeader, *bbEntry, *bbExit, *oa, vmap, *m,
      ".test", /*reattachBlocks=*/SmallBBSet(),
      /*taskResumeBlocks=*/SmallBBSet(), /*sharedEHEntries=*/SmallBBSet(),
      /*oldUnwind=*/nullptr, /*unreachableExits=*/SmallBBSet(),
      /*typeMapper=*/nullptr, mat.get());

  // These attributes are present in the parent function.
  EXPECT_EQ(wrapper->getSection(), "customsec");
  EXPECT_EQ(wrapper->getVisibility(), GlobalValue::ProtectedVisibility);
  EXPECT_EQ(wrapper->getCallingConv(), CallingConv::Cold);
  EXPECT_TRUE(wrapper->isDSOLocal());
  EXPECT_TRUE(wrapper->hasFnAttribute(Attribute::NoReturn));
  EXPECT_TRUE(wrapper->hasFnAttribute(Attribute::NoUnwind));
  EXPECT_TRUE(wrapper->hasFnAttribute(Attribute::OptimizeNone));

  // These attributes are not present in the parent function.
  EXPECT_EQ(wrapper->getUnnamedAddr(), GlobalValue::UnnamedAddr::None);
  EXPECT_FALSE(wrapper->hasFnAttribute(Attribute::NoFree));
  EXPECT_FALSE(wrapper->hasFnAttribute(Attribute::NoInline));
  EXPECT_FALSE(wrapper->hasFnAttribute(Attribute::UWTable));
  EXPECT_FALSE(wrapper->hasFnAttribute(Attribute::WillReturn));

  EXPECT_FALSE(wrapper->hasPersonalityFn());
  EXPECT_FALSE(wrapper->hasPrefixData());
  EXPECT_FALSE(wrapper->hasPrologueData());
}

const StringRef argPropsInp = R"(
define i64 @f(ptr nonnull %a, ptr align 16 dereferenceable(32) %b, i64 noundef returned %n) #0 {
entry:
  %sr = call token @llvm.syncregion.start()
  %dec = sub i64 %n, 1
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(ptr %a, ptr %b, i64 %dec, i64 %i)
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %header, !llvm.loop !0

exit:
  ret i64 %n
}

declare void @ext(ptr, ptr, i64, i64)

attributes #0 = { memory(readwrite) }

!0 = distinct !{!0, !1}
!1 = !{!"tapir.loop.target", i32 512}
)";

TEST_F(KitOutlining, argProps) {
  setup(argPropsInp);

  Value *dec = cast<Instruction>(sr)->getNextNode();
  Value *a = f->getArg(0);
  Value *b = f->getArg(1);
  Value *n = f->getArg(2);

  inputs.insert(c0);
  inputs.insert(a);
  inputs.insert(b);
  inputs.insert(dec);
  inputs.insert(n);

  Function *wrapper = createHelper(
      inputs, outputs, blocks, *bbHeader, *bbEntry, *bbExit, *oa, vmap, *m,
      ".test", /*reattachBlocks=*/SmallBBSet(),
      /*taskResumeBlocks=*/SmallBBSet(), /*sharedEHEntries=*/SmallBBSet(),
      /*oldUnwind=*/nullptr, /*unreachableExits=*/SmallBBSet(),
      /*typeMapper=*/nullptr, mat.get());

  EXPECT_TRUE(f->hasFnAttribute(Attribute::Memory));
  EXPECT_FALSE(wrapper->hasFnAttribute(Attribute::Memory));

  Argument *wa = getArgNamed("a", *wrapper);
  EXPECT_TRUE(wa->hasAttribute(Attribute::NonNull));
  EXPECT_EQ(wa->getParamAlign(), 1U);
  EXPECT_EQ(wa->getAttributes().getNumAttributes(), 2U);

  Argument *wb = getArgNamed("b", *wrapper);
  EXPECT_FALSE(wb->hasAttribute(Attribute::NonNull));
  EXPECT_EQ(wb->getParamAlign(), 16U);
  EXPECT_EQ(wb->getDereferenceableBytes(), 32U);
  EXPECT_EQ(wb->getAttributes().getNumAttributes(), 2U);

  Argument *wdec = getArgNamed("dec", *wrapper);
  EXPECT_EQ(wdec->getAttributes().getNumAttributes(), 0U);

  // If the source argument had a "returned" attribute, it should have been
  // removed from the corresponding attribute in the wrapper function.
  Argument *wn = getArgNamed("n", *wrapper);
  EXPECT_TRUE(wn->hasAttribute(Attribute::NoUndef));
  EXPECT_FALSE(wn->hasAttribute(Attribute::Returned));
  EXPECT_EQ(wn->getAttributes().getNumAttributes(), 1U);
}

const StringRef retPropsInp = R"(
define noalias nonnull ptr @f(ptr returned %a, i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %header, !llvm.loop !0

exit:
  ret ptr %a
}

!0 = distinct !{!0, !1}
!1 = !{!"tapir.loop.target", i32 512}
)";

TEST_F(KitOutlining, retProps) {
  setup(retPropsInp);

  Value *n = f->getArg(1);

  inputs.insert(c0);
  inputs.insert(n);

  Function *wrapper = createHelper(
      inputs, outputs, blocks, *bbHeader, *bbEntry, *bbExit, *oa, vmap, *m,
      ".test", /*reattachBlocks=*/SmallBBSet(),
      /*taskResumeBlocks=*/SmallBBSet(), /*sharedEHEntries=*/SmallBBSet(),
      /*oldUnwind=*/nullptr, /*unreachableExits=*/SmallBBSet(),
      /*typeMapper=*/nullptr, mat.get());

  // Attributes from the return type of the source function should not be
  // present on the wrapper function.
  EXPECT_TRUE(f->hasRetAttribute(Attribute::NoAlias));
  EXPECT_TRUE(f->hasRetAttribute(Attribute::NonNull));
  EXPECT_FALSE(wrapper->hasRetAttribute(Attribute::NoAlias));
  EXPECT_FALSE(wrapper->hasRetAttribute(Attribute::NonNull));
}

const StringRef funcPropsGlobalInp = R"(
@personality = global i8 0
@prefix = global i8 0
@prologue = global i8 0

define void @f(i64 %n) prefix ptr @prefix prologue ptr @prologue personality ptr @personality {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %header, !llvm.loop !0

exit:
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"tapir.loop.target", i32 512}
)";

TEST_F(KitOutlining, funcPropsGlobal) {
  setup(funcPropsGlobalInp);

  GlobalValue *personality = m->getNamedGlobal("personality");
  GlobalValue *prefix = m->getNamedGlobal("prefix");

  Value *n = f->getArg(0);

  inputs.insert(c0);
  inputs.insert(n);

  Function *wrapper = createHelper(
      inputs, outputs, blocks, *bbHeader, *bbEntry, *bbExit, *oa, vmap, *m,
      ".test", /*reattachBlocks=*/SmallBBSet(),
      /*taskResumeBlocks=*/SmallBBSet(), /*sharedEHEntries=*/SmallBBSet(),
      /*oldUnwind=*/nullptr, /*unreachableExits=*/SmallBBSet(),
      /*typeMapper=*/nullptr, mat.get());

  EXPECT_EQ(wrapper->getPersonalityFn(), personality);
  EXPECT_EQ(wrapper->getPrefixData(), prefix);

  // The prologue is always removed from the wrapper function.
  EXPECT_FALSE(wrapper->hasPrologueData());
}

const StringRef vecNoAttrInp = R"(
define void @f(<4 x i64> %vec, i64 %n) {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(<4 x i64> %vec)
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %header, !llvm.loop !0

exit:
  ret void
}

declare void @ext(<4 x i64> %vec)

!0 = distinct !{!0, !1}
!1 = !{!"tapir.loop.target", i32 512}
)";

TEST_F(KitOutlining, vecNoAttrInp) {
  setup(vecNoAttrInp);

  Value *vec = f->getArg(0);
  Value *n = f->getArg(1);

  inputs.insert(c0);
  inputs.insert(vec);
  inputs.insert(n);

  Function *wrapper = createHelper(
      inputs, outputs, blocks, *bbHeader, *bbEntry, *bbExit, *oa, vmap, *m,
      ".test", /*reattachBlocks=*/SmallBBSet(),
      /*taskResumeBlocks=*/SmallBBSet(), /*sharedEHEntries=*/SmallBBSet(),
      /*oldUnwind=*/nullptr, /*unreachableExits=*/SmallBBSet(),
      /*typeMapper=*/nullptr, mat.get());

  EXPECT_FALSE(f->hasFnAttribute("min-legal-vector-width"));
  EXPECT_FALSE(wrapper->hasFnAttribute("min-legal-vector-width"));
}

const StringRef vecAttrInp = R"(
define void @f(<4 x i64> %vec, i64 %n) #0 {
entry:
  %sr = call token @llvm.syncregion.start()
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc, %latch ]
  detach within %sr, label %body, label %latch

body:
  call void @ext(<4 x i64> %vec)
  reattach within %sr, label %latch

latch:
  %inc = add i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %header, !llvm.loop !0

exit:
  ret void
}

declare void @ext(<4 x i64> %vec)

attributes #0 = { "min-legal-vector-width"="128" }

!0 = distinct !{!0, !1}
!1 = !{!"tapir.loop.target", i32 512}
)";

TEST_F(KitOutlining, vecAttrInp) {
  setup(vecAttrInp);

  Value *vec = f->getArg(0);
  Value *n = f->getArg(1);

  inputs.insert(c0);
  inputs.insert(vec);
  inputs.insert(n);

  Function *wrapper = createHelper(
      inputs, outputs, blocks, *bbHeader, *bbEntry, *bbExit, *oa, vmap, *m,
      ".test", /*reattachBlocks=*/SmallBBSet(),
      /*taskResumeBlocks=*/SmallBBSet(), /*sharedEHEntries=*/SmallBBSet(),
      /*oldUnwind=*/nullptr, /*unreachableExits=*/SmallBBSet(),
      /*typeMapper=*/nullptr, mat.get());

  StringRef a = "min-legal-vector-width";
  EXPECT_TRUE(f->hasFnAttribute(a));
  EXPECT_TRUE(wrapper->hasFnAttribute(a));
  EXPECT_EQ(fromString<unsigned>(f->getFnAttribute(a).getValueAsString()),
            256U);
  EXPECT_EQ(fromString<unsigned>(wrapper->getFnAttribute(a).getValueAsString()),
            256U);
}

} // namespace
