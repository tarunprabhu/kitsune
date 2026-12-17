; Check that calls to kit.alloca intrinsic are lowered correctly.
;
; RUN: opt -passes='kit-lower-intrinsics<early>' -S %s | FileCheck %s

; CHECK-LABEL: @scalar
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: br label %[[BB:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BB]]:
; CHECK-NEXT: %[[SLOT:.+]] = alloca float
; CHECK-NEXT: %[[DUMMY:.+]] = call float @extf(ptr null)
; CHECK-NEXT: store float 1.000000e+00, ptr %[[SLOT]]
; CHECK-NEXT: %[[V:.+]] = call float @extf(ptr %[[SLOT]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret float %[[V]]
define float @scalar() {
entry:
  br label %bb

bb:
  %dummy = call float @extf(ptr null)
  %slot = call noalias ptr @llvm.kit.alloca(i32 1024, i32 4, float 1.0)
  %v = call float @extf(ptr %slot)
  br label %exit

exit:
  ret float %v
}

; CHECK-LABEL: @pointer
; CHECK-SAME: ptr %[[INIT:[^)]+]]
; CHECK-NEXT: %[[SLOT:.+]] = alloca [48 x i8]
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i32(ptr %[[SLOT]], ptr %[[INIT]], i32 48, i1 false)
; CHECK-NEXT: %[[ADDR:.+]] = getelementptr i32, ptr %[[SLOT]]
; CHECK-NEXT: %[[V:.+]] = load i32, ptr %[[ADDR]]
; CHECK-NEXT: ret i32 %[[V]]
define i32 @pointer(ptr %init) {
  %slot = call noalias ptr @llvm.kit.alloca(i32 512, i32 48, ptr %init)
  %addr = getelementptr i32, ptr %slot, i32 36
  %v = load i32, ptr %addr
  ret i32 %v
}

; CHECK-LABEL: @multiple
; CHECK-SAME: ptr %[[BOGUS:[^)]+]]
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: br label %[[BB:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[BB]]:
; CHECK-NEXT: %[[SLOT1:.+]] = alloca [16 x i8]
; CHECK-NEXT: %[[SLOT2:.+]] = alloca double
; CHECK-NEXT: %[[DUMMY:.+]] = call float @extf(ptr %[[BOGUS]])
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i32(ptr %[[SLOT1]], ptr null, i32 16, i1 false)
; CHECK-NEXT: %[[INIT:.+]] = call double @extg(ptr %[[SLOT1]])
; CHECK-NEXT: store double %[[INIT]], ptr %[[SLOT2]]
; CHECK-NEXT: %[[ADDR:.+]] = getelementptr double, ptr %[[SLOT2]], i64 0
; CHECK-NEXT: %[[V2:.+]] = load double, ptr %[[ADDR]]
; CHECK-NEXT: %[[V1:.+]] = load double, ptr %[[SLOT1]]
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: %[[RES:.+]] = fadd double %[[V1]], %[[V2]]
; CHECK-NEXT: ret double %[[RES]]
define double @multiple(ptr %bogus) {
entry:
  br label %bb

bb:
  %dummy = call float @extf(ptr %bogus)
  %slot1 = call noalias ptr @llvm.kit.alloca(i32 1024, i32 16, ptr null)
  %init = call double @extg(ptr %slot1)
  %slot2 = call noalias ptr @llvm.kit.alloca(i32 1, i32 8, double %init)
  %addr = getelementptr double, ptr %slot2, i64 0
  %v2 = load double, ptr %addr
  %v1 = load double, ptr %slot1
  br label %exit

exit:
  %res = fadd double %v1, %v2
  ret double %res
}

; Calls with a GPU-centric tapir target are not lowered during early intrinsic
; lowering.
;
; CHECK-LABEL: @gpualloc
; CHECK-NEXT: call ptr @llvm.kit.alloca.i16(i32 2, i32 2, i16 -1)
; CHECK-NEXT: call ptr @llvm.kit.alloca.i8(i32 4, i32 1, i8 65)
define void @gpualloc() {
  %ptr2 = call ptr @llvm.kit.alloca(i32 2, i32 2, i16 -1)
  %ptr4 = call ptr @llvm.kit.alloca(i32 4, i32 1, i8 65)
  ret void
}

declare float @extf(ptr)
declare float @extg(ptr)
