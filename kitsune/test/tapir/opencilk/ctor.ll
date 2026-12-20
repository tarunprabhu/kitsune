; Check that the global ctor calls the appropriate functions in Kitsune's
; runtime depending on the command line options passed.
;
; RUN: opt -passes='kit-ctors' -S %s \
; RUN:     --tapir=opencilk \
; RUN:     --tapir-opencilk-runtime-bc=%S/input/libopencilk-abi.bc \
; RUN:     | FileCheck %s
;
; CHECK: @[[INITOPTS:.+]] = internal constant [8 x i8]
; CHECK-SAME: c"\08\00\00\00\00\00\00\00"
; CHECK-SAME: section ".kit.rtiopt"
;
; CHECK-LABEL: @llvm.global_ctors = appending global
; CHECK-SAME: { i32 65535, ptr @[[CTOR:.+]], ptr null }
;
; CHECK-LABEL: @llvm.global_dtors = appending global
; CHECK-SAME: { i32 65535, ptr @[[DTOR:.+]], ptr null }
;
; CHECK: define internal void @[[CTOR]]()
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: call void @__kitrt_initialize(ptr @[[INITOPTS]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void
; CHECK-NEXT: }
;
; CHECK: define internal void @[[DTOR]]()
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: call void @__kitrt_finalize(ptr @[[INITOPTS]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void
; CHECK-NEXT: }

!kit.module = !{!0}

!0 = distinct !{!0, !1}
!1 = !{!"kit.module.tts", !2}
!2 = !{i32 8}
