; Check that the global ctor calls the appropriate functions in Kitsune's
; runtime depending on the command line arguments passed.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -passes='kit-ctors' -S \
; RUN:     | FileCheck %s
;
; CHECK: @[[DC:.+]] = constant [0 x i8] zeroinitializer
; CHECK-SAME: section ".nv_fatbin"
; CHECK-SAME: !kit.gv ![[MD:[0-9]+]]
;
; CHECK: @[[INITOPTS:.+]] = internal constant [8 x i8]
; CHECK-SAME: c"\02\00\00\00\00\00\00\00"
; CHECK-SAME: section ".kit.rtiopt"
;
; CHECK: @[[BUNDLE:.+]] = internal constant
; CHECK-SAME: { i32 1180844977, i32 1, ptr @[[DC]], ptr null }
; CHECK-SAME: section ".nvFatBinSegment"
;
; CHECK: @[[HANDLE:.+]] = internal global ptr null
;
; CHECK: @llvm.global_ctors = appending global
; CHECK-SAME: { i32 65535, ptr @[[CTOR:.+]], ptr null }
;
; CHECK: @llvm.global_dtors = appending global
; CHECK-SAME: { i32 65535, ptr @[[DTOR:.+]], ptr null }
;
; CHECK: define internal void @[[CTOR]]()
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: call void @__kitrt_initialize(ptr @[[INITOPTS]])
; CHECK-DAG: %[[HC:.+]] = call {{.+}}@llvm.kit.gpu.register.devcode(i32 2, ptr @[[BUNDLE]])
; CHECK-NEXT: store ptr %[[HC]], ptr @[[HANDLE]]
; CHECK-NEXT: %[[HC2:.+]] = load ptr, ptr @[[HANDLE]]
; CHECK-NEXT: call void @llvm.kit.gpu.register.devcode.end(i32 2, ptr %[[HC2]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void
; CHECK: }
;
; CHECK: define internal void @[[DTOR]]()
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: %[[HD:.+]] = load ptr, ptr @[[HANDLE]]
; CHECK-NEXT: call {{.+}} @llvm.kit.gpu.unregister.devcode(i32 2, ptr %[[HD]])
; CHECK-NEXT: call void @__kitrt_finalize(ptr @[[INITOPTS]])
; CHECK-NEXT: br label %[[EXIT:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: [[EXIT]]:
; CHECK-NEXT: ret void
; CHECK-NEXT: }
;
; CHECK-DAG: ![[MD]] = distinct !{![[MD]], ![[DC:[0-9]+]]}
; CHECK-DAG: ![[DC]] = !{!"kit.gv.device.code", i32 2}
;
; ----------------------------------------------------------------------------
