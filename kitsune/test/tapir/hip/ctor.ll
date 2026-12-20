; Check that the global ctor calls the appropriate functions in Kitsune's
; runtime depending on the command line arguments passed.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -passes='kit-ctors' -S \
; RUN:     | FileCheck %s -check-prefixes=COMMON,XNACK,NOYLAUNCH
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -passes='kit-ctors' -S \
; RUN:           --tapir-hip-xnack=on \
; RUN:     | FileCheck %s -check-prefixes=COMMON,XNACK,NOYLAUNCH
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -passes='kit-ctors' -S \
; RUN:           --tapir-hip-xnack=off \
; RUN:     | FileCheck %s -check-prefixes=COMMON,NOXNACK,NOYLAUNCH
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -passes='kit-ctors' -S \
; RUN:           --tapir-hip-xnack=any \
; RUN:     | FileCheck %s -check-prefixes=COMMON,NOXNACK,NOYLAUNCH
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -passes='kit-ctors' -S \
; RUN:           --hipabi-y-launch \
; RUN:     | FileCheck %s -check-prefixes=COMMON,XNACK,YLAUNCH
;
; ------------------------------------------------------------------------------
;
; COMMON: @[[DC:.+]] = constant [0 x i8] zeroinitializer
; COMMON-SAME: section ".hip_fatbin"
; COMMON-SAME: !kit.gv ![[MD:[0-9]+]]
;
; COMMON: @[[INITOPTS:.+]] = internal constant [8 x i8]
; COMMON-SAME: c"\04\00\00\00\00\00\00\00"
; COMMON-SAME: section ".kit.rtiopt"
;
; COMMON: @[[BUNDLE:.+]] = internal constant {{.+}} { i32 1212764230, i32 1, ptr @[[DC]], ptr null }
; COMMON-SAME: section ".hipFatBinSegment"
;
; COMMON: @[[HANDLE:.+]] = internal global ptr null
;
; COMMON: @llvm.global_ctors = appending global
; COMMON-SAME: { i32 65535, ptr @[[CTOR:.+]], ptr null }
;
; COMMON: @llvm.global_dtors = appending global
; COMMON-SAME: { i32 65535, ptr @[[DTOR:.+]], ptr null }
;
; COMMON: define internal void @[[CTOR]]()
; COMMON-NEXT: [[ENTRY:.+]]:
; COMMON-NEXT: call void @__kitrt_initialize(ptr @[[INITOPTS]])
; XNACK-NEXT: call void @__kithip_enable_xnack()
; NOXNACK-NOT: call void @__kithip_enable_xnack()
; YLAUNCH-NEXT: call void @__kithip_enable_ylaunch()
; NOYLAUNCH-NOT: call void @__kithip_enable_ylaunch()
; COMMON-NEXT: %[[HC:.+]] = call {{.+}}@llvm.kit.gpu.register.devcode(i32 4, ptr @[[BUNDLE]])
; COMMON-NEXT: store ptr %[[HC]], ptr @[[HANDLE]]
; COMMON-NEXT: br label %[[EXIT:.+]]
; COMMON-EMPTY:
; COMMON-NEXT: [[EXIT]]:
; COMMON-NEXT: ret void
; COMMON: }
;
; COMMON: define internal void @[[DTOR]]()
; COMMON-NEXT: [[ENTRY:.+]]:
; COMMON-NEXT: %[[HD:.+]] = load ptr, ptr @[[HANDLE]]
; COMMON-NEXT: call {{.+}} @llvm.kit.gpu.unregister.devcode(i32 4, ptr %[[HD]])
; COMMON-NEXT: call void @__kitrt_finalize(ptr @[[INITOPTS]])
; COMMON-NEXT: br label %[[EXIT:.+]]
; COMMON-EMPTY:
; COMMON-NEXT: [[EXIT]]:
; COMMON-NEXT: ret void
; COMMON-NEXT: }
;
; COMMON-DAG: ![[MD]] = distinct !{![[MD]], ![[DC:[0-9]+]]}
; COMMON-DAG: ![[DC]] = !{!"kit.gv.device.code", i32 4}
