; Check that the module is correctly updated after compiling embedded bitcode.
; The initializer of the global containing device code should be updated. The
; global containing embedded bitcode should be removed.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-lld=ld.lld -passes='kit-cgdc' -S \
; RUN:     | FileCheck %s
;
; CHECK-NOT: @{{.+}}.bc{{.*}} = constant [{{[0-9]+}} x i8] c"{{.+}}"
; CHECK: @{{.+}}.dc{{.*}} = constant [{{[0-9]+}} x i8] c"{{.+}}", section
; CHECK-SAME: ".hip_fatbin"
; CHECK-SAME: !kit.gv ![[MD:[0-9]+]]
;
; CHECK-DAG: ![[MD]] = distinct !{![[MD]], ![[DC:[0-9]+]]}
; CHECK-DAG: ![[DC]] = !{!"kit.gv.device.code", i32 4}
