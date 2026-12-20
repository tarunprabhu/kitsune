; Check that the module is correctly updated after compiling embedded bitcode.
; The initializer of the global containing device code should be updated. The
; global containing embedded bitcode should be removed.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda -passes='kit-cgfb' -S \
; RUN:     | FileCheck %s
;
; CHECK-NOT: @{{.+}}.bc{{.*}} = constant [{{[0-9]+}} x i8] c"{{.+}}"
; CHECK: @{{.+}}.dc{{.*}} = constant [{{[0-9]+}} x i8] c"{{.+}}", section
; CHECK-SAME: ".nv_fatbin"
; CHECK-SAME: !kit.gv ![[MD:[0-9]+]]
;
; CHECK-DAG: ![[MD]] = distinct !{![[MD]], ![[DC:[0-9]+]]}
; CHECK-DAG: ![[DC]] = !{!"kit.gv.device.code", i32 2}
