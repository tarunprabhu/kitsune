; Check that calls to puts are lowered correctly.
;
; We run optimizations after resolving libdevice calls to make things easier to
; check.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls' \
; RUN:     | %kit-mbc \
; RUN:     | opt -O1 -S \
; RUN:     | FileCheck %s
;
; Calls to puts(s) are lowered to the equivalent of printf("%s\n", s). This will
; result in a global variable being created for the format string. The AMDGPU
; printf call construction does not seem to use that global directly, so we
; don't check for its use, just its creation.
;
; CHECK-DAG: @[[FMT:.+]] = private unnamed_addr constant [4 x i8] c"%s\0A\00"
; CHECK-DAG: @[[STR:.+]] = constant [7 x i8] c"Line 1\00"
;
; CHECK-LABEL: @f
; CHECK-NEXT: [[ENTRY:.+]]:
; CHECK-NEXT: call i64 @__ockl_printf_begin(i64 0)
; CHECK-NEXT: call i64 @__ockl_printf_append_string_n
; CHECK-SAME: ptr nonnull @[[FMT]]
; CHECK-NEXT: call i64 @__ockl_printf_append_string_n
; CHECK-SAME: ptr nonnull @[[STR]]
; CHECK-NEXT: ret void

@.str = constant [7 x i8] c"Line 1\00", align 1

declare i32 @puts(ptr)

define void @f() {
entry:
  %call = call i32 @puts(ptr @.str)
  ret void
}
