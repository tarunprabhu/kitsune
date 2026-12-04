// RUN: %kitxx --tapir=nolo -S -emit-llvm -o - %s | FileCheck %s

#include <kitsune.h>

// CHECK-LABEL: @reduce_f32
// CHECK: %[[R:.+]] = alloca float
// CHECK-NEXT: %[[V:.+]] = load float, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 22, ptr %[[R]], float %[[V]], i32 0, i32 4,
// CHECK-SAME: float f0x7F7FFFFF)
extern "C" void reduce_f32() {
  float r;
  __kitsune_reduce(&r, KIT_MINIMUM_NUM, r);
}

// CHECK-LABEL: @reduce_f64
// CHECK: %[[R:.+]] = alloca double
// CHECK-NEXT: %[[V:.+]] = load double, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 22, ptr %[[R]], double %[[V]], i32 0, i32 8,
// CHECK-SAME: double f0x7FEFFFFFFFFFFFFF)
extern "C" void reduce_f64() {
  double r;
  __kitsune_reduce(&r, KIT_MINIMUM_NUM, r);
}
