// RUN: %kitxx --tapir=nolo -S -emit-llvm -o - %s | FileCheck %s

#include <kitsune.h>

// CHECK-LABEL: @reduce_i8
// CHECK: %[[R:.+]] = alloca i8
// CHECK-NEXT: %[[V:.+]] = load i8, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 24, ptr %[[R]], i8 %[[V]], i32 0, i32 1, i8 -128)
extern "C" void reduce_i8() {
  int8_t r;
  __kitsune_reduce(&r, KIT_MAX, r);
}

// CHECK-LABEL: @reduce_u8
// CHECK: %[[R:.+]] = alloca i8
// CHECK-NEXT: %[[V:.+]] = load i8, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 26, ptr %[[R]], i8 %[[V]], i32 0, i32 1, i8 0)
extern "C" void reduce_u8() {
  uint8_t r;
  __kitsune_reduce(&r, KIT_MAX, r);
}

// CHECK-LABEL: @reduce_i16
// CHECK: %[[R:.+]] = alloca i16
// CHECK-NEXT: %[[V:.+]] = load i16, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 24, ptr %[[R]], i16 %[[V]], i32 0, i32 2, i16 -32768)
extern "C" void reduce_i16() {
  int16_t r;
  __kitsune_reduce(&r, KIT_MAX, r);
}

// CHECK-LABEL: @reduce_u16
// CHECK: %[[R:.+]] = alloca i16
// CHECK-NEXT: %[[V:.+]] = load i16, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 26, ptr %[[R]], i16 %[[V]], i32 0, i32 2, i16 0)
extern "C" void reduce_u16() {
  uint16_t r;
  __kitsune_reduce(&r, KIT_MAX, r);
}

// CHECK-LABEL: @reduce_i32
// CHECK: %[[R:.+]] = alloca i32
// CHECK-NEXT: %[[V:.+]] = load i32, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 24, ptr %[[R]], i32 %[[V]], i32 0, i32 4, i32 -2147483648)
extern "C" void reduce_i32() {
  int32_t r;
  __kitsune_reduce(&r, KIT_MAX, r);
}

// CHECK-LABEL: @reduce_u32
// CHECK: %[[R:.+]] = alloca i32
// CHECK-NEXT: %[[V:.+]] = load i32, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 26, ptr %[[R]], i32 %[[V]], i32 0, i32 4, i32 0)
extern "C" void reduce_u32() {
  uint32_t r;
  __kitsune_reduce(&r, KIT_MAX, r);
}

// CHECK-LABEL: @reduce_i64
// CHECK: %[[R:.+]] = alloca i64
// CHECK-NEXT: %[[V:.+]] = load i64, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 24, ptr %[[R]], i64 %[[V]], i32 0, i32 8, i64 -9223372036854775808)
extern "C" void reduce_i64() {
  int64_t r;
  __kitsune_reduce(&r, KIT_MAX, r);
}

// CHECK-LABEL: @reduce_u64
// CHECK: %[[R:.+]] = alloca i64
// CHECK-NEXT: %[[V:.+]] = load i64, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 26, ptr %[[R]], i64 %[[V]], i32 0, i32 8, i64 0)
extern "C" void reduce_u64() {
  uint64_t r;
  __kitsune_reduce(&r, KIT_MAX, r);
}

// CHECK-LABEL: @reduce_f32
// CHECK: %[[R:.+]] = alloca float
// CHECK-NEXT: %[[V:.+]] = load float, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 16, ptr %[[R]], float %[[V]], i32 0, i32 4,
// CHECK-SAME: float f0x00800000)
extern "C" void reduce_f32() {
  float r;
  __kitsune_reduce(&r, KIT_MAX, r);
}

// CHECK-LABEL: @reduce_f64
// CHECK: %[[R:.+]] = alloca double
// CHECK-NEXT: %[[V:.+]] = load double, ptr %[[R]]
// CHECK-NEXT: call {{.+}} @llvm.kit.reduce{{[^(]+}}
// CHECK-SAME: (i32 0, i32 16, ptr %[[R]], double %[[V]], i32 0, i32 8,
// CHECK-SAME: double f0x0010000000000000)
extern "C" void reduce_f64() {
  double r;
  __kitsune_reduce(&r, KIT_MAX, r);
}
