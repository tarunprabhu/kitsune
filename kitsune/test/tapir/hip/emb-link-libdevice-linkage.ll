; When resolving libdevice functions in the emb-resolve-libdevice-calls pass, a
; declaration of the libdevice function is added into the device module. At this
; time, the linkage of the function is changed to be external. When the
; definitions of the functions are provided in the emb-link-libdevice-bitcode pass,
; these linkages should be overridden with those in the libdevice module.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip --tapir-hip-arch=gfx90c \
; RUN:           --tapir-hip-runtime-bcs=%S/input/libdevice.ll \
; RUN:           -passes='emb-resolve-libdevice-calls,emb-link-libdevice-bitcode' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; CHECK-DAG: define linkonce_odr protected {{.*}}float @__ocml_j0_f32
; CHECK-DAG: define linkonce_odr hidden {{.*}}double @__ocml_sqrt_f64

declare float @j0f(float)
declare double @sqrt(double)

define void @f(float %x, double %y) {
  %call1 = call float @j0f(float %x)
  %call2 = call double @sqrt(double %y)
  ret void
}
