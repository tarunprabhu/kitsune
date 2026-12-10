; The emb-lower-intrinsics pass must lower calls to the kit.alloca intrinsic.
; The lowering for GPU-centric tapir targets follows the same code path as that
; for CPU-centric tapir targets. The latter is tested more extensively in
; `kitsune/test/transforms/`, so we simply check that some lowering is carried
; out here.
;
; In this case, the alloca that is added is intentionally not in the address
; space required by AMDGPU. The alloca will be moved to the correct address
; space in a different pass.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt -passes='emb-lower-intrinsics' \
; RUN:     | %kit-mbc -S \
; RUN:     | FileCheck %s
;
; NOTE: We cannot simply check for the absence of @llvm.kit.alloca because the
; intrinsic declaration may not have been removed by the pass.
;
; CHECK-NOT: addrspace(1)
; CHECK-LABEL: @f
; CHECK-NEXT: alloca
; CHECK-NEXT: store
; CHECK-NEXT: load
; CHECK-NEXT: ret
; CHECK-NEXT: }

define float @f() {
  %slot = call ptr @llvm.kit.alloca(i32 4, i32 4, float 1.0)
  %v = load float, ptr %slot
  ret float %v
}
