; Check that specifying explicit optimization levels produces an appropriate
; pipeline. This does not attempt to be very thorough. It simply checks that
; the various optimization levels produce "reasonably different" pipelines.
;
; The Kitsune post-tapir passes should not be run, but the mandatory passes
; should always be run.
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -disable-output -passes='emb-optimize' \
; RUN:           -emb-print-pipeline-passes -emb-O0 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=COMMON,O0
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -disable-output -passes='emb-optimize' \
; RUN:           -emb-print-pipeline-passes -emb-O1 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=COMMON,O1
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -disable-output -passes='emb-optimize' \
; RUN:           -emb-print-pipeline-passes -emb-O2 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=COMMON,O2
;
; RUN: %kit-enc --tapir=hip %s \
; RUN:     | opt --tapir=hip -disable-output -passes='emb-optimize' \
; RUN:           -emb-print-pipeline-passes -emb-O3 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=COMMON,O3
;
; COMMON: AMDGPUPrintfRuntimeBindingPass
; O0-NOT: LoopUnrollPass
; O1-SAME: LoopUnrollPass<O1>
; O2-SAME: LoopUnrollPass<O2>
; O3-SAME: LoopUnrollPass<O3>
; COMMON-NOT: EmbResolveLibDeviceCalls
; COMMON-NOT: GenerateCtors
; COMMON-SAME: GlobalDCEPass
; COMMON-SAME: VerifierPass
