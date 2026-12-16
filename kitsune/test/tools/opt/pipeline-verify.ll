; Check that verifiers are run at appropriate times in the pass pipeline if
; requested:
;
; ------------------------------------------------------------------------------
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:      %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; ------------------------------------------------------------------------------
; NOTE: In the test with --kit-verify=passes, the --check-prefixes option must
; contain the prefix for a pipeline only if the pipeline contains at least one
; pass.
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=passes %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,PASSES,EARLY,PREPARE,PRE-VECTORIZE,PRE-SPAWNING,SPAWNING,POST-SPAWNING,POST-TAPIR %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=pipelines %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,EARLY,PREPARE,PRE-VECTORIZE,PRE-TAPIR,PRE-SPAWNING,SPAWNING,POST-SPAWNING,POST-TAPIR %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=early %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,EARLY %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=prepare %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,PREPARE %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=pre-vectorize %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,PRE-VECTORIZE %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=pre-tapir %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,PRE-TAPIR %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=pre-spawning %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,PRE-SPAWNING %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=spawning %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,SPAWNING %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=post-spawning %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,POST-SPAWNING %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=before-post-tapir %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,BEFORE-POST-TAPIR %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=post-tapir %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,POST-TAPIR %s
;
; RUN: opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     --kit-verify=codegen %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; ------------------------------------------------------------------------------
; RUN: not opt -O1 --tapir=serial -debug-pass-manager --kit-instr=timer \
; RUN:     -kit-verify=never %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ERROR %s
;
; ------------------------------------------------------------------------------

; ... pipeline early
; ALL:                 Running pass:       EarlyVerificationPass
; ALL:                 Running pass:       AnnotateEarlyPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; EARLY:               Running pass:       VerifierPass
;
; ... pipeline prepare
; ALL:                 Running pass:       InstCombinePass
; ALL:                 Running pass:       IndVarSimplifyPass
; ALL:                 Running pass:       IndVarCanonicalizePass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       SerializePass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       SecondaryIVEliminationPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       GuardLoopPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       PrepareTapirLoopsPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       LocalizeReductionsPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       ComputeReductionStrategyPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       LowerIntrinsicsEarlyPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       InstrumentPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PREPARE:             Running pass:       VerifierPass
;
; ... pipeline pre-vectorize
; ALL:                 Running pass:       SecondaryIVEliminationPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PRE-VECTORIZE:       Running pass:       VerifierPass
;
; ... pipeline pre-tapir
; There are no standard pre-tapir passes at this time
; PRE-TAPIR:           Running pass:       VerifierPass
;
; ... pipeline pre-spawning
; ALL:                 Running pass:       SecondaryIVEliminationPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       SerializePass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       PreLowerVerificationPass
; ALL:                 Running pass:       AnnotatePreLowerPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       TapirLoopNormalizePass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PRE-SPAWNING:        Running pass:       VerifierPass
;
; ... pipeline spawning
; ALL:                 Running pass:       TaskSpawningPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       LoopSpawningPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; SPAWNING:            Running pass:       VerifierPass
;
; ... pipeline post-spawning
; ALL:                 Running pass:       HoistAllocasPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       EmbHoistAllocasPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; POST-SPAWNING:       Running pass:       VerifierPass
;
; ALL:                 Running pass:       TapirToTargetPass
;
; ... pipeline post-tapir
; BEFORE-POST-TAPIR:   Running pass:       VerifierPass
; ALL:                 Running pass:       PrefetchForDevicePass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       EmbSimplifyPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       EmbLowerIntrinsicsPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       EmbDeadWarpIntrinsicEliminationPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       EmbLowerIntrinsicsPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       EmbResolveLibDeviceCallsPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       EmbPreparePass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       EmbLinkLibDeviceBitcodePass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       EmbOptimizePass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       RecomputeKernelPropertiesPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; PASSES:              Running pass:       VerifierPass
; ALL:                 Running pass:       GenerateCtorsPass
; NOVERIFY-NOT:        Running pass:       VerifierPass
; POST-TAPIR:          Running pass:       VerifierPass
;
; ALL:                 Running pass:       VerifierPass
; ALL:                 Running pass:       BitcodeWriterPass

; ERROR: Cannot find option named 'never'

define i32 @f(i32 %argc, ptr %argv) {
entry:
  %syncreg = tail call token @llvm.syncregion.start()
  %n = sext i32 %argc to i64
  br label %header

header:
  %i = phi i64 [ 0, %entry ], [ %inc.i, %latch ]
  detach within %syncreg, label %body, label %latch

body:
  call void @ext(i64 %i)
  reattach within %syncreg, label %latch

latch:
  %inc.i = add i64 %i, 1
  %cmp = icmp eq i64 %inc.i, %n
  br i1 %cmp, label %exit, label %header, !llvm.loop !0

exit:
  sync within %syncreg, label %end

end:
  ret i32 0
}

declare void @ext(i64)

!0 = distinct !{!0, !1, !2, !3}
!1 = !{!"tapir.loop.target", i32 1}
!2 = !{!"tapir.loop.spawn.strategy", i32 1}
!3 = !{!"tapir.loop.lowering.enabled"}
