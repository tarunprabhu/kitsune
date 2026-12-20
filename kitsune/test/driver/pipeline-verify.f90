! REQUIRES: kitfc

! Check that verifiers are run at appropriate times in the pass pipeline if
! requested:
!
! ------------------------------------------------------------------------------
! RUN: not %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -mllvm --kit-verify=never 2>&1 \
! RUN:     | FileCheck -check-prefixes=ERROR %s
!
! ERROR: Cannot find option named 'never'
!
! ------------------------------------------------------------------------------
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
!
! ------------------------------------------------------------------------------
! NOTE: In the test with --kit-verify=passes, the --check-prefixes option must
! contain the prefix for a pipeline only if the pipeline contains at least one
! pass.
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=passes 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,PASSES,EARLY,PREPARE,PRE-VECTORIZE,PRE-SPAWNING,SPAWNING,POST-SPAWNING,POST-TAPIR,CODEGEN %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=pipelines 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,EARLY,PREPARE,PRE-VECTORIZE,PRE-TAPIR,PRE-SPAWNING,SPAWNING,POST-SPAWNING,POST-TAPIR,CODEGEN %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=early 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,EARLY %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=prepare 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,PREPARE %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=pre-vectorize 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,PRE-VECTORIZE %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=pre-tapir 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,PRE-TAPIR %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=pre-spawning 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,PRE-SPAWNING %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=spawning 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,SPAWNING %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=post-spawning 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,POST-SPAWNING %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=before-post-tapir 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,BEFORE-POST-TAPIR %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=post-tapir 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,POST-TAPIR %s
!
! RUN: %kitfc -O1 --tapir=serial --kit-instr=timer %s -c -o /dev/null \
! RUN:     -Xflang -fdebug-pass-manager -mllvm -debug-pass=Structure \
! RUN:     -mllvm --kit-verify=codegen 2>&1 \
! RUN:     | FileCheck -check-prefixes=ALL,CODEGEN %s
!
! ------------------------------------------------------------------------------
! ... pipeline early
! ALL:                 Running pass:       EarlyVerificationPass
! ALL:                 Running pass:       AnnotateEarlyPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! EARLY:               Running pass:       VerifierPass
!
! ... pipeline prepare
! ALL:                 Running pass:       InstCombinePass
! ALL:                 Running pass:       IndVarSimplifyPass
! ALL:                 Running pass:       IndVarCanonicalizePass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       SerializePass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       SecondaryIVEliminationPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       GuardLoopPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       PrepareTapirLoopsPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       LocalizeReductionsPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       ComputeReductionStrategyPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       LowerIntrinsicsPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       InstrumentPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PREPARE:             Running pass:       VerifierPass
!
! ... pipeline pre-vectorize
! ALL:                 Running pass:       SecondaryIVEliminationPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PRE-VECTORIZE:       Running pass:       VerifierPass
!
! ... pipeline pre-tapir
! There are no standard pre-tapir passes at this time
! PRE-TAPIR:           Running pass:       VerifierPass
!
! ... pipeline pre-spawning
! ALL:                 Running pass:       SecondaryIVEliminationPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       PreLowerVerificationPass
! ALL:                 Running pass:       AnnotatePreLowerPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       TapirLoopNormalizePass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PRE-SPAWNING:        Running pass:       VerifierPass
!
! ... pipeline spawning
! ALL:                 Running pass:       TaskSpawningPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       LoopSpawningPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! SPAWNING:            Running pass:       VerifierPass
!
! ... pipeline post-spawning
! ALL:                 Running pass:       HoistAllocasPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       EmbHoistAllocasPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! POST-SPAWNING:       Running pass:       VerifierPass
!
! ALL:                 Running pass:       TapirToTargetPass
!
! ... pipeline post-tapir
! BEFORE-POST-TAPIR:   Running pass:       VerifierPass
! ALL:                 Running pass:       HostDevicePrefetchPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       EmbSimplifyPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       EmbLowerIntrinsicsPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       EmbDeadWarpIntrinsicEliminationPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       EmbLowerIntrinsicsPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       EmbResolveLibDeviceCallsPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       EmbPreparePass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       EmbLinkLibDeviceBitcodePass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       EmbOptimizePass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       RecomputeKernelPropertiesPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! PASSES:              Running pass:       VerifierPass
! ALL:                 Running pass:       GenerateCtorsPass
! NOVERIFY-NOT:        Running pass:       VerifierPass
! POST-TAPIR:          Running pass:       VerifierPass
!
! ... pipeline codegen
! ALL:                                     Lower Kitsune intrinsics
! NOVERIFY-NOT:                            Module Verifier
! PASSES-NEXT:                             Module Verifier
! ALL-NEXT:                                Dead Global Elimination
! ALL-NEXT:                                Strip Kitsune address spaces
! NOVERIFY-NOT:                            Module Verifier
! PASSES-NEXT:                             FunctionPass Manager
! PASSES-NEXT:                             Module Verifier
! ALL-NEXT:                                Compile embedded bitcode (Kitsune)
! NOVERIFY-NOT:                            Module Verifier
! CODEGEN-NEXT:                            FunctionPass Manager
! CODEGEN-NEXT:                            Module Verifier
!
! ALL:                                     Module Verifier
!
! ------------------------------------------------------------------------------

! XFAIL: *
! NOTE: This test will only work if there is a tapir loop in the body of
! subroutine f below. Since the full lowering is not yet implemented, this test
! is expected to fail. Once we implement an end-to-end lowering - say of DO
! CONCURRENT loops, this test can be re-enabled.
subroutine f()
end subroutine f
