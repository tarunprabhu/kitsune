! REQUIRES: kitfc
!
! TODO: -Os and -Oz are not supported in flang at the time of writing these
! tests. Those will eventually be supported, at which time this test should be
! updated to include those as well.
!
! This test is intended to check the expected passes are run in the LTO prelink
! pipeline. This requires a tapir loop to be present in the IR produced by the
! frontend. Since we don't yet have this setup for Fortran, the test will fail
! since certain passes will not run.

! XFAIL: *
!
! The Kitsune (Tapir) lowering passes should not be run during the prelink
! phase of LTO, but the non-lowering passes should be run.
!
! -----------------------------------------------------------------------------
!
! RUN: %kitfc -O1 --tapir=serial -c -emit-llvm -o /dev/null %s \
! RUN:     -flto -Xflang -fdebug-pass-manager %sysroot 2>&1 \
! RUN:     | FileCheck %s --check-prefix=O123
!
! RUN: %kitfc -O2 --tapir=serial -c -emit-llvm -o /dev/null %s \
! RUN:     -flto -Xflang -fdebug-pass-manager %sysroot 2>&1 \
! RUN:     | FileCheck %s --check-prefix=O123
!
! RUN: %kitfc -O3 --tapir=serial -c -emit-llvm -o /dev/null %s \
! RUN:     -flto -Xflang -fdebug-pass-manager %sysroot 2>&1 \
! RUN:     | FileCheck %s --check-prefix=O123
!
! -----------------------------------------------------------------------------
!
! ... pipeline early
! O123:        Running pass:       EarlyVerificationPass
! O123:        Running pass:       AnnotateEarlyPass
!
! ... pipeline prepare
! O123:        Running pass:       InstCombinePass
! O123:        Running pass:       IndVarSimplifyPass
! O123:        Running pass:       IndVarCanonicalizePass
! O123:        Running pass:       SerializePass
! O123:        Running pass:       SecondaryIVEliminationPass
! O123:        Running pass:       GuardLoopPass
! O123:        Running pass:       PrepareTapirLoopsPass
! O123:        Running pass:       LocalizeReductionsPass
! O123:        Running pass:       ComputeReductionStrategyPass
! O123:        Running pass:       LowerIntrinsicsEarlyPass
! O123-NOT:    Running pass:       InstrumentPass
!
! ... pipeline pre-vectorize
! O123:        Running pass:       SecondaryIVEliminationPass
!
! O123-NOT:    Running pass:       SecondaryIVEliminationPass
! O123-NOT:    Running pass:       SerializePass
! O123-NOT:    Running pass:       PreLowerVerificationPass
! O123-NOT:    Running pass:       AnnotatePreLowerPass
! O123-NOT:    Running pass:       TapirLoopNormalizePass
! O123-NOT:    Running pass:       TaskSpawningPass
! O123-NOT:    Running pass:       LoopSpawningPass
! O123-NOT:    Running pass:       HoistAllocasPass
! O123-NOT:    Running pass:       EmbHoistAllocasPass
! O123-NOT:    Running pass:       TapirToTargetPass
! O123-NOT:    Running pass:       PrefetchForDevicePass
! O123-NOT:    Running pass:       EmbSimplifyPass
! O123-NOT:    Running pass:       EmbLowerIntrinsicsPass
! O123-NOT:    Running pass:       EmbDeadWarpIntrinsicEliminationPass
! O123-NOT:    Running pass:       EmbLowerIntrinsicsPass
! O123-NOT:    Running pass:       EmbResolveLibDeviceCallsPass
! O123-NOT:    Running pass:       EmbPreparePass
! O123-NOT:    Running pass:       EmbLinkLibDeviceBitcodePass
! O123-NOT:    Running pass:       EmbOptimizePass
! O123-NOT:    Running pass:       RecomputeKernelPropertiesPass
! O123-NOT:    Running pass:       GenerateCtorsPass
! O123-NOT:    Running pass:       LowerRuntimeIntrinsicsPass
!
! -----------------------------------------------------------------------------
! The instrumentation pass will only run if instrumentation is explicitly
! enabled.
!
! RUN: %kitfc -O1 --tapir=serial -c -emit-llvm -o /dev/null %s \
! RUN:     --kit-instr=generic \
! RUN:     -flto -Xflang -fdebug-pass-manager 2>&1 \
! RUN:     | FileCheck %s --check-prefix=INSTR
!
! RUN: %kitfc -O2 --tapir=serial -c -emit-llvm -o /dev/null %s \
! RUN:     --kit-instr=generic \
! RUN:     -flto -Xflang -fdebug-pass-manager 2>&1 \
! RUN:     | FileCheck %s --check-prefix=INSTR
!
! RUN: %kitfc -O3 --tapir=serial -c -emit-llvm -o /dev/null %s \
! RUN:     --kit-instr=timer \
! RUN:     -flto -Xflang -fdebug-pass-manager 2>&1 \
! RUN:     | FileCheck %s --check-prefix=INSTR
!
! INSTR:       Running pass:       PrepareTapirLoopsPass
! INSTR:       Running pass:       LocalizeReductionsPass
! INSTR:       Running pass:       LowerIntrinsicsEarlyPass
! INSTR:       Running pass:       InstrumentPass
!
! -----------------------------------------------------------------------------

subroutine f
end subroutine f
