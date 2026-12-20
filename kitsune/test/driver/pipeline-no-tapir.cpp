// If the --tapir argument is not given, none of Kitsune's passes should run.
//
// RUN: %kitxx -O0 -c -emit-llvm -o /dev/null %s \
// RUN:     -Xclang -fdebug-pass-manager -mllvm -debug-pass=Structure 2>&1 \
// RUN:     | FileCheck %s
//
// RUN: %kitxx -O1 -c -emit-llvm -o /dev/null %s \
// RUN:     -Xclang -fdebug-pass-manager -mllvm -debug-pass=Structure 2>&1 \
// RUN:     | FileCheck %s
//
// RUN: %kitxx -O2 -c -emit-llvm -o /dev/null %s \
// RUN:     -Xclang -fdebug-pass-manager -mllvm -debug-pass=Structure 2>&1 \
// RUN:     | FileCheck %s
//
// RUN: %kitxx -O3 -c -emit-llvm -o /dev/null %s \
// RUN:     -Xclang -fdebug-pass-manager -mllvm -debug-pass=Structure 2>&1 \
// RUN:     | FileCheck %s
//
// RUN: not %kitxx -Os -c -emit-llvm -o /dev/null %s \
// RUN:     -Xclang -fdebug-pass-manager -mllvm -debug-pass=Structure 2>&1 \
// RUN:     | FileCheck %s --check-prefix ERROR
//
// RUN: not %kitxx -Oz -c -emit-llvm -o /dev/null %s \
// RUN:     -Xclang -fdebug-pass-manager -mllvm -debug-pass=Structure 2>&1 \
// RUN:     | FileCheck %s --check-prefix ERROR
//
// CHECK-NOT:  Running pass:       EarlyVerificationPass
// CHECK-NOT:  Running pass:       AnnotateEarlyPass
// CHECK-NOT:  Running pass:       IndVarCanonicalizePass
// CHECK-NOT:  Running pass:       SerializePass
// CHECK-NOT:  Running pass:       SecondaryIVEliminationPass
// CHECK-NOT:  Running pass:       PrepareTapirLoopsPass
// CHECK-NOT:  Running pass:       LocalizeReductionsPass
// CHECK-NOT:  Running pass:       ComputeReductionStrategyPass
// CHECK-NOT:  Running pass:       LowerIntrinsicsPass
// CHECK-NOT:  Running pass:       InstrumentPass
// CHECK-NOT:  Running pass:       SecondaryIVEliminationPass
// CHECK-NOT:  Running pass:       SecondaryIVEliminationPass
// CHECK-NOT:  Running pass:       SerializePass
// CHECK-NOT:  Running pass:       PreLowerVerificationPass
// CHECK-NOT:  Running pass:       AnnotatePreLowerPass
// CHECK-NOT:  Running pass:       TapirLoopNormalizePass
// CHECK-NOT:  Running pass:       TaskSpawningPass
// CHECK-NOT:  Running pass:       LoopSpawningPass
// CHECK-NOT:  Running pass:       HoistAllocasPass
// CHECK-NOT:  Running pass:       EmbHoistAllocasPass
// CHECK-NOT:  Running pass:       TapirToTargetPass
// CHECK-NOT:  Running pass:       HostDevicePrefetchPass
// CHECK-NOT:  Running pass:       EmbSimplifyPass
// CHECK-NOT:  Running pass:       EmbLowerIntrinsicsPass
// CHECK-NOT:  Running pass:       EmbDeadWarpIntrinsicEliminationPass
// CHECK-NOT:  Running pass:       EmbLowerIntrinsicsPass
// CHECK-NOT:  Running pass:       EmbResolveLibDeviceCallsPass
// CHECK-NOT:  Running pass:       EmbPreparePass
// CHECK-NOT:  Running pass:       EmbLinkLibDeviceBitcodePass
// CHECK-NOT:  Running pass:       EmbOptimizePass
// CHECK-NOT:  Running pass:       RecomputeKernelPropertiesPass
// CHECK-NOT:  Running pass:       GenerateCtorsPass
// CHECK-NOT:                      Lower Kitsune intrinsics
// CHECK-NOT:                      Strip Kitsune address spaces
// CHECK-NOT:                      Compile embedded bitcode (Kitsune)

// ERROR: unsupported optimization level '-O{{[sz]}}'
