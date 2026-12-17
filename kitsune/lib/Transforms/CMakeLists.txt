add_llvm_component_library(LLVMKitTransforms
  AnnotateEarly.cpp
  AnnotatePreLower.cpp
  ComputeReductionStrategy.cpp
  EmbDeadWarpIntrinsicElimination.cpp
  EmbLinkLibDeviceBitcode.cpp
  EmbLowerIntrinsics.cpp
  EmbPrepare.cpp
  EmbPrepareCuda.cpp
  EmbPrepareHip.cpp
  EmbOptimize.cpp
  EmbResolveCallsCuda.cpp
  EmbResolveCallsHip.cpp
  EmbResolveLibDeviceCalls.cpp
  EmbSimplify.cpp
  GenerateCtors.cpp
  GuardLoop.cpp
  HoistAllocas.cpp
  IndVarCanonicalize.cpp
  Instrument.cpp
  LocalizeReductions.cpp
  LoopWrapping.cpp
  LowerGPUIndexIntrinsics.cpp
  LowerGPUMemoryIntrinsics.cpp
  LowerGPUWarpIntrinsics.cpp
  LowerIntrinsics.cpp
  LowerIntrinsicsEarly.cpp
  LowerLaunchIntrinsics.cpp
  LowerMemoryIntrinsics.cpp
  LowerMobileIntrinsics.cpp
  LowerOtherIntrinsics.cpp
  LowerReduceIntrinsics.cpp
  PrefetchForDevice.cpp
  PrepareTapirLoops.cpp
  PrepareTapirLoopsCPU.cpp
  PrepareTapirLoopsGPU.cpp
  RecomputeKernelProperties.cpp
  SecondaryIVElimination.cpp
  Serialize.cpp
  TapirLoopNormalize.cpp
  TaskSpawning.cpp

  DEPENDS
  intrinsics_gen
  kitsune_generated

  # The pass that optimizes embedded modules constructs a private pass pipeline
  # and runs a standard sequence of optimization passes on the module. This
  # requires a PassBuilder which is provided by libLLVMPasses. However,
  # libLLVMPasses requires this library, libLLVMKitTransforms, to instantiate
  # the passes when constructing the pass pipeline, thus resulting in a circular
  # dependence.
  #
  #     libLLVMPasses => libLLVMKitTransforms => libLLVMPasses
  #
  LINK_COMPONENTS
  Analysis
  Core
  IRReader
  KitAnalysis
  KitCore
  KitSupport
  Linker
  Passes
  Support
  TargetParser
)

if (CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  target_link_options(LLVMKitTransforms PUBLIC
    LINKER:-U,_clRefineLaunches,-U,_clUseYLaunch)
endif ()
