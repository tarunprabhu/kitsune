add_llvm_component_library(LLVMKitCodeGen
  CGAMD.cpp
  CGDC.cpp
  CGDeviceCode.cpp
  CGNV.cpp
  EmbModuleLegacyPass.cpp
  LowerIntrinsics.cpp
  StripKitAddrSpaces.cpp

  DEPENDS
  intrinsics_gen
  kitsune_generated

  LINK_COMPONENTS
  Analysis
  Core
  KitAnalysis
  KitCore
  KitSupport
  Support
)
