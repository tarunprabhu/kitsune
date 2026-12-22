//===- Diagnostics.td - Kitsune-specific diagnostics -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the diagnostics that Kitsune may emit from the middle-end
//
//===----------------------------------------------------------------------===//

// Base class indicating the severity of a diagnostic. Each instance of this
// class represents a different severity.
class Severity;

// A note. This is intended to add additional information to a previously
// emitted diagnostic - usually a remark.
def SNote : Severity;

// A remark. This is used to indicate the result of an analysis or
// transformation performed by Kitsune.
def SRemark : Severity;

// A warning.
def SWarn : Severity;

// An error.
def SErr : Severity;

// A diagnostic message.
class Diag<Severity SevParam, string MsgParam> {
  // The severity of the diagnostic.
  Severity Sev = SevParam;

  // The message that this diagnostic emits. This may be a format string that
  // follows the grammar supported by llvm::formatv.
  string Msg = MsgParam;
}

// Base class for all errors.
class Error<string Msg> : Diag<SErr, Msg>;

// Base class for all warnings.
class Warning<string Msg> : Diag<SWarn, Msg>;

// Base class for all remarks.
class Remark<string Msg> : Diag<SRemark, Msg>;

// Base class for all notes.
class Note<string Msg> : Diag<SNote, Msg>;


// -------------------------- Kitsune-specific errors --------------------------
//
// Although not strictly required, the names of all errors should be prefixed
// with Err.

def ErrAttrAdd
  : Error<"cannot add attribute '{}' without values">;

def ErrAttrMissing
  : Error<"missing required attribute '{}'">;

def ErrAttrNotCompatible
  : Error<"attribute '{}': not compatible with '{}'">;

def ErrAttrValueNotInRange
  : Error<"attribute '{}': value '{}' not in range [{},{}]">;

def ErrAttrBadValues
  : Error<"attribute '{}': incorrect value count '{}' (expecting '{}')">;

def ErrAttrBadValue
  : Error<"attribute '{}': invalid value. {}">;

def ErrAttrBadValueAt
  : Error<"attribute '{}': invalid value at index '{}'. {}">;

def ErrAttrNoValue
  : Error<"attribute '{}': missing value of type '{}'">;

def ErrAttrNoValueAt
  : Error<"attribute '{}': missing value of type '{}' at index '{}'">;

def ErrAttrGlobalNoName
  : Error<"global with attribute '{}': missing required name">;

def ErrAttrGlobalBadType
  : Error<"global with attribute '{}': incorrect type">;

def ErrAttrGlobalNoInit
  : Error<"global with attribute '{}': missing required initializer">;

def ErrAttrGlobalBadInit
  : Error<"global with attribute '{}': invalid initializer. {}">;

def ErrAttrInstKind
  : Error<"attribute '{}' not allowed on '{}' instruction">;

def ErrAttrInstLoopTargetMismatch
  : Error<"target attribute mismatch between instruction ('{}') and containing loop ('{}')">;

def ErrTooManyBitCodeGlobals
  : Error<"too many embedded bitcode globals for tapir target '{}'">;

def ErrTooManyDeviceCodeGlobals
  : Error<"too many embedded device code globals for tapir target '{}'">;

def ErrMissingDeviceCodeGlobal
  : Error<"missing device code global for tapir target '{}'">;

def ErrEmbModuleGeneric
  : Error<"embedded module: {}">;

def ErrRequiredPassNotRun
  : Error<"'{}': required pass '{}' has not been run">;

def ErrParseEmbBC
  : Error<"could not parse embedded bitcode in global '{}': {}">;

def ErrParseLLVM
  : Error<"could not parse LLVM file: {}">;

def ErrLinkLLVM
  : Error<"could not link LLVM file: {}">;

def ErrNumUses
  : Error<"incorrect number of uses. Expected {}. Got {}">;

def ErrOptOccurrences
  : Error<"option '--{}' must be provided exactly once">;

def ErrOptValueMissing
  : Error<"option '--{}' requires at least one valid value">;

def ErrOptValueInvalid
  : Error<"option '--{}' has invalid value '{}'">;

def ErrOptValueInvalidRange
  : Error<"option '--{}' has value '{}' not in range [{},{}]">;

def ErrTTPluginAPIVersion
  : Error<"wrong API version on plugin '{}'. Got version {}, supported version is {}">;

def ErrTTPluginCBConstructor
  : Error<"missing constructor callback in plugin '{}'">;

def ErrTTPluginCBCompilerOpts
  : Error<"missing compiler options callback in plugin '{}'">;

def ErrTTPluginCBLinkerOpts
  : Error<"missing linker options callback in plugin '{}'">;

def ErrTTPluginEntryPoint
  : Error<"plugin entry point not found in '{}'">;

def ErrTTPluginLoad
  : Error<"could not load plugin library '{}': {}">;

def ErrTTNotEnabled
  : Error<"required tapir target '{}' has not been enabled">;

def ErrTTMultiple
  : Error<"compiling with multiple tapir targets is not yet supported">;

def ErrTTIncompatible
  : Error<"tapir targets '{}' and '{}' are incompatible">;

def ErrTTIncompatibleLoop
  : Error<"tapir targets '{}' and '{}' are incompatible in loop nest">;

def ErrTTIncompatibleLoopGPU
  : Error<"tapir targets '{}' and '{}' are incompatible in GPU loop nest">;

def ErrTapirInstNotInTapirLoop
  : Error<"tapir instructions outside tapir loops are not yet supported">;

def ErrTapirLoopHeaderInstNotPHI
  : Error<"tapir loop header must contain only phi nodes">;

def ErrTapirLoopLatchInstUnexpected
  : Error<"tapir loop latch contains unexpected instruction: {}">;

def ErrTapirLoopNoUniqueDetachInst
  : Error<"tapir loop does not have a unique detach instruction">;

def ErrTapirLoopNoUniqueReattachInst
  : Error<"tapir loop does not have a unique reattach instruction">;

def ErrTapirLoopNoUniqueSyncInst
  : Error<"tapir loop does not have a unique sync instruction">;

def ErrTapirLoopNoUniqueSyncRegion
  : Error<"tapir loop not associated with a unique sync region">;

def ErrTapirLoopSyncRegionDefn
  : Error<"syncregion is not the result of an intrinsic call">;

def ErrTapirLoopSyncRegionUses
  : Error<"unexpected use of sync region associated with tapir loop">;

def ErrTapirLoopSyncMustPostDominate
  : Error<"tapir loop not post-dominated by sync instruction">;

def ErrTapirLoopNoGuardBlock
  : Error<"tapir loop must have a guard block">;

def ErrTapirLoopNoBypassBlock
  : Error<"tapir loop must have a bypass block">;

def ErrTapirLoopNestInvalidDepth
  : Error<"depth of tapir loop nest must be in range [{},{}]">;

def ErrTapirLoopIVCount
  : Error<"tapir loop must have exactly one induction variable">;

def ErrTapirLoopIVNotCanonical
  : Error<"tapir loop does not have a canonical induction variable">;

def ErrTapirLoopIVUseNotInst
  : Error<"use of tapir loop induction variable is not an instruction">;

def ErrTapirLoopIVUsedOutsideLoop
  : Error<"tapir loop induction variable used outside tapir loop">;

def ErrTapirLoopIVUsesInLatch
  : Error<"tapir loop induction variable must have at most one use in latch">;

def ErrTapirLoopIVNotUpdatedInLatch
  : Error<"tapir loop induction variable not updated in latch">;

def ErrTapirLoopPrimaryIVMissing
  : Error<"tapir loop does not have a primary induction variable">;

def ErrTapirLoopNoFiniteTripCount
  : Error<"tapir loop trip count is not finite">;

def ErrTapirLoopUncomputableBounds
  : Error<"tapir loop bounds could not be computed">;

def ErrLoopNotSimplifyForm
  : Error<"loop is not in loop-simplify form">;

def ErrLoopNotLCSSAForm
  : Error<"loop is not in LCSSA form">;

def ErrLoopNotRotateForm
  : Error<"loop is not in loop-rotate form">;

def ErrTapirLoopNoTask
  : Error<"cannot get task for tapir loop">;

def ErrTapirLoopNotSafeToClone
  : Error<"tapir loop is not safe to clone">;

def ErrTapirLoopConvergent
  : Error<"tapir loop contains convergent operation: '{}'">;

def ErrTapirLoopThrowsException
  : Error<"tapir loop may not throw an exception">;

// The first argument is the "kind" of a tapir loop block, e.g. 'header' or
// 'latch'. The second argument is the "kind" of the terminator, e.g.
// 'conditional branch', or 'unconditional branch'.
def ErrTapirLoopBlockTerminator
  : Error<"tapir loop {} must be terminated by a {}">;

def ErrTapirLoopNoUniqueNonDeadEndExitBlock
  : Error<"tapir loop does not contain a unique non-dead-end exit block">;

def ErrTapirLoopNoUniqueNonDeadEndExitingBlock
  : Error<"tapir loop does not contain a unique non-dead-end exiting block">;

def ErrTapirLoopHeaderAddressTaken
  : Error<"tapir loop header has its address taken">;

def ErrTapirLoopBodyDoesNotReattach
  : Error<"at least one path in tapir loop body does not reattach">;

def ErrTapirLoopTaskEntryMismatch
  : Error<"tapir loop task entry does not match detached block">;

def ErrVarArgCallRequiredType
  : Error<"invalid argument in call '{}' at '{}'. Expected value of type '{}'">;

def ErrNumCallArgs
  : Error<"incorrect number of arguments to call '{}'. Expected {}. Got {}">;

def ErrKernelNoMainLoop
  : Error<"kernel function must contain exactly one top-level loop">;

def ErrKernelMainLoopNoExitBlock
  : Error<"main kernel loop must have a unique exit block">;

def ErrFuncNoUniqueReturn
  : Error<"function must have a unique return">;

def ErrFuncExitNotPostDomEntry
  : Error<"function exit does not post dominate entry">;

def ErrAllocaInvalidSize
  : Error<"invalid size of alloca '{}' in call '{}'">;

def ErrAllocaMismatchSize
  : Error<"mismatch in alloca and initializer size in call '{}'">;

def ErrMobileInitExpectSize
  : Error<"call '{}' requires an additional size argument of type '{}'">;

def ErrMobileInitExpectPointer
  : Error<"initializer argument in call '{}' must be a pointer">;

def ErrMobileInitExpectExtra
  : Error<"call '{}' requires additional size argument">;

def ErrMobileInitUnsupportedType
  : Error<"unsupported initializer type '{}' in call '{}'">;

def ErrReduceOpUnknown
  : Error<"unknown reduction operator '{}'">;

def ErrReduceStrategyUnknown
  : Error<"unknown reduction strategy '{}'">;

def ErrReduceBuiltinReducer
  : Error<"non-custom reductions must not provide a reducer">;

def ErrReduceMissingReducer
  : Error<"missing reducer in custom reduction">;

def ErrReduceElemSizeInvalid
  : Error<"invalid element size in reduction '{}'">;

def ErrReduceDestLoopVariant
  : Error<"destination of reduction, '{}' is not loop-invariant">;

def ErrReduceDestUsedInLoop
  : Error<"value '{}' must only be used as destination of reduction in loop">;

def ErrReduceDestMultipleOps
  : Error<"value '{}' used as destination of inconsistent reduce operations">;

def ErrReducerMinArgs
  : Error<"incorrect number of params in reducer '{}'. Expected 2">;

def ErrReducerReturnType
  : Error<"reducer '{}' must return void">;

def ErrReducerTypeMismatch
  : Error<"type mismatch in reducer '{}' at param '{}'. Expected '{}'">;

def ErrReducerNumParams
  : Error<"incorrect number of params in reducer '{}'. Expected {}. Got {}">;

def ErrInconsistentReduceStrategies
  : Error<"inconsistent reduce strategies">;

def ErrInvalidReduceStrategyForTT
  : Error<"invalid reduce strategy '{}' for tapir target '{}'">;

def ErrKitIntrNoTTID
  : Error<"first argument to call is not a valid TTID">;

def ErrKitIntrTTIDNotCPU
  : Error<"TTID argument in call is not CPU-centric">;

def ErrKitIntrTTIDNotGPU
  : Error<"TTID argument in call is not GPU-centric">;

def ErrKitIntrWrongTTID
  : Error<"TTID argument in call must be '{}'">;

def ErrSecIVType
  : Error<"secondary induction variable has unsupported type '{}'">;

def ErrSecIVPtr
  : Error<"secondary induction variable has unsupported pointer induction">;

def ErrSecIVNotBinOp
  : Error<"secondary induction variable has unsupported incoming value '{}'">;

def ErrSecIVOperator
  : Error<"secondary induction variable has unsupported operator '{}'">;

def ErrSecIVLoopVariantStep
  : Error<"secondary induction variable has loop-variant step">;

def ErrGPUDimensionsNotInRange
  : Error<"Dimensions in GPU intrinsic call must be in range [1,3]. Got '{}'">;

def ErrInstMissingReturnAttr
  : Error<"instruction '{}' missing return attribute '{}'">;

def ErrUnsupportedDeviceCodeFormat
  : Error<"device code format '{}' not valid for tapir target '{}'">;

// Generic errors that can be used to emit any error message.
def ErrGeneric
  : Error<"{}">;

def ErrAttrGeneric
  : Error<"attribute '{}': {}">;

def ErrNYI
  : Error<"NOT YET IMPLEMENTED: {}">;


// ------------------------- Kitsune-specific warnings -------------------------
//
// Although not strictly required, the names of all warnings should be prefixed
// with Warn.

// FIXME: This should be an error, not just a warning. But there are a number of
// bigger issues that need to be fixed. We can get away with headers containing
// non-PHI instructions for now, so we just issue a warning.
def WarnTapirLoopHeaderInstNotPHI
  : Warning<"tapir loop header contains unexpected instruction '{}'">;

def WarnSerialInParallelLoopNest
  : Warning<"serial loop between parallel loops in loop nest">;

def WarnInstrumentNestedLoop
  : Warning<"cannot instrument tapir loop that is not a top-level loop">;

def WarnInstrumentNoSync
  : Warning<"cannot instrument loop without unique sync instruction">;

def WarnInstrumentLoopPAPI
  : Warning<"cannot add PAPI instrumentation to loop with tapir target '{}'">;

def WarnInstrumentThreads
  : Warning<"cannot instrument threads in loop with tapir target '{}'">;

def WarnInstrumentThreadsSerial
  : Warning<"cannot instrument threads in loop with serial tapir target">;

// Generic warning that can be used to emit any warning message.
def WarnGeneric
  : Warning<"{}">;


// ------------------------- Kitsune-specific remarks -------------------------
//
// Although not strictly required, the names of all remarks should be prefixed
// with Remark.

def RemarkSerializedLoop
  : Remark<"serialized loop">;


// -------------------------- Kitsune-specific notes --------------------------
//
// Although not strictly required, the names of all notes should be prefixed
// with Note.

def NoteFromArgument
  : Note<"from argument '{}' of '{}'">;

def NoteFromAttribute
  : Note<"from attribute '{}' of '{}'">;

def NoteFromBasicBlock
  : Note<"from basic block '{}'">;

def NoteFromFunction
  : Note<"from function '{}'">;

def NoteFromGlobalVariable
  : Note<"from global variable '{}'">;

def NoteFromInstruction
  : Note<"from instruction '{}'">;

def NoteFromLoop
  : Note<"from loop '{}'">;

def NoteLoopNestRoot
  : Note<"root of tapir loop nest is '{}'">;

def NoteAncestorLoopTarget
  : Note<"target on ancestor loop is '{}'">;

def NoteDescendantLoopTarget
  : Note<"target on descendant loop is '{}'">;
