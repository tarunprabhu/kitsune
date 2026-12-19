; Check that verifiers are run at appropriate times in the pass pipeline if
; requested:
;
; -----------------------------------------------------------------------------
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=passes 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,PASSES,CODEGEN %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=pipelines 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,CODEGEN %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=early 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=prepare 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=pre-vectorize 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=pre-spawning 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=spawning 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=post-spawning 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=before-post-tapir 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=post-tapir 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,NOVERIFY %s
;
; RUN: llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     --kit-verify=codegen 2>&1 \
; RUN:     | FileCheck -check-prefixes=ALL,CODEGEN %s
;
; ------------------------------------------------------------------------------
; RUN: not llc -O1 --tapir=nolo -debug-pass=Structure %s -o /dev/null \
; RUN:     -kit-verify=never 2>&1 \
; RUN:     | FileCheck -check-prefixes=ERROR %s
;
; ------------------------------------------------------------------------------

; ALL:               FunctionPass Manager
; ALL-NEXT:          Lower Kitsune intrinsics
; NOVERIFY-NOT:      Module Verifier
; PASSES-NEXT:       Module Verifier
; ALL-NEXT:          Dead Global Elimination
; ALL-NEXT:          Strip Kitsune address spaces
; NOVERIFY-NOT:      Module Verifier
; PASSES-NEXT:       FunctionPass Manager
; PASSES-NEXT:       Module Verifier
; ALL-NEXT:          Compile embedded bitcode (Kitsune)
; NOVERIFY-NOT:      Module Verifier
; CODEGEN-NEXT:      FunctionPass Manager
; CODEGEN-NEXT:      Module Verifier
; ALL:               Module Verifier

; ERROR: Cannot find option named 'never'
