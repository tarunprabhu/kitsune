; Check that the external programs invoked when compiling embedded bitcode are
; passed the correct command-line arguments.
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-arch=sm_86 -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-### 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=PTXAS,FB,FB-OUT,FB-BIN,NO-COMPRESS
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-arch=sm_86 -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=default 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=PTXAS,FB,FB-OUT,FB-BIN,NO-COMPRESS
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-arch=sm_86 -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=bin 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=PTXAS,NO-FB,NO-COMPRESS
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-arch=sm_86 -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=fb 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=PTXAS,FB,FB-OUT,FB-BIN,NO-COMPRESS
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-arch=sm_86 -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=ptx 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=FB,FB-OUT-NEW,FB-PTX,COMPRESS
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-arch=sm_86 -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=fbc 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=PTXAS,FB,FB-OUT,FB-BIN,COMPRESS
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-arch=sm_86 -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=fbptx 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=PTXAS,FB,FB-OUT,FB-PTX,FB-BIN,NO-COMPRESS
;
; RUN: %kit-enc --tapir=cuda %s \
; RUN:     | opt --tapir=cuda --tapir-cuda-arch=sm_86 -disable-output \
; RUN:           -passes='kit-cgdc' -cgdc-### -cgdc-format=fbptxc 2>&1 \
; RUN:     | FileCheck %s --check-prefixes=PTXAS,FB,FB-OUT,FB-PTX,FB-BIN,COMPRESS
;
; PTXAS: ptxas
; PTXAS-SAME: --warn-on-spills
; PTXAS-SAME: --gpu-name sm_86
; PTXAS-SAME: --opt-level 1
; PTXAS-SAME: --output-file [[BASENAME:.+]].cubin
; PTXAS-SAME: [[BASENAME]].ptx
;
; NO-FB-NOT: {{^.+$}}
; FB: fatbinary
; FB-SAME: --64
; FB-OUT-NEW-SAME: --create [[BASENAME:.+]].cufatbin
; FB-OUT-SAME: --create [[BASENAME]].cufatbin
; FB-PTX-SAME: --image3=kind=ptx,sm=86,file=[[BASENAME]].ptx
; FB-BIN-SAME: --image3=kind=elf,sm=86,file=[[BASENAME]].cubin
; NO-COMPRESS-NOT: --compress-all
; COMPRESS-SAME: --compress-all
