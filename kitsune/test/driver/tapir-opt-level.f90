! REQUIRES: kitfc
!
! TODO: -Os and -Oz are not supported in flang at the time of writing these
! tests. Those will eventually be supported, at which time this test should be
! updated to include those as well.
!
! -----------------------------------------------------------------------------
! The --tapir option requires optimizations, unless the tapir target is nolo.
!
! RUN: not %kitfc -### --tapir=serial %s -o /dev/null 2>&1 \
! RUN:      | FileCheck %s --check-prefix=MINOPT
!
! RUN: not %kitfc -### --tapir=serial -O0 %s -o /dev/null 2>&1 \
! RUN:      | FileCheck %s --check-prefix=MINOPT
!
! -----------------------------------------------------------------------------
!
! RUN: %kitfc -### --tapir=nolo -O0 %s -o /dev/null 2>&1 \
! RUN:      | FileCheck %s --allow-empty --check-prefix=OK
!
! -----------------------------------------------------------------------------
! Sanity check that we don't require optimizations if --tapir is not provided.
!
! RUN: %kitfc -### %s -o /dev/null \
! RUN:     | FileCheck %s --allow-empty -check-prefix OK
!
! RUN: %kitfc -### -O0 %s -o /dev/null \
! RUN:     | FileCheck %s --allow-empty -check-prefix OK
!
! -----------------------------------------------------------------------------
! -flto works even at -O1 (at one time, it required at least -O2).
!
! RUN: not %kitfc -### -flto --tapir=serial -O0 %s -o /dev/null 2>&1 \
! RUN:      | FileCheck %s --check-prefix=MINOPT
!
! RUN: %kitfc -### -flto --tapir=serial -O1 %s -o /dev/null 2>&1 \
! RUN:      | FileCheck %s --allow-empty --check-prefix=OK
!
! RUN: %kitfc -### -flto --tapir=serial -O2 %s -o /dev/null 2>&1 \
! RUN:      | FileCheck %s --allow-empty --check-prefix=OK
!
! RUN: %kitfc -### -flto --tapir=serial -O3 %s -o /dev/null 2>&1 \
! RUN:      | FileCheck %s --allow-empty --check-prefix=OK
!
! RUN: not %kitfc -### -flto --tapir=serial -Os %s -o /dev/null 2>&1 \
! RUN:      | FileCheck %s --allow-empty --check-prefix=ERROR
!
! RUN: not %kitfc -### -flto --tapir=serial -Oz %s -o /dev/null 2>&1 \
! RUN:      | FileCheck %s --allow-empty --check-prefix=ERROR
!
! -----------------------------------------------------------------------------
!
! MINOPT: error: --tapir requires optimization level O1 or higher
! ERROR: unsupported optimization level '-O{{[sz]}}'
! OK-NOT: error:

end program
