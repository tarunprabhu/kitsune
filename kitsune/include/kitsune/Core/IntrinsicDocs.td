//===- IntrinsicDocs.td - Docs for Kitsune's intrinsics ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Documentation for Kitsune-specific intrinsics. These are used to generate
// the HTML documentation.
//
//===----------------------------------------------------------------------===//

// The category to which the intrinsic belongs. This is only used when
// organizing the documentation.
class KitDocCategory {
  // The text to be used in the section header when generating the
  // documentation.
  string Header;

  // The text for the introductory paragraph for the section containing
  // intrinsics in this category.
  code Intro;
}

// Memory allocation intrinsics.
def KitDocCatMemAlloc : KitDocCategory {
  let Header = "Memory Allocation Intrinsics";
  let Intro = [{
These intrinsics specifically allocate and free
:doc:`mobile buffers <MemoryManagement>`.
}];
}

// Intrinsics shared by Kitsune's various runtimes.
def KitDocCatCommon : KitDocCategory {
  let Header = "Common Intrinsics";
  let Intro = [{
These intrinsics correspond to operations that are likely to be supported by
several tapir targets and their associated runtimes.
}];
}

// Intrinsics used by Ktsune's multithreaded CPU runtimes.
def KitDocCatThreading : KitDocCategory {
  let Header = "Threading Intrinsics";
  let Intro = [{
These intrinsics are generally used by tapir targets that lower to a
multithreaded runtime such as OpenMP or Qthreads. These generally operate by
splitting iterations of a :ref:`tapir loop <glossary-tapir-loop>` across threads
on a CPU.
}];
}

// Intrinsics used by the GPU-centric tapir targets.
def KitDocCatGPU : KitDocCategory {
  let Header = "GPU-centric Intrinsics";
  let Intro = [{
These intrinsics are only be used by the GPU-centric tapir targets,
:ref:`cuda <tapir-targets-cuda>` and :ref:`hip <tapir-targets-hip>`.
}];
}

// Documentation for the parameter of an intrinsic.
class KitDocParam<string NameParam, string DescrParam> {
  // The name of the parameter.
  string Name = NameParam;

  // Description of the parameter.
  string Descr = DescrParam;
}

// Documentation for a Kitsune-specific intrinsic.
class KitDocIntrinsic {
  // The category to which this intrinsic belongs. This is only used when
  // generating the HTML documentation.
  KitDocCategory Category;

  // Documentation for the intrinsic function parameters. This must, obviously,
  // be kept consistent with the intrinsics signature.
  list<KitDocParam> ParamDocs;

  // Description of the intrinsic.
  code Descr;
}

def KitMobileAllocDoc : KitDocIntrinsic {
  let Category = KitDocCatMemAlloc;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">,
      KitDocParam<"size", "The number of bytes to allocate">
  ];
  let Descr = [{
Allocate a mobile buffer of `size` bytes. The lowering of this intrinsic may
depend on:

  - The tapir target(s) that have been enabled
  - The uses of the allocated buffer

.. note::
  As of April 2026, uses of the allocated buffer are *not* considered - only
  the primary tapir target is used to decide how the intrinsic is lowered.

The allocated memory must be freed using the :ref:`llvm.kit.mobile.free`
intrinsic.
}];
}

def KitMobileFreeDoc : KitDocIntrinsic {
  let Category = KitDocCatMemAlloc;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">,
      KitDocParam<"buf", "The mobile buffer to be freed">
  ];
  let Descr = [{
Free a mobile buffer that was previously allocated using
:ref:`llvm.kit.mobile.alloc`.
}];
}

def KitMobileInitDoc : KitDocIntrinsic {
  let Category = KitDocCatMemAlloc;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">,
      KitDocParam<"buf", "The mobile buffer to initialize">,
      KitDocParam<"n", "The number of elements in the array">,
      KitDocParam<"v", "The initializer">,
      KitDocParam<"size", "If :code:`v` is a pointer, the size of the pointee">,
  ];
  let Descr = [{
Initialize a mobile buffer. This is most useful when the buffer is a
contiguous array and each element of the array needs to be initialized with a
certain value.

The exactly lowering of this intrinsic is not specified. It may be lowered to a
loop in LLVM IR, or may call an external function. If :code:`tt` is a
GPU-centric tapir target, the initialization may be performed on the GPU, but
this is not guaranteed.

.. note::
  Currently, only the following types are supported for the initializer
  :code:`v`: :code:`i8 i16 i32 i64 float double`. In the future, we may also
  support passing a pointer to the value in cases where the initializer has
  a non-scalar type - such as a struct.
}];
}

def KitAllocaDoc : KitDocIntrinsic {
  let Category = KitDocCatMemAlloc;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">,
      KitDocParam<"size", "The number of bytes to allocate">,
      KitDocParam<"init", "The inital value of the allocated memory">,
  ];
  let Descr = [{
Allocate initialized stack memory. This intrinsic will be lowered to a static
alloca, and must not be used when dynamic memory allocation is needed. It should
only be used in cases where temporary memory is required, but which may need to
be moved around by optimization passes.

For example, when lowering reductions, we compute each thread's contribution to
the final reduction in thread-local memory, which is then accumulated into the
final result (which is not in thread-local memory). This requires allocating
thread-local memory. While we could just allocate dynamic memory, this is not
possible from within the GPU. Besides, we generally know the amount of memory
needed at compile-time, so allocating anything at runtime would just be added
overhead. While we could use an `AllocaInst` for this, that would involve adding
an `AllocaInst` to the body of a tapir loop. We cannot add it at function-scope
because doing so would cause it to be shared by all threads. However, some
utility functions, such as `BasicBlock::getFirstNonPHIOrAlloca` also only expect
to find `AllocaInst`'s in the function entry block. It is also not clear if
LLVM's optimization passes do so as well.

In addition to this, Kitsune's optimization passes may need to move around such
memory blocks. Once again, in the case of reductions, the thread-local memory
must be allocated in the innermost tapir loop. Some passes may serialize tapir
loops - for instance if the loop is "unresolved", i.e. if its trip count cannot
be determined without entering at least the root of the tapir loop nest. In
such cases, a tapir reduction loop may become serialized, in which case the
thread-local memory allocation - and initialization - must be moved to the next
nearest tapir loop. Allocating memory with this intrinsic makes this much easier
than chasing `AllocaInst`'s and an initializing store instruction.

`init` is the initial value of the allocated memory. If the type of init is
`ptr`, then it is expected to point to at least `size` bytes of memory which
will be memcpy'ed into the memory allocated by this intrinsic. In other words,
during lowering a `memcpy` intrinsic will be inserted where the destination will
be the value returned by this intrinsic. In other cases, during lowering a store
instruction will be generated to write the value of `init` into the allocated
memory.

NOTE: This is not intended to be used for generic memory allocation and
initialization and will probably only work for the narrow cases for which it is
intended, and that is to allocate thread-local memory for reductions.
}];
}

def KitInitializeDoc : KitDocIntrinsic {
  let Category = KitDocCatCommon;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">
  ];
  let Descr = [{
Initialize Kitsune's runtime(s). This will initialize the runtime specific to
the tapir target `tt`, as well as the common runtime shared by all tapir
targets.
}];
}

def KitFinalizeDoc : KitDocIntrinsic {
  let Category = KitDocCatCommon;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">
  ];
  let Descr = [{
Finalize Kitsune's runtime(s). This will initialize the runtime specific to
the tapir target `tt`, as well as the common runtime shared by all tapir
targets.
}];
}

def KitCPUMallocDoc : KitDocIntrinsic {
  let Category = KitDocCatCommon;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"bytes", "The number of bytes to allocate">
  ];
  let Descr = [{
Allocate memory on the heap. Although this is lowered to a function in Kitsune's
runtime, that is a simply a wrapper around `malloc`. Importantly, the runtime
will *not* track the allocated memory. It is the caller's responsibility to free
the allocated memory.
}];
}

def KitCPUFreeDoc : KitDocIntrinsic {
  let Category = KitDocCatCommon;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"ptr", "Pointer to memory to be freed">
  ];
  let Descr = [{
Free memory that was previously allocated by :ref:`llvm.kit.cpu.malloc`.
}];
}

def KitCPUNumThreadsDoc : KitDocIntrinsic {
  let Category = KitDocCatThreading;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">
  ];
  let Descr = [{
Get the number of CPU threads available on the system. This will return the same
value every time it is called. The actual value that is returned will depend on
the tapir target in use.

In the future, this intrinsic could be modified to take one or more arguments
that would return a number of threads that is most suitable for the loop that
will be executed in parallel.
}];
}

def KitCPUThreadIDDoc : KitDocIntrinsic {
  let Category = KitDocCatThreading;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">
  ];
  let Descr = [{
Get the ID of the thread from which this is called. This will query the
underlying threading runtime being used. As a result, the ID that is returned
may *not* be in the range [0, :ref:`llvm.kit.cpu.num.threads`].

If `tt` is :ref:`serial <tapir-targets-serial>`, this will always return 0.
If `tt` is not :ref:`serial <tapir-targets-serial>`, and this is called from
outside a threaded context, the result is undefined.
  }];
}

def KitLaunchThreadsDoc : KitDocIntrinsic {
  let Category = KitDocCatThreading;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">,
      KitDocParam<"threadFunc", "The function executed on each thread">,
      KitDocParam<"beg", "Start value of the loop induction variable">,
      KitDocParam<"end", "Trip count of the loop">,
      KitDocParam<"extra...", "Additional arguments required by `threadFunc`">
  ];
  let Descr = [{
Launch a parallel loop on one or more CPU threads.

Currently, `beg` must be 0. `threadFunc` runs on each thread and handles a
subset of the loop iterations. The body of a parallel loop will have been
outlined into `threadFunc`. Any entities required by the function will be passed
as extra arguments to the intrinsic. During lowering, these will be bundled
into a struct since the corresponding runtime functions in Kitsune will expect
an argument bundle.

.. code :: c++

  parallel_for(size_t i = 0; i < n; ++i)
      dst[i] = src[i]

For instance, in the loop above, `argBundle` will be a pointer to a struct
consisting of two pointers, `dst` and `src`.

This blocks until all threads launched by the intrinsic have finished executing.
For the asynchronous equivalent of this intrinsic, see
:ref:`llvm.kit.async.cpu.threads.launch`.
}];
}

def KitAsyncLaunchThreadsDoc : KitDocIntrinsic {
  let Category = KitDocCatThreading;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">,
      KitDocParam<"threadFunc", "The function executed on each thread">,
      KitDocParam<"beg", "Start value of the loop induction variable">,
      KitDocParam<"end", "Trip count of the loop">,
      KitDocParam<"extra...", "Additional arguments required by `threadFunc`">
  ];
  let Descr = [{
Launch a parallel loop on one or more CPU threads. This is non-blocking and
will return immediately.

Returns a pointer to an opaque thread context object. This object must be passed
to :ref:`llvm.kit.cpu.threads.sync` in order to synchronize the threads. It is
the caller's responsibility to ensure that any memory that is used by
`threadFunc` is not used until after all threads launched here have finished
executing i.e. after the threads have been synchronized.

Currently, `beg` must be 0. `threadFunc` runs on each thread and handles a
subset of the loop iterations. The body of a parallel loop will have been
outlined into `threadFunc`. Any entities required by the function will be passed
as extra arguments to the intrinsic. During lowering, these will be bundled
into a struct since the corresponding runtime functions in Kitsune will expect
an argument bundle.

.. code :: c++

  parallel_for(size_t i = 0; i < n; ++i)
      dst[i] = src[i]

For instance, in the loop above, `argBundle` will be a pointer to a struct
consisting of two pointers, `dst` and `src`.

For the synchronous, i.e. blocking, equivalent of this intrinsic, see
:ref:`llvm.kit.cpu.threads.launch`.
}];
}

def KitSyncThreadsDoc : KitDocIntrinsic {
  let Category = KitDocCatThreading;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"ctx", "The thread context to synchronize">
  ];
  let Descr = [{
Block until all threads launched by an earlier call to
:ref:`llvm.kit.async.cpu.threads.launch` have finished executing. `ctx` must be
the context object returned by that earlier call.
}];
}

def KitAsyncMemcpyDToHDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"dest", "Pointer to the destination buffer (on the host)">,
    KitDocParam<"source", "Pointer to the source buffer (on the device)">,
    KitDocParam<"n", "The number of bytes to copy">,
    KitDocParam<"stream", "The stream on which to carry out the copy">
  ];
  let Descr = [{
Copy data from a device (usually a GPU) to the host.

This is a non-blocking call i.e. it will return immediately - potentially before
all the data has been copied. For the blocking equivalent of this, see
:ref:`llvm.kit.gpu.memcpy.dtoh`.
}];
}

def KitAsyncMemcpyHToDDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"dest", "Pointer to the destination buffer (on the device)">,
    KitDocParam<"source", "Pointer to the source buffer (on the host)">,
    KitDocParam<"n", "The number of bytes to copy">,
    KitDocParam<"stream", "The stream on which to carry out the copy">
  ];
  let Descr = [{
Copy data from the host to a device (usually a GPU).

This is a non-blocking call i.e. it will return immediately - potentially before
all the data has been copied. For the blocking equivalent of this, see
:ref:`llvm.kit.gpu.memcpy.htod`.
}];
}

def KitMemcpyDToHDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"dest", "Pointer to the destination buffer (on the host)">,
    KitDocParam<"source", "Pointer to the source buffer (on the device)">,
    KitDocParam<"n", "The number of bytes to copy">,
  ];
  let Descr = [{
Copy data from a device (usually a GPU) to the host.

This is a blocking call. For the non-blocking equivalent of this, see
:ref:`llvm.kit.async.gpu.memcpy.dtoh`.
}];
}

def KitMemcpyHToDDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"dest", "Pointer to the destination buffer (on the device)">,
    KitDocParam<"source", "Pointer to the source buffer (on the host)">,
    KitDocParam<"n", "The number of bytes to copy">,
  ];
  let Descr = [{
Copy data from the host to a device (usually a GPU).

This is a blocking call. For the non-blocking equivalent of this, see
:ref:`llvm.kit.async.gpu.memcpy.htod`.
}];
}

def KitAsyncPrefetchDToHDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"ptr", "Pointer to the buffer (on the device) to prefetch">,
    KitDocParam<"n", "The number of bytes to prefetch">,
    KitDocParam<"stream", "The stream on which to carry out the prefetch">
  ];
  let Descr = [{
Prefetch data from a device (usually a GPU) to the host. This will be lowered to
a call to a function in Kitsune's runtime.

Returns the stream on which the prefetch was carried out. If `stream` is not
`nullptr`, this will be returned. Otherwise, a new stream will be created and
returned. `n` may be -1, in which case the number of bytes to prefetch will be
determined by the runtime.

This is a non-blocking intrinsic and may return before all the data has been
prefetched.
}];
}

def KitAsyncPrefetchHToDDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"ptr", "Pointer to the buffer (on the host) to prefetch">,
    KitDocParam<"n", "The number of bytes to prefetch">,
    KitDocParam<"stream", "The stream on which to carry out the prefetch">
  ];
  let Descr = [{
Prefetch data from the host to a device (usually a GPU). This will be lowered to
a call to a function in Kitsune's runtime.

Returns the stream on which the prefetch was carried out. If `stream` is not
`nullptr`, this will be returned. Otherwise, a new stream will be created and
returned. `n` may be -1, in which case the number of bytes to prefetch will be
determined by the runtime.

This is a non-blocking intrinsic and may return before all the data has been
prefetched.
}];
}

def KitGPUEnableXnackDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">
  ];
  let Descr = [{
Enable xnack in Kitsune's runtime. This is only relevant for the
:ref:`hip <tapir-targets-hip>` tapir target and its associated Kitsune runtime.
}];
}

def KitGPUEnableYAxisKernelLaunchDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">
  ];
  let Descr = [{
Enable the Y-axis launch pattern for all GPU kernels.

.. note::
  As of May 2025, this is has only been implemented for the
  :ref:`hip <tapir-targets-hip>` tapir target.
}];
}

def KitGPUMallocDoc : KitDocIntrinsic {
  let Category = KitDocCatCommon;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"bytes", "The number of bytes to allocate">
  ];
  let Descr = [{
Allocate memory on the GPU. The runtime will *not* track the allocated memory.
It is the caller's responsibility to free the allocated memory. The returned
pointer *cannot* be used on the host. This simply calls `cudaMalloc` when used
with the `cuda` tapir target and `hipMalloc` when used with the `hip` tapir
target.
}];
}

def KitGPUFreeDoc : KitDocIntrinsic {
  let Category = KitDocCatCommon;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"ptr", "Pointer to memory to be freed">
  ];
  let Descr = [{
Free memory that was previously allocated by :ref:`llvm.kit.gpu.malloc`.
}];
}

def KitGPUMemsetDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"ptr", "Pointer to device memory">,
      KitDocParam<"n", "The number of bytes to initialize">,
      KitDocParam<"v", "Initializer for each byte">,
      KitDocParam<"size", "If :code:`v` is a pointer, the size of the pointee">
  ];
  let Descr = [{
Initialize a contiguous block of GPU memory. If :code:`v` is a
pointer, the optional :code:`size` argument must be provided and will be treated
as the size of the object pointed to by :code:`v`. This treats the block pointed
to by :code:`ptr` as a contiguous 1D array of :code:`n` elements. Each element
of this array will be initialized with :code:`v` if :code:`v` is not a pointer,
or :code:`*v` if :code:`v` is a pointer.

.. note::
  Currently, only the following types are supported for the initializer
  :code:`v`: :code:`i8 i16 i32 i64 float double ptr`.
}];
}

def KitGPUSymbolAddressDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"deviceCode", "The global variable containing compiled device code">,
    KitDocParam<"name", "The name of the symbol">
  ];
  let Descr = [{
Get the address of a symbol on a device (typically a GPU). This is typically
used to get a pointer to a global variable, but it could, in principle, be used
to get the address of any global value.
}];
}

def KitGPUTIDXDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the thread index in the `x` dimension in a GPU kernel. In a
multi-dimensional kernel launch, this will be the fastest-changing index.
This is lowered to one of the following intrinsics:

.. csv-table::
  :header: "", ""

  NVPTX, `nvvm.read.ptx.sreg.tid.x`
  AMDGPU, `amdgcn.workitem.id.x`
}];
}

def KitGPUTIDYDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the thread index in the `y` dimension in a GPU kernel. In a
multi-dimensional kernel launch, this will be the second-fastest-changing index.
This is lowered to one of the following intrinsics:

.. csv-table::
  :header: "", ""

  NVPTX, `nvvm.read.ptx.sreg.tid.y`
  AMDGPU, `amdgcn.workitem.id.y`
}];
}

def KitGPUTIDZDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the thread index in the `z` dimension in a GPU kernel. In a 3-dimensional
kernel launch, this will be the slowest-changing index. This is lowered to one
of the following intrinsics:

.. csv-table::
  :header: "", ""

  NVPTX, `nvvm.read.ptx.sreg.tid.z`
  AMDGPU, `amdgcn.workitem.id.z`
}];
}

def KitGPUBlockIDXDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the block index in the `x` dimension in a GPU kernel. In a
multi-dimensional kernel launch, this will be the fastest-changing index.
This is lowered to one of the following intrinsics:

.. csv-table::
   :header: "", ""

   NVPTX, `nvvm.read.ptx.sreg.ctaid.x`
   AMDGPU, `amdgcn.workgroup.id.x`
}];
}

def KitGPUBlockIDYDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the block index in the `y` dimension in a GPU kernel. In a
multi-dimensional kernel launch, this will be the second-fastest-changing index.
This is lowered to one of the following intrinsics:

.. csv-table::
   :header: "", ""

   NVPTX, `nvvm.read.ptx.sreg.ctaid.y`
   AMDGPU, `amdgcn.workgroup.id.y`
}];
}

def KitGPUBlockIDZDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the block index in the `z` dimension in a GPU kernel. In a 3-dimensional
kernel launch, this will be the slowest-changing index. This is lowered to one
of the following intrinsics:

.. csv-table::
   :header: "", ""

   NVPTX, `nvvm.read.ptx.sreg.ctaid.z`
   AMDGPU, `amdgcn.workgroup.id.z`
}];
}

def KitGPUBlockSizeXDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the number of blocks in the `x` dimension in a GPU kernel. In a
multi-dimensional kernel launch, this will be the fastest-changing index.
This is lowered to one of the following:

.. csv-table::
   :header: "", ""

   NVPTX, `nvvm.read.ptx.sreg.ntid.x`
   AMDGPU, `__ockl_get_local_size(0)`

Note that in AMDGPU kernels, the intrinsic is lowered to a function from a
vendor-provided bitcode file, which is called with a specific argument.
}];
}

def KitGPUBlockSizeYDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the number of blocks in the `y` dimension in a GPU kernel. In a
multi-dimensional kernel launch, this will be the second-fastest-changing index.
This is lowered to one of the following:

.. csv-table::
   :header: "", ""

   NVPTX, `nvvm.read.ptx.sreg.ntid.y`
   AMDGPU, `__ockl_get_local_size(1)`

Note that in AMDGPU kernels, the intrinsic is lowered to a function from a
vendor-provided bitcode file, which is called with a specific argument.
}];
}

def KitGPUBlockSizeZDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the number of blocks in the `z` dimension in a GPU kernel. In a
3-dimensional kernel launch, this will be the slowest-changing index. This is
lowered to one of the following:

.. csv-table::
   :header: "", ""

   NVPTX, `nvvm.read.ptx.sreg.ntid.z`
   AMDGPU, `__ockl_get_local_size(2)`

Note that in AMDGPU kernels, the intrinsic is lowered to a function from a
vendor-provided bitcode file, which is called with a specific argument.
}];
}

def KitGPUGridSizeXDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the number of grids in the `x` dimension in a GPU kernel. In a
multi-dimensional kernel launch, this will be the fastest-changing index.
This is lowered to one of the following:

.. csv-table::
   :header: "", ""

   NVPTX, `nvvm.read.ptx.sreg.nctaid.x`
   AMDGPU, `__ockl_get_global_size(0)`

Note that in AMDGPU kernels, the intrinsic is lowered to a function from a
vendor-provided bitcode file, which is called with a specific argument.
}];
}

def KitGPUGridSizeYDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the number of grids in the `y` dimension in a GPU kernel. In a
multi-dimensional kernel launch, this will be the second-fastest-changing index.
This is lowered to one of the following:

.. csv-table::
   :header: "", ""

   NVPTX, `nvvm.read.ptx.sreg.nctaid.y`
   AMDGPU, `__ockl_get_global_size(1)`

Note that in AMDGPU kernels, the intrinsic is lowered to a function from a
vendor-provided bitcode file, which is called with a specific argument.
}];
}

def KitGPUGridSizeZDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
  ];
  let Descr = [{
Get the number of grids in the `z` dimension in a GPU kernel. In a
3-dimensional kernel launch, this will be the slowest-changing index. This is
lowered to one of the following:

.. csv-table::
   :header: "", ""

   NVPTX, `nvvm.read.ptx.sreg.nctaid.z`
   AMDGPU, `__ockl_get_global_size(2)`

Note that in AMDGPU kernels, the intrinsic is lowered to a function from a
vendor-provided bitcode file, which is called with a specific argument.
}];
}

def KitGPUWarpSizeDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">
  ];
  let Descr = [{
The number of threads per warp. This is generally lowered to a compile-time
constant of 32 or 64 depending on the device. On NVIDIA GPU's, this is always
32, but on AMD GPU's, it may be 32 or 64 depending on the device. Some AMD GPU's
support warp sizes of both 32 and 64, in which case the value being used will
depend on a compile-time option. On devices that support customizing at runtime,
this could be lowered to a runtime call.
}];
}

def KitGPUWarpIDDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"dims", "The number of dimensions in the thread block">
  ];
  let Descr = [{
Get the index of a warp within a thread block. In general, this is computed as
follows

.. code :: c++

  warpID = (threadIdx.x
               + threadIdx.y * blockDim.x
               + threadIdx.z * blockDim.x * blockDim.y) / warpSize;

Here `warpSize` is the number of threads in a warp. `dims` must be in the range
`[1,3]`, inclusive. This is a hint that can be used to enable a more efficient
lowering of this intrinsic. The table below shows the expression used to compute
the warp ID for the allowed values of `dims`. An entry of `warpID` in the "ID"
column indicates that the full expression shown above is used.

.. csv-table::
   :header: "`dims`", "ID"

   1, `threadIdx.x / warpSize`
   2, `(threadIdx.x + threadIdx.y * blockDim.x) / warpSize`
   3, `warpID`

If the number of dimensions in a thread block is not known, `dims` should be set
to 3. This works even for 1D launches because the values of `blockDim.y`,
`blockDim.z`, `threadIdx.y`, and `threadIdx.z` will be 0. However, performing
the full calculation in such cases is, obviously, inefficient.
}];
}

def KitGPUWarpLaneDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"dims", "The number of dimensions in the thread block">
  ];
  let Descr = [{
Get the lane of a warp within a thread block. In general, this is computed as
follows

.. code :: c++

  warpLane = (threadIdx.x
                 + threadIdx.y * blockDim.x
                 + threadIdx.z * blockDim.x * blockDim.y) % warpSize;

Here `warpSize` is the number of threads in a warp. `dims` must be in the range
`[1,3]`, inclusive. This is a hint that can be used to enable a more efficient
lowering of this intrinsic. The table below shows the expression used to compute
the warp lane for the allowed values of `dims`. An entry of `warpLane` in the
"Lane" column indicates that the full expression shown above is used.

.. csv-table::
   :header: "`dims`", "Lane"

   1, `threadIdx.x % warpSize`
   2, `(threadIdx.x + threadIdx.y * blockDim.x) % warpSize`
   3, `warpLane`

If the number of dimensions in a thread block is not known, `dims` should be set
to 3. This works even for 1D launches because the values of `blockDim.y`,
`blockDim.z`, `threadIdx.y`, and `threadIdx.z` will be 0. However, performing
the full calculation in such cases is, obviously, inefficient.
}];
}

def KitGPUWarpActiveDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"mask", "Mask of the active threads">
  ];
  let Descr = [{
Count the number of active threads specified in the mask, `mask`. This
essentially counts the number of set bits in `mask`, modulo the warp/wavefront
size of the device on which this is executing.
}];
}

def KitGPUWarpBallotDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"mask", "Bit mask for the threads participating in this operation">,
    KitDocParam<"predicate", "The predicate for the thread">
  ];
  let Descr = [{
Returns a 64-bit bitmask where the `i`'th bit is set if `predicate` is `true`
for the thread in the `i`'th lane of a warp. `mask` is a bitmask indicating
which threads participate in this operation. A value of -1 indicates that all
threads participate. By contrast, if `mask` is `0x7ff`, only the first 11
threads in the warp are participate. The caller must ensure that the mask is
accurate and that the expected threads will actually reach a call to this
intrinsic. Otherwise, the code may crash or deadlock at runtime.

The result of this intrinsic is suitable for use as a mask for other intrinsics
such as :ref:`llvm.kit.gpu.warp.shfl.down`, and :ref:`llvm.kit.gpu.warp.sync`.
}];
}

def KitGPUWarpShflDownDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"mask", "Bit mask for the threads participating in this operation">,
    KitDocParam<"v", "The variable whose value is to be obtained from the source thread">,
    KitDocParam<"offset", "The offset of the source thread from the current thread">
  ];
  let Descr = [{
For a thread at lane `n` in a warp, get the value of the variable `v` from the
thread in the lane with id `n + offset` in the same warp. This is equivalent to
the following call in high-level source:

.. code :: c++

  __shfl_down_sync(mask, v, offset);

Here, `mask` is a bitmask indicating which threads take part in this operation.
A value of -1 indicates that all threads in the warp take part since this value
consists entirely of 1's. By contrast, if `mask == 0x7ff`, it indicates that
only the first 11 threads in the warp take part. The caller must ensure that the
mask is accurate and that the expected threads will actually reach a call to
this intrinsic. If any threads fail to do so, typically because of divergent
control flow, a deadlock or crash may occur.

When called from a thread in lane `n`, the thread in lane `n + offset` *must* be
in the same warp. It is the caller's responsibility to ensure this. Failing to
to do so may result in a catastrophic failure at runtime, or the production of
garbage results.
}];
}

def KitGPUWarpSyncDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
    KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
    KitDocParam<"mask", "Bit mask for the threads participating in this operation">,
  ];
  let Descr = [{
Synchronize threads in a warp. `mask` is a bitmask indicating which threads are
to be sync'ed. A value of -1 indicates that all threads in the warp are synced.
By contrast, if `mask == 0x7ff`, only the first 11 threads in the warp are
synchronized. The caller must ensure that the mask is accurate and that the
expected threads will actually reach a call to this intrinsic. If any threads
fail to do so, typically because of divergent control flow, the code may crash
or deadlock at runtime.
}];
}

def KitAsyncGPULaunchKernelDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">,
      KitDocParam<"devCode", "The global variable containing the compiled kernel">,
      KitDocParam<"name", "The name of the kernel to launch">,
      KitDocParam<"tcZ", "Trip count of the loop at depth 3, or 0 if there is no such loop">,
      KitDocParam<"tcY", "Trip count of the loop at depth 2, or 0 if there is no such loop">,
      KitDocParam<"tcX", "Trip count of the loop at depth 1">,
      KitDocParam<"tpb", "The threads per block to use when launching the kernel">,
      KitDocParam<"props", "Pre-computed properties of the kernel being launched">,
      KitDocParam<"stream", "The stream on which to launch the kernel">,
      KitDocParam<"extra...", "Additional arguments required by the GPU kernel">
  ];
  let Descr = [{
Launch a GPU kernel on a specific stream. The kernel will have been compiled
from a nest of parallel loops with depth in the range [1,3] inclusive.

This will return the stream on which the kernel was launched. This will be the
same as `stream` if `stream` was not `nullptr`. If `stream` is `nullptr`, a
suitable stream will be created and that stream will be returned. The stream is
a pointer to an opaque object and must not be examined directly.

The variable number of arguments are additional arguments required by the
kernel. These will typically be entities used within the loop nest that has been
compiled to a GPU kernel.

.. code :: c++

  parallel_for(size_t i = 0; i < n; ++i)
      dst[i] = src[i]

For instance, in the loop above, `dst` and `src` will be arguments to this
intrinsic since they are used in the body of the parallel loop.

This is a non-blocking intrinsic and will return immediately. The returned
stream can be used to synchronize the GPU i.e. to block until all kernels that
were launched on the stream have finished executing. This is done by passing the
stream to the :ref:`llvm.kit.gpu.stream.sync` intrinsic. It is the callers
responsibility to ensure that the GPU has finished executing before any memory
modified by the kernel is used - either on the host or by another GPU kernel.
}];
}

def KitGPUSyncStreamDoc : KitDocIntrinsic {
   let Category = KitDocCatGPU;
   let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">,
      KitDocParam<"stream", "The stream on to synchronize">,
   ];
   let Descr = [{
Synchronize a GPU stream. This will block until all GPU kernels launched on
the stream have finished executing.
}];
}

def KitGPUGetStreamDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">
  ];
  let Descr = [{
Get a new GPU stream. Returns a pointer to the opaque stream object. This
pointer must not be used to examine the returned object directly.
}];
}

def KitGPURegisterDevCodeDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"data", "Pointer to the device code to register">,
  ];
  let Descr = [{
Register a global variable containing device code. This will nearly always be
called in a global constructor for Kitsune's runtime. Returns an opaque handle
that can be used to register any global variables used in the device code, and
other things.
}];
}

def KitGPURegisterDevCodeEndDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"handle", "The opaque handle returned by :ref:`llvm.kit.gpu.register.devcode`">,
  ];
  let Descr = [{
Signal that all global variables in the device code have been registered. This
will nearly always be called in a global constructor for Kitsune's runtime. This
is currently only used with the :ref:`cuda <tapir-targets-cuda>` tapir target.
}];
}

def KitGPURegisterGlobalDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"handle", "The opaque handle returned by :ref:`llvm.kit.gpu.register.devcode`">,
      KitDocParam<"hostAddr", "The address of the global variable on the host. The device-side global variable will be initialized with the value on the host">,
      KitDocParam<"hostName", "Name of the global in host code">,
      KitDocParam<"deviceName", "Name of the global in device code">,
      KitDocParam<"size", "Size, in bytes, of the global">,
      KitDocParam<"isExternal", "Is the global externally visible">,
      KitDocParam<"isConstant", "Is the global constant">,
  ];
  let Descr = [{
Register a global variable that is present in device code that was previously
registered with a call to :ref:`llvm.kit.gpu.register.devcode`. This will nearly
always be called from a global constructor for Kitsune's runtime.
}];
}

def KitGPURegisterGlobalManagedDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"handle", "The opaque handle returned by :ref:`llvm.kit.gpu.register.devcode`">,
      KitDocParam<"newAddr", "Address of pointer variable that will eventually contain the address, in UVM, for the global that will be allocated by this function">,
      KitDocParam<"hostAddr", "Address of the global in host code">,
      KitDocParam<"deviceName", "Name of the global in device code">,
      KitDocParam<"size", "Size, in bytes, of the global variable">,
      KitDocParam<"align", "Requested alignment, in bytes, of the memory to be allocated">,
      KitDocParam<"isExternal", "Is the global externally visible">,
      KitDocParam<"isConstant", "Is the global constant">,
  ];
  let Descr = [{
Register a global variable that is present in device code that was previously
previously registered with a call to :ref:`llvm.kit.gpu.register.devcode`. This
will allocate space for the global variable in UVM and return a pointer to that
allocated memory via the `newAddr` out variable. This will nearly always be
called from a global constructor for Kitsune's runtime.
}];
}

def KitGPUUnregisterDevCodeDoc : KitDocIntrinsic {
  let Category = KitDocCatGPU;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"handle", "The opaque handle returned by :ref:`llvm.kit.gpu.register.devcode`">,
  ];
  let Descr = [{
Unregister device code that was previously registered with
:ref:`llvm.kit.gpu.register.devcode`.
}];
}

def KitGPUNumComputeUnitsDoc : KitDocIntrinsic {
  let Category = KitDocCatCommon;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling the intrinsic">
  ];
  let Descr = [{
Get the maximum number of compute units on the default device used by the given
tapir target. On NVIDIA GPUs, this is the number of SM's (streaming
multiprocessors). On AMD GPUs, this is the number of multiprocessors.
}];
}

def KitReduceDoc : KitDocIntrinsic {
  let Category = KitDocCatCommon;
  let ParamDocs = [
      KitDocParam<"tt", "The ID of the tapir target calling this intrinsic">,
      KitDocParam<"op", "The reduction operator enum value">,
      KitDocParam<"result", "Pointer to the result of the reduction">,
      KitDocParam<"value", "The value to reduce into `result`">,
      KitDocParam<"strategy", "The reduction strategy to use">,
      KitDocParam<"size", "The size (in bytes) of the reduced result">,
      KitDocParam<"unit", "The unit value for the reducer">,
      KitDocParam<"...", "Custom reducer functions and extra arguments for it">
  ];
  let Descr = [{
Reduces a 0-dimensional array, i.e. a scalar. A fixed number of reduction
operators are supported natively. `op` is expected to be a member of Kitsune's
`ReduceOp` enum. Even for these natively supported operators, a reducer function
must be provided. In most cases, this will have been generated by the frontend.
This is an overloaded intrinsic that can be specialized for any type of `value`.
If a `unit` is provided, its type must be the same as that of `value`. If
`value` is a scalar type, the provided `size` and the storage size of `value`
must be equal. If `value` is a pointer, `size` must equal the size of the
pointee. `strategy` is the strategy to employ when reducing values with this
intrinsic. A value of 0 indicates that the compiler can choose an appropriate
strategy. This will generally only be the case when the intrinsic is first
generated by the frontend. The frontend may also pass a non-zero value here
which will be the integer representation of a member of the `ReduceStrategy`
enum.

For custom reductions, a reducer function must be provided as the first of the
variadic arguments. This function has the signature shown below. Here, the first
argument to the reducer is the destination of the reduction, the second is the
value being reduced. The function may require some additional arguments denoted
by `ExtraArgs...` in the signature below. These additional arguments must be
provided after the reducer function.

.. code :: c++

  template <typename T, typename ExtraArgs...>
  void custom(T *result, T value, ExtraArgs ...);

The example below shows how this intrinsic may be used with a sum reduction.

.. code :: kitll

  call void (i32, i32, ptr, double, i32, i32, double, ...) @llvm.kit.reduce(i32 512, i32 11, ptr %res, double %v, i32 0, i32 8, double 0.0)

Here, the addition is being performed over doubles. The example below shows how
the same can be done with a custom reducer. In this case, the reducer does not
require any additional parameters.

.. code :: kitll

  define void @f(ptr %res, double %v) {
    %1 = load double, ptr %res
    %2 = fadd double %1, %v
    store double %2, ptr %res
    ret void
  }

  define void @f(double %v) {
    %res = alloca double
    call void(i32, i32, ptr, double, i32, i32, double, ptr, ...) @llvm.kit.reduce(i32 2, i32 23, ptr %res, double %v, i32 0, i32 8, double 0.0, ptr @f)
    ret void
  }

A basic lowering for the intrinsic call above might be as shown below:

.. code :: kitll

  call void @f(ptr %res, double %v)

For the reductions natively supported by Kitsune, the lowering may involve a
the generation of a reduction function, but may also be done "directly", i.e. by
generating the appropriate arithmetic operations directly at the callsite.
}];
}
