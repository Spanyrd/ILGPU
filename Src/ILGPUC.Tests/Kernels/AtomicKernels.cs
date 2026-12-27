// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: AtomicKernels.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU;
using ILGPU.Runtime;
using ILGPUC.Tests.Framework;

namespace ILGPUC.Tests.Kernels;

/// <summary>
/// Atomic operation kernels using ILGPU.Atomic.
/// </summary>
static class AtomicKernels
{
    public static void AtomicAddKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> data,
        int value)
    {
        Atomic.Add(ref data[0], value);
    }

    public static void AtomicMaxKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> data,
        int value)
    {
        Atomic.Max(ref data[0], value);
    }

    public static void AtomicMinKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> data,
        int value)
    {
        Atomic.Min(ref data[0], value);
    }

    public static void AtomicExchangeKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> data,
        int value)
    {
        Atomic.Exchange(ref data[0], value);
    }

    /// <summary>
    /// Built-in <see cref="Atomic.Add"/> for <c>double</c>. Family B.1
    /// regression — exercises the Float64 atomic add path through the
    /// emitter on every backend that supports Float64 atomics
    /// (CPU + CUDA + ROCm; Metal/OpenCL skip via capability gate).
    /// </summary>
    [RequiresCapability(BackendCapability.Float64Atomics)]
    public static void AtomicAddDoubleKernel(
        Index1D index,
        ArrayView1D<double, Stride1D.Dense> data,
        double value)
    {
        Atomic.Add(ref data[0], value);
    }

    /// <summary>
    /// Custom <c>double</c> atomic add via <see cref="Atomic.MakeAtomic"/>
    /// with a delegate-driven CAS loop. Family B.1 regression — exercises
    /// the three emitter defects fixed on <c>temp5</c>:
    /// self-loop classification (<c>do/while</c> vs <c>while</c>),
    /// <see cref="ILGPU.IR.Values.FloatAsIntCast"/> /
    /// <see cref="ILGPU.IR.Values.IntAsFloatCast"/> dispatch arms in
    /// <c>ExpressionEmitter</c>, and element-type-aware pointer-cast
    /// emission.
    /// </summary>
    [RequiresCapability(BackendCapability.Float64Atomics)]
    public static void AtomicMakeAtomicAddDoubleKernel(
        Index1D index,
        ArrayView1D<double, Stride1D.Dense> data,
        double value)
    {
        Atomic.MakeAtomic(
            ref data[0],
            value,
            (current, val) => current + val,
            (ref double target, double compare, double val) =>
                Atomic.CompareExchange(ref target, compare, val));
    }

    /// <summary>
    /// Direct compare-exchange on device-resident storage. Exercises the Metal
    /// helper route end to end: MSL exposes only the weak exchange, so the
    /// generated helper must retry while the observed value still matches the
    /// expected one. Keeping this kernel in the registry means every backend's
    /// source-generation and native-compilation matrices compile the helper
    /// text, catching a malformed or missing retry loop without needing a GPU.
    /// </summary>
    public static void AtomicCompareExchangeKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> data,
        int compare,
        int value)
    {
        Atomic.CompareExchange(ref data[0], compare, value);
    }

    /// <summary>
    /// Unsigned compare-exchange. Keeps the unsigned element type in the registry
    /// so every backend's source-generation matrix covers the UInt32 arm.
    /// </summary>
    public static void AtomicCompareExchangeUnsignedKernel(
        Index1D index,
        ArrayView1D<uint, Stride1D.Dense> data,
        uint compare,
        uint value)
    {
        Atomic.CompareExchange(ref data[0], compare, value);
    }

    /// <summary>
    /// Float32 compare-exchange routed through the shared bit-cast lowering.
    /// Stored and compared by bit pattern, so the exchange survives -0.0/+0.0
    /// and NaN payloads that a value-based comparison would collapse.
    /// </summary>
    public static void AtomicCompareExchangeFloatKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> data,
        float compare,
        float value)
    {
        Atomic.CompareExchange(ref data[0], compare, value);
    }

    /// <summary>
    /// Float64 compare-exchange through the same shared lowering at width 64.
    /// Proves the width derives from the target's element type rather than
    /// being hardcoded to 32 bits. Capability-gated like the sibling double
    /// kernels: only CPU/CUDA/ROCm advertise Float64 atomics.
    /// </summary>
    /// <remarks>
    /// WHY THE GATE KEYS ON THE FLOAT CAPABILITY EVEN THOUGH THE EMITTED OP IS
    /// AN INTEGER. The frontend rewriting lowers this to an Int64 exchange, so a
    /// reader might expect the gate to name an integer-atomics capability. No
    /// such capability exists: <c>BackendCapability</c> offers only
    /// <c>Float64</c>, <c>Float16</c> and <c>Float64Atomics</c>. Keeping the
    /// float gate is also the RIGHT proxy semantically — the kernel is meaningful
    /// only where doubles exist at all, and <c>Float64Atomics</c> is the narrowest
    /// advertised capability covering that plus the exchange path. Switching to an
    /// integer gate would change WHICH backends execute this kernel and ripple
    /// through skip accounting, buying nothing.
    /// </remarks>
    [RequiresCapability(BackendCapability.Float64Atomics)]
    public static void AtomicCompareExchangeDoubleKernel(
        Index1D index,
        ArrayView1D<double, Stride1D.Dense> data,
        double compare,
        double value)
    {
        Atomic.CompareExchange(ref data[0], compare, value);
    }

    /// <summary>
    /// Compare-exchange on shared (threadgroup) memory, selecting the
    /// <c>threadgroup</c>-qualified Metal helper instantiation.
    /// </summary>
    /// <remarks>
    /// COMPARE AND VALUE ARE DELIBERATELY DISTINCT. Passing the same expression
    /// as both made the exchange unfailable — the comparand always matched the
    /// freshly-written seed — so the helper's FAILURE branch was unreachable and
    /// contending lanes could not exercise it. The call below compares AGAINST zero
    /// and STORES the seed, so both outcomes are representable: lanes whose
    /// seeded value is zero succeed trivially, and every other lane contends
    /// and fails.
    /// </remarks>
    public static void AtomicCompareExchangeOnSharedMemoryKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> source)
    {
        var shared = Group.GetSharedMemory<int>(1);
        // Bounds-checked like AtomicMaxOnSharedMemoryKernel below: a launch wider
        // than the buffer would otherwise read past the end on the seeding thread.
        if (Group.IsFirstThread && index < source.Length)
            shared[0] = source[index];
        Group.Barrier();

        if (index < source.Length)
            Atomic.CompareExchange(ref shared[0], 0, source[index]);
    }

    /// <summary>
    /// Atomic on shared (threadgroup) memory. Mirrors the
    /// <c>Samples/SharedMemory</c> pattern that surfaced the Metal
    /// codegen bug where <c>atomic_*_explicit</c> hard-coded a
    /// <c>(device atomic_int*)</c> cast — Metal rejects the cross
    /// address-space cast from <c>threadgroup int *</c>.
    /// </summary>
    public static void AtomicMaxOnSharedMemoryKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> source,
        ArrayView1D<int, Stride1D.Dense> result)
    {
        var shared = Group.GetSharedMemory<int>(1);
        if (Group.IsFirstThread)
            shared[0] = 0;
        Group.Barrier();

        if (index < source.Length)
            Atomic.Max(ref shared[0], source[index]);
        Group.Barrier();

        if (Group.IsFirstThread && index < result.Length)
            result[index] = shared[0];
    }
}
