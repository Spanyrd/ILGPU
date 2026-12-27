// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FloatCasMatrixKernels.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU;
using ILGPU.Runtime;
using ILGPUC.Tests.Framework;
using System;

namespace ILGPUC.Tests.Kernels;

/// <summary>
/// Bit-pattern helpers shared by the float CAS matrix kernels.
/// </summary>
/// <remarks>
/// Spelled through <see cref="BitConverter"/> rather than <c>Unsafe.As</c>: the
/// generated program imports <c>System</c> but not
/// <c>System.Runtime.CompilerServices</c>.
/// </remarks>
static class FloatCasBits
{
    /// <summary>The IEEE-754 encoding of -0.0f.</summary>
    public const int NegativeZeroSingle = unchecked((int)0x80000000);

    /// <summary>
    /// A quiet NaN carrying a distinctive payload (signaling bit cleared,
    /// mantissa 0x700000), distinguishable from the canonical NaN.
    /// </summary>
    /// <remarks>
    /// Naming convention only: the IR-shape theories below seed the slot from the
    /// LAUNCHER, so this constant documents WHICH pattern belongs in the slot
    /// rather than supplying it. The executable counterpart lives in
    /// <c>SignedZeroCas.cs</c> as <c>DistinctPayloadNaNSingle</c>, which asserts
    /// the pattern survives the exchange bit-for-bit. Keeping the two spellings
    /// aligned is what stops this constant drifting into fiction.
    /// </remarks>
    public const int PayloadQuietNaNSingle = unchecked((int)0x7FF00000);

    public static float FromSingle(int bits) =>
        BitConverter.Int32BitsToSingle(bits);

    public static int ToSingle(float value) =>
        BitConverter.SingleToInt32Bits(value);
}

/// <summary>
/// Cross-product kernels for the float compare-exchange lowering: both handler
/// spellings (<c>Atomic.CompareExchange</c> and
/// <c>System.Threading.Interlocked.CompareExchange</c>) crossed with both
/// emulatable float widths.
/// </summary>
/// <remarks>
/// The two spellings differ in DECLARATION order — ILGPU's is
/// (target, comparand, value) while the CLR's is (location, value, comparand) —
/// so each spelling needs its own kernel to prove the handler's positional pulls
/// land on the right operand. Registering them here feeds every backend's
/// source-generation matrix without a GPU.
/// </remarks>
static class FloatCasMatrixKernels
{
    // ---- Atomic.CompareExchange: (ref target, comparand, value) -------------

    /// <summary>Float32 through the ILGPU spelling.</summary>
    public static void AtomicFloat32(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> data,
        float compare,
        float value) =>
        Atomic.CompareExchange(ref data[0], compare, value);

    /// <summary>Float64 through the ILGPU spelling.</summary>
    [RequiresCapability(BackendCapability.Float64Atomics)]
    public static void AtomicFloat64(
        Index1D index,
        ArrayView1D<double, Stride1D.Dense> data,
        double compare,
        double value) =>
        Atomic.CompareExchange(ref data[0], compare, value);

    // ---- Interlocked.CompareExchange: (ref location, value, comparand) ------

    /// <summary>Float32 through the CLR spelling.</summary>
    public static void InterlockedFloat32(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> data,
        float value,
        float compare) =>
        System.Threading.Interlocked.CompareExchange(
            ref data[0], value, compare);

    /// <summary>Float64 through the CLR spelling.</summary>
    [RequiresCapability(BackendCapability.Float64Atomics)]
    public static void InterlockedFloat64(
        Index1D index,
        ArrayView1D<double, Stride1D.Dense> data,
        double value,
        double compare) =>
        System.Threading.Interlocked.CompareExchange(
            ref data[0], value, compare);

    // ---- Unsigned-flag poisoning -------------------------------------------

    /// <summary>
    /// A float CAS coexisting with a <c>uint</c> parameter on the SAME method.
    /// </summary>
    /// <remarks>
    /// <c>DetermineAtomicFlags</c> derives unsignedness from
    /// <c>HasUnsignedArguments</c>, which inspects EVERY parameter of the
    /// enclosing method. A stray <c>uint</c> parameter must therefore NOT stamp
    /// unsigned semantics onto the float exchange, which is lowered with
    /// <c>AtomicFlags.None</c> precisely so the raw-bit comparison stays signed.
    /// </remarks>
    public static void Float32AlongsideUnsignedParameter(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> data,
        uint unrelatedUnsigned,
        float compare,
        float value)
    {
        // Touch the parameter so it cannot be optimised away before the flag
        // analysis sees it.
        if (unrelatedUnsigned == 0)
            return;

        Atomic.CompareExchange(ref data[0], compare, value);
    }

    /// <summary>
    /// The same poisoning scenario through the CLR spelling.
    /// </summary>
    public static void InterlockedFloat32AlongsideUnsignedParameter(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> data,
        uint unrelatedUnsigned,
        float value,
        float compare)
    {
        if (unrelatedUnsigned == 0)
            return;

        System.Threading.Interlocked.CompareExchange(
            ref data[0], value, compare);
    }

    /// <summary>
    /// An INTEGRAL location exchanging under a stray <c>uint</c> parameter.
    /// </summary>
    /// <remarks>
    /// The complement of the float poisoning kernels above. Those cannot observe
    /// unsignedness leaking into the emitted CAST: the float path forces
    /// <c>AtomicFlags.None</c> and composes its pointer from a float-derived
    /// (hence signed) element type, so no flag pressure reaches the spelling.
    /// Here the location is genuinely integral, so
    /// <c>AtomicCAS.ArithmeticBasicValueType</c> — which derives SOLELY from
    /// <c>Flags</c> — drives the printed element name, and the unsigned
    /// projection of the same primitive becomes observable. This is the channel
    /// that RESPONDS to <c>AtomicFlags.Unsigned</c>.
    /// </remarks>
    public static void IntegralCasUnderUnsignedFlag(
        Index1D index,
        ArrayView1D<uint, Stride1D.Dense> data,
        uint unrelatedUnsigned,
        uint value,
        uint compare)
    {
        if (unrelatedUnsigned == 0)
            return;

        Atomic.CompareExchange(ref data[0], compare, value);
    }

    // ---- Success / failure discrimination ----------------------------------

    /// <summary>
    /// Stores a value DISTINCT from the comparand, so a successful exchange and a
    /// failed one are observably different.
    /// </summary>
    /// <remarks>
    /// Feeds the pull-boundary sentinel: transposing the handler's positional
    /// pulls swaps which operand is compared against the stored bits, and the
    /// two orderings produce different observable results here.
    /// </remarks>
    public static void UnequalBitsFailure(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        ArrayView1D<int, Stride1D.Dense> returnedBits)
    {
        // Slot holds 1.5f; comparand 2.5f differs, so the exchange FAILS and
        // yields the stored 1.5f.
        var original = Atomic.CompareExchange(ref slot[0], 2.5f, 7.25f);
        returnedBits[0] = FloatCasBits.ToSingle(original);
    }

    /// <summary>
    /// Compares against the EXACT stored bits, so the exchange SUCCEEDS.
    /// </summary>
    public static void EqualBitsSuccess(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        ArrayView1D<int, Stride1D.Dense> returnedBits)
    {
        // Slot holds 1.5f and the comparand is the same 1.5f, so the exchange
        // succeeds and stores 7.25f, yielding the stored 1.5f.
        var original = Atomic.CompareExchange(ref slot[0], 1.5f, 7.25f);
        returnedBits[0] = FloatCasBits.ToSingle(original);
    }

    /// <summary>
    /// Compares the slot against itself and stores 1.0f on a match.
    /// </summary>
    /// <remarks>
    /// The intended feeding is a quiet NaN with a distinctive payload
    /// (<see cref="FloatCasBits.PayloadQuietNaNSingle"/>, mantissa 0x700000),
    /// not the canonical NaN. A lowering that canonicalises or narrows the
    /// payload shows up as differing bits in the returned original, which
    /// relational comparison cannot detect.
    /// </remarks>
    public static void NanPayloadPreservation(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        ArrayView1D<int, Stride1D.Dense> returnedBits)
    {
        var stored = slot[0];
        var original = Atomic.CompareExchange(ref slot[0], stored, 1.0f);
        returnedBits[0] = FloatCasBits.ToSingle(original);
    }

    /// <summary>
    /// Distinguishes +0.0 from -0.0 by bits.
    /// </summary>
    /// <remarks>
    /// The two zeroes are EQUAL BY VALUE, so a value-based comparison would call
    /// the exchange spuriously unsuccessful and retry forever. Bit equality
    /// recognises them as different and lets the exchange fail deterministically.
    /// </remarks>
    public static void SignedZeroDistinctByBits(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        ArrayView1D<int, Stride1D.Dense> returnedBits)
    {
        // Slot holds +0.0; the comparand is -0.0. Different bits, same value.
        var negativeZero = FloatCasBits.FromSingle(
            FloatCasBits.NegativeZeroSingle);
        var original = Atomic.CompareExchange(
            ref slot[0], negativeZero, 5.0f);
        returnedBits[0] = FloatCasBits.ToSingle(original);
    }

    /// <summary>
    /// Seeds a float slot from a caller-supplied bit pattern.
    /// </summary>
    /// <remarks>
    /// Seeding by bits keeps the specials (denormals, NaN, ±0.0) free of any
    /// dependence on how the generated program parses float literals.
    /// </remarks>
    public static void SeedSlotFromBits(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        int bits) =>
        slot[0] = FloatCasBits.FromSingle(bits);

    /// <summary>
    /// Seeds a float slot with +0.0.
    /// </summary>
    public static void SeedPositiveZero(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot) =>
        slot[0] = 0.0f;

    /// <summary>
    /// Seeds a float slot with 1.5f.
    /// </summary>
    public static void SeedOneAndAHalf(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot) =>
        slot[0] = 1.5f;
}
