// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CasArgumentOrderSentinel.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: InterlockedCas / CasArgumentOrderSentinel
// Pins the ARGUMENT ORDER of a float compare-exchange. Split out of SignedZeroCas so
// the signed-zero and NaN checks stay focused on bit-pattern preservation, and this
// program states one thing: which operand is the expected value and which is the new
// value.
//
// The slot holds 2.5f — the EXPECTED value, spelled as a bit pattern. Supplying
// 2.5f as the expected value and 7.25f as the new value must SUCCEED: the exchange
// stores 7.25f and yields the stored 2.5f. Transposing the two pulls promotes 7.25f
// to the expected value, which MISSES the stored 2.5f, so nothing is stored and the
// exchange yields 2.5f as well. The two orientations AGREE on the returned bits and
// DISAGREE on memory, so the success direction asserts the STORED bits: 7.25f under
// the correct pull order, 2.5f under a transposition. Discriminating on storage is
// what makes this direction falsifiable — a returned-bits-only check observes 2.5f
// either way and would happily pass a swapped handler.
//
// A FAILURE direction follows, reporting raw bits: the expected value 7.25f misses
// the stored 2.5f, so the slot must survive at 2.5f and the returned value must be
// that same 2.5f. Transposing promotes 2.5f to the expected value, which now MATCHES
// and writes 7.25f — converting the intended failure into a write. This direction
// therefore catches a transposition INDEPENDENTLY of the success direction, and it
// does so on the surviving bits rather than on operand identity.
//
// Together the two directions bracket the pull boundary from both sides: one demands
// a write that a transposition suppresses, the other forbids a write that a
// transposition performs. Neither can pass a swapped handler.
//
// Expected output:
//   1            (successful exchange stored 7.25f, by bits)
//   1075838976   (failed exchange returned the stored 2.5f, by bits)
//   1075838976   (the slot still holds 2.5f, by bits)

using System;
using ILGPU;
using ILGPU.Runtime;

static class OrderBits
{
    // Spelled through BitConverter rather than Unsafe.As: the generated program
    // imports System but not System.Runtime.CompilerServices.
    public static float FromSingle(int bits) =>
        BitConverter.Int32BitsToSingle(bits);

    public static int ToSingle(float value) =>
        BitConverter.SingleToInt32Bits(value);
}

static class Kernels
{
    /// <summary>
    /// Seeds the slot from a caller-supplied bit pattern.
    /// </summary>
    /// <remarks>
    /// Seeding by bits keeps the sentinel free of any dependence on how the
    /// generated program parses float literals.
    /// </remarks>
    public static void SeedSlotFromBits(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        int bits)
    {
        slot[0] = OrderBits.FromSingle(bits);
    }

    /// <summary>
    /// Performs a SUCCESSFUL exchange whose new value and expected value are
    /// asymmetrically distinguishable, and reports the bits the SLOT ended with.
    /// </summary>
    /// <remarks>
    /// Reporting STORAGE rather than the returned value is deliberate. Under the
    /// correct pull order the exchange matches the stored expected value and writes
    /// the new value; under a transposition the promoted expected value misses and
    /// nothing is written. Both orientations happen to return the originally stored
    /// bits, so only the stored bits separate them.
    ///
    /// The stored value is deliberately neither +/-0.0 nor NaN, keeping this
    /// sentinel orthogonal to the signed-zero and NaN checks in SignedZeroCas.
    /// </remarks>
    public static void OperandOrderSentinelKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        ArrayView1D<int, Stride1D.Dense> storedBits)
    {
        // Success direction: the SECOND operand is the new value and the THIRD
        // is the expected value, so the exchange matches the stored 2.5f and
        // leaves 7.25f behind.
        _ = System.Threading.Interlocked.CompareExchange(
            ref slot[0], 7.25f, 2.5f);

        storedBits[0] = OrderBits.ToSingle(slot[0]);
    }

    /// <summary>
    /// Performs a FAILED exchange and reports both the returned bits and the
    /// bits the slot survived with.
    /// </summary>
    /// <remarks>
    /// This is the direction that attacks the pull boundary hardest. The expected
    /// value is 7.25f, which does not match the stored 2.5f, so NOTHING is stored
    /// and the slot survives at 2.5f. Transposing the two pulls promotes 2.5f to
    /// the expected value — which MATCHES — and offers 7.25f for storing, turning
    /// the intended failure into a write. Recording the SURVIVING slot bits
    /// separates the orientations by EFFECT rather than by operand identity: a
    /// transposition fingerprints the memory the kernel wrote, which an
    /// identity-only check cannot detect.
    /// </remarks>
    public static void OperandOrderFailureSentinelKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        ArrayView1D<int, Stride1D.Dense> observations)
    {
        var original = System.Threading.Interlocked.CompareExchange(
            ref slot[0], 2.5f, 7.25f);

        observations[0] = OrderBits.ToSingle(original);
        observations[1] = OrderBits.ToSingle(slot[0]);
    }
}

static class Program
{
    // Host-only: the IEEE-754 encodings compared by bits, never by magnitude.
    // StoredSeed doubles as the expected value of the succeeding exchange, which
    // is what lets the success direction discriminate on storage.
    private const int StoredSeed = 0x40200000;    // 2.5f
    private const int SevenAndQuarter = 0x40E80000; // 7.25f

    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;

        using var slot = stream.Allocate1D<float>(1);
        using var storedBits = stream.Allocate1D<int>(1);
        using var observations = stream.Allocate1D<int>(2);

        // Direction 1: the exchange SUCCEEDS and must leave 7.25f behind.
        stream.Launch((Index1D)1,
            index => Kernels.SeedSlotFromBits(index, slot.View, StoredSeed));
        stream.Synchronize();

        stream.Launch((Index1D)1,
            index => Kernels.OperandOrderSentinelKernel(
                index, slot.View, storedBits.View));
        stream.Synchronize();

        Console.WriteLine(
            storedBits.GetAsArray1D()[0] == SevenAndQuarter ? "1" : "0");

        // Direction 2: the exchange FAILS and the slot must survive untouched.
        // Reported as raw bits so a transposition shows up as a changed value
        // rather than merely a lost success.
        stream.Launch((Index1D)1,
            index => Kernels.SeedSlotFromBits(index, slot.View, StoredSeed));
        stream.Synchronize();

        stream.Launch((Index1D)1,
            index => Kernels.OperandOrderFailureSentinelKernel(
                index, slot.View, observations.View));
        stream.Synchronize();

        var observed = observations.GetAsArray1D();
        Console.WriteLine(observed[0]);
        Console.WriteLine(observed[1]);
    }
}
