// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: AtomicCasArgumentOrderSentinel.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: InterlockedCas / AtomicCasArgumentOrderSentinel
// Companion to CasArgumentOrderSentinel, which pins the operand order of the
// System.Threading.Interlocked.CompareExchange spelling. This program pins the
// OTHER producer of an AtomicCAS node: ILGPU's own Atomic.CompareExchange.
//
// WHY A SEPARATE PROGRAM. The two spellings reach the IR through DIFFERENT
// handlers with OPPOSITE declaration orders:
//   Atomic.CompareExchange(ref target, compare, value)
//   Interlocked.CompareExchange(ref location, value, comparand)
// Both funnel into CreateAtomicCAS(location, target, value, compareValue), so
// each handler must reconcile the difference itself. A transposition in EITHER
// handler is invisible to the other's sentinel, which is why one program cannot
// stand in for the other.
//
// The slot holds 2.5f. Declared order puts 2.5f in the COMPARE slot and 7.25f in
// the VALUE slot, so the exchange must SUCCEED, store 7.25f and return 2.5f.
// Transposing the pulls promotes 7.25f to the comparator, which misses the
// stored 2.5f: nothing is stored, and the return is 2.5f as well. Returned bits
// therefore agree across both orientations while MEMORY disagrees, so the
// success direction asserts the STORED bits — 7.25f correct, 2.5f transposed.
//
// A FAILURE direction follows. Comparing against 7.25f misses the stored 2.5f,
// so the slot must survive at 2.5f. Transposing promotes 2.5f to the comparator,
// which MATCHES, and writes 7.25f — converting the intended failure into a write.
// Like the sibling program, this brackets the pull boundary from both sides.
//
// Expected output:
//   1            (successful exchange stored 7.25f, by bits)
//   1075838976   (failed exchange returned the stored 2.5f, by bits)
//   1075838976   (the slot still holds 2.5f, by bits)

using System;
using ILGPU;
using ILGPU.Runtime;

static class AtomicOrderBits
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
        slot[0] = AtomicOrderBits.FromSingle(bits);
    }

    /// <summary>
    /// Successful exchange through the ILGPU spelling; reports the bits the
    /// SLOT ended with.
    /// </summary>
    /// <remarks>
    /// Storage rather than the returned value is the discriminating quantity:
    /// both orientations return the originally stored bits, and only the correct
    /// orientation writes.
    /// </remarks>
    public static void AtomicOperandOrderSentinelKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        ArrayView1D<int, Stride1D.Dense> storedBits)
    {
        // Declared order: (ref target, compare, value). The SECOND operand is
        // the expected value and the THIRD is the new value — the inverse of
        // the Interlocked spelling's arrangement.
        _ = Atomic.CompareExchange(ref slot[0], 2.5f, 7.25f);

        storedBits[0] = AtomicOrderBits.ToSingle(slot[0]);
    }

    /// <summary>
    /// Failed exchange through the ILGPU spelling; reports the returned bits and
    /// the bits the slot survived with.
    /// </summary>
    /// <remarks>
    /// Attacking the boundary from the other side: comparing against 7.25f must
    /// MISS, leaving the slot at 2.5f. A transposition promotes 2.5f to the
    /// comparator, which matches, and writes 7.25f.
    /// </remarks>
    public static void AtomicOperandOrderFailureSentinelKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        ArrayView1D<int, Stride1D.Dense> observations)
    {
        var original = Atomic.CompareExchange(ref slot[0], 7.25f, 2.5f);

        observations[0] = AtomicOrderBits.ToSingle(original);
        observations[1] = AtomicOrderBits.ToSingle(slot[0]);
    }
}

static class Program
{
    // Host-only: the IEEE-754 encodings compared by bits, never by magnitude.
    private const int StoredSeed = 0x40200000;      // 2.5f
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
            index => Kernels.AtomicOperandOrderSentinelKernel(
                index, slot.View, storedBits.View));
        stream.Synchronize();

        Console.WriteLine(
            storedBits.GetAsArray1D()[0] == SevenAndQuarter ? "1" : "0");

        // Direction 2: the exchange FAILS and the slot must survive untouched.
        stream.Launch((Index1D)1,
            index => Kernels.SeedSlotFromBits(index, slot.View, StoredSeed));
        stream.Synchronize();

        stream.Launch((Index1D)1,
            index => Kernels.AtomicOperandOrderFailureSentinelKernel(
                index, slot.View, observations.View));
        stream.Synchronize();

        var observed = observations.GetAsArray1D();
        Console.WriteLine(observed[0]);
        Console.WriteLine(observed[1]);
    }
}
