// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: SignedZeroCas.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: InterlockedCas / SignedZeroCas
// A float compare-exchange compares bit patterns. The slot holds +0.0 and the comparand
// is -0.0. The two are equal by value but differ bitwise, so the exchange must fail and
// return the stored +0.0, leaving the slot untouched.
//
// A helper that classifies failures by value comparison treats this failure as
// spurious and retries forever. The harness kills the process on timeout, so that
// regression shows up as a failed test.
//
// The program also exchanges into slots holding special bit patterns. NaN never
// compares equal to itself, so only bit equality can recognize the stored payload;
// reporting the observed original as bits catches a lowering that converts
// numerically instead of preserving the pattern. Three patterns are exercised:
// the CANONICAL quiet NaN, a quiet NaN with a DISTINCTIVE payload (so a lowering
// that canonicalises the pattern cannot pass by accident), and a DENORMAL one
// binade below the smallest normal (so a flush-to-zero or a widening detour
// cannot slip through). The
// distinctive-payload case additionally echoes the seed back, guarding the
// precondition that the pattern really did reach the slot. Special values are
// spelled as bit patterns because the generated program resolves no static members
// beyond the ones it imports.
//
// Argument order is pinned separately by CasArgumentOrderSentinel.cs, which keeps
// this program focused on bit-pattern preservation.
//
// EXPECTED OUTPUT (nine lines, in order):
//   1 (the exchange returned positive zero, the stored value)
//   1 (the slot still holds positive zero afterwards)
//   1 (the canonical NaN exchange returned the stored payload bit-for-bit)
//   1 (the canonical NaN exchange LEFT ITS REPLACEMENT in the slot)
//   1 (the distinctive-payload seed arrived in the slot intact)
//   1 (the distinctive-payload exchange preserved it bit-for-bit)
//   1 (the distinctive-payload exchange LEFT ITS REPLACEMENT in the slot)
//   1 (the denormal survived the exchange bit-for-bit)
//   1 (the denormal exchange LEFT ITS REPLACEMENT in the slot)
//
// WHY EACH SPECIAL CASE READS THE SLOT BACK. CompareExchange returns the STORED
// value on BOTH success and failure, so asserting only the returned bits cannot
// distinguish "the exchange happened" from "the exchange was refused". A lowering
// that canonicalised the comparand before comparing (denormal 0x00400000 becoming
// zero, say) would FAIL the exchange, leave the slot untouched, and still return
// the original pattern — scoring a pass on the returned bits alone. Every special
// case therefore also asserts the slot afterwards holds the REPLACEMENT (1.0f,
// bits 0x3F800000), which only a SUCCESSFUL exchange can produce.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Bits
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
    public static void SeedSlot(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot)
    {
        slot[0] = 0.0f;
    }

    /// <summary>
    /// Exchanges +5.0 into a slot holding +0.0 while comparing against -0.0.
    /// </summary>
    /// <remarks>
    /// Bitwise the comparand differs from the stored value, so the exchange must
    /// fail and yield the stored +0.0. Relational comparison would call them equal.
    /// </remarks>
    public static void SignedZeroCasKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        ArrayView1D<float, Stride1D.Dense> returned)
    {
        returned[0] = System.Threading.Interlocked.CompareExchange(
            ref slot[0], 5.0f, -0.0f);
    }

    /// <summary>
    /// Writes a caller-supplied bit pattern into a float slot.
    /// </summary>
    /// <remarks>
    /// Seeding by bits keeps the specials (canonical NaN, 1.5f) free of any
    /// dependence on how the generated program parses float literals.
    /// </remarks>
    public static void SeedSlotFromBits(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        int bits)
    {
        slot[0] = Bits.FromSingle(bits);
    }

    /// <summary>
    /// Exchanges into a slot holding NaN and reports the ORIGINAL value's bits
    /// together with the bits the slot holds AFTERWARDS.
    /// </summary>
    /// <remarks>
    /// Comparing the stored NaN against itself supplies identical bit patterns, so
    /// the exchange must succeed and return that pattern untouched. Reporting bits
    /// is the only sound check: NaN is unordered with respect to every value,
    /// including itself.
    /// <para>
    /// The POST-SLOT bits are equally necessary. CompareExchange returns the stored
    /// value whether or not it succeeded, so the returned pattern alone cannot tell
    /// a performed exchange from a refused one. Reading the slot afterwards captures
    /// the REPLACEMENT (1.0f), which only a success writes.
    /// </para>
    /// </remarks>
    public static void NanPayloadPreservationKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> nanSlot,
        ArrayView1D<int, Stride1D.Dense> returnedBits,
        ArrayView1D<int, Stride1D.Dense> slotBits)
    {
        var nan = nanSlot[0];
        var original = System.Threading.Interlocked.CompareExchange(
            ref nanSlot[0], 1.0f, nan);

        // Reported as bits: comparing NaN relationally is always false.
        returnedBits[0] = Bits.ToSingle(original);

        // Proof the exchange LANDED: a refused exchange leaves the seed behind.
        slotBits[0] = Bits.ToSingle(nanSlot[0]);
    }

    /// <summary>
    /// Exchanges into a slot holding a DENORMAL and reports the ORIGINAL value's
    /// bits together with the bits the slot holds AFTERWARDS.
    /// </summary>
    /// <remarks>
    /// Structurally the same exchange as
    /// <see cref="NanPayloadPreservationKernel"/> — compare the stored value
    /// against itself, so the exchange succeeds and must hand back the stored
    /// pattern — but the SUBJECT differs, and the subject is what distinguishes
    /// the two carriers: a NaN stresses payload preservation, whereas a denormal
    /// stresses flushing toward zero and renormalisation through a wider
    /// intermediate. Naming the kernel after its subject keeps a failure readable
    /// instead of pointing at a NaN kernel that never saw a NaN.
    /// <para>
    /// The POST-SLOT bits matter MOST here. A lowering that canonicalised the
    /// comparand — flushing the denormal 0x00400000 to zero, for instance — would
    /// fail the exchange, leave the denormal in place, and STILL return the
    /// original pattern. Only the slot read-back reveals the refusal.
    /// </para>
    /// </remarks>
    public static void DenormalPreservationKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> denormalSlot,
        ArrayView1D<int, Stride1D.Dense> returnedBits,
        ArrayView1D<int, Stride1D.Dense> slotBits)
    {
        var denormal = denormalSlot[0];
        var original = System.Threading.Interlocked.CompareExchange(
            ref denormalSlot[0], 1.0f, denormal);

        // Reported as bits: relational comparison cannot speak to a denormal's
        // magnitude, and a flushed result would compare equal to zero.
        returnedBits[0] = Bits.ToSingle(original);

        // Proof the exchange LANDED: a refused exchange leaves the seed behind.
        slotBits[0] = Bits.ToSingle(denormalSlot[0]);
    }

    /// <summary>
    /// Reports the bits currently held in the slot WITHOUT performing an exchange.
    /// </summary>
    /// <remarks>
    /// Used by the payload-preserving exchanges below to prove the SEED arrived
    /// intact. A payload check that only inspects the returned value cannot tell a
    /// faithful carrier apart from one that rewrote the slot before comparing, so
    /// the seed is echoed back through the same bit channel the assertions use.
    /// </remarks>
    public static void ReportSlotBitsKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slot,
        ArrayView1D<int, Stride1D.Dense> observedBits)
    {
        observedBits[0] = Bits.ToSingle(slot[0]);
    }
}

static class Program
{
    // Host-only: 0xFFC00000 is a quiet NaN carrying the canonical payload. Kept
    // out of the kernel-visible classes because a constant referenced from a
    // kernel body is folded into the generated source, where the literal has no
    // meaning.
    private const int QuietNaNSingle = unchecked((int)0xFFC00000);

    // A DIFFERENT quiet NaN, chosen so a payload-carrying exchange cannot be
    // confused with one that merely preserves "some NaN". Canonicalising a NaN to
    // the default quiet-NaN pattern, or narrowing it through a double detour,
    // destroys the trailing payload bits and shows up here as a mismatch.
    //
    // WHAT MAKES THIS PATTERN SAFE UNDER PAYLOAD MANGLING. The exponent field is
    // all-ones, which is what places the value in the NaN class and separates it
    // from infinity. Sign plays no part in that: this pattern is POSITIVE
    // (0x7FF00000) while the canonical NaN above is NEGATIVE (0xFFC00000), so the
    // two differ in sign as well as payload. Clearing the lowest mantissa bit
    // cannot escape the NaN class, because the exponent is untouched, so the
    // result stays a NaN and the exchange still succeeds. The assertion then
    // isolates PAYLOAD drift rather than collapsing into a benign failure.
    //
    // The pattern retains a distinctive payload (mantissa 0x700000, versus the
    // canonical 0x400000), which is the property this case exists to test.
    private const int DistinctPayloadNaNSingle = unchecked((int)0x7FF00000);

    // A denormal one binade below the smallest normal: exponent field zero,
    // mantissa 0x400000, i.e. 2^-127. A lowering that flushes denormals toward
    // zero, or that widens to double and renormalises, loses this pattern
    // outright.
    private const int DenormalSingle = unchecked((int)0x00400000);

    // The REPLACEMENT every special-case exchange stores: 1.0f. Its bits are the
    // fingerprint of a SUCCESSFUL exchange, because CompareExchange returns the
    // stored value on failure too — a slot holding this pattern can only have
    // gotten there by landing the exchange.
    private const int ReplacementSingle = unchecked((int)0x3F800000);

    static bool IsPositiveZero(float value) =>
        value == 0.0f && Bits.ToSingle(value) == 0;

    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;

        using var slot = stream.Allocate1D<float>(1);
        using var returned = stream.Allocate1D<float>(1);

        stream.Launch((Index1D)1,
            index => Kernels.SeedSlot(index, slot.View));
        stream.Synchronize();

        stream.Launch((Index1D)1,
            index => Kernels.SignedZeroCasKernel(index, slot.View, returned.View));
        stream.Synchronize();

        Console.WriteLine(IsPositiveZero(returned.GetAsArray1D()[0]) ? "1" : "0");
        Console.WriteLine(IsPositiveZero(slot.GetAsArray1D()[0]) ? "1" : "0");

        RunNaNPayloadCheck(stream);
        RunDistinctPayloadCheck(stream);
        RunDenormalCheck(stream);
    }

    /// <summary>
    /// Exercises the NaN half of the lowering.
    /// </summary>
    private static void RunNaNPayloadCheck(AcceleratorStream stream)
    {
        using var nanSlot = stream.Allocate1D<float>(1);
        using var nanBits = stream.Allocate1D<int>(1);
        using var slotBits = stream.Allocate1D<int>(1);

        stream.Launch((Index1D)1,
            index => Kernels.SeedSlotFromBits(index, nanSlot.View, QuietNaNSingle));
        stream.Synchronize();

        stream.Launch((Index1D)1,
            index => Kernels.NanPayloadPreservationKernel(
                index, nanSlot.View, nanBits.View, slotBits.View));
        stream.Synchronize();

        // The exchange must return the stored payload bit-for-bit.
        Console.WriteLine(
            nanBits.GetAsArray1D()[0] == QuietNaNSingle ? "1" : "0");

        // And it must have WRITTEN the replacement: a refused exchange scores a
        // pass on the returned bits alone, so this is what makes the case bite.
        Console.WriteLine(
            slotBits.GetAsArray1D()[0] == ReplacementSingle ? "1" : "0");
    }

    /// <summary>
    /// Repeats the NaN check with a NON-canonical payload, and echoes the seed
    /// back so a rewrite of the slot is caught rather than assumed away.
    /// </summary>
    private static void RunDistinctPayloadCheck(AcceleratorStream stream)
    {
        using var slot = stream.Allocate1D<float>(1);
        using var seedEcho = stream.Allocate1D<int>(1);
        using var returnedBits = stream.Allocate1D<int>(1);
        using var slotBits = stream.Allocate1D<int>(1);

        stream.Launch((Index1D)1,
            index => Kernels.SeedSlotFromBits(
                index, slot.View, DistinctPayloadNaNSingle));
        stream.Synchronize();

        // Guard the precondition: if the seed itself did not arrive intact, the
        // exchange result below would be meaningless.
        stream.Launch((Index1D)1,
            index => Kernels.ReportSlotBitsKernel(index, slot.View, seedEcho.View));
        stream.Synchronize();

        stream.Launch((Index1D)1,
            index => Kernels.NanPayloadPreservationKernel(
                index, slot.View, returnedBits.View, slotBits.View));
        stream.Synchronize();

        Console.WriteLine(seedEcho.GetAsArray1D()[0] == DistinctPayloadNaNSingle
            ? "1" : "0");
        Console.WriteLine(
            returnedBits.GetAsArray1D()[0] == DistinctPayloadNaNSingle
                ? "1" : "0");

        // The distinctive payload must have been OVERWRITTEN by the replacement.
        Console.WriteLine(
            slotBits.GetAsArray1D()[0] == ReplacementSingle ? "1" : "0");
    }

    /// <summary>
    /// Preserves a denormal through the exchange, checked by exact bits.
    /// </summary>
    private static void RunDenormalCheck(AcceleratorStream stream)
    {
        using var slot = stream.Allocate1D<float>(1);
        using var returnedBits = stream.Allocate1D<int>(1);
        using var slotBits = stream.Allocate1D<int>(1);

        stream.Launch((Index1D)1,
            index => Kernels.SeedSlotFromBits(index, slot.View, DenormalSingle));
        stream.Synchronize();

        stream.Launch((Index1D)1,
            index => Kernels.DenormalPreservationKernel(
                index, slot.View, returnedBits.View, slotBits.View));
        stream.Synchronize();

        Console.WriteLine(
            returnedBits.GetAsArray1D()[0] == DenormalSingle ? "1" : "0");

        // The strongest of the three read-backs: a comparand canonicalised toward
        // zero fails the exchange, returns the denormal unchanged, and would pass
        // the line above. Only the slot showing 1.0f proves it succeeded.
        Console.WriteLine(
            slotBits.GetAsArray1D()[0] == ReplacementSingle ? "1" : "0");
    }
}
