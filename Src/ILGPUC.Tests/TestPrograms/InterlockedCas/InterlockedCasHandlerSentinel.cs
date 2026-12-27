// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: InterlockedCasHandlerSentinel.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: InterlockedCas / InterlockedCasHandlerSentinel
// Gives the Interlocked.CompareExchange intrinsic handler (the generator-table
// target for the PlatformSupport.Interlocked shim) a NAMED execution-level
// witness. The pre-existing InterlockedCompareExchange program already traverses
// this handler — mutating the handler's pull order flips that program red — but
// its coverage is incidental: it asserts aggregate sums, so a regression that
// cancels across lanes could slip through. This sentinel states one contract per
// printed line and discriminates on MEMORY, not just on returned values.
//
// Contract 1 (success direction): the slot holds 7. Comparing against 7 and
// exchanging for 42 must SUCCEED: the exchange stores 42 and yields the stored
// 7. A transposed pull order promotes 42 to the expected value, which misses
// the stored 7, so nothing is stored — the slot line drops by 35.
//
// Contract 2 (failure direction): the slot holds 42. Comparing against 7 must
// MISS: nothing is stored and the exchange yields the current value 42. A
// transposition promotes 7 to the expected value, which now matches, turning
// the intended failure into a write of 99 — visible as a changed slot line.
//
// Expected output:
//   49   (contract 1: yield 7 + contract 2: yield 42)
//   42   (the slot survived at 42 after the failed exchange)

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    /// <summary>
    /// Seeds the slot with the expected value of the succeeding exchange.
    /// </summary>
    public static void SeedSlot(Index1D index, ArrayView1D<int, Stride1D.Dense> slot)
    {
        slot[0] = 7;
    }

    /// <summary>
    /// Successful exchange through the CLR spelling, then a failed one. Records
    /// the summed yielded values and the surviving slot contents.
    /// </summary>
    public static void InterlockedCasHandlerSentinelKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> slot,
        ArrayView1D<int, Stride1D.Dense> yields)
    {
        // Slot holds 7 (seeded above). The exchange matches and must leave
        // 42 behind.
        int success = System.Threading.Interlocked.CompareExchange(
            ref slot[0], 42, 7);

        // Slot now holds 42. The expected value 7 misses; nothing is stored
        // and the call yields the current value.
        int failure = System.Threading.Interlocked.CompareExchange(
            ref slot[0], 99, 7);

        yields[0] = success + failure;
    }
}

static class Program
{
    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;

        using var slot = stream.Allocate1D<int>(1);
        using var yields = stream.Allocate1D<int>(1);

        // Deterministic seed through a kernel: no host-device transfer is
        // involved, matching the house style of the other sentinel programs.
        stream.Launch((Index1D)1,
            index => Kernels.SeedSlot(index, slot.View));
        stream.Synchronize();

        stream.Launch((Index1D)1,
            index => Kernels.InterlockedCasHandlerSentinelKernel(
                index, slot.View, yields.View));
        stream.Synchronize();

        Console.WriteLine(yields.GetAsArray1D()[0]);
        Console.WriteLine(slot.GetAsArray1D()[0]);
    }
}
