// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: InterlockedExchangeInt.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: InterlockedCas / InterlockedExchangeInt
// Verifies that System.Threading.Interlocked.Exchange honours the CLR contract:
// each call REPLACES the target and RETURNS THE OLD (PREVIOUS) value — NOT the
// newly stored one. Contrast Add/Increment/Decrement, which return the NEW value.
//
// Unlike the contended CAS programs, every lane owns its own slot and the
// exchanges within a lane are strictly sequenced, so the program is fully
// deterministic without any inter-lane synchronization.
// Seed: int slots = 100. Sequence per lane:
//   Exchange(7)  -> stores 7,   returns the original 100
//   Exchange(42) -> stores 42,  returns the original 7
//   Exchange(0)  -> stores 0,   returns the original 42
// Expected output (four lanes summed):
//   596  (4 x (100 + 7 + 42): the three OLD values)
//   0    (4 x 0: the slots left by the THIRD exchange)
//
// Discriminating power: accumulating the RETURNED values instead of the OLD ones
// would yield 4 x (7 + 42 + 0) = 196 on the first line, so the two contracts
// cannot both satisfy this program. The second line confirms the final store
// landed, ruling out a kernel that computed the exchanges but never wrote.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void InterlockedExchangeIntSeedKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> slots)
    {
        slots[index] = 100;
    }

    public static void InterlockedExchangeIntKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> slots,
        ArrayView1D<int, Stride1D.Dense> returns)
    {
        // Each call must yield the value BEFORE the replacement.
        int r1 = System.Threading.Interlocked.Exchange(ref slots[index], 7);
        int r2 = System.Threading.Interlocked.Exchange(ref slots[index], 42);
        int r3 = System.Threading.Interlocked.Exchange(ref slots[index], 0);
        returns[index] = r1 + r2 + r3;
    }
}

static class Program
{
    const int LaneCount = 4;

    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;

        using var slots = stream.Allocate1D<int>(LaneCount);
        using var returns = stream.Allocate1D<int>(LaneCount);

        stream.Launch((Index1D)LaneCount,
            index => Kernels.InterlockedExchangeIntSeedKernel(index, slots.View));
        stream.Synchronize();

        stream.Launch((Index1D)LaneCount,
            index => Kernels.InterlockedExchangeIntKernel(
                index, slots.View, returns.View));
        stream.Synchronize();

        int returnSum = 0;
        foreach (var r in returns.GetAsArray1D())
            returnSum += r;

        // The slots hold whatever the THIRD exchange wrote, i.e. 0 per lane.
        int slotSum = 0;
        foreach (var v in slots.GetAsArray1D())
            slotSum += v;

        Console.WriteLine(returnSum);
        Console.WriteLine(slotSum);
    }
}
