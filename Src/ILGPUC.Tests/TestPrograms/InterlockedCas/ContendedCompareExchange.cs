// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: ContendedCompareExchange.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: InterlockedCas / ContendedCompareExchange
// 1024 lanes race to add a quantum to one shared total through compare-exchange. Each
// lane retries until its exchange lands, so the total must equal LaneCount * Quantum.
//
// MSL exposes only the weak exchange (atomic_compare_exchange_weak_explicit), which may
// fail even when the slot still holds the expected value. A helper that abandons those
// attempts loses contributions and the total falls short.
//
// Expected output:
//   40960 (LaneCount 1024 x Quantum 40: no exchange is lost)

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void SeedAccumulator(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> accumulator)
    {
        accumulator[0] = 0;
    }

    /// <summary>
    /// Adds <paramref name="quantum"/> to a shared total through compare-exchange.
    /// </summary>
    /// <remarks>
    /// Written as the canonical retry loop: a failed exchange returns the value the
    /// slot holds, which becomes the next expected value.
    /// </remarks>
    public static void ContendedAccumulateKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> accumulator,
        int quantum)
    {
        var current = accumulator[0];
        var observed = System.Threading.Interlocked.CompareExchange(
            ref accumulator[0], current + quantum, current);

        while (observed != current)
        {
            current = observed;
            observed = System.Threading.Interlocked.CompareExchange(
                ref accumulator[0], current + quantum, current);
        }
    }
}

static class Program
{
    const int LaneCount = 1024;
    const int Quantum = 40;

    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;

        using var accumulator = stream.Allocate1D<int>(1);

        stream.Launch((Index1D)1,
            index => Kernels.SeedAccumulator(index, accumulator.View));
        stream.Synchronize();

        stream.Launch((Index1D)LaneCount,
            index => Kernels.ContendedAccumulateKernel(
                index, accumulator.View, Quantum));
        stream.Synchronize();

        Console.WriteLine(accumulator.GetAsArray1D()[0]);
    }
}
