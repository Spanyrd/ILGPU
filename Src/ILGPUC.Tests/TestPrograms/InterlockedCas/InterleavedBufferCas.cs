// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: InterleavedBufferCas.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: InterlockedCas / InterleavedBufferCas
// Float compare-exchanges that alternate between two buffers, over more than one SIMD
// batch. The address of the first buffer stays in use while the second one is computed,
// so each exchange must keep addressing its own buffer.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void InterleavedKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> first,
        ArrayView1D<float, Stride1D.Dense> second,
        ArrayView1D<float, Stride1D.Dense> returned)
    {
        ref float slot = ref first[index];
        Atomic.CompareExchange(ref slot, 0.0f, 1.0f);
        Atomic.CompareExchange(ref second[index], 0.0f, 2.0f);
        returned[index] = Atomic.CompareExchange(ref slot, 1.0f, 3.0f);
    }

    // Mixes exchanges, which need no pointer cast, with a compare-exchange
    public static void ExchangeThenCasKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> first,
        ArrayView1D<float, Stride1D.Dense> second,
        ArrayView1D<float, Stride1D.Dense> returned)
    {
        ref float slot = ref first[index];
        Atomic.Exchange(ref slot, 5.0f);
        Atomic.Exchange(ref second[index], 6.0f);
        returned[index] = Atomic.CompareExchange(ref slot, 5.0f, 7.0f);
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
        const int Length = 40;
        using var first = stream.Allocate1D(new float[Length]);
        using var second = stream.Allocate1D(new float[Length]);
        using var returned = stream.Allocate1D<float>(Length);

        stream.Launch((Index1D)Length,
            index => Kernels.InterleavedKernel(
                index, first.View, second.View, returned.View));
        stream.Synchronize();

        Console.WriteLine(Count(first.GetAsArray1D(), 3.0f));
        Console.WriteLine(Count(second.GetAsArray1D(), 2.0f));
        Console.WriteLine(Count(returned.GetAsArray1D(), 1.0f));

        stream.Launch((Index1D)Length,
            index => Kernels.ExchangeThenCasKernel(
                index, first.View, second.View, returned.View));
        stream.Synchronize();

        Console.WriteLine(Count(first.GetAsArray1D(), 7.0f));
        Console.WriteLine(Count(second.GetAsArray1D(), 6.0f));
        Console.WriteLine(Count(returned.GetAsArray1D(), 5.0f));
    }

    static int Count(float[] values, float expected)
    {
        int count = 0;
        foreach (var value in values)
            count += value == expected ? 1 : 0;
        return count;
    }
}
