// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: DivergentSwitchStructMerge.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: CompositeMerge / DivergentSwitchStructMerge
// A switch whose selector differs between lanes and whose cases all rebuild the
// same struct value.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public struct Pair
    {
        public int First;
        public int Second;
    }

    // First + case value: 1 12 23 34 5 16 27 38, then Second: 0 2 4 6 8 10 12 14
    public static void SharedStructKernel(
        Index1D index,
        ArrayView1D<Pair, Stride1D.Dense> pairs,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int first = index.X + 1;
        int second = index.X * 2;
        int extra;
        Pair passed;
        switch (index.X % 4)
        {
            case 0:
                extra = 0;
                passed = new Pair { First = first, Second = second };
                break;
            case 1:
                extra = 10;
                passed = new Pair { First = first, Second = second };
                break;
            case 2:
                extra = 20;
                passed = new Pair { First = first, Second = second };
                break;
            default:
                extra = 30;
                passed = new Pair { First = first, Second = second };
                break;
        }
        pairs[index] = passed;
        output[index] = extra;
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
        using var pairs = stream.Allocate1D<Kernels.Pair>(8);
        using var output = stream.Allocate1D<int>(8);

        stream.Launch((Index1D)8,
            index => Kernels.SharedStructKernel(index, pairs.View, output.View));
        stream.Synchronize();

        var pairValues = pairs.GetAsArray1D();
        var extras = output.GetAsArray1D();
        for (int i = 0; i < pairValues.Length; i++)
        {
            Console.WriteLine(
                $"{pairValues[i].First + extras[i]} {pairValues[i].Second}");
        }
    }
}
