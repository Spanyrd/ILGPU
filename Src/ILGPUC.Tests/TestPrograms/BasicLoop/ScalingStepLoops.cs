// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: ScalingStepLoops.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: BasicLoop / ScalingStepLoops
// Loops whose counter is scaled rather than added to. The running total must not be
// mistaken for the counter, and a lane whose condition is false at the start must not
// run the body.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    // Digit sums of 9 to 16: 9 1 2 3 4 5 6 7
    public static void DigitSumKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int n = index.X + 9, sum = 0;
        while (n > 0)
        {
            sum += n % 10;
            n /= 10;
        }
        output[index] = sum;
    }

    // 1 + 2 + ... + 64 = 127, plus the index
    public static void PowerSumKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int sum = index.X;
        for (int i = 1; i < 100; i *= 2)
            sum += i;
        output[index] = sum;
    }

    // 1 3 4 7 8 10 11 15
    public static void ShiftSumKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int sum = 0;
        for (int i = index.X + 1; i > 0; i >>= 1)
            sum += i;
        output[index] = sum;
    }

    // Lanes 0 to 4 run no iteration: 0 1 2 3 4 2 3 3
    public static void HalvingKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int x = index.X;
        while (x > 4)
            x /= 2;
        output[index] = x;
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
        using var output = stream.Allocate1D<int>(8);

        stream.Launch((Index1D)8,
            index => Kernels.DigitSumKernel(index, output.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", output.GetAsArray1D()));

        stream.Launch((Index1D)8,
            index => Kernels.PowerSumKernel(index, output.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", output.GetAsArray1D()));

        stream.Launch((Index1D)8,
            index => Kernels.ShiftSumKernel(index, output.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", output.GetAsArray1D()));

        stream.Launch((Index1D)8,
            index => Kernels.HalvingKernel(index, output.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", output.GetAsArray1D()));
    }
}
