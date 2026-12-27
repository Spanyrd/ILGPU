// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: ParallelUpdateLoops.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: BasicLoop / ParallelUpdateLoops
// Loops that hand the value of one variable to another. Every update at the end of an
// iteration must read the values from before the first one.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    // Leading digit: 1 2 3 4 5 6 7 8
    public static void LastValueKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int n = index.X + 1, last = -1;
        while (n > 0)
        {
            last = n;
            n /= 10;
        }
        output[index] = last;
    }

    // 0 1 1 2 3 5 8 13
    public static void FibonacciKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int a = 0, b = 1;
        for (int i = 0; i < index.X; i++)
        {
            int next = a + b;
            a = b;
            b = next;
        }
        output[index] = a;
    }

    // An odd number of swaps: 100 minus the index
    public static void SwapKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int a = index.X, b = 100;
        for (int i = 0; i < 3; i++)
        {
            int previous = a;
            a = b;
            b = previous;
        }
        output[index] = a - b;
    }

    // One rotation per halving step: 231 312 312 123 123 123 123 231
    public static void RotateKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int a = 1, b = 2, c = 3;
        int n = index.X + 1;
        while (n > 0)
        {
            int first = a;
            a = b;
            b = c;
            c = first;
            n /= 2;
        }
        output[index] = a * 100 + b * 10 + c;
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
            index => Kernels.LastValueKernel(index, output.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", output.GetAsArray1D()));

        stream.Launch((Index1D)8,
            index => Kernels.FibonacciKernel(index, output.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", output.GetAsArray1D()));

        stream.Launch((Index1D)8,
            index => Kernels.SwapKernel(index, output.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", output.GetAsArray1D()));

        stream.Launch((Index1D)8,
            index => Kernels.RotateKernel(index, output.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", output.GetAsArray1D()));
    }
}
