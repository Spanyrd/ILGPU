// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: DoWhileConstantStart.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: BasicLoop / DoWhileConstantStart
// A do-while loop whose variable starts from a constant.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    // 2 4 4 8 8 8 8 16
    public static void DoublingKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int limit = index.X + 2;
        int value = 1;
        do
        {
            value *= 2;
        } while (value < limit);
        output[index] = value;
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
            index => Kernels.DoublingKernel(index, output.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", output.GetAsArray1D()));
    }
}
