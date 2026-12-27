// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: AtomicMakeAtomicSingleAndBranchMerge.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------


// disable: max_line_length
// Test program: AtomicsFloat64 / AtomicMakeAtomicSingleAndBranchMerge
// Line 1: 64 threads each add 1.0 to a location holding 100.0 through a single
//         Atomic.MakeAtomic call whose result is discarded. Expected: 164
// Lines 2-6: a plain if-without-else merge with separate input and output
//         buffers. Expected: 0, 1, 1, 30, 40

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void InitializeTargetKernel(
        Index1D index,
        ArrayView1D<double, Stride1D.Dense> data) =>
        data[index] = 100.0;

    public static void SingleMakeAtomicKernel(
        Index1D index,
        ArrayView1D<double, Stride1D.Dense> data)
    {
        Atomic.MakeAtomic(
            ref data[0],
            1.0,
            (current, val) => current + val,
            (ref double target, double compare, double val) =>
                Atomic.CompareExchange(ref target, compare, val));
    }

    public static void InitializeInputKernel(
        Index1D index,
        ArrayView1D<double, Stride1D.Dense> input) =>
        input[index] = (index.X + 1) * 10.0;

    public static void IfWithoutElseKernel(
        Index1D index,
        ArrayView1D<double, Stride1D.Dense> input,
        ArrayView1D<double, Stride1D.Dense> output)
    {
        double x = 1.0;
        if (index.X > 1)
            x = input[index.X];
        output[index.X + 1] = x;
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

        using var target = stream.Allocate1D<double>(1);
        stream.Launch(
            (Index1D)1,
            index => Kernels.InitializeTargetKernel(index, target.View));
        stream.Launch(
            (Index1D)64,
            index => Kernels.SingleMakeAtomicKernel(index, target.View));
        stream.Synchronize();
        Console.WriteLine((int)target.GetAsArray1D()[0]);

        using var input = stream.Allocate1D<double>(4);
        using var output = stream.Allocate1D<double>(5);
        output.MemSetToZero();
        stream.Launch(
            (Index1D)4,
            index => Kernels.InitializeInputKernel(index, input.View));
        stream.Launch(
            (Index1D)4,
            index => Kernels.IfWithoutElseKernel(index, input.View, output.View));
        stream.Synchronize();
        foreach (var value in output.GetAsArray1D())
            Console.WriteLine((int)value);
    }
}
