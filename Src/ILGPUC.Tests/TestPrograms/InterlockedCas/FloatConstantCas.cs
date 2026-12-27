// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FloatConstantCas.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: InterlockedCas / FloatConstantCas
// A float compare-exchange against the constant the kernel has just stored. The two
// only match when the generated source carries the exact constant.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void ConstantKernel(
        Index1D index,
        ArrayView1D<float, Stride1D.Dense> slots)
    {
        slots[0] = 3.1415927f;
        slots[1] = 1e-7f;
        slots[2] = 1.5e30f;
        slots[3] = 16777216f;
        Atomic.CompareExchange(ref slots[0], 3.1415927f, 5.0f);
        Atomic.CompareExchange(ref slots[1], 1e-7f, 6.0f);
        Atomic.CompareExchange(ref slots[2], 1.5e30f, 7.0f);
        Atomic.CompareExchange(ref slots[3], 16777216f, 8.0f);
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
        using var slots = stream.Allocate1D<float>(4);

        stream.Launch((Index1D)1,
            index => Kernels.ConstantKernel(index, slots.View));
        stream.Synchronize();

        Console.WriteLine(string.Join(" ", slots.GetAsArray1D()));
    }
}
