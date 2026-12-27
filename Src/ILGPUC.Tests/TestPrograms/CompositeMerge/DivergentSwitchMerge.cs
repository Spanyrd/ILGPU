// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: DivergentSwitchMerge.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: CompositeMerge / DivergentSwitchMerge
// Primitive merges out of switches whose selector differs BETWEEN LANES. Each
// lane must receive the value its own case assigned, and a lane falling into no
// case must keep whatever it carried into the switch.
//
// Lives under TestPrograms/ so the conventional layout holds: the csproj excludes
// TestPrograms/** from Compile and copies it as Content, so WHICH CLASS NAMES a
// file decides whether it participates — nothing about the directory restricts
// the backend. The driver below prefers a CPU accelerator, which suits these
// deterministically-divergent programs.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Kernels
{
    public static void TwoCaseKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int v = 0;
        switch (index.X % 3)
        {
            case 0: v = 10; break;
            case 1: v = 20; break;
            default: v = 30; break;
        }
        output[index] = v;
    }

    // Three or more dense case labels keep a switch in the IR; two lower
    // to a chain of ifs.
    public static void JumpTableKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int v = 0;
        switch (index.X % 4)
        {
            case 0: v = 10; break;
            case 1: v = 20; break;
            case 2: v = 25; break;
            default: v = 30; break;
        }
        output[index] = v;
    }

    // Lanes that match no case keep the value from before the switch.
    public static void NoDefaultKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int v = index.X * 7;
        switch (index.X % 4)
        {
            case 0: v = output[index] + 100; break;
            case 1: v = output[index] + index.X + 200; break;
            case 2: v = index.X + 300; break;
        }
        output[index] = v;
    }

    // The switch and the enclosing if share one merge block.
    public static void NestedKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int v;
        if (index.X < 5)
        {
            switch (index.X % 4)
            {
                case 0: v = 10; break;
                case 1: v = 20; break;
                case 2: v = 25; break;
                default: v = 30; break;
            }
        }
        else
        {
            v = -1;
        }
        output[index] = v;
    }

    // A case that ASSIGNS NOTHING must leave the incoming value standing on
    // that lane. Selector cycles over 4, so lanes 0..3 exercise: assign, assign,
    // EMPTY CASE, fall-through-retains.
    //
    // Expected per lane (input seed = index.X * 7):
    //   X%4==0 -> 10                       (assigned)
    //   X%4==1 -> 20                       (assigned)
    //   X%4==2 -> seed retained            (empty case: break, no assignment)
    //   X%4==3 -> seed retained            (matched no case)
    public static void EmptyCaseKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int v = index.X * 7;
        switch (index.X % 4)
        {
            case 0: v = 10; break;
            case 1: v = 20; break;
            case 2: break;                  // deliberately assigns nothing
        }
        output[index] = v;
    }

    // A POPULATED DEFAULT supplies the value for unmatched lanes while the
    // matched lanes overwrite theirs. Selector cycles over 4.
    //
    // Shares its switch shape with JumpTableKernel above; the difference is the
    // incoming value. Here v STARTS NON-ZERO (index.X * 7), so the default arm
    // OVERWRITES a live incoming value and the merge must discard it. JumpTableKernel
    // seeds v with 0, so its default arm cannot reveal a missed initializer. Keeping
    // both pins the two distinct situations rather than duplicating one.
    //
    // Expected per lane (seed = index.X * 7):
    //   X%4==0 -> 10
    //   X%4==1 -> 20
    //   X%4==2 -> 25
    //   X%4==3 -> 30 (default)
    public static void WritingDefaultKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int v = index.X * 7;
        switch (index.X % 4)
        {
            case 0: v = 10; break;
            case 1: v = 20; break;
            case 2: v = 25; break;
            default: v = 30; break;
        }
        output[index] = v;
    }

}

static class Program
{
    // Every launch site is spelled DIRECTLY against a named kernel: the test
    // harness extracts each kernel individually and rewrites its call sites, so
    // routing launches through an indirect lambda hides them ("Could not
    // resolve kernel 'Invoke', using stub").
    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;

        using var twoCase = stream.Allocate1D(new int[8]);
        stream.Launch((Index1D)8,
            index => Kernels.TwoCaseKernel(index, twoCase.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", twoCase.GetAsArray1D()));

        using var jumpTable = stream.Allocate1D(new int[8]);
        stream.Launch((Index1D)8,
            index => Kernels.JumpTableKernel(index, jumpTable.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", jumpTable.GetAsArray1D()));

        using var noDefault = stream.Allocate1D(new int[8]);
        stream.Launch((Index1D)8,
            index => Kernels.NoDefaultKernel(index, noDefault.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", noDefault.GetAsArray1D()));

        using var nested = stream.Allocate1D(new int[8]);
        stream.Launch((Index1D)8,
            index => Kernels.NestedKernel(index, nested.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", nested.GetAsArray1D()));

        using var emptyCase = stream.Allocate1D(new int[8]);
        stream.Launch((Index1D)8,
            index => Kernels.EmptyCaseKernel(index, emptyCase.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", emptyCase.GetAsArray1D()));

        using var writingDefault = stream.Allocate1D(new int[8]);
        stream.Launch((Index1D)8,
            index => Kernels.WritingDefaultKernel(index, writingDefault.View));
        stream.Synchronize();
        Console.WriteLine(string.Join(" ", writingDefault.GetAsArray1D()));
    }
}
