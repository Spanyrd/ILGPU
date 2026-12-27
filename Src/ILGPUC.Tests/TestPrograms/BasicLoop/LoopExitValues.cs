// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: LoopExitValues.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

// Test program: BasicLoop / LoopExitValues
// Loops in which every lane runs a different number of iterations. The same functions
// run in the kernel and on the host, and the program prints the lanes that disagree.

using System;
using ILGPU;
using ILGPU.Runtime;

static class Loops
{
    // Bool flag as the condition
    public static int Flag(int x)
    {
        int count = 0;
        bool done = false;
        while (!done)
        {
            count++;
            done = count > x;
        }
        return count;
    }

    // A variable that trails another by one iteration
    public static int Previous(int x)
    {
        int previous = 0;
        int current = 1;
        int count = 0;
        do
        {
            previous = current;
            current = current * 3 % 17;
            count++;
        } while (count <= x);
        return previous * 100 + current;
    }

    // The counter is read after the loop
    public static int Counter(int x)
    {
        int sum = 0;
        int i;
        for (i = 0; i < x; i++)
            sum += i;
        return sum * 100 + i;
    }

    // The step differs between lanes
    public static int Step(int x)
    {
        int count = 0;
        for (int i = 0; i < 20; i += x + 1)
            count++;
        return count;
    }

    // The exit test is an inequality that differs between lanes
    public static int NotEqual(int x)
    {
        int count = 0;
        for (int i = 0; i != x; i++)
            count += 2;
        return count;
    }

    // The counter starts at the kernel index, which is read again
    public static int StartAtIndex(int x)
    {
        int sum = 0;
        for (int i = x; i < 14; i++)
            sum += i;
        return sum * 100 + x;
    }

    // The counter runs down
    public static int Countdown(int x)
    {
        int sum = 0;
        int i;
        for (i = x; i > 0; i--)
            sum += i;
        return sum * 100 + i;
    }

    // An inner loop whose bound is the outer counter
    public static int Nested(int x)
    {
        int sum = 0;
        int i = 0;
        while (i < x)
        {
            int j = 0;
            do
            {
                sum += j + 1;
                j++;
            } while (j < i);
            i++;
        }
        return sum * 100 + i;
    }
}

static class Kernels
{
    public static void FlagKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> output) =>
        output[index] = Loops.Flag(index.X);

    public static void PreviousKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> output) =>
        output[index] = Loops.Previous(index.X);

    public static void CounterKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> output) =>
        output[index] = Loops.Counter(index.X);

    public static void StepKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> output) =>
        output[index] = Loops.Step(index.X);

    public static void NotEqualKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> output) =>
        output[index] = Loops.NotEqual(index.X);

    public static void StartAtIndexKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> output) =>
        output[index] = Loops.StartAtIndex(index.X);

    public static void CountdownKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> output) =>
        output[index] = Loops.Countdown(index.X);

    public static void NestedKernel(
        Index1D index, ArrayView1D<int, Stride1D.Dense> output) =>
        output[index] = Loops.Nested(index.X);

    // The value that ends the loop is loaded in the exit test
    public static void HeaderLoadKernel(
        Index1D index,
        ArrayView1D<int, Stride1D.Dense> data,
        ArrayView1D<int, Stride1D.Dense> output)
    {
        int value;
        int i = 0;
        while ((value = data[index.X + i]) > 3)
            i++;
        output[index] = value * 100 + i;
    }
}

static class Program
{
    const int Length = 13;

    static void Main()
    {
        using var context = Context.Create(b => b.Default());
        using var accelerator = context.GetPreferredDevice(preferCPU: true)
            .CreateAccelerator(context);
        var stream = accelerator.DefaultStream;
        using var output = stream.Allocate1D<int>(Length);

        stream.Launch((Index1D)Length,
            index => Kernels.FlagKernel(index, output.View));
        Report(stream, "Flag", output.GetAsArray1D(), Loops.Flag);

        stream.Launch((Index1D)Length,
            index => Kernels.PreviousKernel(index, output.View));
        Report(stream, "Previous", output.GetAsArray1D(), Loops.Previous);

        stream.Launch((Index1D)Length,
            index => Kernels.CounterKernel(index, output.View));
        Report(stream, "Counter", output.GetAsArray1D(), Loops.Counter);

        stream.Launch((Index1D)Length,
            index => Kernels.StepKernel(index, output.View));
        Report(stream, "Step", output.GetAsArray1D(), Loops.Step);

        stream.Launch((Index1D)Length,
            index => Kernels.NotEqualKernel(index, output.View));
        Report(stream, "NotEqual", output.GetAsArray1D(), Loops.NotEqual);

        stream.Launch((Index1D)Length,
            index => Kernels.StartAtIndexKernel(index, output.View));
        Report(stream, "StartAtIndex", output.GetAsArray1D(), Loops.StartAtIndex);

        stream.Launch((Index1D)Length,
            index => Kernels.CountdownKernel(index, output.View));
        Report(stream, "Countdown", output.GetAsArray1D(), Loops.Countdown);

        stream.Launch((Index1D)Length,
            index => Kernels.NestedKernel(index, output.View));
        Report(stream, "Nested", output.GetAsArray1D(), Loops.Nested);

        var data = new int[32];
        for (int i = 0; i < data.Length; i++)
            data[i] = i % 7 == 6 ? i / 7 : 4 + i;
        using var input = stream.Allocate1D(data);
        stream.Launch((Index1D)Length,
            index => Kernels.HeaderLoadKernel(index, input.View, output.View));
        Report(stream, "HeaderLoad", output.GetAsArray1D(), x =>
        {
            int i = 0;
            while (data[x + i] > 3)
                i++;
            return data[x + i] * 100 + i;
        });
    }

    static void Report(
        AcceleratorStream stream, string name, int[] actual, Func<int, int> expected)
    {
        stream.Synchronize();
        var wrong = "";
        for (int i = 0; i < actual.Length; i++)
        {
            if (actual[i] != expected(i))
                wrong += $" [{i}] {actual[i]} instead of {expected(i)}";
        }
        Console.WriteLine($"{name}:{(wrong.Length == 0 ? " ok" : wrong)}");
    }
}
