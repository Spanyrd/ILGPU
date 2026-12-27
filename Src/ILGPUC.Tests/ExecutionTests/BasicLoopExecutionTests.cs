// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: BasicLoopExecutionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.Backends;
using ILGPUC.Tests.Framework;
using System.Threading.Tasks;
using Xunit;
using Xunit.Abstractions;

namespace ILGPUC.Tests.ExecutionTests;

public abstract class BasicLoopExecutionTests : ExecutionTestBase
{
    protected BasicLoopExecutionTests(ITestOutputHelper output, BackendType backend)
        : base(output, backend) { }

    /// <summary>
    /// Checks the values that code after a loop reads when every lane runs a
    /// different number of iterations.
    /// </summary>
    [SkippableFact]
    public async Task LoopExitValues_MatchTheHost() =>
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/LoopExitValues.cs",
            [
                "Kernels.FlagKernel",
                "Kernels.PreviousKernel",
                "Kernels.CounterKernel",
                "Kernels.StepKernel",
                "Kernels.NotEqualKernel",
                "Kernels.StartAtIndexKernel",
                "Kernels.CountdownKernel",
                "Kernels.NestedKernel",
                "Kernels.HeaderLoadKernel"
            ],
            [
                "Flag: ok",
                "Previous: ok",
                "Counter: ok",
                "Step: ok",
                "NotEqual: ok",
                "StartAtIndex: ok",
                "Countdown: ok",
                "Nested: ok",
                "HeaderLoad: ok"
            ]);

    [SkippableFact]
    public async Task WhileLoop_ProducesCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/WhileLoop.cs",
            ["Kernels.WhileLoopKernel"],
            ["45", "45", "45", "45"]);
    }

    [SkippableFact]
    public async Task ForLoop_ProducesCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/ForLoop.cs",
            ["Kernels.ForLoopKernel"],
            ["15", "15", "15", "15"]);
    }

    [SkippableFact]
    public async Task DoWhileLoop_ProducesCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/DoWhileLoop.cs",
            ["Kernels.DoWhileLoopKernel"],
            ["5", "5", "5", "5"]);
    }

    [SkippableFact]
    public async Task NestedLoop_ProducesCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/NestedLoop.cs",
            ["Kernels.NestedLoopKernel"],
            ["120", "120", "120", "120"]);
    }

    [SkippableFact]
    public async Task DivergentLoop_ProducesCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/DivergentLoop.cs",
            ["Kernels.DivergentLoopKernel"],
            ["0", "1", "3", "6"]);
    }

    [SkippableFact]
    public async Task LoopWithBreak_ProducesCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/LoopWithBreak.cs",
            ["Kernels.LoopWithBreakKernel"],
            ["15", "15", "15", "15"]);
    }

    [SkippableFact]
    public async Task LoopWithContinue_ProducesCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/LoopWithContinue.cs",
            ["Kernels.LoopWithContinueKernel"],
            ["25", "25", "25", "25"]);
    }

    /// <summary>
    /// A loop whose counter is divided, multiplied or shifted keeps that operator, and a
    /// lane whose condition is false at the start skips the body.
    /// </summary>
    [SkippableFact]
    public async Task ScalingStepLoops_ProduceCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/ScalingStepLoops.cs",
            [
                "Kernels.DigitSumKernel",
                "Kernels.PowerSumKernel",
                "Kernels.ShiftSumKernel",
                "Kernels.HalvingKernel"
            ],
            [
                "9 1 2 3 4 5 6 7",
                "127 128 129 130 131 132 133 134",
                "1 3 4 7 8 10 11 15",
                "0 1 2 3 4 2 3 3"
            ]);
    }

    /// <summary>
    /// Variables that hand their value to one another at the end of an iteration all read
    /// the values from before the first update.
    /// </summary>
    [SkippableFact]
    public async Task ParallelUpdateLoops_ProduceCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/ParallelUpdateLoops.cs",
            [
                "Kernels.LastValueKernel",
                "Kernels.FibonacciKernel",
                "Kernels.SwapKernel",
                "Kernels.RotateKernel"
            ],
            [
                "1 2 3 4 5 6 7 8",
                "0 1 1 2 3 5 8 13",
                "100 99 98 97 96 95 94 93",
                "231 312 312 123 123 123 123 231"
            ]);
    }

    [SkippableFact]
    public async Task DoWhileConstantStart_ProducesCorrectOutput()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/BasicLoop/DoWhileConstantStart.cs",
            [
                "Kernels.DoublingKernel"
            ],
            [
                "2 4 4 8 8 8 8 16"
            ]);
    }
}
