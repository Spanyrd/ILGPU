// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CPU_SingleMakeAtomicExecutionTests.cs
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

/// <summary>
/// CPU execution tests for a single <c>Atomic.MakeAtomic</c> call whose result is
/// discarded. The companion if-without-else merge defect is described at the foot
/// of this file and pinned in <c>DivergentSwitchMergeExecutionTests</c>.
/// </summary>
public sealed class CPU_SingleMakeAtomicExecutionTests : ExecutionTestBase
{
    private const string ProgramPath =
        "TestPrograms/AtomicsFloat64/AtomicMakeAtomicSingleAndBranchMerge.cs";

    private static readonly string[] KernelNames =
    [
        "Kernels.InitializeTargetKernel",
        "Kernels.SingleMakeAtomicKernel",
        "Kernels.InitializeInputKernel",
        "Kernels.IfWithoutElseKernel",
    ];

    public CPU_SingleMakeAtomicExecutionTests(ITestOutputHelper output)
        : base(output, BackendType.CPU) { }

    [SkippableFact]
    public async Task SingleMakeAtomic_AddsOncePerThread()
    {
        RequireCapability(Backend, BackendCapability.Float64Atomics);

        var result = await RunProgramAsync(ProgramPath, KernelNames);

        Assert.False(result.TimedOut, "Test program timed out");
        Assert.Equal(0, result.ExitCode);
        // Initial value 100 plus one increment from each of the 64 threads. The
        // remaining lines belong to the branch merge test below.
        Assert.Equal("164", result.StdOutLines[0]);
    }

    // KNOWN DEFECT, DELIBERATELY UNASSERTED. The CPU backend loses the
    // pre-branch value of a variable merged by an if without else, so the
    // untaken lanes of IfWithoutElseKernel come out 0 instead of retaining the
    // seeded value. The defect reproduces on pristine upstream and is not
    // atomic-specific, so it is out of scope for this change.
    //
    // The authoritative pin lives in DivergentSwitchMergeExecutionTests.cs,
    // where the expected-output rows carry "KNOWN DEFECT PINNED" comments and
    // record OBSERVED behaviour so a repair lights the row up instead of
    // passing unnoticed. Reproducing that pin here would duplicate it and drift.
    //
    // This test formerly asserted the buggy values behind Skip.If(true, ...),
    // which made every assertion unreachable dead weight while pretending to
    // document the defect. Deleted rather than repaired: an unreachable
    // assertion protects nothing, and the framework's KnownFailingOnAttribute
    // is keyed to KERNEL METHODS consulted by BackendTestBase.AssertNative-
    // CompilationSucceeds, not to execution tests, so it cannot express this.
}
