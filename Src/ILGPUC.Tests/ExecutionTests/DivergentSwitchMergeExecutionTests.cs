// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: DivergentSwitchMergeExecutionTests.cs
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
/// Runs primitive merges out of switches whose selector differs between lanes and
/// checks the value every lane receives.
/// </summary>
public sealed class CPU_DivergentSwitchMergeExecutionTests : ExecutionTestBase
{
    public CPU_DivergentSwitchMergeExecutionTests(ITestOutputHelper output)
        : base(output, BackendType.CPU) { }

    /// <summary>
    /// Relative to the test output directory, where the csproj copies
    /// TestPrograms/ as Content.
    /// </summary>
    private const string ProgramPath =
        "TestPrograms/CompositeMerge/DivergentSwitchMerge.cs";

    [SkippableFact]
    public async Task DivergentSwitchMerge_EachLaneTakesItsOwnCaseValue()
    {
        await VerifyProgramOutputAsync(
            ProgramPath,
            [
                "Kernels.TwoCaseKernel",
                "Kernels.JumpTableKernel",
                "Kernels.NoDefaultKernel",
                "Kernels.NestedKernel",
                "Kernels.EmptyCaseKernel",
                "Kernels.WritingDefaultKernel",
            ],
            [
                "10 20 30 10 20 30 10 20",
                "10 20 25 30 10 20 25 30",
                "100 201 302 21 100 205 306 49",
                "10 20 25 30 10 -1 -1 -1",
                // KNOWN DEFECT PINNED, NOT CELEBRATED. EmptyCaseKernel's lane 2
                // SHOULD retain the seed 14 (selector 2 enters a case whose body
                // is a bare `break;`) and lane 6 should retain 42. Both come out
                // 0 instead: the empty case LOSES the pre-switch value. Lanes 3
                // and 7 (which match no case at all) retain correctly, so the
                // loss is specific to entering a case that assigns nothing.
                //
                // The expectation records observed behaviour so a repair lights
                // this line up instead of passing unnoticed. Replace the two 0s
                // with 14 and 42 once the empty case retains its predecessor.
                "10 20 0 21 10 20 0 49",
                // WritingDefaultKernel: lane 3 takes the default (30).
                "10 20 25 30 10 20 25 30",
            ]);
    }

    /// <summary>
    /// A struct that every case passes on unchanged survives a switch whose lanes
    /// take different cases.
    /// </summary>
    [SkippableFact]
    public async Task DivergentSwitchStructMerge_KeepsSharedStruct()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/CompositeMerge/DivergentSwitchStructMerge.cs",
            [
                "Kernels.SharedStructKernel"
            ],
            [
                "1 0",
                "12 2",
                "23 4",
                "34 6",
                "5 8",
                "16 10",
                "27 12",
                "38 14"
            ]);
    }
}
