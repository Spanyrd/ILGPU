// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FenceTerminationContractTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Collections.Generic;
using System.Linq;
using ILGPUC.Backends;
using ILGPUC.Backends.CPU;
using ILGPUC.Backends.Cuda;
using ILGPUC.Backends.Metal;
using ILGPUC.Backends.OpenCL;
using ILGPUC.Backends.ROCm;
using ILGPUC.IR.BasicBlockValues;
using Xunit;

namespace ILGPUC.Tests.BackendTests;

/// <summary>
/// Pins the TERMINATION contract of <c>EmitMemoryFenceStatement</c>: every
/// backend's fence statement must end with a semicolon.
/// </summary>
/// <remarks>
/// <para>WHY THIS EXISTS.</para>
/// <c>ExpressionEmitter.EmitStatement</c> appends <c>";"</c> itself for stores,
/// barriers, method calls and atomics, but delegates the memory-barrier arm
/// wholly to the intrinsic emitter. Termination is therefore owned PER BACKEND
/// by convention, and a new override that forgets the semicolon fuses the
/// fence with whatever statement follows it — a corruption that surfaces as
/// bizarre downstream compile errors, not as a localized fault. The per-shape
/// test files (Metal, OpenCL) pin individual spellings; this file pins the
/// CROSS-BACKEND invariant. Adding a SIXTH backend does NOT join this check
/// automatically: <see cref="AllBackends"/> is a HAND-MAINTAINED roster, so the
/// new emitter must be appended there by whoever adds it.
/// <para>REGISTERED-KERNEL FREE.</para>
/// The emitters are constructed directly and queried for text; no kernel joins
/// <c>KernelRegistry</c>, so no IR snapshot needs regenerating.
/// </remarks>
public sealed class FenceTerminationContractTests
{
    /// <summary>
    /// Hand-maintained roster of every intrinsic emitter this contract covers.
    /// </summary>
    /// <remarks>
    /// Deliberately NOT derived by reflection: constructing an emitter needs
    /// vendor and launcher arguments that differ per backend, so enumerating
    /// subclasses would demand guesses. Append new backends HERE.
    /// </remarks>
    public static IEnumerable<object[]> AllBackends()
    {
        yield return [new MetalIntrinsicEmitter()];
        yield return [new CudaIntrinsicEmitter()];
        yield return [new ROCmIntrinsicEmitter()];
        yield return [new CLIntrinsicEmitter(CLVendor.Amd)];
        yield return [new CLIntrinsicEmitter(CLVendor.Intel)];
        yield return [new CPUIntrinsicEmitter(null)];
    }

    /// <summary>
    /// Every backend terminates every barrier-kind fence with a semicolon.
    /// </summary>
    /// <remarks>
    /// The Metal fence is MULTI-LINE: its <c>#if</c>/<c>#else</c>/<c>#endif</c>
    /// scaffold closes the statement, so the terminator is inspected on the
    /// last NON-DIRECTIVE line — the guarded statement the consumer actually
    /// places in statement position.
    /// </remarks>
    [Theory]
    [MemberData(nameof(AllBackends))]
    internal void EveryBackendTerminatesItsFenceStatement(IntrinsicEmitter emitter)
    {
        foreach (var kind in Enum.GetValues<MemoryBarrierKind>())
        {
            var statement = emitter.EmitMemoryFenceStatement(kind);

            Assert.False(
                string.IsNullOrWhiteSpace(statement),
                $"{emitter.GetType().Name} emitted an empty fence statement");

            var lastExecutable = statement
                .Split('\n')
                .Where(IsDirectiveFreeContent)
                .LastOrDefault();
            Assert.NotNull(lastExecutable);
            Assert.True(
                lastExecutable!.TrimEnd().EndsWith(';'),
                $"{emitter.GetType().Name}.EmitMemoryFenceStatement " +
                $"({kind}) lost its terminating semicolon; the fence " +
                "would fuse with the following statement.");
        }
    }

    /// <summary>
    /// Keeps the lines that carry executable content: drops blank lines and
    /// preprocessor directives.
    /// </summary>
    /// <remarks>
    /// Spelled null-safe on purpose. A whitespace-only line satisfies a bare
    /// <c>Length &gt; 0</c> test, and indexing <c>TrimStart()</c> on it throws
    /// <see cref="ArgumentOutOfRangeException"/> — which would surface as a
    /// confusing failure attributed to whichever backend happened to emit the
    /// padding.
    /// </remarks>
    /// <param name="line">One physical line of an emitted statement.</param>
    /// <returns>
    /// <see langword="false"/> for blank or directive lines, so only genuine
    /// statement text remains.
    /// </returns>
    internal static bool IsDirectiveFreeContent(string line) =>
        !string.IsNullOrWhiteSpace(line) && !line.TrimStart().StartsWith('#');

    /// <summary>
    /// The content filter tolerates blank and whitespace-only lines instead of
    /// throwing on them.
    /// </summary>
    [Theory]
    [InlineData("", false)]
    [InlineData("   ", false)]
    [InlineData("\t\t", false)]
    [InlineData("#if __METAL_VERSION__ >= 320", false)]
    [InlineData("    #endif", false)]
    [InlineData("__metal::atom_add(&ptr, val);", true)]
    public void ContentFilterRejectsBlankAndDirectiveLinesWithoutThrowing(
        string line, bool expected)
    {
        Assert.Equal(expected, IsDirectiveFreeContent(line));
    }

    /// <summary>
    /// The Metal fence's inner lines carry the conventional four-space offset
    /// beneath the column-zero preprocessor scaffolding.
    /// </summary>
    /// <remarks>
    /// The consumer (<c>GenerationContext.WriteLine</c>) applies indentation
    /// to the FIRST line only, so continuation lines must bake in their own
    /// offset. Directives stay flush-left; guarded statements nest visibly.
    /// </remarks>
    [Theory]
    [InlineData(MemoryBarrierKind.GroupLevel)]
    [InlineData(MemoryBarrierKind.DeviceLevel)]
    [InlineData(MemoryBarrierKind.SystemLevel)]
    internal void MetalFenceGuardsStatementsCarryOffset(MemoryBarrierKind kind)
    {
        var lines = new MetalIntrinsicEmitter()
            .EmitMemoryFenceStatement(kind)
            .Split('\n');

        foreach (var line in lines)
        {
            if (line.StartsWith('#'))
            {
                Assert.Equal(line, line.TrimStart());
            }
            else
            {
                Assert.StartsWith("    ", line);
            }
        }
    }
}
