// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: DeepInliningRegressionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System.Reflection;
using System.Threading.Tasks;
using ILGPUC.Backends;
using ILGPUC.Tests.Framework;
using ILGPUC.Tests.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace ILGPUC.Tests.KnownIssues;

/// <summary>
/// Regression tests for the inliner/seal bug that caused orphan blocks during
/// deep inlining chains: blocks were created but never registered, leaving phi
/// nodes citing unregistered blocks.
/// </summary>
/// <remarks>
/// The corruption happens in the frontend and IR, ahead of any backend, so the
/// shape of the failure is backend-invariant. These pin it to Metal, which has
/// a native compilation target and can therefore be pushed all the way through
/// source generation and code emission. Asserting on the emitted source alone
/// would miss a regression that only surfaces once a real compiler sees it.
/// </remarks>
public sealed class DeepInliningRegressionTests : BackendTestBase
{
    public DeepInliningRegressionTests(ITestOutputHelper output)
        : base(output, BackendType.Metal)
    {
    }

    // Each kernel is pinned twice. Source generation needs no toolchain and is
    // what detects an unregistered block, so it is a plain Fact that runs on every
    // host. The native compile is a SkippableFact: BackendTestBase reports an
    // absent Metal toolchain by throwing SkipException, which xUnit would count
    // as a failure under a plain Fact.

    /// <summary>
    /// A kernel whose body folds several helper calls into one expression drives
    /// the inliner into a deep chaining history. The merge that reunites the
    /// folded arms must cite only blocks the seal actually registered.
    /// </summary>
    [Fact]
    public void ComplexCombination_SourceGeneratesWithoutOrphanBlocks() =>
        AssertSourceGenerationSucceeds(ComplexCombination);

    /// <summary>
    /// The source emitted for the folded-helper kernel also passes the native
    /// compiler.
    /// </summary>
    [SkippableFact]
    public Task ComplexCombination_KernelCompilesWithoutOrphanBlocks() =>
        AssertNativeCompilationSucceeds(ComplexCombination);

    /// <summary>
    /// Three levels of nested helper calls, deep enough that a missed block
    /// registration surfaces as a phi citing a block no successor list names.
    /// </summary>
    [Fact]
    public void TripleNested_SourceGeneratesWithoutOrphanBlocks() =>
        AssertSourceGenerationSucceeds(TripleNested);

    /// <summary>
    /// The source emitted for the nested-helper kernel also passes the native
    /// compiler.
    /// </summary>
    [SkippableFact]
    public Task TripleNested_KernelCompilesWithoutOrphanBlocks() =>
        AssertNativeCompilationSucceeds(TripleNested);

    private MethodInfo ComplexCombination =>
        GetKernel(
            typeof(DeepInliningKernels),
            nameof(DeepInliningKernels.ComplexCombinationKernel));

    private MethodInfo TripleNested =>
        GetKernel(
            typeof(DeepInliningKernels),
            nameof(DeepInliningKernels.TripleNestedKernel));
}
