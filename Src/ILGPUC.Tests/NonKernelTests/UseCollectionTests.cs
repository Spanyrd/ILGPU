// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: UseCollectionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Reflection;
using ILGPU;
using ILGPUC.IR;
using ILGPUC.IR.MethodValues;
using ILGPUC.IR.ModuleValues.Construction;
using ILGPUC.Util;
using Xunit;

namespace ILGPUC.Tests.NonKernelTests;

/// <summary>
/// Pins the cardinality predicates on <see cref="UseCollection"/>.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="UseCollection.TryGetSingleUse"/> used to test <c>!MoveNext()</c> BEFORE
/// capturing <c>Current</c>, which inverted both halves of the contract: an EMPTY
/// collection fell through to the assign branch and handed back a default
/// <see cref="Use"/>, while a MULTIPLY-used collection walked the enumerator to the END
/// and then reported SUCCESS on the strength of the exhausted iterator. Net effect: the
/// method reported success precisely when there was MORE THAN ONE use, and failure when
/// there was exactly one — the opposite of its name.
/// </para>
/// <para>
/// No production caller exists yet, which is exactly why the defect stayed hidden. These
/// tests are the reason a future caller inherits correct behaviour rather than the
/// inverted one.
/// </para>
/// </remarks>
public sealed class UseCollectionTests
{
    /// <summary>
    /// Standalone kernel used only to give the method builder a real
    /// <see cref="MethodBase"/> to derive capacities from.
    /// </summary>
    private static void DummyKernel(Index1D index) { }

    /// <summary>
    /// Builds a method whose entry block contributes one parameter, then wires the
    /// given number of uses onto it.
    /// </summary>
    private static (ModuleBuilder Modules, Value Subject) CreateSubject(int useCount)
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var declaration = modules.CreateMethodDeclaration(
            typeof(UseCollectionTests).GetMethod(
                nameof(DummyKernel), BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new InvalidOperationException("DummyKernel not found."));

        var methodBuilder = modules.GetOrCreateMethod(declaration);
        var subject = methodBuilder.CreateParameter(
            modules.GetPrimitiveType(BasicValueType.Int32), "subject");

        // A second parameter stands in for whoever consumes the subject. Uses are
        // registered DIRECTLY on the subject: the predicate under test reads the
        // collection, so constructing real consumers must not perturb what it sees.
        var consumer = methodBuilder.CreateParameter(
            modules.GetPrimitiveType(BasicValueType.Int32), "consumer");

        for (int i = 0; i < useCount; ++i)
            subject.AddUseInternal(new Use(consumer, i));

        return (modules, subject);
    }

    [Theory]
    [InlineData(0, false)]
    [InlineData(1, true)]
    [InlineData(2, false)]
    [InlineData(3, false)]
    public void TryGetSingleUse_AcceptsExactlyOneUse(int useCount, bool expected)
    {
        (_, var subject) = CreateSubject(useCount);

        // Sanity-check the fixture itself: the collection must hold exactly the
        // number of uses the theory row asked for, or the expectation below would
        // be measuring the scaffolding rather than the predicate.
        Assert.Equal(useCount, subject.NumUses);

        bool found = subject.Uses.TryGetSingleUse(out var use);
        Assert.Equal(expected, found);

        // Success hands back the sole use, which is necessarily the consumer.
        // A refusal leaves the out parameter holding whichever use the walker saw
        // last (nothing at all for an empty collection), so the BOOLEAN is the only
        // trustworthy signal — hence the explicit pin below.
        if (found)
            Assert.Equal("consumer", ((Parameter)use.Target).Name);
        else
            Assert.Equal(useCount > 0, use.Target is not null);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    [InlineData(5)]
    public void TryGetSingleUse_RefusesAmbiguousCollections(int useCount)
    {
        (_, var subject) = CreateSubject(useCount);

        // A refusal does NOT clear the out parameter: the walker has already
        // assigned the last use it saw, so a caller that discards the boolean
        // quietly adopts an ARBITRARY consumer. That hazard is exactly why the
        // boolean is load-bearing; pinning the residue keeps it honest.
        Assert.False(subject.Uses.TryGetSingleUse(out var use));
        Assert.Equal(useCount > 0, use.Target is not null);
    }

    [Theory]
    [InlineData(0, false)]
    [InlineData(1, true)]
    [InlineData(2, false)]
    public void HasExactlyOne_AgreesWithTryGetSingleUse(int useCount, bool expected)
    {
        (_, var subject) = CreateSubject(useCount);

        Assert.Equal(expected, subject.Uses.HasExactlyOne);
        Assert.Equal(expected, subject.Uses.TryGetSingleUse(out _));
    }
}