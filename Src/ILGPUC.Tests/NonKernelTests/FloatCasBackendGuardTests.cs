// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FloatCasBackendGuardTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.Backends;
using ILGPUC.IR;
using ILGPUC.IR.BasicBlockValues;
using BlockBuilders = ILGPUC.IR.BasicBlockValues.Construction.BasicBlockBuilder;
using ILGPUC.IR.ModuleValues;
using ILGPUC.IR.ModuleValues.Construction;
using ILGPUC.Tests.Framework;
using Xunit;

namespace ILGPUC.Tests.NonKernelTests;

/// <summary>
/// Guards the invariant that a float-typed compare-exchange never survives into
/// the backend phase.
/// </summary>
/// <remarks>
/// The frontend lowering strips every float CAS, so this guard is defence in
/// depth rather than a live path. Constructing the offending node directly is the
/// only honest way to exercise it: routing through a kernel would merely prove
/// the lowering works, which <c>FloatCasIRTests</c> already covers. Following the
/// precedent for intentional backend throws, the case is asserted rather than
/// skipped.
/// </remarks>
public sealed class FloatCasBackendGuardTests
{
    /// <summary>
    /// Minting a float-typed CAS trips the named diagnostic instead of drifting
    /// into code generation, where an emitter would coerce the float into an
    /// integer width and quietly corrupt the exchange.
    /// </summary>
    [Fact]
    public void FloatTypedCas_ReachingBackendPhase_IsRejectedByName()
    {
        var (builder, target, _) = Scaffold(
            "SyntheticFloatCas", BasicValueType.Float32);
        var location = Location.Nowhere;

        var cas = builder.CreateAtomicCAS(
            location, target,
            builder.CreatePrimitiveValue(location, 1.5f),
            builder.CreatePrimitiveValue(location, 2.5f),
            AtomicFlags.None);

        Assert.NotNull(cas);
        Assert.IsType<AtomicCAS>(cas);

        var exception = Assert.Throws<InternalCompilerException>(
            () => AtomicBitCast.RejectFloatCasInBackendPhase(
                location, (AtomicCAS)cas!));

        // The named diagnostic travels in the INNER exception; the outer one
        // carries only the generic internal-error notice. Pin the diagnostic's
        // shape wording, not a private member name: a reader can distinguish
        // this from an ordinary internal error without depending on identifiers
        // surviving refactors.
        var inner = exception.InnerException ?? exception;
        Assert.Contains("float-typed compare-exchange", inner.Message);
        Assert.Contains("backend phase", inner.Message);
        Assert.Contains("AtomicBitCast.TryLowerFloatCas", inner.Message);

        // Float32 IS emulatable, so the remedy must be CONSTRUCTIVE: route the
        // producer through the lowering helper. Folded in from a former duplicate
        // case that rebuilt this identical scaffold only to add the paired
        // negative assertion below — the Half case is what earns that pairing,
        // since a blanket "route through TryLowerFloatCas" would send a Half
        // producer to a helper that throws the same limitation back.
        Assert.Contains("IS emulatable", inner.Message);
        Assert.DoesNotContain("has NO emulatable integer exchange", inner.Message);
    }

    /// <summary>
    /// The diagnostic NAMES THE WIDTH and adapts its remedy, so a Half producer
    /// is told the limitation instead of being routed to a helper that throws
    /// the same limitation back.
    /// </summary>
    /// <remarks>
    /// Regression guard for the remedy text. A blanket instruction to "route
    /// through TryLowerFloatCas" is actively harmful for Half: that helper
    /// admits only Float32/Float64, so following the advice merely swaps this
    /// diagnostic for "no backend provides a 16-bit integer exchange to emulate
    /// it with". The reader must learn the ceiling, not chase a producer that
    /// cannot exist.
    /// </remarks>
    [Fact]
    public void HalfTypedRejection_NamesTheMissingSixteenBitExchange()
    {
        var (builder, target, _) = Scaffold(
            "SyntheticHalfCas", BasicValueType.Float16);
        var location = Location.Nowhere;

        var cas = builder.CreateAtomicCAS(
            location, target,
            builder.CreatePrimitiveValue(location, (ILGPU.Half)1.5),
            builder.CreatePrimitiveValue(location, (ILGPU.Half)2.5),
            AtomicFlags.None);

        var exception = Assert.Throws<InternalCompilerException>(
            () => AtomicBitCast.RejectFloatCasInBackendPhase(
                location, (AtomicCAS)cas!));

        var inner = exception.InnerException ?? exception;
        Assert.Contains("'Half'", inner.Message);
        Assert.Contains("NO emulatable integer exchange", inner.Message);
        Assert.Contains("16-bit integer compare-exchange", inner.Message);
    }

    /// <summary>
    /// The guard must stay silent for integer CAS nodes, or it would reject the
    /// overwhelming majority of legitimate exchanges.
    /// </summary>
    [Fact]
    public void IntegerTypedCas_IsAcceptedByTheGuard()
    {
        var (builder, target, _) = Scaffold(
            "SyntheticIntCas", BasicValueType.Int32);
        var location = Location.Nowhere;

        var cas = builder.CreateAtomicCAS(
            location, target,
            builder.CreatePrimitiveValue(location, 1),
            builder.CreatePrimitiveValue(location, 2),
            AtomicFlags.None);

        Assert.NotNull(cas);

        // Must not throw.
        AtomicBitCast.RejectFloatCasInBackendPhase(
            location, (AtomicCAS)cas!);
    }

    /// <summary>
    /// An exchange over a non-primitive element type is rejected BY NAME rather
    /// than waved through, because the float lowering declines exactly that
    /// shape and the node therefore arrives here unlowered.
    /// </summary>
    /// <remarks>
    /// Returning early whenever the element behind the pointer is not a
    /// <see cref="PrimitiveType"/> would be unsound, even though only floats need
    /// lowering: <c>TryGetIntegerCounterpart</c> answers <see langword="false"/>
    /// for a non-primitive element, so a float exchange hiding behind a
    /// structure, array, view or handle element is DECLINED by the lowering and
    /// reaches the backend untouched. Silence would hand it to an emitter that
    /// enumerates integer widths only.
    /// <para>
    /// The element type is chosen so the node is unmistakably non-primitive:
    /// <see cref="BasicValueType"/> has no representation for an aggregate, so
    /// the scaffolding builds the pointer over an ARRAY type instead.
    /// </para>
    /// </remarks>
    [Fact]
    public void NonPrimitiveElementCas_IsRejectedByName()
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var methodBuilder = modules.GetOrCreateMethod(new MethodDeclaration(
            MethodHandle.Create("SyntheticAggregateCas"),
            modules.VoidType,
            MethodFlags.None));

        // An array element type is not a PrimitiveType, so the guard cannot
        // classify it as an emulatable float and must reject it outright.
        var arrayType = modules.CreateArrayType(
            modules.GetPrimitiveType(BasicValueType.Int32), dimensions: 1);
        var pointerType = modules.CreatePointerType(
            arrayType, MemoryAddressSpace.Global);
        var target = methodBuilder.CreateParameter(pointerType, "target");

        var location = Location.Nowhere;
        var builder = methodBuilder.EntryBuilder;

        // The operand must carry the element type, so a null standing in for
        // the aggregate supplies the type without pretending to hold a value.
        var sentinel = builder.CreateNull(location, arrayType);

        var cas = builder.CreateAtomicCAS(
            location, target, sentinel, sentinel, AtomicFlags.None);

        Assert.NotNull(cas);

        var exception = Assert.Throws<InternalCompilerException>(
            () => AtomicBitCast.RejectFloatCasInBackendPhase(
                location, (AtomicCAS)cas!));

        var inner = exception.InnerException ?? exception;
        Assert.Contains("non-primitive element type", inner.Message);
        Assert.Contains("backend phase", inner.Message);

        // Named by STRUCTURED SHAPE, not by the CLR class name: the diagnostic
        // interpolates the IR type's ToString(), which prints the element's own
        // shape. This matches the convention AtomicElementValidationTests pins
        // for the frontend validators, and it is STRICTER than matching the bare
        // class name — a regression back to GetType().Name drops the shape and
        // fails here.
        Assert.Contains(arrayType.ToString(), inner.Message);

        // Paired with the non-pointer case above: a genuine aggregate keeps the
        // element-type framing and must not attract the malformed-node wording.
        Assert.DoesNotContain("target is not a pointer", inner.Message);
    }

    /// <summary>
    /// The aggregate diagnostic names the ACTUAL element type and never prints the
    /// literal string "unknown".
    /// </summary>
    /// <remarks>
    /// REGRESSION GUARD AGAINST A PLACEHOLDER LEAKING INTO USER-VISIBLE TEXT. The
    /// branch that formats this message used to substitute "unknown" whenever the
    /// element type could not be classified, which included the case of a target
    /// that was not a pointer at all. Printing a placeholder told the reader
    /// nothing about the defect. The real type name must always appear.
    /// <para>
    /// SCOPE NOTE. A truly non-pointer target cannot be minted through
    /// <c>CreateAtomicCAS</c>, which asserts a pointer target, so the companion
    /// branch in <c>RejectFloatCasInBackendPhase</c> is reachable only by a
    /// producer that bypasses that builder. This test pins the reachable half:
    /// that the aggregate message is accurate and free of placeholders.
    /// </para>
    /// </remarks>
    [Fact]
    public void AggregateElementDiagnostic_NamesTheActualTypeWithoutPlaceholders()
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var methodBuilder = modules.GetOrCreateMethod(new MethodDeclaration(
            MethodHandle.Create("SyntheticAggregateDiagnosticCas"),
            modules.VoidType,
            MethodFlags.None));

        var arrayType = modules.CreateArrayType(
            modules.GetPrimitiveType(BasicValueType.Int32), dimensions: 1);
        var pointerType = modules.CreatePointerType(
            arrayType, MemoryAddressSpace.Global);
        var target = methodBuilder.CreateParameter(pointerType, "target");

        var location = Location.Nowhere;
        var builder = methodBuilder.EntryBuilder;
        var sentinel = builder.CreateNull(location, arrayType);

        var cas = builder.CreateAtomicCAS(
            location, target, sentinel, sentinel, AtomicFlags.None);

        Assert.NotNull(cas);

        var exception = Assert.Throws<InternalCompilerException>(
            () => AtomicBitCast.RejectFloatCasInBackendPhase(
                location, (AtomicCAS)cas!));

        var inner = exception.InnerException ?? exception;

        // The concrete type is named by its STRUCTURED SHAPE (ToString()), the
        // same convention the frontend validators follow — richer than the bare
        // class name, so this assertion tightens rather than loosens the guard.
        Assert.Contains(arrayType.ToString(), inner.Message);

        // ...and no placeholder stands in for it.
        Assert.DoesNotContain("'unknown'", inner.Message);
    }

    /// <summary>
    /// Drives a float-typed CAS through each backend's REAL code-generation path
    /// and asserts the named diagnostic propagates out of the emitter.
    /// </summary>
    /// <remarks>
    /// <para>WHY THIS EXISTS SEPARATELY FROM THE GUARD TEST ABOVE.</para>
    /// Calling <see cref="AtomicBitCast.RejectFloatCasInBackendPhase"/> directly
    /// proves the helper throws, but nothing ties it to the emitters: deleting
    /// the wiring call in <c>ExpressionEmitter.EmitAtomicCAS</c> or
    /// <c>CPUExpressionEmitter.EmitAtomicCAS</c> would leave every direct-call
    /// test green while the guard went dead in production. Routing a synthetic
    /// float CAS through <c>Backend.GenerateCode</c> exercises the actual call
    /// site, so removing the wiring fails these cases.
    /// </remarks>
    /// <remarks>
    /// The module is assembled by hand rather than disassembled from a kernel,
    /// because no source-level construct produces a float CAS: the frontend
    /// lowers every one. Building the node directly is the only way to reach the
    /// emitter with the offending shape.
    /// </remarks>
    [Theory]
    [InlineData(BackendType.Cuda)]
    [InlineData(BackendType.ROCm)]
    [InlineData(BackendType.OpenCL)]
    [InlineData(BackendType.Metal)]
    [InlineData(BackendType.CPU)]
    public void FloatCasDrivenThroughBackendCodeGen_IsRejectedByName(
        BackendType backend)
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var declaration = new MethodDeclaration(
            MethodHandle.Create("SyntheticFloatCasBody"),
            modules.VoidType,
            MethodFlags.None);
        var methodBuilder = modules.GetOrCreateMethod(declaration);

        var pointerType = modules.CreatePointerType(
            modules.GetPrimitiveType(BasicValueType.Float32),
            MemoryAddressSpace.Global);
        var target = methodBuilder.CreateParameter(pointerType, "target");

        var location = Location.Nowhere;
        var builder = methodBuilder.EntryBuilder;

        // Mint the float CAS the frontend would never leave behind.
        builder.CreateAtomicCAS(
            location, target,
            builder.CreatePrimitiveValue(location, 1.5f),
            builder.CreatePrimitiveValue(location, 2.5f),
            AtomicFlags.None);

        // Seal() refuses a block left Pending, so give the body a terminator.
        builder.CreateReturnTermination();

        var module = modules.Seal(declaration.Handle);

        var exception = Assert.Throws<InternalCompilerException>(() =>
            CompilationHelper.CreateBackend(backend).GenerateCode(
                new CompilationProperties(),
                new TypeInformationManager(),
                module));

        // The named diagnostic rides in the INNER exception; the outer one
        // carries only the generic internal-error notice.
        var inner = exception.InnerException ?? exception;
        Assert.Contains("float-typed compare-exchange", inner.Message);
        Assert.Contains("backend phase", inner.Message);
    }

    /// <summary>
    /// Builds a minimal module holding one method whose single parameter is a
    /// pointer to <paramref name="elementType"/>. The guard reads only the
    /// element type behind the pointer, so a parameter stands in for a real
    /// address and no kernel source is involved.
    /// </summary>
    private static (
        BlockBuilders Builder,
        Value Target,
        ModuleBuilder Modules) Scaffold(
        string name, BasicValueType elementType)
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var methodBuilder = modules.GetOrCreateMethod(new MethodDeclaration(
            MethodHandle.Create(name), modules.VoidType, MethodFlags.None));

        var pointerType = modules.CreatePointerType(
            modules.GetPrimitiveType(elementType),
            MemoryAddressSpace.Global);
        var target = methodBuilder.CreateParameter(pointerType, "target");

        return (methodBuilder.EntryBuilder, target, modules);
    }
}
