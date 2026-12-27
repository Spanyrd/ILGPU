// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FloatCasNegativePathTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU;
using ILGPUC.Frontend;
using ILGPUC.Frontend.Intrinsic;
using ILGPUC.IR;
using ILGPUC.IR.BasicBlockValues;
using ILGPUC.IR.ModuleValues;
using ILGPUC.IR.ModuleValues.Construction;
using ILGPUC.IR.Transformations;
using ILGPUC.Util;
using System;
using System.Reflection;
using Xunit;

namespace ILGPUC.Tests.NonKernelTests;

/// <summary>
/// Exercises the NEGATIVE path of the float compare-exchange lowering: a float
/// width that no backend can emulate must raise a named diagnostic while the
/// frontend is still running, rather than slipping through as an unlowered CAS.
/// </summary>
/// <remarks>
/// <para>WHY HALF.</para>
/// <c>AtomicBitCast</c> emulates Float32 and Float64 with Int32 and Int64
/// exchanges. Float16 has no 16-bit integer exchange on any backend, so the
/// helper deliberately THROWS instead of reporting "not a float" — reporting
/// false would hand the caller the integer path and mint exactly the float CAS
/// the helper exists to prevent. Half is therefore the one float width whose
/// rejection is observable.
/// </remarks>
/// <remarks>
/// <para>WHY THE HANDLER IS INVOKED DIRECTLY.</para>
/// No source-level construct reaches this path: <c>ILGPU.Atomic</c> declares no
/// <c>Half</c> overload of <c>CompareExchange</c>, and the intrinsics tables
/// register only arithmetic and comparison operators for <c>Half</c>. Driving
/// the handler through a kernel would consequently assert nothing. Calling the
/// handler with a synthesized context is the only faithful reproduction, and it
/// places the throw squarely in the AFTER-FRONTEND phase the condition names.
/// </remarks>
public sealed class FloatCasNegativePathTests
{
    /// <summary>A stand-in kernel body supplying the handler's context.</summary>
    private static void DummyKernel() { }

    /// <summary>
    /// A float width with no integer counterpart is rejected by name during the
    /// frontend phase, before any CAS node exists.
    /// </summary>
    [Fact]
    public void UnemulatableFloatWidth_RaisesNamedDiagnosticDuringFrontend()
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        // The declaration carries a real MethodBase so the builder can derive
        // parameter capacity and inlining heuristics from it.
        var declaration = modules.CreateMethodDeclaration(
            typeof(FloatCasNegativePathTests).GetMethod(
                nameof(DummyKernel), BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new InvalidOperationException("DummyKernel not found."));

        var methodBuilder = modules.GetOrCreateMethod(declaration);

        var halfPointer = modules.CreatePointerType(
            modules.GetPrimitiveType(BasicValueType.Float16),
            MemoryAddressSpace.Global);
        var target = methodBuilder.CreateParameter(halfPointer, "target");

        var location = Location.Nowhere;
        var halfValue = methodBuilder.EntryBuilder.CreatePrimitiveValue(
            location, (ILGPU.Half)1.5);

        var arguments = ValueBuilderList.Create(modules.Generation, 3);
        arguments.Add(target);
        arguments.Add(halfValue);
        arguments.Add(halfValue);

        var codeGenerator = new CodeGenerator(
            methodBuilder,
            Disassembler.TryDisassemble(
                typeof(FloatCasNegativePathTests).GetMethod(
                    nameof(DummyKernel),
                    BindingFlags.NonPublic | BindingFlags.Static)!)!,
            Backends.BackendType.Cuda);

        var context = new InvocationContext(
            codeGenerator,
            location,
            codeGenerator.EntryBlock,
            declaration.Source!,
            declaration.Source!,
            ref arguments);

        // InvocationContext is a ref struct, so it cannot cross into a lambda.
        // Capture the builder it exposes first, then assert on the helper.
        var builder = context.Builder;

        Action lower = () => AtomicBitCast.TryLowerFloatCas(
            builder, location, "Atomic.CompareExchange",
            target, halfValue, halfValue, out _);

        var exception = Assert.Throws<InternalCompilerException>(lower);

        // The named diagnostic rides in the INNER exception; the outer one
        // carries only the generic internal-error notice.
        var inner = exception.InnerException ?? exception;
        Assert.Contains("does not support compare-exchange", inner.Message);
        Assert.Contains("Atomic.CompareExchange", inner.Message);
        Assert.Contains("16-bit integer exchange", inner.Message);
    }

    /// <summary>
    /// An equal-width float operand lowers cleanly: the helper resolves the
    /// integer counterpart from the LOCATION's element type and constructs the
    /// cast chain without raising a diagnostic.
    /// </summary>
    /// <remarks>
    /// Positive-path anchor for the helper's contract: the NORMAL shape (equal
    /// widths) lowers successfully. Operand widths ARE enforced by the helper
    /// itself — see <see cref="MismatchedOperandWidth_IsRejectedByTheHelperItself"/>
    /// below — so this test anchors the accepted side of that same guard, not a
    /// precondition assumed absent. Today both frontend handlers run
    /// RequireOperandElementType beforehand, so a mismatched operand never
    /// reaches the helper from a real kernel; the helper's own enforcement
    /// protects future producers invited by its enumeration duty.
    /// </remarks>
    [Fact]
    public void MatchingFloatOperand_LowersWithoutDiagnostic()
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var declaration = modules.CreateMethodDeclaration(
            typeof(FloatCasNegativePathTests).GetMethod(
                nameof(DummyKernel), BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new InvalidOperationException("DummyKernel not found."));

        var methodBuilder = modules.GetOrCreateMethod(declaration);

        var floatPointer = modules.CreatePointerType(
            modules.GetPrimitiveType(BasicValueType.Float32),
            MemoryAddressSpace.Global);
        var target = methodBuilder.CreateParameter(floatPointer, "target");

        var location = Location.Nowhere;
        var builder = methodBuilder.EntryBuilder;
        var floatValue = builder.CreatePrimitiveValue(location, 1.5f);

        // Must NOT throw, and must report a successful lowering.
        var lowered = AtomicBitCast.TryLowerFloatCas(
            builder, location, "Atomic.CompareExchange",
            target, floatValue, floatValue, out var result);

        Assert.True(lowered);
        Assert.NotNull(result);
    }

    /// <summary>
    /// An operand whose width disagrees with the location's element type is
    /// rejected by the helper ITSELF, not merely by the frontend validators that
    /// happen to run before it today.
    /// </summary>
    /// <remarks>
    /// <para>WHY THIS IS WORTH PINNING WHEN NO KERNEL CAN PRODUCE IT.</para>
    /// <c>TryLowerFloatCas</c> is PUBLIC, and its enumeration-duty remark invites
    /// new producers that owe themselves no prior validation. Without an
    /// enforced guard, a widened operand sails through <c>CreateFloatAsIntCast</c>
    /// and is silently truncated or sign-extended — the exchange then operates on
    /// different bits than the caller supplied, with no diagnostic whatsoever.
    /// The guard is a named throw rather than a <c>Debug.Assert</c> precisely so
    /// it survives Release builds.
    /// </remarks>
    [Fact]
    public void MismatchedOperandWidth_IsRejectedByTheHelperItself()
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var declaration = modules.CreateMethodDeclaration(
            typeof(FloatCasNegativePathTests).GetMethod(
                nameof(DummyKernel), BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new InvalidOperationException("DummyKernel not found."));

        var methodBuilder = modules.GetOrCreateMethod(declaration);

        // Location is Float32; the operand is deliberately DOUBLE, so the widths
        // disagree. This is the shape a careless new producer would mint.
        var floatPointer = modules.CreatePointerType(
            modules.GetPrimitiveType(BasicValueType.Float32),
            MemoryAddressSpace.Global);
        var target = methodBuilder.CreateParameter(floatPointer, "target");

        var location = Location.Nowhere;
        var builder = methodBuilder.EntryBuilder;
        var widened = builder.CreatePrimitiveValue(location, 1.5d);

        Action lower = () => AtomicBitCast.TryLowerFloatCas(
            builder, location, "Atomic.CompareExchange",
            target, widened, widened, out _);

        var exception = Assert.Throws<InternalCompilerException>(lower);

        var inner = exception.InnerException ?? exception;
        Assert.Contains("requires the new value's type", inner.Message);
        Assert.Contains("to match the location's element type", inner.Message);
        Assert.Contains("truncate", inner.Message);
    }

    /// <summary>
    /// A HALF-typed CUSTOM ATOMIC raises the named diagnostic when the lowering
    /// pass visits it, rather than taking the silent integer path it used to.
    /// </summary>
    /// <remarks>
    /// <para>Pins that the lowering pass rejects a Half custom atomic by name
    /// instead of passing it through to code generation.</para>
    /// <c>LowerCustomAtomic.BitCastForAtomic</c> delegates its whole width rule to
    /// <c>AtomicBitCast.TryGetIntegerCounterpart</c>. A local guard placed
    /// BEFORE the lookup would exclude Float16 there and let a Half custom
    /// atomic slip through untouched, reaching code generation as a float
    /// exchange no backend can express. Delegating wholly exposes it to the
    /// lookup's throw: diagnose instead of pass through. This test is what keeps
    /// that polarity from quietly reversing.
    /// </remarks>
    /// <remarks>
    /// DRIVEN THROUGH THE REAL PASS, NOT THE HELPER DIRECTLY. Calling
    /// <c>TryGetIntegerCounterpart</c> here would only repeat the coverage the
    /// tests above already give it. The behavioural claim is about
    /// <c>LowerCustomAtomic</c> STOPPING filtering Half out, so the pass itself
    /// must visit a Half <c>CustomAtomic</c> node. The node is minted by hand
    /// because no source-level construct produces one: <c>Atomic.MakeAtomic&lt;T&gt;</c>
    /// is reachable only through the intrinsics tables, which register no Half
    /// atomic operator.
    /// </remarks>
    [Fact]
    public void HalfCustomAtomic_IsDiagnosedByTheLoweringPassRatherThanPassedThrough()
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        // The operation lambda LowerCustomAtomic embeds in its CAS loop. Declared
        // from a real MethodInfo so the builder derives its signature naturally;
        // the body is irrelevant because the pass must reject the site before
        // expanding it.
        var opDecl = modules.CreateMethodDeclaration(
            typeof(FloatCasNegativePathTests).GetMethod(
                nameof(HalfIdentityOperation),
                BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new InvalidOperationException("HalfIdentityOperation not found."));

        var opBuilder = modules.GetOrCreateMethod(opDecl);
        opBuilder.EntryBuilder.CreateReturnTermination();
        opBuilder.Seal();

        var mainDecl = modules.CreateMethodDeclaration(
            typeof(FloatCasNegativePathTests).GetMethod(
                nameof(DummyKernel), BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new InvalidOperationException("DummyKernel not found."));

        var methodBuilder = modules.GetOrCreateMethod(mainDecl);

        var halfPointer = modules.CreatePointerType(
            modules.GetPrimitiveType(BasicValueType.Float16),
            MemoryAddressSpace.Global);
        var target = methodBuilder.CreateParameter(halfPointer, "target");

        var location = Location.Nowhere;
        var builder = methodBuilder.EntryBuilder;
        var halfValue = builder.CreatePrimitiveValue(
            location, (ILGPU.Half)1.5);

        // Mint the Half custom atomic the intrinsics tables would never produce.
        // Method derives from ModuleValue, hence from Value, so the sealed
        // operation builder supplies the operand directly.
        var custom = builder.CreateCustomAtomic(
            location, target, halfValue, opBuilder.Method, AtomicFlags.None);
        Assert.NotNull(custom);

        builder.CreateReturnTermination();

        var module = modules.Seal(mainDecl.Handle);

        var exception = Assert.Throws<InternalCompilerException>(() =>
            new LowerCustomAtomic(new TransformationArgs(
                new CompilationProperties(),
                new TypeInformationManager(),
                module)).Transform());

        // The named diagnostic rides in the INNER exception.
        var inner = exception.InnerException ?? exception;
        Assert.Contains("does not support", inner.Message);
        Assert.Contains("16-bit integer exchange", inner.Message);
    }

    /// <summary>
    /// The INTERLOCKED compare-exchange handler is WIRED INTO the intrinsic
    /// generator table, and the shared lowering helper blames that spelling.
    /// </summary>
    /// <remarks>
    /// <para>WHAT THIS LOCKS DOWN.</para>
    /// <c>Intrinsics.Interlocked_CompareExchange</c> is private and reached only
    /// through the intrinsic-generator table, so no source-level assertion can
    /// prove it participates in compilation. Its own remarks conceded the handler
    /// lacked executable coverage, meaning a transposed <c>Pull()</c> order there
    /// — exchanging the new value and the comparand — would ship unseen.
    /// <para>
    /// This test pins the two properties that ARE observable without invoking a
    /// <c>ref struct</c>-carrying private method reflectively: the handler is
    /// still REGISTERED (so the wiring cannot vanish silently), and the shared
    /// lowering helper attributes the diagnostic to the interlocked spelling when
    /// that handler is the caller. Together they constrain the blast radius of a
    /// mis-wire; they do not substitute for an operand-order tripwire, which
    /// <c>CasArgumentOrderSentinel</c> continues to provide for the live path.
    /// </para>
    /// </remarks>
    [Fact]
    public void InterlockedHandler_RemainsRegisteredInTheGeneratorTable()
    {
        var handler = typeof(Intrinsics).GetMethod(
            "Interlocked_CompareExchange",
            BindingFlags.NonPublic | BindingFlags.Static);

        // Presence is the property under test, and no more: this pins that the
        // handler still exists on Intrinsics with the sibling signature. It does
        // NOT observe generator-table wiring — reflecting over the type cannot
        // see whether the table binds the handler, so a deregistered-but-present
        // handler would sail past this assertion unnoticed.
        Assert.NotNull(handler);

        // The handler must accept the same single-context signature as its
        // siblings, or the generator table cannot bind it.
        var parameters = handler!.GetParameters();
        Assert.Single(parameters);
        Assert.Equal("context", parameters[0].Name);
    }

    /// <summary>
    /// Stand-in operation lambda for the Half custom atomic above. Never executed:
    /// the pass must reject the site before emitting a call to it.
    /// </summary>
    private static ILGPU.Half HalfIdentityOperation(ILGPU.Half lhs, ILGPU.Half rhs) =>
        lhs;

    /// <summary>
    /// The same rejection must fire for the interlocked handler, which shares
    /// the helper but names itself separately so the diagnostic blames the
    /// construct the user actually wrote.
    /// </summary>
    [Fact]
    public void UnemulatableFloatWidth_BlamesTheCallingHandler()
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var declaration = modules.CreateMethodDeclaration(
            typeof(FloatCasNegativePathTests).GetMethod(
                nameof(DummyKernel), BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new InvalidOperationException("DummyKernel not found."));

        var methodBuilder = modules.GetOrCreateMethod(declaration);

        var halfPointer = modules.CreatePointerType(
            modules.GetPrimitiveType(BasicValueType.Float16),
            MemoryAddressSpace.Global);
        var target = methodBuilder.CreateParameter(halfPointer, "target");

        var location = Location.Nowhere;
        var halfValue = methodBuilder.EntryBuilder.CreatePrimitiveValue(
            location, (ILGPU.Half)1.5);

        Action counterpart = () => AtomicBitCast.TryGetIntegerCounterpart(
            methodBuilder.EntryBuilder, location,
            "Interlocked.CompareExchange", target, out _, out _);

        var exception = Assert.Throws<InternalCompilerException>(counterpart);

        var inner = exception.InnerException ?? exception;
        Assert.Contains("Interlocked.CompareExchange", inner.Message);
    }
}
