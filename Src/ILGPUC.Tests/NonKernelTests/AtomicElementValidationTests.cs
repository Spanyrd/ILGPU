// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: AtomicElementValidationTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.Frontend;
using ILGPUC.Frontend.Intrinsic;
using ILGPUC.IR;
using ILGPUC.IR.ModuleValues;
using ILGPUC.IR.ModuleValues.Construction;
using ILGPUC.Util;
using System;
using System.Reflection;
using Xunit;

namespace ILGPUC.Tests.NonKernelTests;

/// <summary>
/// Pins how <c>Intrinsics.RequirePrimitiveElementType</c> NAMES the offending
/// type in its diagnostic.
/// </summary>
/// <remarks>
/// The validator follows the same rendering convention as
/// <c>RequireOperandElementType</c> and <c>AtomicBitCast</c>'s operand check:
/// interpolate the IR type's <c>ToString()</c>, falling back to <c>null</c>.
/// Rendering the bare CLR class name instead printed things like
/// <c>ArrayType</c>, which tells the user nothing actionable, whereas
/// <c>ToString()</c> prints the structured shape. These assertions fail if
/// either diagnostic drifts back to a class name.
/// </remarks>
public sealed class AtomicElementValidationTests
{
    private static void DummyKernel() { }

    /// <summary>
    /// Drives the private <c>Interlocked.Add</c> handler with a target whose
    /// <paramref name="targetType"/> becomes the declared type of the pulled
    /// location argument.
    /// </summary>
    /// <remarks>
    /// <c>InvocationContext</c> is a ref struct, so it cannot be boxed into a
    /// reflection argument list; the handler is invoked directly instead.
    /// </remarks>
    private static Exception? Reject(TypeValue targetType)
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var declaration = modules.CreateMethodDeclaration(
            typeof(AtomicElementValidationTests).GetMethod(
                nameof(DummyKernel), BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new InvalidOperationException("DummyKernel not found."));

        var methodBuilder = modules.GetOrCreateMethod(declaration);

        var target = methodBuilder.CreateParameter(targetType, "target");

        var filler = methodBuilder.EntryBuilder.CreatePrimitiveValue(
            Location.Nowhere, 0);

        var codeGenerator = new CodeGenerator(
            methodBuilder,
            Disassembler.TryDisassemble(
                typeof(AtomicElementValidationTests).GetMethod(
                    nameof(DummyKernel),
                    BindingFlags.NonPublic | BindingFlags.Static)!)!,
            Backends.BackendType.Cuda);

        // Arguments are PULLED POSITIONALLY: the first is the ref-T location,
        // the second the delta. Feeding scalars here would trip the POINTER arm
        // in both theories instead of isolating the intended one.
        var arguments = ValueBuilderList.Create(methodBuilder.Generation, 2);
        arguments.Add(target);
        arguments.Add(filler);

        var context = new InvocationContext(
            codeGenerator,
            Location.Nowhere,
            codeGenerator.EntryBlock,
            declaration.Source!,
            declaration.Source!,
            ref arguments);

        // InvocationContext is a ref struct, so it cannot be boxed into a
        // reflection argument array; the handler is called directly instead.
        try
        {
            Intrinsics.Interlocked_Add(ref context);
            return null;
        }
        catch (InternalCompilerException ice)
        {
            // The named diagnostic rides in the INNER exception; the outer one
            // carries only the generic internal-error notice.
            return ice.InnerException ?? ice;
        }
    }

    /// <summary>
    /// A non-primitive ELEMENT TYPE is named by its structured shape, not by
    /// the CLR class name.
    /// </summary>
    [Fact]
    public void AggregateElementType_IsRenderedByStructuredShape()
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var arrayType = modules.CreateArrayType(
            modules.GetPrimitiveType(BasicValueType.Int32), dimensions: 1);

        // The LOCATION is a pointer, so the POINTER arm passes and the
        // ELEMENT-TYPE arm is the one under test.
        var ex = Reject(modules.CreatePointerType(arrayType,
                                                  MemoryAddressSpace.Global));

        var notSupported = Assert.IsAssignableFrom<NotSupportedException>(ex);
        Assert.Contains(arrayType.ToString(), notSupported.Message);
        Assert.DoesNotContain("'ArrayType'", notSupported.Message);
    }

    /// <summary>
    /// A non-pointer TARGET TYPE is likewise named by its structured shape.
    /// </summary>
    [Fact]
    public void NonPointerTarget_IsRenderedByStructuredShape()
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());

        var intType = modules.GetPrimitiveType(BasicValueType.Int32);

        var ex = Reject(intType);

        var notSupported = Assert.IsAssignableFrom<NotSupportedException>(ex);
        Assert.Contains(intType.ToString(), notSupported.Message);
        Assert.Contains("is not a PointerType", notSupported.Message);
    }
}
