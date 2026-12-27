// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FloatCasEmissionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU;
using ILGPU.Runtime;
using ILGPUC.Backends;
using ILGPUC.Backends.Cuda;
using ILGPUC.Backends.Metal;
using ILGPUC.Backends.OpenCL;
using ILGPUC.Backends.ROCm;
using ILGPUC.IR;
using ILGPUC.IR.BasicBlockValues;
using ILGPUC.IR.ModuleValues;
using ILGPUC.IR.ModuleValues.Construction;
using ILGPUC.IR.PureValues;
using ILGPUC.Tests.Framework;
using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using Xunit;

namespace ILGPUC.Tests.BackendTests;

/// <summary>
/// Custom atomics placed so that lowering has to split different block shapes.
/// </summary>
static class SplitAtomicKernels
{
    public static void Single(
        Index1D index, ArrayView1D<double, Stride1D.Dense> data)
    {
        Atomic.MakeAtomic(
            ref data[0], 1.0, (c, v) => c + v,
            (ref double t, double c, double v) =>
                Atomic.CompareExchange(ref t, c, v));
    }

    public static void Twice(
        Index1D index, ArrayView1D<double, Stride1D.Dense> data)
    {
        Atomic.MakeAtomic(
            ref data[0], 1.0, (c, v) => c + v,
            (ref double t, double c, double v) =>
                Atomic.CompareExchange(ref t, c, v));
        Atomic.MakeAtomic(
            ref data[1], 2.0, (c, v) => c + v,
            (ref double t, double c, double v) =>
                Atomic.CompareExchange(ref t, c, v));
    }

    public static void InLoop(
        Index1D index, ArrayView1D<double, Stride1D.Dense> data)
    {
        for (int i = 0; i < index.X; ++i)
        {
            Atomic.MakeAtomic(
                ref data[0], 1.0, (c, v) => c + v,
                (ref double t, double c, double v) =>
                    Atomic.CompareExchange(ref t, c, v));
        }
    }

    public static void AssigningBranch(
        Index1D index, ArrayView1D<double, Stride1D.Dense> data)
    {
        double x = 1.0;
        if (index.X > 1)
        {
            Atomic.MakeAtomic(
                ref data[0], 1.0, (c, v) => c + v,
                (ref double t, double c, double v) =>
                    Atomic.CompareExchange(ref t, c, v));
            x = 7.0;
        }
        data[index.X + 1] = x;
    }

    public static void UsedDoubleResult(
        Index1D index, ArrayView1D<double, Stride1D.Dense> data)
    {
        data[index.X + 1] = Atomic.MakeAtomic(
            ref data[0], 1.0, (c, v) => c + v,
            (ref double t, double c, double v) =>
                Atomic.CompareExchange(ref t, c, v));
    }

    public static void UsedIntResult(
        Index1D index, ArrayView1D<int, Stride1D.Dense> data)
    {
        data[index.X + 1] = Atomic.MakeAtomic(
            ref data[0], 1, (c, v) => c + v,
            (ref int t, int c, int v) =>
                Atomic.CompareExchange(ref t, c, v));
    }

    /// <summary>
    /// Violates TWO restrictions at once: the result is used AND the block
    /// feeds a merged value. Pins the fixed diagnostic order — the
    /// used-result complaint must win over the merged-value one.
    /// </summary>
    public static void UsedResultInAssigningBranch(
        Index1D index, ArrayView1D<double, Stride1D.Dense> data)
    {
        double x = 1.0;
        if (index.X > 1)
        {
            x = Atomic.MakeAtomic(
                ref data[0], 1.0, (c, v) => c + v,
                (ref double t, double c, double v) =>
                    Atomic.CompareExchange(ref t, c, v));
        }
        data[index.X + 1] = x;
    }
}

/// <summary>
/// Kernel holder for the float compare-exchange emission tests. Kept out of the
/// test class so the xUnit analyzer does not treat the kernels as test methods.
/// </summary>
static class FloatCasKernels
{
    public static void CasFloat(ArrayView1D<float, Stride1D.Dense> data) =>
        Atomic.CompareExchange(ref data[0], 1.0f, 2.0f);

    public static void CasDouble(ArrayView1D<double, Stride1D.Dense> data) =>
        Atomic.CompareExchange(ref data[0], 1.0, 2.0);

    /// <summary>
    /// Drives the STRUCT-valued CompareExchange overload.
    /// </summary>
    /// <remarks>
    /// Exists to pin the registration-scope claim documented on
    /// <c>Intrinsics.Atomic_CompareExchange</c>: the generator entry for
    /// CompareExchange is unspecialized, so its validators nominally cover this
    /// overload too. Because the overload is aggressively inlined and delegates
    /// to the int form, the struct never reaches those validators. This test is
    /// what turns that claim from a comment into a checked fact — if the
    /// delegation ever disappears, the struct target WILL trip
    /// RequirePrimitiveElementType and this test fails loudly.
    /// </remarks>
    public static void CasIndex(Index1D data) =>
        Atomic.CompareExchange(ref data, new Index1D(0), new Index1D(1));

    /// <summary>
    /// Feeds both exchange operands through conditional expressions, the
    /// lowest-binding shape an inlined operand can take.
    /// </summary>
    public static void ConditionalOperandsCas(
        ArrayView1D<int, Stride1D.Dense> data, bool selectLow) =>
        Atomic.CompareExchange(
            ref data[0],
            selectLow ? 11 : 22,
            selectLow ? 33 : 44);

    /// <summary>
    /// Adds through unsigned locations of both emulated widths.
    /// </summary>
    public static void UnsignedAdd(
        ArrayView1D<uint, Stride1D.Dense> narrow,
        ArrayView1D<ulong, Stride1D.Dense> wide)
    {
        Atomic.Add(ref narrow[0], 5u);
        Atomic.Add(ref wide[0], 7UL);
    }
}

/// <summary>
/// Verifies that a float compare-exchange reaches every backend as an INTEGER
/// exchange over the raw bits, never as a native float atomic.
/// </summary>
/// <remarks>
/// No backend implements a portable float CAS: MSL exposes one only in the device
/// address space, OpenCL and HIP advertise no float compare-exchange at all, and a
/// value-based comparison would collapse -0.0/+0.0 and NaN. The frontend lowers
/// the exchange onto the target's integer width, so the emitted source must show
/// an integer atomic operating on a recast pointer.
/// </remarks>
public sealed class FloatCasEmissionTests
{
    // IEEE-754 encodings of the operands the kernels above exchange.
    private const string FloatOneBits = "1065353216";
    private const string FloatTwoBits = "1073741824";
    private const string DoubleOneBits = "4607182418800017408L";
    private const string DoubleTwoBits = "4611686018427387904L";

    private static string Generate(BackendType backend, string kernelName)
    {
        using var helper = new CompilationHelper(backend);
        var method = typeof(FloatCasKernels).GetMethod(
            kernelName, BindingFlags.Public | BindingFlags.Static)!;
        return helper.GenerateBackendCode(method, backend).SourceCode;
    }

    private static string Float32Source(BackendType backend) =>
        Generate(backend, nameof(FloatCasKernels.CasFloat));

    private static string Float64Source(BackendType backend) =>
        Generate(backend, nameof(FloatCasKernels.CasDouble));

    /// <summary>
    /// The struct-valued overload compiles, which is the observable consequence
    /// of its aggressive inlining delegating to the int form ahead of intrinsic
    /// recognition.
    /// </summary>
    /// <remarks>
    /// METAL IS DELIBERATELY EXCLUDED, and the exclusion is informative rather
    /// than convenient. Generating this kernel for Metal fails with
    /// "Atomic 'cas' on Int32 is not supported on Metal: MSL atomics exist in
    /// the device and threadgroup address spaces only; 'Local' is unsupported" —
    /// raised by MetalIntrinsicEmitter.AtomicCast AFTER the frontend accepted
    /// the exchange. That is the proof this test wants: the failure is about the
    /// ADDRESS SPACE of the synthesized local target, not about a struct
    /// reaching RequirePrimitiveElementType. Including Metal would conflate an
    /// address-space restriction with the registration-scope question.
    /// </remarks>
    [Theory]
    [InlineData(BackendType.Cuda)]
    [InlineData(BackendType.ROCm)]
    [InlineData(BackendType.OpenCL)]
    [InlineData(BackendType.CPU)]
    public void StructOverloadCompilesDespiteUnspecializedRegistration(
        BackendType backend)
    {
        // Generation itself is HALF the assertion: reaching the validators with
        // a struct target raises InternalCompilerException, surfacing here as a
        // thrown error rather than a silent pass. But "produced SOME text"
        // distinguishes compiled from crashed and nothing else, so the emitted
        // SHAPE is witnessed below as well.
        var source = Generate(
            backend, nameof(FloatCasKernels.CasIndex));

        Assert.False(string.IsNullOrWhiteSpace(source));

        // Positive observation of what the unspecialized registration actually
        // produces. The struct overload delegates to the INT form, so the
        // exchange must emerge as a 32-bit INTEGER compare-exchange — the same
        // mnemonic each backend uses for its integral CAS. Observed emission
        // (recorded by generating this kernel on every included backend):
        //
        //   CUDA / ROCm : atomicCAS(tmp_0, 0, 1);
        //   OpenCL      : atomic_cmpxchg(tmp_0, 0, 1);
        //   CPU         : pool.pool_int_0 = CPUAtomicIntrinsics.CompareExchange(...)
        //
        // The operands are the folded Index1D fields (0 and 1), which is why the
        // exchange is spelled with literals rather than parameters.
        var expected = ExpectedStructCasSpelling(backend);
        Assert.Contains(expected, source);

        // And the negative companion: the struct must NEVER have surfaced as a
        // float exchange, nor reached the float lowering path.
        Assert.DoesNotContain("__float_as_int(", source);
        Assert.DoesNotContain("as_type<float>", source);
    }

    /// <summary>
    /// The CAS mnemonic the struct overload's int-form delegation emits for
    /// <paramref name="backend"/>. Exhaustive: an unmapped backend throws rather
    /// than handing back an empty substring that would make the containment
    /// assertion vacuous.
    /// </summary>
    private static string ExpectedStructCasSpelling(BackendType backend) =>
        backend switch
        {
            BackendType.Cuda or BackendType.ROCm => "atomicCAS(",
            BackendType.OpenCL => "atomic_cmpxchg(",
            BackendType.CPU => "CPUAtomicIntrinsics.CompareExchange(",
            _ => throw new NotSupportedException(
                $"No struct-overload CAS spelling registered for backend " +
                $"'{backend}'. Extend ExpectedStructCasSpelling."),
        };

    /// <summary>
    /// A conditional operand must arrive parenthesized, exactly as the target
    /// does, so that no lower-binding operator reaches into a neighbouring
    /// argument or an enclosing cast.
    /// </summary>
    /// <remarks>
    /// Text-splicing backends only. The CPU emitter builds a call tree rather
    /// than splicing text, so its operands travel through broadcast temporaries
    /// and carry no inline grouping to assert on.
    /// </remarks>
    [Theory]
    [InlineData(BackendType.Cuda)]
    [InlineData(BackendType.ROCm)]
    [InlineData(BackendType.OpenCL)]
    public void ConditionalOperandsStayInsideTheirOwnArgument(
        BackendType backend)
    {
        using var helper = new CompilationHelper(backend);
        var method = typeof(FloatCasKernels).GetMethod(
            nameof(FloatCasKernels.ConditionalOperandsCas),
            BindingFlags.Public | BindingFlags.Static)!;
        var source = helper.GenerateBackendCode(method, backend).SourceCode;

        Assert.False(string.IsNullOrWhiteSpace(source));

        // Every conditional operand must be enclosed: the closing ')' sits
        // immediately after the ':' arm, so a lost grouping shows up as a
        // missing parenthesis here.
        Assert.Contains("? 11 : 22)", source);
        Assert.Contains("? 33 : 44)", source);

        // Negative companion: the exchange still names all three inputs.
        Assert.Contains(ExpectedStructCasSpelling(backend), source);
    }

    /// <summary>
    /// Unsigned 32-bit and 64-bit atomic adds resolve on every text-splicing
    /// backend rather than being rejected by the emitter.
    /// </summary>
    [Theory]
    [InlineData(BackendType.Cuda, "atomicAdd(", "atomicAdd((unsigned long long*)")]
    [InlineData(BackendType.ROCm, "atomicAdd(", "atomicAdd((unsigned long long*)")]
    [InlineData(BackendType.OpenCL, "atomic_add(", "atom_add(")]
    public void UnsignedAtomicAddResolves(
        BackendType backend, string narrowSpelling, string wideSpelling)
    {
        var source = Generate(backend, nameof(FloatCasKernels.UnsignedAdd));

        Assert.Contains(narrowSpelling, source);
        Assert.Contains(wideSpelling, source);
    }

    [Theory]
    [InlineData(nameof(SplitAtomicKernels.Single), BackendType.Cuda)]
    [InlineData(nameof(SplitAtomicKernels.Single), BackendType.CPU)]
    public void SupportedCustomAtomicShapesCompile(
        string kernelName, BackendType backend) =>
        Assert.NotEmpty(GenerateSplit(backend, kernelName));

    [Theory]
    [InlineData(
        nameof(SplitAtomicKernels.Twice), BackendType.Cuda, "more than one")]
    [InlineData(
        nameof(SplitAtomicKernels.Twice), BackendType.CPU, "more than one")]
    [InlineData(
        nameof(SplitAtomicKernels.InLoop), BackendType.Cuda, "merged value")]
    [InlineData(
        nameof(SplitAtomicKernels.InLoop), BackendType.CPU, "merged value")]
    [InlineData(
        nameof(SplitAtomicKernels.AssigningBranch),
        BackendType.Cuda,
        "merged value")]
    [InlineData(
        nameof(SplitAtomicKernels.AssigningBranch),
        BackendType.CPU,
        "merged value")]
    [InlineData(
        nameof(SplitAtomicKernels.UsedDoubleResult),
        BackendType.Cuda,
        "result of Atomic.MakeAtomic is used")]
    [InlineData(
        nameof(SplitAtomicKernels.UsedDoubleResult),
        BackendType.CPU,
        "result of Atomic.MakeAtomic is used")]
    [InlineData(
        nameof(SplitAtomicKernels.UsedIntResult),
        BackendType.Cuda,
        "result of Atomic.MakeAtomic is used")]
    [InlineData(
        nameof(SplitAtomicKernels.UsedIntResult),
        BackendType.CPU,
        "result of Atomic.MakeAtomic is used")]
    [InlineData(
        nameof(SplitAtomicKernels.UsedResultInAssigningBranch),
        BackendType.Cuda,
        "result of Atomic.MakeAtomic is used")]
    [InlineData(
        nameof(SplitAtomicKernels.UsedResultInAssigningBranch),
        BackendType.CPU,
        "result of Atomic.MakeAtomic is used")]
    public void UnsupportedCustomAtomicIsRejectedByName(
        string kernelName, BackendType backend, string reason)
    {
        var error = Assert.Throws<NotSupportedException>(
            () => GenerateSplit(backend, kernelName));

        Assert.Contains("Atomic.MakeAtomic", error.Message);
        Assert.Contains(reason, error.Message);

        // Deterministic order: a doubly-defective site reports the used-result
        // violation, never the merged-value one hiding behind it.
        if (reason == "result of Atomic.MakeAtomic is used")
        {
            Assert.DoesNotContain("merged value", error.Message);
        }
    }

    private static string GenerateSplit(BackendType backend, string kernelName)
    {
        using var helper = new CompilationHelper(backend);
        var method = typeof(SplitAtomicKernels).GetMethod(
            kernelName, BindingFlags.Public | BindingFlags.Static)!;
        return helper.GenerateBackendCode(method, backend).SourceCode;
    }

    [Fact]
    public void CudaExchangesRecastFloatBits()
    {
        var source = Float32Source(BackendType.Cuda);

        // DOUBLE PARENS ARE OBSERVED, NOT TYPOGRAPHICAL: the CAS target is
        // parenthesized at Prec.Postfix before the emitter prepends its pointer
        // cast, so the cast lands INSIDE an extra pair. See
        // CastingAtomicArmsParenthesiseAConditionalTarget below.
        Assert.Contains($"atomicCAS(((int*)", source);
        Assert.Contains(FloatOneBits, source);
        Assert.Contains(FloatTwoBits, source);

        // No native float atomic: MSL-style atomic<float> CAS has no CUDA analogue
        // reachable here, and the exchange must not smuggle a float pointer in.
        Assert.DoesNotContain("atomicCAS((float*)", source);
    }

    [Fact]
    public void RocmExchangesRecastFloatBits()
    {
        var source = Float32Source(BackendType.ROCm);

        Assert.Contains($"atomicCAS(((int*)", source);
        Assert.Contains(FloatOneBits, source);
        Assert.Contains(FloatTwoBits, source);
        Assert.DoesNotContain("atomicCAS((float*)", source);
    }

    [Fact]
    public void OpenClExchangesRecastFloatBits()
    {
        var source = Float32Source(BackendType.OpenCL);

        // OpenCL advertises atomic_cmpxchg for integral types only, so the
        // pointer must be recast before the exchange.
        Assert.Contains("atomic_cmpxchg(((global int*)", source);
        Assert.Contains(FloatOneBits, source);
        Assert.Contains(FloatTwoBits, source);
    }

    [Fact]
    public void MetalRoutesThroughAnIntegerHelperRatherThanAnAtomicFloat()
    {
        var source = Float32Source(BackendType.Metal);

        // The kernel body must select the integer helper: the frontend lowered
        // the float exchange onto the target's integer width.
        Assert.Contains(
            "ilgpu_atomic_cas_device_int(",
            CallSiteRegion(source, BackendType.Metal));

        // No float helper exists to select — the header emits integer widths
        // only, since a float CAS cannot survive to code generation.
        Assert.DoesNotContain("_float(", source);
    }

    /// <summary>
    /// Each float width reaching the Metal emitter gets the diagnostic that
    /// MATCHES its fate, not the generic atomic-type roster.
    /// </summary>
    /// <remarks>
    /// REGRESSION GUARD FOR A MISORDERED CHECK. <c>EmitAtomicCAS</c> used to run
    /// <c>ValidateAtomicOperation</c> first, and that validator lists Float16 and
    /// Float64 among the types it rejects with the generic "MSL defines
    /// atomic_int, atomic_uint..." roster message. Consequently only Float32 ever
    /// reached the corrective text explaining that the lowering SHOULD have
    /// removed the node — a Float64 or Float16 CAS was told about the type table
    /// instead of about the thing that determines its fate. Hoisting the float
    /// diagnoses above the validator restores the promise.
    /// <para>
    /// The messages must stay DISTINGUISHABLE PER WIDTH: Float32/Float64 have an
    /// integer exchange to ride on, whereas Half has no 16-bit integer exchange at
    /// all, so advising Half to route through the lowering would send it to a
    /// helper that throws the same limitation back.
    /// </para>
    /// </remarks>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MetalFloatCasDiagnosticExplainsTheLoweringForEmulatableWidths(
        bool isDouble)
    {
        // The width is selected indirectly because ArithmeticBasicValueType is
        // internal to the compiler assembly and cannot appear in a public test
        // signature.
        var type = isDouble
            ? ArithmeticBasicValueType.Float64
            : ArithmeticBasicValueType.Float32;

        var emitter = new MetalIntrinsicEmitter();

        var exception = Assert.Throws<NotSupportedException>(
            () => emitter.EmitAtomicCAS(
                "ptr", "cmp", "val", type, MemoryAddressSpace.Global));

        // The corrective message, not the roster.
        Assert.Contains("lowered onto an integer exchange", exception.Message);
        Assert.Contains(type.ToString(), exception.Message);
        Assert.DoesNotContain("defines atomic_int", exception.Message);
    }

    /// <summary>
    /// Half is told the CEILING rather than routed to a helper that cannot help.
    /// </summary>
    [Fact]
    public void MetalHalfCasDiagnosticNamesTheCeilingInsteadOfRoutingToTheLowering()
    {
        var emitter = new MetalIntrinsicEmitter();

        var exception = Assert.Throws<NotSupportedException>(
            () => emitter.EmitAtomicCAS(
                "ptr", "cmp", "val", ArithmeticBasicValueType.Float16,
                MemoryAddressSpace.Global));

        Assert.Contains("NO emulatable integer exchange", exception.Message);
        Assert.Contains("16-bit integer compare-exchange", exception.Message);

        // Crucially NOT the emulatable-width remedy: following it would merely
        // swap this diagnostic for the same limitation thrown from elsewhere.
        Assert.DoesNotContain("lowered onto an integer exchange", exception.Message);
        Assert.DoesNotContain("defines atomic_int", exception.Message);
    }

    [Fact]
    public void CpuExchangesRecastFloatBits()
    {
        var source = Float32Source(BackendType.CPU);

        // The runtime intrinsic receives integer pointers and integer operands.
        Assert.Contains("CPUAtomicIntrinsics.CompareExchange(", source);
        Assert.Contains("Broadcast<int>(", source);
        Assert.Contains(FloatOneBits, source);
        Assert.Contains(FloatTwoBits, source);
    }

    [Fact]
    public void Float64DerivesItsWidthFromTheTargetElement()
    {
        // Width follows the target's element type, so a double widens the
        // exchange to 64 bits rather than truncating into an int32.
        var cuda = Float64Source(BackendType.Cuda);
        // The 64-bit arm HARDCODES its pointee cast, so the postfix parenthesis
        // around the target lands INSIDE it: the cast is followed by '((' and
        // the target's own cast sits one level deeper. Contrast the 32-bit arm,
        // which receives the cast as substituted text and shows '((('.
        Assert.Contains(
            "atomicCAS((unsigned long long*)(((long long*)", cuda);
        // The operands are cast to the pointee spelling so a reader sees the
        // same width the overload keys on; CUDA discards operand signedness,
        // so the cast is legibility, not semantics — but it must SURVIVE, or
        // the ambiguity this spelling exists to remove returns.
        //
        // The operand is wrapped in PARENTHESES: the emitter substitutes raw
        // expression text, and a unary cast binds tighter than every binary
        // operator, so an unwrapped operand that is itself a binary expression
        // would reparse wrongly. The needle therefore spans the cast AND its
        // parentheses rather than abutting the digits.
        // The POINTER operand is wrapped too, so the pointee cast is followed by
        // '(' rather than by the raw expression. Anchored on the cast plus the
        // opening delimiter, avoiding any dependence on the generated parameter
        // name.
        Assert.Contains("(unsigned long long*)((", cuda);
        Assert.Contains(
            "(unsigned long long)(4607182418800017408LL)", cuda);
        Assert.Contains(DoubleOneBits, cuda);
        Assert.Contains(DoubleTwoBits, cuda);

        // ROCm has its own emitter with the same 64-bit arm, so it is pinned
        // separately: the CUDA assertions cannot see a regression there.
        var rocm = Float64Source(BackendType.ROCm);
        Assert.Contains("(unsigned long long*)((", rocm);
        Assert.Contains(
            "(unsigned long long)(4607182418800017408LL)", rocm);

        var openCl = Float64Source(BackendType.OpenCL);
        // atom_cmpxchg is the cl_khr_int64_base_atomics 64-bit builtin; core
        // atomic_cmpxchg has only 32-bit overloads, so this spelling is the
        // ONLY correct one for a 64-bit exchange. Renaming it to
        // atomic_cmpxchg would introduce a narrowing defect.
        // Receives the cast as substituted text, like the 32-bit arm, so the
        // postfix parenthesis surrounds the cast: '(((' before the pointee.
        Assert.Contains("atom_cmpxchg(((global long*)", openCl);
        Assert.Contains(DoubleOneBits, openCl);
    }

    /// <summary>
    /// A pointer cast that an atomic arm splices in front of its target must apply
    /// to the whole target. A cast binds tighter than <c>?:</c>, so an inlined
    /// conditional ref that is not parenthesised would hand the cast to the
    /// condition instead of the selected pointer.
    /// </summary>
    /// <remarks>
    /// The node is built by hand so that the pointer predicate has a single use
    /// and is therefore inlined into the atomic's argument list.
    /// </remarks>
    [Theory]
    [InlineData(BackendType.Cuda, nameof(GenericAtomicKind.Add),
        nameof(BasicValueType.Int64), "atomicAdd((unsigned long long*)")]
    [InlineData(BackendType.Cuda, nameof(GenericAtomicKind.Add),
        nameof(BasicValueType.Float64), "atomicAdd((double*)")]
    [InlineData(BackendType.Cuda, nameof(GenericAtomicKind.Exchange),
        nameof(BasicValueType.Int64), "atomicExch((unsigned long long*)")]
    [InlineData(BackendType.Cuda, nameof(GenericAtomicKind.Min),
        nameof(BasicValueType.Int64), "atomicMin((long long*)")]
    [InlineData(BackendType.Cuda, nameof(GenericAtomicKind.Max),
        nameof(BasicValueType.Int64), "atomicMax((long long*)")]
    [InlineData(BackendType.Cuda, nameof(GenericAtomicKind.And),
        nameof(BasicValueType.Int64), "atomicAnd((unsigned long long*)")]
    [InlineData(BackendType.Cuda, nameof(GenericAtomicKind.Or),
        nameof(BasicValueType.Int64), "atomicOr((unsigned long long*)")]
    [InlineData(BackendType.Cuda, nameof(GenericAtomicKind.Xor),
        nameof(BasicValueType.Int64), "atomicXor((unsigned long long*)")]
    [InlineData(BackendType.ROCm, nameof(GenericAtomicKind.Add),
        nameof(BasicValueType.Int64), "atomicAdd((unsigned long long*)")]
    [InlineData(BackendType.ROCm, nameof(GenericAtomicKind.Add),
        nameof(BasicValueType.Float64), "atomicAdd((double*)")]
    [InlineData(BackendType.ROCm, nameof(GenericAtomicKind.Exchange),
        nameof(BasicValueType.Int64), "atomicExch((unsigned long long*)")]
    [InlineData(BackendType.ROCm, nameof(GenericAtomicKind.Min),
        nameof(BasicValueType.Int64), "atomicMin((long long*)")]
    [InlineData(BackendType.ROCm, nameof(GenericAtomicKind.Max),
        nameof(BasicValueType.Int64), "atomicMax((long long*)")]
    [InlineData(BackendType.ROCm, nameof(GenericAtomicKind.And),
        nameof(BasicValueType.Int64), "atomicAnd((unsigned long long*)")]
    [InlineData(BackendType.ROCm, nameof(GenericAtomicKind.Or),
        nameof(BasicValueType.Int64), "atomicOr((unsigned long long*)")]
    [InlineData(BackendType.ROCm, nameof(GenericAtomicKind.Xor),
        nameof(BasicValueType.Int64), "atomicXor((unsigned long long*)")]
    [InlineData(BackendType.Metal, nameof(GenericAtomicKind.Add),
        nameof(BasicValueType.Int32),
        "atomic_fetch_add_explicit((device atomic_int*)")]
    public void CastingAtomicArmsParenthesiseAConditionalTarget(
        BackendType backend,
        string kindName,
        string elementName,
        string castPrefix)
    {
        var kind = Enum.Parse<GenericAtomicKind>(kindName);
        var elementType = Enum.Parse<BasicValueType>(elementName);
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());
        var method = modules.GetOrCreateMethod(new MethodDeclaration(
            MethodHandle.Create("SyntheticConditionalAtomic"),
            modules.VoidType,
            MethodFlags.None));

        var pointerType = modules.CreatePointerType(
            modules.GetPrimitiveType(elementType), MemoryAddressSpace.Global);
        var left = method.CreateParameter(pointerType, "left");
        var right = method.CreateParameter(pointerType, "right");
        var flag = method.CreateParameter(
            modules.GetPrimitiveType(BasicValueType.Int32), "flag");

        var location = Location.Nowhere;
        var builder = method.EntryBuilder;
        var condition = builder.CreateCompare(
            location,
            flag,
            builder.CreatePrimitiveValue(location, 0),
            CompareKind.NotEqual);
        var target = builder.CreatePredicate(location, condition, left, right);
        Value? operand = elementType switch
        {
            BasicValueType.Int32 => builder.CreatePrimitiveValue(location, 1),
            BasicValueType.Int64 => builder.CreatePrimitiveValue(location, 1L),
            _ => builder.CreatePrimitiveValue(location, 1.0),
        };
        var atomic = builder.CreateAtomic(
            location, target, operand, kind, AtomicFlags.None);

        LanguageConfiguration config = backend switch
        {
            BackendType.Cuda => new CudaLanguageConfiguration(),
            BackendType.ROCm => new ROCmLanguageConfiguration(),
            BackendType.Metal => new MetalLanguageConfiguration(),
            _ => throw new NotSupportedException($"Unmapped backend {backend}."),
        };
        var context = new GenerationContext(
            modules.Module, config, new StringWriter());
        var emitter = new ExpressionEmitter(context, new TypeEmitter(context));

        var statement = emitter.EmitStatement(atomic!);

        var selected =
            $"{context.GetValueName(flag)} != 0 ? " +
            $"{context.GetValueName(left)} : {context.GetValueName(right)}";
        Assert.StartsWith($"{castPrefix}({selected}), ", statement);
    }

    /// <summary>
    /// The COMPARE-EXCHANGE arm parenthesises its target the same way, on every
    /// GPU backend.
    /// </summary>
    /// <remarks>
    /// <para>
    /// WHY THIS EXISTS SEPARATELY FROM THE ROWS ABOVE. The two arms are emitted
    /// by DIFFERENT methods — <c>EmitAtomicOperation</c> for the seven kinds
    /// above, <c>EmitAtomicCAS</c> for exchanges — so the postfix parenthesis
    /// has to be applied twice, once per method. Covering only the first leaves
    /// the second free to regress: a select-valued CAS target interpolated
    /// WITHOUT the parenthesis becomes <c>(c ? a : b)*ptr</c>, which reparses
    /// as a dereference of the SELECTED POINTER rather than of the exchanged
    /// location. That is a silently different CAS, not a compile error.
    /// </para>
    /// <para>
    /// The node is assembled by hand for the same reason as above: the pointer
    /// predicate needs a SINGLE USE so the emitter inlines it into the atomic's
    /// argument list instead of hoisting it into a temporary.
    /// </para>
    /// </remarks>
    [Theory]
    [InlineData(BackendType.Cuda, "atomicCAS(")]
    [InlineData(BackendType.ROCm, "atomicCAS(")]
    [InlineData(BackendType.OpenCL, "atomic_cmpxchg(")]
    [InlineData(BackendType.Metal, "ilgpu_atomic_cas_device_int(")]
    public void ConditionalCasTargetsAreParenthesisedOnEveryGpuBackend(
        BackendType backend, string casSpelling)
    {
        var modules = new ModuleBuilder(
            new CompilationProperties(),
            new Generation(),
            Location.Unknown,
            new TypeInformationManager());
        var method = modules.GetOrCreateMethod(new MethodDeclaration(
            MethodHandle.Create("SyntheticConditionalCas"),
            modules.VoidType,
            MethodFlags.None));

        // Int32 everywhere: every GPU backend has a 32-bit CAS arm, so the
        // assertion measures PARENTHESIZATION and nothing about widths.
        var pointerType = modules.CreatePointerType(
            modules.GetPrimitiveType(BasicValueType.Int32),
            MemoryAddressSpace.Global);
        var left = method.CreateParameter(pointerType, "left");
        var right = method.CreateParameter(pointerType, "right");
        var flag = method.CreateParameter(
            modules.GetPrimitiveType(BasicValueType.Int32), "flag");

        var location = Location.Nowhere;
        var builder = method.EntryBuilder;
        var condition = builder.CreateCompare(
            location,
            flag,
            builder.CreatePrimitiveValue(location, 0),
            CompareKind.NotEqual);
        var target = builder.CreatePredicate(location, condition, left, right);
        var cas = builder.CreateAtomicCAS(
            location,
            target!,
            builder.CreatePrimitiveValue(location, 1),
            builder.CreatePrimitiveValue(location, 0),
            AtomicFlags.None);

        LanguageConfiguration config = backend switch
        {
            BackendType.Cuda => new CudaLanguageConfiguration(),
            BackendType.ROCm => new ROCmLanguageConfiguration(),
            BackendType.OpenCL => new CLLanguageConfiguration(),
            BackendType.Metal => new MetalLanguageConfiguration(),
            _ => throw new NotSupportedException($"Unmapped backend {backend}."),
        };
        var context = new GenerationContext(
            modules.Module, config, new StringWriter());
        var emitter = new ExpressionEmitter(context, new TypeEmitter(context));

        var statement = emitter.EmitStatement(cas!);

        var selected =
            $"{context.GetValueName(flag)} != 0 ? " +
            $"{context.GetValueName(left)} : {context.GetValueName(right)}";

        // The mnemonic must be present at all, so a backend that declined the
        // exchange fails here rather than satisfying a vacuous shape check.
        Assert.Contains(casSpelling, statement);

        // And the conditional target must be enclosed in parentheses before the
        // emitter's pointer cast is considered. Asserting on the RELATIVE ORDER
        // of the ternary and the cast keeps this robust across the emitters'
        // differing cast placements (some prepend the cast, Metal routes through
        // a helper taking the pointer as an argument).
        var ternaryIndex = statement.IndexOf(selected, StringComparison.Ordinal);
        Assert.True(
            ternaryIndex >= 0,
            $"Conditional target not inlined into the CAS statement: {statement}");

        // Everything the ternary occupies must be bracketed: the character
        // immediately before it opens a group, and the one after closes it.
        Assert.True(
            statement[ternaryIndex - 1] == '(' &&
            statement[selected.Length + ternaryIndex] == ')',
            $"Conditional CAS target is not parenthesised: {statement}");
    }

    /// <summary>
    /// Narrows a generated source to the kernel body proper, discarding the
    /// helper block prepended ahead of it.
    /// </summary>
    /// <remarks>
    /// The entry-point signature is recognised by the LANGUAGE CONFIGURATION'S OWN
    /// <c>KernelAttribute</c> — <c>kernel</c> on Metal, <c>__global__</c> on CUDA
    /// and ROCm, <c>__kernel</c> on OpenCL, <c>public static unsafe</c> on CPU —
    /// because that is the exact string <c>MethodEmitter</c> writes in front of the
    /// signature. Hardcoding <c>"\nkernel "</c> matched METAL ONLY: every other
    /// backend missed the needle and silently fell back to the FULL source, so the
    /// helper preamble stayed in the compared text and the narrowing quietly
    /// stopped happening. Cutting at the first brace after the signature drops the
    /// parameter list too.
    /// <para>
    /// A MISS IS AN ERROR, NOT A FALLBACK. Silently returning the whole source is
    /// what hid the Metal-only assumption in the first place; throwing names the
    /// backend so a signature-format change surfaces as a legible failure.
    /// </para>
    /// </remarks>
    /// <param name="source">Full generated source for one kernel.</param>
    /// <param name="backend">
    /// The backend that produced it, used to pick the signature marker.
    /// </param>
    /// <returns>The source from the kernel signature onward.</returns>
    private static string CallSiteRegion(string source, BackendType backend)
    {
        var marker = SignatureMarkers()[backend];
        var start = source.IndexOf(marker, StringComparison.Ordinal);
        Assert.True(
            start >= 0,
            $"No '{marker}' signature marker for {backend} in the generated " +
            $"source; the emitter's signature format changed. Head of source:\n" +
            $"{source[..Math.Min(400, source.Length)]}");

        // Cut at the opening brace that terminates the signature, so the
        // parameter list does not participate in comparisons either.
        var brace = source.IndexOf('{', start);
        Assert.True(
            brace >= 0,
            $"Kernel signature for {backend} has no opening brace after " +
            $"'{marker}'.");

        return source[brace..];
    }

    /// <summary>
    /// Maps each backend to the signature prefix its language configuration emits.
    /// </summary>
    /// <remarks>
    /// Kept beside the tests rather than read from a live
    /// <c>LanguageConfiguration</c> so the expectation stays INDEPENDENT of the
    /// emitter: if the emitter's marker changes, this table does not follow it
    /// silently, and <see cref="CallSiteRegion"/> fails loudly instead.
    /// </remarks>
    private static Dictionary<BackendType, string> SignatureMarkers() => new()
    {
        [BackendType.Metal] = "kernel ",
        [BackendType.Cuda] = "__global__ ",
        [BackendType.ROCm] = "__global__ ",
        [BackendType.OpenCL] = "__kernel ",
        [BackendType.CPU] = "public static unsafe ",
    };
}
