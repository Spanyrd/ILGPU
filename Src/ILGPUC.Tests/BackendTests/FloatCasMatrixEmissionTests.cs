// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FloatCasMatrixEmissionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU;
using ILGPU.Runtime;
using ILGPUC.Backends;
using ILGPUC.Tests.Framework;
using ILGPUC.Tests.Kernels;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using Xunit;

namespace ILGPUC.Tests.BackendTests;

/// <summary>
/// Per-backend SOURCE GENERATION assertions for the lowered integer compare-
/// exchange, spanning both handler spellings and both float widths.
/// </summary>
/// <remarks>
/// Follows the <c>MemoryFenceEmissionTests</c> pattern: generate the source for a
/// kernel and assert on the emitted text, so a regression in the lowering or in
/// any backend's CAS arm surfaces WITHOUT needing a GPU or a native toolchain.
/// </remarks>
public sealed class FloatCasMatrixEmissionTests
{
    // The matrix kernels take their operands as PARAMETERS, so the emitted
    // exchange carries runtime values rather than baked-in constants. What the
    // lowering controls is the SPELLING: the pointer is recast to an integer
    // width and each float operand is bit-translated by the backend's own
    // reinterpretation intrinsic. Assertions therefore pin those two facts.

    private static string Generate(BackendType backend, string kernelName)
    {
        using var helper = new CompilationHelper(backend);
        var method = typeof(FloatCasMatrixKernels).GetMethod(
            kernelName, BindingFlags.Public | BindingFlags.Static)
            ?? throw new InvalidOperationException(
                $"Kernel '{kernelName}' not found.");
        return helper.GenerateBackendCode(method, backend).SourceCode;
    }

    // ---------------------------------------------------------------------
    // Directive 2: handler x width matrix, positive path
    // ---------------------------------------------------------------------

    [Theory]
    [InlineData(BackendType.Cuda)]
    [InlineData(BackendType.ROCm)]
    public void CudaFamilyLowersBothHandlersAndWidthsToIntegerCas(
        BackendType backend)
    {
        // Float32 through the ILGPU spelling -> 32-bit SIGNED integer CAS,
        // with each float operand translated by the family's own intrinsic.
        var f32 = Generate(backend, nameof(FloatCasMatrixKernels.AtomicFloat32));
        AssertContainsCas(f32, "(int*)", "__float_as_int(");

        // Float64 widens to the 64-bit integer pairing.
        var f64 = Generate(backend, nameof(FloatCasMatrixKernels.AtomicFloat64));
        AssertContainsCas(f64, "(unsigned long long*)", "__double_as_longlong(");

        // The CLR spelling differs only in DECLARED parameter order, so the
        // emitted exchange must differ nowhere else. Equivalence is checked as
        // a multiset of executable statements; the operand each position feeds
        // is pinned by the assertions above.
        var clr32 = Generate(
            backend, nameof(FloatCasMatrixKernels.InterlockedFloat32));
        AssertContainsCas(clr32, "(int*)", "__float_as_int(");
        AssertEquivalentExchanges(f32, clr32, backend);

        var clr64 = Generate(
            backend, nameof(FloatCasMatrixKernels.InterlockedFloat64));
        AssertContainsCas(clr64, "(unsigned long long*)", "__double_as_longlong(");
        AssertEquivalentExchanges(f64, clr64, backend);
    }

    [Fact]
    public void OpenClLowersBothHandlersAndWidthsToIntegralCas()
    {
        var f32 = Generate(
            BackendType.OpenCL, nameof(FloatCasMatrixKernels.AtomicFloat32));
        AssertContainsCas(f32, "(global int*)", "as_int(");

        var f64 = Generate(
            BackendType.OpenCL, nameof(FloatCasMatrixKernels.AtomicFloat64));
        AssertContainsCas(f64, "(global long*)", "as_long(");

        var clr32 = Generate(
            BackendType.OpenCL,
            nameof(FloatCasMatrixKernels.InterlockedFloat32));
        AssertContainsCas(clr32, "(global int*)", "as_int(");
        AssertEquivalentExchanges(f32, clr32, BackendType.OpenCL);

        var clr64 = Generate(
            BackendType.OpenCL,
            nameof(FloatCasMatrixKernels.InterlockedFloat64));
        AssertContainsCas(clr64, "(global long*)", "as_long(");
        AssertEquivalentExchanges(f64, clr64, BackendType.OpenCL);
    }

    [Fact]
    public void MetalRoutesEveryFloatCasThroughAnIntegerHelper()
    {
        // Metal has no Float64 at all, so only the 32-bit column exists.
        var f32 = Generate(
            BackendType.Metal, nameof(FloatCasMatrixKernels.AtomicFloat32));
        var clr32 = Generate(
            BackendType.Metal,
            nameof(FloatCasMatrixKernels.InterlockedFloat32));

        foreach (var source in new[] { f32, clr32 })
        {
            // The kernel selects the integer helper and translates each float
            // operand with MSL's as_type spelling.
            Assert.Contains(
                "ilgpu_atomic_cas_device_int(",
                CallSiteRegion(source, BackendType.Metal));
            Assert.Contains(
                "as_type<int>(", CallSiteRegion(source, BackendType.Metal));

            // There is no float helper to select: emitting a call to one would
            // surface as an opaque MSL linker error rather than a diagnostic.
            Assert.DoesNotContain("_float(", source);
            Assert.DoesNotContain("atomic<float>", source);
        }

        AssertEquivalentExchanges(f32, clr32, BackendType.Metal);
    }

    [Fact]
    public void CpuRoutesFloatCasThroughIntegerIntrinsics()
    {
        // The CPU backend expresses the exchange through its own intrinsic
        // facade; the lowering shows up as the SLOT TYPE chosen for the
        // exchanged value, which must track the float's bit width.
        var f32 = Generate(
            BackendType.CPU, nameof(FloatCasMatrixKernels.AtomicFloat32));
        // Only the slot's type tag is pinned: its index is the allocator's choice.
        Assert.Matches(
            @"CPUAtomicIntrinsics\.CompareExchange\(pool\.pool_nint_.*pool\.pool_int_",
            f32);
        // The view stays float-typed (storage really is a float); what must
        // not happen is a GENERIC float compare-exchange, since no portable
        // float CAS exists.
        Assert.DoesNotContain("CompareExchange<float>", f32);

        var f64 = Generate(
            BackendType.CPU, nameof(FloatCasMatrixKernels.AtomicFloat64));
        Assert.Matches(
            @"CPUAtomicIntrinsics\.CompareExchange\(pool\.pool_nint_.*pool\.pool_long_",
            f64);

        var clr32 = Generate(
            BackendType.CPU,
            nameof(FloatCasMatrixKernels.InterlockedFloat32));
        AssertEquivalentExchanges(f32, clr32, BackendType.CPU);
    }

    // ---------------------------------------------------------------------
    // Directive 3: unsigned-flag poisoning
    // ---------------------------------------------------------------------

    [Theory]
    [InlineData(BackendType.Cuda)]
    [InlineData(BackendType.ROCm)]
    public void StrayUnsignedParameterDoesNotPoisonTheFloatCas(
        BackendType backend)
    {
        // A uint parameter shares the method with the float CAS. The lowering
        // forces AtomicFlags.None precisely so that InvocationContext's
        // unsigned-argument scan cannot widen the exchange: an unsigned
        // spelling would reinterpret the raw bits and corrupt the comparison.
        var source = Generate(
            backend,
            nameof(FloatCasMatrixKernels
                .Float32AlongsideUnsignedParameter));

        AssertContainsCas(source, "(int*)", "__float_as_int(");
    }

    [Fact]
    public void StrayUnsignedParameterDoesNotPoisonTheClrSpelling()
    {
        var source = Generate(
            BackendType.OpenCL,
            nameof(FloatCasMatrixKernels
                .InterlockedFloat32AlongsideUnsignedParameter));

        AssertContainsCas(source, "(global int*)", "as_int(");
    }

    [Theory]
    [InlineData(BackendType.Cuda)]
    [InlineData(BackendType.ROCm)]
    [InlineData(BackendType.OpenCL)]
    [InlineData(BackendType.Metal)]
    [InlineData(BackendType.CPU)]
    public void PoisoningScenarioStillEmitsACas(BackendType backend)
    {
        // Guards the shape of the poisoning experiment itself: if a refactor
        // stopped emitting an exchange altogether, the negative assertions
        // above would vacuously hold. Each backend spells the exchange
        // differently, so the expectation is spelled per backend.
        var source = Generate(
            backend,
            nameof(FloatCasMatrixKernels
                .Float32AlongsideUnsignedParameter));

        var expected = ExpectedCasSpelling(backend);

        Assert.Contains(expected.PointerSpelling, source);
        Assert.Contains(expected.OperandSpelling, source);
    }

    /// <summary>
    /// Observes <c>AtomicFlags.Unsigned</c> PROPAGATING INTO AN EMITTED CAST —
    /// the channel that actually responds to the flag.
    /// </summary>
    /// <remarks>
    /// WHY THIS CHANNEL AND NOT THE FLOAT POISONING KERNELS. The float path
    /// cannot witness unsignedness at all: <c>AtomicBitCast</c> forces
    /// <c>AtomicFlags.None</c>, and its pointer cast is composed from a
    /// float-derived (hence signed) element type. The needles in
    /// <c>AssertContainsCas</c> are therefore permanently green over that path.
    ///
    /// <para>An INTEGRAL location closes the gap.
    /// <c>AtomicCAS.ArithmeticBasicValueType</c> derives SOLELY from
    /// <c>Flags</c> — not from the element type — so a stray <c>uint</c>
    /// parameter projecting onto a uint location changes the projected type, and
    /// the emitters consume it.</para>
    ///
    /// <para>HOW EACH BACKEND RESPONDS TO THE FLAG:</para>
    /// <list type="bullet">
    /// <item>Metal: <c>ilgpu_atomic_cas_device_uint((device atomic_uint*)...</c>
    /// becomes <c>..._int((device atomic_int*)...</c>. The flag CHANGES the
    /// emitted spelling — this is the responding channel.</item>
    /// <item>CUDA / ROCm: <c>atomicCAS(&lt;expr&gt;, ...)</c> prints the pointer
    /// EXPRESSION verbatim, so neither spelling appears in parentheses and the
    /// flag is invisible in the text.</item>
    /// <item>OpenCL: same verbatim-pointer shape as CUDA.</item>
    /// <item>CPU: routes through the pool's int-tagged slots; the flag does not
    /// alter the mnemonic.</item>
    /// </list>
    ///
    /// <para>So the assertion is scoped to Metal, where the propagation is
    /// observable, and the other backends are asserted only for emitting an
    /// exchange at all.</para>
    /// </remarks>
    [Fact]
    public void IntegralCasUnderStrayUnsignedFlag_ProjectsOntoTheUnsignedSpelling()
    {
        var metal = Generate(
            BackendType.Metal,
            nameof(FloatCasMatrixKernels.IntegralCasUnderUnsignedFlag));

        // The exchange happened, and it took the UINT projection of the flag.
        Assert.Contains(
            "ilgpu_atomic_cas_device_uint(",
            CallSiteRegion(metal, BackendType.Metal));
        Assert.Contains("atomic_uint*", metal);

        // The signed projection must NOT have been selected: were the flag lost,
        // the helper chosen would be the _int variant.
        Assert.DoesNotContain(
            "ilgpu_atomic_cas_device_int(",
            CallSiteRegion(metal, BackendType.Metal));

        // Backends whose emitters print the pointer expression verbatim cannot
        // reveal the flag in text; assert only that the exchange is emitted, so
        // this row still fails if the exchange vanishes entirely.
        foreach (var backend in new[]
        {
            BackendType.Cuda, BackendType.ROCm, BackendType.OpenCL,
        })
        {
            var source = Generate(
                backend,
                nameof(FloatCasMatrixKernels.IntegralCasUnderUnsignedFlag));
            Assert.Contains(
                ExecutableStatements(CallSiteRegion(source, backend)),
                line => CasMnemonicRegex.IsMatch(line));
        }
    }

    // ---------------------------------------------------------------------
    // Assertion plumbing
    // ---------------------------------------------------------------------

    /// <summary>
    /// Resolves the two substrings that identify a lowered integer exchange
    /// for the given backend. Exhaustive: adding a backend without teaching
    /// this table about its CAS spelling fails loudly rather than returning
    /// null for the caller to dereference.
    /// </summary>
    /// <remarks>
    /// The CUDA-family and OpenCL needles carry TWO opening parens before the
    /// cast. That is observed emission, not decoration: the CAS target is
    /// parenthesized at Prec.Postfix before the emitter prepends its pointer
    /// cast, so the cast sits inside an extra pair. Witnessed by
    /// FloatCasEmissionTests.CastingAtomicArmsParenthesiseAConditionalTarget.
    /// </remarks>
    private static CasSpelling ExpectedCasSpelling(BackendType backend) =>
        backend switch
        {
            BackendType.Cuda or BackendType.ROCm =>
                new CasSpelling("atomicCAS(((int*)", "__float_as_int("),
            BackendType.OpenCL =>
                new CasSpelling("atomic_cmpxchg(((global int*)", "as_int("),
            BackendType.Metal =>
                new CasSpelling("ilgpu_atomic_cas_device_int(", "as_type<int>("),
            BackendType.CPU =>
                // The CPU backend has no bit-cast CALL to name: the float is
                // reinterpreted through the pool's INT-TYPED slots, so the
                // operand spelling is the slot's OWN type tag. Observed emission:
                //   pool.pool_int_2 = CPUAtomicIntrinsics.CompareExchange(
                //       pool.pool_nint_1, pool.pool_int_0, pool.pool_int_1, ...)
                // Pinned on ", pool.pool_int_" — the comma plus the int-tagged
                // slot — which witnesses that the OPERANDS are integer-typed
                // without depending on the allocator's numbering, which shifts
                // between kernels. An empty string would make Contains()
                // vacuously true and silently weaken this row.
                new CasSpelling(
                    "CPUAtomicIntrinsics.CompareExchange(", ", pool.pool_int_"),
            _ => throw new NotSupportedException(
                $"No CAS spelling registered for backend '{backend}'. " +
                "Extend ExpectedCasSpelling."),
        };

    /// <summary>The two substrings identifying a lowered integer exchange.</summary>
    private sealed record CasSpelling(
        string PointerSpelling,
        string OperandSpelling)
    {
    }
    private static void AssertContainsCas(
        string source, string pointerSpelling, string operandSpelling)
    {
        Assert.Contains(pointerSpelling, source);
        Assert.Contains(operandSpelling, source);

        // Signedness discrimination: the pointer cast is composed from the
        // CAS's ARITHMETIC element type, so a stray Unsigned flag flips the
        // element name to the unsigned spelling of the very same primitive
        // ("unsigned int*" on CUDA, "uint*" on OpenCL/Metal). Rejecting them
        // catches a poisoned exchange wherever it appears — including the
        // 64-bit casts, whose pointers are hardcoded in the emitters and thus
        // invisible to the positive assertion above.
        //
        // LIMITATION: these two needles cannot fire while the pointer cast is
        // composed from the LOCATION'S element type (float-derived, hence
        // signed), because no unsigned flag pressure reaches these strings. See
        // the remarks on
        // FloatCasIRTests.StrayUnsignedParameterLeavesTheExchangeSigned.
        //
        // Kept as tripwires for a refactor that composes the pointer from the
        // FLAGS rather than the element type. They are NOT counted as coverage
        // of the poisoning scenario. The RESPONSIBLE channel — the one that
        // demonstrably reacts to the flag — is
        // IntegralCasUnderStrayUnsignedFlag_ProjectsOntoTheUnsignedSpelling
        // below. Labelled as such rather than presented as protection.
        Assert.DoesNotContain("(unsigned int*)", source);
        Assert.DoesNotContain("(uint*)", source);
    }

    /// <summary>
    /// Proves two generated bodies express the SAME exchange.
    /// </summary>
    /// <remarks>
    /// The two handler spellings declare their operands in OPPOSITE order, so
    /// the emitted parameter lists occupy DIFFERENT slots and cannot be aligned
    /// by rewriting text. Comparing sorted lines sidesteps that: the MULTISETS
    /// must coincide exactly, counting repetitions, which establishes that the
    /// handlers agree on WHICH operand feeds the exchange and differ nowhere
    /// else. Multiplicities matter — a body that emits the exchange twice is not
    /// equivalent to one that emits it once, and <c>Enumerable.Except</c>'s set
    /// semantics would have waved that through. Divergence beyond the operand
    /// labelling — a dropped bit-cast, a differing pointer width, an extra or
    /// DUPLICATED statement — breaks this assertion. Which operand lands in which
    /// slot is pinned separately by the positive-path assertions.
    /// </remarks>
    private static void AssertEquivalentExchanges(
        string lhs, string rhs, BackendType backend)
    {
        var left = ExecutableStatements(CanonicalBody(lhs, backend));
        var right = ExecutableStatements(CanonicalBody(rhs, backend));

        // Vacuity guards: an EMPTY extraction on either side makes the set
        // comparison below trivially equal, so demand substance first — a
        // non-empty multiset on each side, carrying the backend's CAS
        // mnemonic somewhere among the retained statements.
        Assert.NotEmpty(left);
        Assert.NotEmpty(right);
        Assert.Contains(
            left, stmt => CasMnemonicRegex.IsMatch(stmt));

        var onlyLeft = MultisetDifference(left, right);
        var onlyRight = MultisetDifference(right, left);
        Assert.True(
            onlyLeft.Count == 0 && onlyRight.Count == 0,
            "Handler spellings lowered to different exchanges.\n" +
            "left only:  " + string.Join(" | ", onlyLeft) + "\n" +
            "right only: " + string.Join(" | ", onlyRight));
    }

    /// <summary>
    /// Returns the statements present in <paramref name="subject"/> MORE OFTEN
    /// than in <paramref name="comparison"/>, respecting multiplicities.
    /// </summary>
    /// <remarks>
    /// LINQ's <c>Except</c> uses SET semantics: duplicates collapse, so a body
    /// emitting the same statement TWICE compares equal to one emitting it ONCE.
    /// That is exactly the divergence a duplicated exchange introduces, and it is
    /// the failure mode this helper exists to catch — notably the double-emission
    /// shape seen in the Metal while-loop CAS lowering. Taking counts pairwise
    /// makes surplus repetitions surface as differences.
    /// </remarks>
    private static List<string> MultisetDifference(
        IEnumerable<string> subject, IEnumerable<string> comparison)
    {
        var counts = new Dictionary<string, int>();
        foreach (var line in comparison)
        {
            counts[line] = counts.GetValueOrDefault(line) + 1;
        }

        var surplus = new List<string>();
        foreach (var line in subject)
        {
            var available = counts.GetValueOrDefault(line);
            if (available <= 0)
            {
                surplus.Add(line);
                continue;
            }

            counts[line] = available - 1;
        }

        return surplus;
    }

    /// <summary>
    /// Matches the CAS mnemonics every backend ultimately funnels through
    /// (direct builtin, MSL helper, or the CPU intrinsic facade). Used as a
    /// vacuity anchor for the exchange-equivalence comparisons.
    /// </summary>
    private static readonly Regex CasMnemonicRegex = new(
        @"atomicCAS\b|atomic_cmpxchg\b|atom_cmpxchg\b|" +
        @"ilgpu_atomic_cas_|CPUAtomicIntrinsics\.CompareExchange\b",
        RegexOptions.Compiled);

    /// <summary>
    /// Collects the EXECUTABLE statements of a canonical body. Signature
    /// headers are excluded: they embed the parameter ORDER, which is exactly
    /// what the two handler spellings reverse, and the operand-slot mapping is
    /// pinned by the positive-path assertions instead. Bare CALL STATEMENTS
    /// (such as the exchange itself) are retained — filtering them out would
    /// strip the very operation under comparison from both sides.
    /// </summary>
    private static IReadOnlyList<string> ExecutableStatements(string body) =>
        body.Split(new[] { "\n", "\r\n" }, StringSplitOptions.RemoveEmptyEntries)
            .Select(line => line.Trim())
            .Where(line => line.EndsWith(";"))
            .Where(line => !line.StartsWith("//"))
            .Where(line => !SyntheticSymbolRegex.IsMatch(line))
            .Where(line => !OpensSignature(line))
            .OrderBy(line => line, StringComparer.Ordinal)
            .ToList();

    /// <summary>
    /// Matches the compiler's synthesized bookkeeping lines: numbered
    /// temporaries (<c>tmp_0;</c>, <c>tmp_1 = x;</c>), labels
    /// (<c>block_3:</c>) and the FIELD DECLARATIONS of synthesized structs
    /// (<c>float* Field0;</c>). None belongs to the exchange under
    /// comparison, and the temporaries arrive AFTER canonicalization strips
    /// their numeric suffixes, so the matcher tolerates absent suffixes.
    /// </summary>
    private static readonly Regex SyntheticSymbolRegex = new(
        @"^(?:[^;=(]*\s)?(?:tmp|label)[\w]*\s*[;=:]|" +
        @"(?:^|[*\s])Field\d*;|^struct[_\d]|^(?:block|label)_\d+:?$",
        RegexOptions.Compiled);

    /// <summary>
    /// True for a line that DECLARES a symbol rather than performing work:
    /// a declaration places a PascalCase declarator or method name
    /// (<c>void Foo(int p)</c>, <c>Foo(int p);</c>) immediately before its
    /// opening parenthesis. Everything else — assignments, bare calls, the
    /// CAS builtins themselves (<c>atomicCAS(</c>, <c>CPUAtomicIntrinsics.
    /// CompareExchange(</c>) — performs work and is RETAINED, because the
    /// exchange statement is the heart of the comparison. False negatives
    /// (retaining a rare signature) degrade gracefully: both sides derive
    /// from the same kernel shapes, so symmetric noise cancels.
    /// </summary>
    private static bool OpensSignature(string line)
    {
        var open = line.IndexOf('(', StringComparison.Ordinal);
        if (open <= 0)
        {
            return false;
        }

        var identEnd = open;
        while (identEnd > 0 &&
               (char.IsLetterOrDigit(line[identEnd - 1]) ||
                line[identEnd - 1] == '_' || line[identEnd - 1] == '.'))
        {
            identEnd--;
        }

        var identStart = identEnd;
        while (identStart > 0 &&
               (char.IsLetterOrDigit(line[identStart - 1]) ||
                line[identStart - 1] == '_'))
        {
            identStart--;
        }

        var ident = line[identStart..identEnd];
        return ident.Length >= 2 && char.IsUpper(ident[0]);
    }

    /// <summary>
    /// Reduces a generated kernel body to comparable form: strips the
    /// synthesized-symbol counters the emitters append, masks the kernel name,
    /// and collapses each parameter to its trailing semantic tag
    /// (<c>param_3_compare</c> becomes <c>P_compare</c>).
    /// </summary>
    private static string CanonicalBody(string source, BackendType backend)
    {
        var body = CallSiteRegion(source, backend);
        body = Regex.Replace(body, @"\bmethod_[A-Za-z0-9]+_", "METHOD_");
        body = Regex.Replace(body, @"\bparam_\d+_([A-Za-z][A-Za-z0-9]*)", "P_$1");
        return Regex.Replace(body, "_\\d+\\b", "");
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
    /// helper preamble stayed in the compared text and the narrowing quietly stopped
    /// happening. Deriving the needle keeps the five backends in agreement, and
    /// cutting at the first brace after the signature drops the parameter list too.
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
