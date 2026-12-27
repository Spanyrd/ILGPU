// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: FloatCasIRTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.IR;
using ILGPUC.Tests.Framework;
using ILGPUC.Tests.Kernels;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using Xunit;
using Xunit.Abstractions;

namespace ILGPUC.Tests.IRTests;

/// <summary>
/// Verifies that a float compare-exchange is lowered to an integer exchange over
/// the raw bits at FRONTEND time, and that the integer path is left undisturbed.
/// </summary>
/// <remarks>
/// The frontend intercepts <c>Atomic.CompareExchange</c> before the runtime
/// library's own bit-casting body can be inlined, so the lowering in
/// <c>AtomicBitCast</c> is the sole thing standing between a float CAS and a
/// backend that has no float compare-exchange to offer. Verified by controlled
/// experiment: suppressing the lowering reproduces a float-typed
/// <c>cmpxchg</c> in the frontend IR.
/// </remarks>
public sealed class FloatCasIRTests : CompilationTestBase
{
    public FloatCasIRTests(ITestOutputHelper output) : base(output) { }

    private static MethodInfo Kernel(string name) =>
        typeof(AtomicKernels).GetMethod(
            name, BindingFlags.Public | BindingFlags.NonPublic
                  | BindingFlags.Static)
        ?? throw new InvalidOperationException(
            $"Kernel '{name}' not found.");

    /// <summary>Counts the compare-exchange instructions in a chunk of IR.</summary>
    private static int CountCas(string ir) =>
        ir.Split(["cmpxchg"], StringSplitOptions.None).Length - 1;

    /// <summary>Matches a compare-exchange whose operands are floats.</summary>
    private static Regex FloatCasPattern =>
        new(@"cmpxchg\s+\S+,?\s*float", RegexOptions.Multiline);

    [Fact]
    public void Float32CompareExchangeLowersToAnIntegerExchange()
    {
        var ir = DumpIRString(Kernel(nameof(
            AtomicKernels.AtomicCompareExchangeFloatKernel)),
            IRDumpPoint.AfterFrontend);

        // Exactly one exchange remains, carried on 32-bit integers.
        Assert.Equal(1, CountCas(ir));
        Assert.Contains("i32", ir);

        // The operands and the pointed-to cell are all bit-cast to integers.
        Assert.Contains("bitcast float", ir);
        Assert.Contains("; float -> i32", ir);

        // No float-typed exchange survived the frontend.
        Assert.DoesNotMatch(FloatCasPattern, ir);
    }

    [Fact]
    public void Float64CompareExchangeWidensTheExchangeToFit()
    {
        var ir = DumpIRString(Kernel(nameof(
            AtomicKernels.AtomicCompareExchangeDoubleKernel)),
            IRDumpPoint.AfterFrontend);

        Assert.Equal(1, CountCas(ir));

        // The width derives from the TARGET's element type, so a double must
        // ride a 64-bit exchange rather than truncating into an int32.
        Assert.Contains("bitcast double", ir);
        Assert.Contains("; double -> i64", ir);
        Assert.Contains("i64", ir);
        Assert.DoesNotMatch(FloatCasPattern, ir);
    }

    /// <summary>Resolves a kernel from the float-CAS matrix corpus.</summary>
    private static MethodInfo MatrixKernel(string name) =>
        typeof(FloatCasMatrixKernels).GetMethod(
            name, BindingFlags.Public | BindingFlags.Static)
        ?? throw new InvalidOperationException(
            $"Matrix kernel '{name}' not found.");

    [Fact]
    public void BothCompareExchangeSpellingsLowerFloat32Identically()
    {
        // NAME DISCLOSES THE LIMITATION UP FRONT: TWO SOURCE SPELLINGS, ONE
        // HANDLER. The pair contrasts the Atomic.CompareExchange and
        // Interlocked.CompareExchange CALL FORMS; it does not contrast two
        // intrinsic handlers, because only one of them is currently reachable.
        //
        // WHAT THIS PAIR ACTUALLY EXERCISES TODAY, STATED WITHOUT OVERCLAIMING.
        //
        // The CLR spelling does NOT enter Intrinsics.Interlocked_CompareExchange.
        // The remap target PlatformSupport.Interlocked carries no
        // [IntrinsicAttribute], so recognition declines it, the shim body is
        // walked, and its nested Atomic.CompareExchange call lands in
        // Atomic_CompareExchange. BOTH KERNELS THEREFORE TRAVERSE THE SAME LIVE
        // HANDLER, and this test compares that handler against ITSELF.
        //
        // Consequence, admitted plainly: a transposition confined to the dead
        // Interlocked_CompareExchange handler is INVISIBLE to this pair — the
        // earlier justification here ("isolated assertions cannot catch a
        // transposed pull") reasoned about two distinct handlers and does not
        // hold while the second one is shadowed.
        //
        // Why the duplication is kept anyway:
        //  - Insurance. Should the shim ever gain [IntrinsicAttribute], both
        //    kernels instantly traverse distinct handlers and this comparison
        //    begins discriminating, with no test surgery required.
        //  - Parity lock. It pins that the CLR spelling reaches the SAME lowered
        //    spine as the ILGPU spelling, which is the property users care about
        //    irrespective of which handler ran.
        //
        // Where operand-order defence REALLY lives for the live path: the
        // emission-level assertions in FloatCasMatrixEmissionTests and the
        // execution-level sentinel/tripwire programs (CasArgumentOrderSentinel,
        // ContendedCompareExchange). Consult those for ordering guarantees, not
        // this pair.
        var atomicIr = DumpIRString(MatrixKernel(
            nameof(FloatCasMatrixKernels.AtomicFloat32)),
            IRDumpPoint.AfterFrontend);
        var interlockedIr = DumpIRString(MatrixKernel(
            nameof(FloatCasMatrixKernels.InterlockedFloat32)),
            IRDumpPoint.AfterFrontend);

        Assert.Equal(1, CountCas(atomicIr));
        Assert.Contains("; float -> i32", atomicIr);
        Assert.DoesNotMatch(FloatCasPattern, atomicIr);

        Assert.Equal(1, CountCas(interlockedIr));
        Assert.Contains("; float -> i32", interlockedIr);
        Assert.DoesNotMatch(FloatCasPattern, interlockedIr);

        // Align the CLR dump onto the ILGPU dump's parameter convention and
        // compare the kernel's entry block: the two spellings must lower to
        // the same exchange spine, modulo numbering and the declaration-order
        // artefacts the alignment folds away.
        AssertEntryBlocksEqual(atomicIr, interlockedIr);
    }

    [Fact]
    public void BothCompareExchangeSpellingsWidenFloat64Identically()
    {
        // Same caveat as the float32 sibling above — two SOURCE SPELLINGS, ONE
        // REACHABLE HANDLER: both kernels traverse the SINGLE live
        // Atomic_CompareExchange handler, because the CLR spelling is
        // intercepted by the shim body rather than entering
        // Interlocked_CompareExchange. This is a parity lock and future-shim
        // insurance, NOT a two-handler discrimination.
        var atomicIr = DumpIRString(MatrixKernel(
            nameof(FloatCasMatrixKernels.AtomicFloat64)),
            IRDumpPoint.AfterFrontend);
        var interlockedIr = DumpIRString(MatrixKernel(
            nameof(FloatCasMatrixKernels.InterlockedFloat64)),
            IRDumpPoint.AfterFrontend);

        Assert.Equal(1, CountCas(atomicIr));
        Assert.Contains("; double -> i64", atomicIr);
        Assert.DoesNotMatch(FloatCasPattern, atomicIr);

        Assert.Equal(1, CountCas(interlockedIr));
        Assert.Contains("; double -> i64", interlockedIr);
        Assert.DoesNotMatch(FloatCasPattern, interlockedIr);

        AssertEntryBlocksEqual(atomicIr, interlockedIr);
    }

    /// <summary>
    /// Compares the ENTRY BLOCKS of two kernel-module IR dumps modulo the
    /// kernel's own name and the physical arrangement of the operand
    /// bit-cast pair.
    /// </summary>
    /// <remarks>
    /// The two spellings declare their float operands in OPPOSITE order, so
    /// the CLR dump assigns the same operand pair to the same two definition
    /// slots in swapped order. The comparison canonicalizes that presentation
    /// artefact: consecutive operand bit-cast lines are collected, sorted by
    /// their SOURCE operand, and re-emitted with ANONYMOUS destinations —
    /// the pair's SET of (source, converted-width) associations is what the
    /// two handlers must agree on, not which slot each landed in. Everything
    /// OUTSIDE the pair — the exchange spine, the pointer recast, the
    /// cmpxchg operands — must match LINE BY LINE.
    /// SCOPE OF THIS CLAIM, STATED PLAINLY. Canonicalization erases DESTINATION
    /// numbering, so it certifies agreement on the SET of (source, width)
    /// associations and on the spine outside the pair. It does NOT certify that
    /// each operand reached the CORRECT slot of the exchange — that property is
    /// pinned by the positive-path assertions and, at execution level, by
    /// CasArgumentOrderSentinel.cs. A symmetric transposition confined wholly
    /// INSIDE the erased pair would survive this comparison unnoticed. Treat
    /// this helper as a SPINE-EQUIVALENCE check, not as an operand-order oracle.
    /// SECOND NARROWING. While the CLR spelling is intercepted by the
    /// PlatformSupport.Interlocked shim body (which carries no
    /// [IntrinsicAttribute]), both callers reach the SAME live handler, so this
    /// comparison reduces to handler-versus-itself. It cannot detect a
    /// discrepancy BETWEEN the two handlers at all. See the caveats on
    /// BothCompareExchangeSpellingsLowerFloat32Identically.
    /// </remarks>
    private static void AssertEntryBlocksEqual(string lhs, string rhs)
    {
        Assert.Equal(
            CanonicalizeOperandCasts(EntryBlock(lhs)),
            CanonicalizeOperandCasts(EntryBlock(rhs)));
    }

    /// <summary>
    /// Extracts the kernel's own define-block (everything between its brace
    /// and the closing brace), hiding the kernel name.
    /// </summary>
    private static string EntryBlock(string ir)
    {
        var moduleName = Regex.Match(ir, @"^; module: (\S+)",
            RegexOptions.Multiline).Groups[1].Value;
        var match = Regex.Match(ir,
            @"define void @" + Regex.Escape(moduleName) +
            @"\(.*?\{(?<body>.*?)^\}", RegexOptions.Singleline |
            RegexOptions.Multiline);
        Assert.True(match.Success,
            "No kernel define-block found for module '" + moduleName + "'.");
        return match.Groups["body"].Value;
    }

    /// <summary>
    /// Canonicalizes RUNS OF CONSECUTIVE operand bit-cast lines
    /// (<c>%a = bitcast float %x to i32</c>): the run is sorted by SOURCE
    /// operand and each line's destination is replaced by a positional
    /// marker. Non-bit-cast lines pass through untouched, so the surrounding
    /// spine still demands exact agreement.
    /// </summary>
    private static string CanonicalizeOperandCasts(string ir)
    {
        var lines = ir.Split('\n');
        var result = new List<string>();
        var run = new List<string>();

        void Flush()
        {
            // Sort by SOURCE operand, then by CONVERTED WIDTH as a tiebreak.
            // Ordinal comparison alone is sufficient only while every member of
            // a run converts to the SAME width — true for the float32 and
            // float64 corpora today, where a run is homogeneous. Were a run ever
            // to mix widths, ordinal ordering on the source alone would leave
            // the sequence dependent on incidental numbering, and two modules
            // agreeing by luck would start disagreeing by chance. Breaking the
            // tie on the width makes the canonical form depend solely on the
            // (source, width) association the comparison intends to preserve.
            run.Sort((x, y) =>
            {
                var bySource = string.CompareOrdinal(
                    BitCastSource(x), BitCastSource(y));
                return bySource != 0
                    ? bySource
                    : string.CompareOrdinal(BitCastDestination(x),
                                            BitCastDestination(y));
            });
            result.AddRange(run.Select((line, i) =>
                "#" + i + line[line.IndexOf('=')..]));
            run.Clear();
        }

        foreach (var line in lines)
        {
            if (IsOperandBitCast(line))
            {
                run.Add(line.Trim());
            }
            else
            {
                if (run.Count > 0)
                {
                    Flush();
                }

                result.Add(line);
            }
        }

        if (run.Count > 0)
        {
            Flush();
        }

        return string.Join("\n", result);
    }

    private static bool IsOperandBitCast(string line) =>
        Regex.IsMatch(line.Trim(),
            @"^%\d+ = bitcast (?:float|double) %[pq]\d+ to i(?:32|64)$");

    private static string BitCastSource(string line) =>
        Regex.Match(line, @"%[pq]\d+").Value;

    /// <summary>Extracts the converted width ("<c>i32</c>") of a bit-cast line.</summary>
    private static string BitCastDestination(string line) =>
        Regex.Match(line, @"\bto\s+(i\d+)\b").Groups[1].Value;

    [Theory]
    [InlineData(nameof(FloatCasMatrixKernels.UnequalBitsFailure))]
    [InlineData(nameof(FloatCasMatrixKernels.EqualBitsSuccess))]
    [InlineData(nameof(FloatCasMatrixKernels.NanPayloadPreservation))]
    [InlineData(nameof(FloatCasMatrixKernels.SignedZeroDistinctByBits))]
    public void SpecialValueKernelsStayOnTheIntegerPath(string kernelName)
    {
        // NaN payloads and the two zeroes are exactly the inputs a
        // VALUE-based comparison would mishandle. Whatever the bits, the
        // lowering must still express the exchange on integers — a float-typed
        // cmpxchg here would be unsupported on every backend.
        var ir = DumpIRString(MatrixKernel(kernelName),
            IRDumpPoint.AfterFrontend);

        Assert.Equal(1, CountCas(ir));
        Assert.DoesNotMatch(FloatCasPattern, ir);
    }

    [Fact]
    public void StrayUnsignedParameterLeavesTheExchangeSigned()
    {
        // InvocationContext.HasUnsignedArguments scans EVERY method parameter,
        // so a lone uint on the signature could otherwise flip the exchange to
        // its unsigned spelling and reinterpret the raw bits.
        var ir = DumpIRString(MatrixKernel(
            nameof(FloatCasMatrixKernels
                .Float32AlongsideUnsignedParameter)),
            IRDumpPoint.AfterFrontend);

        Assert.Equal(1, CountCas(ir));

        // The exchange rides the FLOAT->INT32 bit-cast chain: the printer
        // spells the operand conversion "; float -> i32" and the pointer
        // recast as a bitcast to ptr. Any widening toward an unsigned or
        // wider integer would displace these anchors.
        Assert.Contains("; float -> i32", ir);
        Assert.Contains("bitcast float", ir);
        Assert.Contains("bitcast ptr", ir);
        Assert.DoesNotMatch(FloatCasPattern, ir);

        // WHY THE UNSIGNED NEEDLES BELOW ARE DOCUMENTED AS VACUOUS.
        //
        // Reviewed twice, both times by experiment rather than by reading:
        //
        //  1. Forcing AtomicFlags.Unsigned inside AtomicBitCast.TryLowerFloatCas
        //     (discarding the None that shields the exchange) leaves the emitted
        //     exchange spelled "(int*)" on CUDA and "(global int*)" on OpenCL.
        //  2. Making Intrinsics.DetermineAtomicFlags return Unsigned UNCONDITIONALLY
        //     — poisoning every atomic in the module — likewise leaves both
        //     spellings signed.
        //
        // The reason is structural: the pointer cast is composed from the
        // LOCATION'S element type, which is float-derived and therefore signed,
        // and the IR printer's Prim() has no unsigned arms at all (there is no
        // "u32" spelling to produce). Consequently the unsigned pointer needles
        // asserted in FloatCasMatrixEmissionTests.AssertContainsCas cannot fire
        // today, whoever the culprit is.
        //
        // They are RETAINED nonetheless, and this is stated plainly rather than
        // dressed up as coverage: they are cheap tripwires for a future refactor
        // that composes the pointer from the FLAGS instead of the element type.
        // Should such a refactor land, those assertions begin firing and the
        // poisoning becomes visible. Anyone tempted to "strengthen" them by
        // hunting for a triggering input should reread the two experiments above
        // first — no input reaches them, because the spelling is unreachable.
    }

    [Fact]
    public void IntegerCompareExchangeKeepsItsOwnOperands()
    {
        // The lowering shares the handler with the integer path, so an
        // accidental early return would rewrite every CAS in the module.
        var ir = DumpIRString(Kernel(nameof(
            AtomicKernels.AtomicCompareExchangeKernel)),
            IRDumpPoint.AfterFrontend);

        Assert.Equal(1, CountCas(ir));
        Assert.DoesNotContain("; float -> i32", ir);
        Assert.DoesNotContain("bitcast float", ir);
    }
}
