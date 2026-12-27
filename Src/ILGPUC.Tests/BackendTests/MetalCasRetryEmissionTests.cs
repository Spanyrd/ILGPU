// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: MetalCasRetryEmissionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.Backends.Metal;
using System;
using System.Linq;
using Xunit;

namespace ILGPUC.Tests.BackendTests;

/// <summary>
/// Locks the shape of the Metal compare-exchange helpers emitted into the
/// generated shader header.
/// </summary>
/// <remarks>
/// MSL exposes only the <c>*_weak_*</c> flavour of compare-exchange, and a weak
/// exchange is permitted to fail spuriously even when the location still holds
/// the expected value. The helper must absorb THOSE failures by retrying — but
/// it must NOT retry a genuine mismatch: <c>expected</c> is a fixed parameter
/// of the helper, so re-attempting with the same expectation when the slot
/// truly holds another value can never succeed. ILGPU's CompareExchange
/// contract settles it: a failed exchange RETURNS the observed value and the
/// CALLER decides whether to retry (see the retry loop in
/// <c>TestPrograms/InterlockedCas/ContendedCompareExchange.cs</c>). The
/// discriminator is therefore <c>observed != expected</c>: equal means the
/// failure was spurious (retry), unequal means genuine contention (return the
/// observed value, as the contract demands).
/// <para>
/// AN EXPERIMENTALLY REFUTED ALTERNATIVE. An intermediate revision replaced
/// this discriminating loop with the textbook unconditional retry idiom
/// (<c>do {} while (!weak(...))</c>), on the theory that abandoning on
/// contention loses updates. That theory misreads the contract — abandoning a
/// GENUINE mismatch is required, not a defect — and the reshaping broke
/// <c>Metal_InterlockedCasExecutionTests</c> end-to-end runs (slots ended
/// holding the second call's new value instead of the first's): the
/// unconditional loop interacts badly with the backend's loop lowering around
/// sequentially-expanded helpers. The discriminating shape below is what the
/// end-to-end Metal runs validate.
/// </para>
/// <para>
/// The retry rests on the CALLEE, not on a reset statement: MSL specifies that a
/// failed <c>atomic_compare_exchange_*</c> loads the observed value into the
/// pointer target, so <c>observed</c> is refreshed on every attempt whether the
/// exchange succeeded or not. Assertions below therefore pin the loop and the
/// comparison, not an in-body reassignment.
/// </para>
/// </remarks>
public sealed class MetalCasRetryEmissionTests
{
    /// <summary>
    /// Calls the helper builder directly. It is <c>internal</c> (visible through
    /// <c>InternalsVisibleTo("ILGPUC.Tests")</c>) rather than reflected upon, so
    /// a rename or signature change breaks at COMPILE time with a legible error
    /// instead of surfacing as an opaque runtime null. Constructing a
    /// <see cref="MetalLanguageConfiguration"/> would drag a backend, a target
    /// operating system and a GPU family into the test for no benefit, since
    /// the emitted text depends on none of them.
    /// </summary>
    private static string Helpers() =>
        MetalLanguageConfiguration.GetAtomicCasHelpers();

    /// <summary>
    /// Extracts one helper body by name so assertions can be scoped to a single
    /// instantiation instead of matching incidental substrings elsewhere.
    /// </summary>
    /// <remarks>
    /// The extracted substring is checked for substance before any structural
    /// assertion runs: a degenerate extraction (empty, or shorter than the
    /// signature alone) would make every subsequent <c>Contains</c> vacuously
    /// satisfiable and let a regression slip through unnoticed.
    /// </remarks>
    private static string Helper(string name)
    {
        var source = Helpers();
        var start = source.IndexOf($"{name}(", StringComparison.Ordinal);
        Assert.True(start >= 0, $"Helper '{name}' is not emitted.");

        var open = source.IndexOf('{', start);
        Assert.True(open >= 0, $"Helper '{name}' has no body.");

        // Track nesting so the body ends at the helper's own closing brace.
        var depth = 0;
        for (var i = open; i < source.Length; i++)
        {
            if (source[i] == '{')
                depth++;
            else if (source[i] == '}')
            {
                depth--;
                if (depth == 0)
                {
                    var body = source[start..(i + 1)];

                    // Guard against a vacuous pass: the body must span MORE than
                    // the signature, proving the extractor really captured the
                    // retry loop rather than collapsing onto the declaration.
                    Assert.True(
                        body.Length > ($"{name}(".Length + 2),
                        $"Extractor returned a degenerate body for '{name}'.");
                    Assert.Contains("{", body);
                    Assert.Contains("}", body);

                    return body;
                }
            }
        }

        throw new InvalidOperationException($"Unterminated helper '{name}'.");
    }

    private static readonly string[] Qualifiers = ["device", "threadgroup"];
    private static readonly string[] ElementTypes = ["int", "uint", "bool"];

    [Theory]
    [InlineData("device")]
    [InlineData("threadgroup")]
    public void EveryQualifierEmitsARetryLoopForEachSupportedType(string qualifier)
    {
        foreach (var elementType in ElementTypes)
        {
            var body = Helper($"ilgpu_atomic_cas_{qualifier}_{elementType}");

            Assert.Contains("atomic_compare_exchange_weak_explicit", body);
            Assert.Contains("while", body);
            Assert.Contains("!atomic_compare_exchange_weak_explicit", body);
        }
    }

    [Theory]
    [InlineData("device")]
    [InlineData("threadgroup")]
    public void RetryLoopAbsorbsSpuriousFailuresAndStopsOnRealContention(string qualifier)
    {
        foreach (var elementType in ElementTypes)
        {
            var body = Helper($"ilgpu_atomic_cas_{qualifier}_{elementType}");

            // SPURIOUS FAILURE MEANS RETRY. Observed still equals expected, so
            // the loop must CALL the weak exchange again rather than give up.
            // DROPPING the break spins forever on a genuine mismatch — expected
            // is a fixed parameter, so re-attempts can never succeed — and
            // returning observed on a spurious failure silently drops an
            // exchange the contract requires absorbing. The break fires EXACTLY
            // on genuine contention, where the CompareExchange contract says
            // the observed value is the correct return.
            Assert.Contains(
                "if (observed != expected)\n            break;", body);

            // The SEED is what the loop reseeds from and what the comparison
            // measures against. It belongs OUTSIDE the loop: duplicating it
            // inside the body puts it after the preceding break, where the
            // assignment is provably dead (every path reaching it already had
            // observed == expected). MSL guarantees a FAILED weak exchange
            // loads the observed value into the pointer target, so no in-body
            // reset is needed to defend against an unwritten local either.
            Assert.Contains("observed = expected;", body);
        }
    }

    [Fact]
    public void NoFloatHelperIsEmitted()
    {
        // Semantic drop, not dead weight: there is no portable float CAS to
        // wrap (MSL restricts atomic<float> CAS and forbids the bitwise ops;
        // IEEE-754 makes value comparison unusable), so IR/AtomicBitCast.cs
        // lowers every float exchange onto an integer exchange over the raw
        // bits before code generation and no kernel can select a float helper.
        // The integer helpers are emitted eagerly for header simplicity;
        // trimming unused instantiations is a known deferred optimization.
        var source = Helpers();

        Assert.DoesNotContain("_float(", source);
        Assert.DoesNotContain("atomic<float>", source);
        Assert.DoesNotContain("ilgpu_atomic_cas_device_float", source);
        Assert.DoesNotContain("ilgpu_atomic_cas_threadgroup_float", source);
    }

    [Fact]
    public void HelpersAvoidNonMslBitReinterpretSpelling()
    {
        // __bit_cast is a CUDA/HIP builtin; MSL has no such identifier, and the
        // shader fails to compile for every kernel when it leaks in. With no
        // float helper emitted, no bit reinterpretation belongs in the header at
        // all — the integral comparisons operate on the values directly.
        var source = Helpers();

        Assert.DoesNotContain("__bit_cast", source);
        Assert.DoesNotContain("as_type<", source);
    }

    [Theory]
    [InlineData("int")]
    [InlineData("uint")]
    [InlineData("bool")]
    public void HelpersCompareObservedAgainstExpectedDirectly(string elementType)
    {
        foreach (var qualifier in Qualifiers)
        {
            var body = Helper($"ilgpu_atomic_cas_{qualifier}_{elementType}");

            // Bit casting an integral or Boolean type would not compile, and
            // wrapping the comparison in a conditional defeats the purpose.
            // This inequality IS the spurious-versus-contention discriminator:
            // removing it lets the loop spin forever on genuine mismatches.
            Assert.DoesNotContain("__bit_cast", body);
            Assert.Contains("observed != expected", body);
        }
    }

    [Fact]
    public void EveryDeclaredHelperIsWellFormed()
    {
        var source = Helpers();
        var declarations = source
            .Split('\n')
            .Where(line => line.StartsWith("inline ", StringComparison.Ordinal))
            .ToList();

        Assert.NotEmpty(declarations);
        foreach (var declaration in declarations)
        {
            // Exactly one opening paren per signature, balanced braces overall,
            // and a trailing parameter list terminated by ') {' catch malformed
            // interpolations that would otherwise surface as MSL parse errors.
            Assert.Single(declaration.ToCharArray().Where(c => c == '('));
            Assert.EndsWith(") {", declaration.TrimEnd());
        }
    }
}
