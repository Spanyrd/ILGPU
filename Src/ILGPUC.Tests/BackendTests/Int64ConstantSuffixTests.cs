// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: Int64ConstantSuffixTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.Backends;
using ILGPUC.Backends.CPU;
using ILGPUC.Backends.Cuda;
using ILGPUC.Backends.Metal;
using ILGPUC.Backends.OpenCL;
using ILGPUC.Backends.ROCm;
using System.Collections.Generic;
using Xunit;

namespace ILGPUC.Tests.BackendTests;

/// <summary>
/// Pins the integer-literal suffixes the C-family configurations emit for Int64
/// constants.
/// </summary>
/// <remarks>
/// The BASE non-negative branch must carry <c>LL</c>, not <c>L</c>: CUDA and HIP
/// compile as C++, where a small <c>L</c> literal has type <c>long</c>, which is
/// 32 bits on LLP64 hosts (Windows), so arithmetic on two such constants can wrap
/// at 32 bits. <c>LL</c> is 64-bit for every value.
/// <para>The suffix is PER-CONFIGURATION:</para>
/// OpenCL overrides it to a single <c>L</c>, because OpenCL C's <c>long</c> is 64
/// bits on every host. Both spellings are therefore pinned separately.
/// </remarks>
public sealed class Int64ConstantSuffixTests
{
    /// <summary>
    /// A value wider than <c>INT_MAX</c> is emitted with an <c>LL</c> suffix.
    /// </summary>
    [Theory]
    [InlineData(0L)]
    [InlineData(int.MaxValue + 1L)]
    [InlineData(long.MaxValue)]
    public void PositiveInt64CarriesDoubleLSuffix(long value)
    {
        var formatted = new CudaLanguageConfiguration().FormatInt64Constant(value);

        Assert.EndsWith("LL", formatted);
        Assert.DoesNotContain('U', formatted);
        Assert.StartsWith(value.ToString(), formatted);
    }

    /// <summary>
    /// Values below <c>INT_MAX</c> use the SAME suffix, so no threshold splits
    /// the two spellings apart.
    /// </summary>
    [Fact]
    public void EvenSmallPositiveInt64UsesOneSpelling()
    {
        const long value = 7L;

        Assert.Equal($"{value}LL",
                     new CudaLanguageConfiguration().FormatInt64Constant(value));
    }

    /// <summary>
    /// OpenCL overrides the suffix to a SINGLE <c>L</c>, matching OpenCL C's
    /// 64-bit <c>long</c>. Pinning the override distinguishes it from the base
    /// spelling rather than letting both configs drift together.
    /// </summary>
    [Theory]
    [InlineData(0L)]
    [InlineData(int.MaxValue + 1L)]
    [InlineData(long.MaxValue)]
    public void OpenClPositiveInt64CarriesSingleLSuffix(long value)
    {
        var formatted =
            new CLLanguageConfiguration().FormatInt64Constant(value);

        Assert.Equal($"{value}L", formatted);
        Assert.DoesNotContain("LL", formatted);
    }

    /// <summary>
    /// The two configurations DISAGREE on purpose, so a change to one must not
    /// silently drag the other along. Guards against collapsing the override
    /// back into inheritance.
    /// </summary>
    [Fact]
    public void ConfigurationsDisagreeOnDecimalSuffix()
    {
        const long value = int.MaxValue + 1L;

        Assert.NotEqual(
            new CudaLanguageConfiguration().FormatInt64Constant(value),
            new CLLanguageConfiguration().FormatInt64Constant(value));
    }

    /// <summary>
    /// Every configuration formats a NEGATIVE Int64, including the one value the
    /// decimal trick cannot express.
    /// </summary>
    /// <remarks>
    /// The negative branch is where the configurations genuinely diverge, and
    /// <see cref="long.MinValue"/> is the sharp edge: negating it overflows, so
    /// a configuration that computes "-value" blindly produces garbage. Metal
    /// special-cases it as <c>(-9223372036854775807L - 1L)</c>; the others reach
    /// the same magnitude through an unsigned bit pattern. Enumerating every
    /// configuration means deleting any one of those arms fails a test instead
    /// of slipping through.
    /// </remarks>
    [Theory]
    [MemberData(nameof(NegativeFormatters))]
    internal void EveryConfigurationFormatsNegativesIncludingMinValue(
        LanguageConfiguration config, long value, string expected)
    {
        var formatted = config.FormatInt64Constant(value);

        Assert.Equal(expected, formatted);
    }

    /// <summary>
    /// Rows of (configuration, value, expected literal) covering every
    /// <see cref="LanguageConfiguration"/> implementation.
    /// </summary>
    /// <remarks>
    /// Derived by construction rather than reflection: instantiating each
    /// configuration is trivial, while discovering subclasses would need a scan
    /// that silently misses a backend nobody remembered to register.
    /// </remarks>
    public static IEnumerable<object[]> NegativeFormatters()
    {
        // Base / CUDA family: hex bit pattern behind a signed cast.
        yield return [
            new CudaLanguageConfiguration(),
            -1L,
            "(long long)0xFFFFFFFFFFFFFFFFULL"];
        yield return [
            new CudaLanguageConfiguration(),
            long.MinValue,
            "(long long)0x8000000000000000ULL"];
        yield return [
            new ROCmLanguageConfiguration(),
            -1L,
            "(long long)0xFFFFFFFFFFFFFFFFULL"];
        yield return [
            new ROCmLanguageConfiguration(),
            long.MinValue,
            "(long long)0x8000000000000000ULL"];

        // OpenCL: same hex shape behind its own primitive name.
        yield return [
            new CLLanguageConfiguration(),
            -1L,
            "(long)0xFFFFFFFFFFFFFFFFULL"];
        yield return [
            new CLLanguageConfiguration(),
            long.MinValue,
            "(long)0x8000000000000000ULL"];

        // Metal: decimal negation, and the MinValue special case.
        yield return [new MetalLanguageConfiguration(), -1L, "(-1L)"];
        yield return [
            new MetalLanguageConfiguration(),
            long.MinValue,
            "(-9223372036854775807L - 1L)"];

        // CPU: unchecked hex cast.
        yield return [
            new CPULanguageConfiguration(vectorWidth: 1),
            -1L,
            "unchecked((long)0xFFFFFFFFFFFFFFFFUL)"];
        yield return [
            new CPULanguageConfiguration(vectorWidth: 1),
            long.MinValue,
            "unchecked((long)0x8000000000000000UL)"];
    }

    /// <summary>
    /// Negative values keep the hex-plus-cast form, whose <c>ULL</c> suffix is
    /// unrelated to the decimal branch and must remain untouched.
    /// </summary>
    [Fact]
    public void CudaNegativeInt64StillEmitsHexWithUnsignedSuffix()
    {
        var formatted = new CudaLanguageConfiguration().FormatInt64Constant(-1L);

        Assert.Contains("0xFFFFFFFFFFFFFFFF", formatted);
        Assert.EndsWith("ULL", formatted);
    }
}
