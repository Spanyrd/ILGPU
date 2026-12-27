// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: InterlockedCasExecutionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.Backends;
using ILGPUC.Tests.Framework;
using System.Threading.Tasks;
using Xunit;
using Xunit.Abstractions;

namespace ILGPUC.Tests.ExecutionTests;

/// <summary>
/// Covers the <c>System.Threading.Interlocked.CompareExchange</c> spelling,
/// which is remapped onto <c>PlatformSupport.Interlocked.CompareExchange</c>
/// and therefore keeps the CLR argument order (location, newValue,
/// expectedValue) rather than ILGPU's <c>Atomic.CompareExchange</c> order.
/// </summary>
public abstract class InterlockedCasExecutionTests : ExecutionTestBase
{
    protected InterlockedCasExecutionTests(ITestOutputHelper output, BackendType backend)
        : base(output, backend) { }

    [SkippableFact]
    public async Task InterlockedCompareExchange_ProducesCorrectOutput()
    {
        // Held conservatively: the program's float half rides the shared
        // bit-cast lowering onto an Int32 exchange, which the OpenCL emitter
        // DOES implement (FloatCasEmissionTests pins the emitted source), so
        // the earlier "not implemented by the OpenCL emitter" wording was
        // false. The gate stays only because no OpenCL device is available
        // here to demonstrate the program passing end to end. Unblock once a
        // real OpenCL run confirms the float half.
        Skip.If(
            Backend == BackendType.OpenCL,
            "Unverified on OpenCL: the float half lowers onto an Int32 " +
            "exchange the emitter supports, but no OpenCL device was " +
            "available to confirm the program end to end.");
        await VerifyProgramOutputAsync(
            "TestPrograms/InterlockedCas/InterlockedCompareExchange.cs",
            ["Kernels.InterlockedCasKernel"],
            ["196", "168", "16", "10"]);
    }

    /// <summary>
    /// Races many lanes over one int slot through compare-exchange and checks that
    /// no exchange is lost. Each lane retries until its exchange lands.
    /// </summary>
    /// <remarks>
    /// A weak exchange can fail while the slot still holds the expected value. A helper
    /// that gives up on such a failure loses updates, and one that also retries when
    /// the value differs never ends.
    /// </remarks>
    [SkippableFact]
    public async Task ContendedCompareExchange_LosesNoExchanges()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/InterlockedCas/ContendedCompareExchange.cs",
            ["Kernels.ContendedAccumulateKernel"],
            ["40960"]);
    }

    /// <summary>
    /// Checks that a float compare-exchange compares bit patterns. The stored +0.0
    /// and the comparand -0.0 are equal by value, so a value-based comparison would
    /// treat the failure as spurious and retry forever.
    /// </summary>
    /// <remarks>
    /// The program also exchanges into a NaN slot and pins the argument order of
    /// a successful exchange; neither depends on a native float atomic, since
    /// both ride on the raw bits.
    /// <para>
    /// VERIFICATION DEBT — OPEN. The gate below is held conservatively, NOT
    /// because the emitters lack the machinery: both accept Int32/Int64 and
    /// UInt32/UInt64 CAS, and <c>FloatCasEmissionTests</c> pins the recasted
    /// integer exchange each of them emits for a float CAS. No OpenCL or ROCm
    /// device has run this program, so those arms have NO end-to-end proof; the
    /// confidence resting on them is source inspection plus emission-shape tests.
    /// Closing the debt takes a hardware run on a machine with both drivers
    /// loaded: delete both <c>Skip.If</c> blocks below and confirm the program
    /// prints every expected line on each of those two backends.
    /// </para>
    /// </remarks>
    [SkippableFact]
    public async Task SignedZeroCompareExchange_ReturnsStoredZero()
    {
        // TODO: requires OpenCL/ROCm hardware run — see the VERIFICATION DEBT
        // remark above. Remove this gate once the program is observed passing.
        SkipUnverifiedFloatExchangeGate();

        await VerifyProgramOutputAsync(
            "TestPrograms/InterlockedCas/SignedZeroCas.cs",
            ["Kernels.SignedZeroCasKernel",
             "Kernels.NanPayloadPreservationKernel",
             "Kernels.DenormalPreservationKernel",
             "Kernels.ReportSlotBitsKernel"],
            ["1", "1", "1", "1", "1", "1", "1", "1", "1"]);
    }

    /// <summary>
    /// Pins the argument order of a float compare-exchange: a successful exchange
    /// must WRITE the new value, and a failed one must leave the slot untouched.
    /// </summary>
    /// <remarks>
    /// Split out of <see cref="SignedZeroCompareExchange_ReturnsStoredZero"/> so
    /// each program states one contract. Carries the same conservative gate for
    /// the same reason: no OpenCL or ROCm device has run it.
    /// </remarks>
    [SkippableFact]
    public async Task CasArgumentOrderSentinel_YieldsStoredValue()
    {
        // TODO: requires OpenCL/ROCm hardware run — same debt as
        // SignedZeroCompareExchange_ReturnsStoredZero above.
        SkipUnverifiedFloatExchangeGate();

        await VerifyProgramOutputAsync(
            "TestPrograms/InterlockedCas/CasArgumentOrderSentinel.cs",
            ["Kernels.OperandOrderSentinelKernel",
             "Kernels.OperandOrderFailureSentinelKernel"],
            ["1", "1075838976", "1075838976"]);
    }

    /// <summary>
    /// Pins the argument order of the ILGPU-spelled compare-exchange, the OTHER
    /// producer of an <c>AtomicCAS</c> node.
    /// </summary>
    /// <remarks>
    /// NOT REDUNDANT WITH THE SENTINEL ABOVE. The two spellings arrive through
    /// different handlers declaring their operands in OPPOSITE orders —
    /// <c>Atomic.CompareExchange(ref target, compare, value)</c> versus
    /// <c>Interlocked.CompareExchange(ref location, value, comparand)</c> — and
    /// each handler reconciles that difference on its own. A transposition in
    /// one handler is entirely invisible to the other's program, so both need a
    /// witness. Identical expected output, identical discrimination-on-storage
    /// technique.
    /// </remarks>
    [SkippableFact]
    public async Task AtomicCasArgumentOrderSentinel_YieldsStoredValue()
    {
        // Same hardware caveat as the Interlocked-spelled sentinel: the float
        // exchange lowers onto an Int32 exchange every backend supports, but no
        // OpenCL/ROCm device was available to confirm it end to end.
        SkipUnverifiedFloatExchangeGate();

        await VerifyProgramOutputAsync(
            "TestPrograms/InterlockedCas/AtomicCasArgumentOrderSentinel.cs",
            ["Kernels.AtomicOperandOrderSentinelKernel",
             "Kernels.AtomicOperandOrderFailureSentinelKernel"],
            ["1", "1075838976", "1075838976"]);
    }

    /// <summary>
    /// Named execution-level witness for the Interlocked.CompareExchange
    /// intrinsic handler: a successful exchange must WRITE the new value and a
    /// failed one must leave the slot untouched, asserted per line rather than
    /// through aggregates.
    /// </summary>
    /// <remarks>
    /// The handler is reached through the generator table keyed on
    /// <c>PlatformSupport.Interlocked.CompareExchange</c>, which the
    /// <c>System.Threading.Interlocked</c> remap targets. Coverage existed
    /// only incidentally before this test: mutating the handler's pull order
    /// flips <see cref="InterlockedCompareExchange_ProducesCorrectOutput"/>
    /// red, but that program asserts
    /// aggregate sums. This sentinel discriminates on memory in both
    /// directions, so a transposition cannot cancel across lanes.
    /// </remarks>
    [SkippableFact]
    public async Task InterlockedCasHandlerSentinel_PerDirectionContractHolds()
    {
        await VerifyProgramOutputAsync(
            "TestPrograms/InterlockedCas/InterlockedCasHandlerSentinel.cs",
            ["Kernels.InterlockedCasHandlerSentinelKernel"],
            ["49", "42"]);
    }

    /// <summary>
    /// Alternates exchanges between two buffers across several SIMD batches.
    /// </summary>
    /// <remarks>
    /// Carries the same conservative OpenCL/ROCm gate as the neighbours above:
    /// the program's float exchanges ride the shared bit-cast lowering onto an
    /// Int32 exchange, and no device for either backend has demonstrated it.
    /// </remarks>
    [SkippableFact]
    public async Task InterleavedBufferCas_AddressesEachBuffer()
    {
        // TODO: requires OpenCL/ROCm hardware run — same debt as
        // SignedZeroCompareExchange_ReturnsStoredZero above.
        SkipUnverifiedFloatExchangeGate();

        await VerifyProgramOutputAsync(
            "TestPrograms/InterlockedCas/InterleavedBufferCas.cs",
            [
                "Kernels.InterleavedKernel",
                "Kernels.ExchangeThenCasKernel"
            ],
            [
                "40",
                "40",
                "40",
                "40",
                "40",
                "40"
            ]);
    }

    /// <summary>
    /// Constants must reach the generated source with full precision.
    /// </summary>
    /// <remarks>
    /// Precision preservation is the whole point of this program, which makes an
    /// unverifiable backend doubly worth gating: a mangled constant would surface
    /// as a wrong value rather than a skip.
    /// </remarks>
    [SkippableFact]
    public async Task FloatConstantCas_KeepsExactConstants()
    {
        // TODO: requires OpenCL/ROCm hardware run — same debt as
        // SignedZeroCompareExchange_ReturnsStoredZero above.
        SkipUnverifiedFloatExchangeGate();

        await VerifyProgramOutputAsync(
            "TestPrograms/InterlockedCas/FloatConstantCas.cs",
            [
                "Kernels.ConstantKernel"
            ],
            [
                "5 6 7 8"
            ]);
    }

    /// <summary>
    /// Gates the float-CAS programs on the two backends whose emitters support
    /// the Int32-exchange lowering but whose devices were never available here
    /// to confirm the programs end to end. Lift the gate once a real OpenCL or
    /// ROCm run demonstrates the programs passing.
    /// </summary>
    private void SkipUnverifiedFloatExchangeGate()
    {
        Skip.If(
            Backend == BackendType.OpenCL || Backend == BackendType.ROCm,
            "Unverified on OpenCL/ROCm: the float exchange lowers onto an " +
            "Int32 exchange both emitters support, but no device was " +
            "available to confirm the program end to end.");
    }
}

// Hand-written per-backend subclasses mirroring the Backends.Generated.cs
// pattern ({Backend}_ prefix), deliberately kept out of the T4 generator list
// so this file stays purely additive.

public sealed class CPU_InterlockedCasExecutionTests : InterlockedCasExecutionTests
{
    public CPU_InterlockedCasExecutionTests(ITestOutputHelper output)
        : base(output, BackendType.CPU) { }
}

public sealed class Metal_InterlockedCasExecutionTests : InterlockedCasExecutionTests
{
    public Metal_InterlockedCasExecutionTests(ITestOutputHelper output)
        : base(output, BackendType.Metal) { }
}

public sealed class Cuda_InterlockedCasExecutionTests : InterlockedCasExecutionTests
{
    public Cuda_InterlockedCasExecutionTests(ITestOutputHelper output)
        : base(output, BackendType.Cuda) { }
}

public sealed class ROCm_InterlockedCasExecutionTests : InterlockedCasExecutionTests
{
    public ROCm_InterlockedCasExecutionTests(ITestOutputHelper output)
        : base(output, BackendType.ROCm) { }
}

public sealed class OpenCL_InterlockedCasExecutionTests : InterlockedCasExecutionTests
{
    public OpenCL_InterlockedCasExecutionTests(ITestOutputHelper output)
        : base(output, BackendType.OpenCL) { }
}
