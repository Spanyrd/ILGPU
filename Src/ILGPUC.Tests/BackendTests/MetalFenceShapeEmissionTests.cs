// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: MetalFenceShapeEmissionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using ILGPUC.Backends.Metal;
using ILGPUC.IR.BasicBlockValues;
using Xunit;

namespace ILGPUC.Tests.BackendTests;

/// <summary>
/// Locks the SHAPE of the Metal memory-fence statement against the signature
/// MSL actually declares.
/// </summary>
/// <remarks>
/// <para>WHY THESE ASSERTIONS EARN THEIR PLACE.</para>
/// <c>atomic_thread_fence</c> is declared in MSL as
/// <c>void atomic_thread_fence(mem_flags flags, memory_order order,
/// thread_scope scope = thread_scope_device)</c> — FLAGS FIRST, THEN ORDER,
/// THEN SCOPE. Dropping the leading <c>mem_flags</c> argument, which reads
/// plausibly because <c>threadgroup_barrier</c> takes flags and a fence might
/// seem to take only a scope, does NOT compile: the compiler reports
/// "no known conversion from 'metal::memory_order' to 'metal::mem_flags' for
/// 1st argument". Confirmed against the shipped toolchain (metalfe-32023.864)
/// by compiling both spellings; the three-argument form succeeds and the
/// two-argument form fails.
/// <para>
/// So the seemingly tidy "just drop the flags" edit is a REGRESSION, and this
/// test exists to make that outcome impossible to land silently. The
/// assertions pin the argument ORDER, not merely the presence of a substring.
/// </para>
/// <para>REGISTERED-KERNEL FREE.</para>
/// The emitter is instantiated directly and queried for text, so no kernel is
/// added to <c>KernelRegistry</c> and no IR snapshot needs regenerating.
/// </remarks>
public sealed class MetalFenceShapeEmissionTests
{
    private static string Fence(MemoryBarrierKind kind) =>
        new MetalIntrinsicEmitter().EmitMemoryFenceStatement(kind);

    /// <summary>
    /// Isolates the fenced call from the surrounding <c>#if</c>/<c>#else</c>
    /// scaffold so an assertion cannot be satisfied by the legacy barrier arm.
    /// </summary>
    private static string FencedCall(string emitted)
    {
        var start = emitted.IndexOf("atomic_thread_fence(", StringComparison.Ordinal);
        Assert.True(start >= 0, "emitted fence omits atomic_thread_fence");

        var end = emitted.IndexOf(");", start, StringComparison.Ordinal);
        Assert.True(end > start, "atomic_thread_fence call is unterminated");

        return emitted.Substring(start, end - start + 1);
    }

    /// <summary>
    /// The device-level fence passes the memory-window flags FIRST, matching
    /// MSL's declared parameter order.
    /// </summary>
    [Fact]
    public void DeviceLevelFence_PassesMemFlagsAsFirstArgument()
    {
        var call = FencedCall(Fence(MemoryBarrierKind.DeviceLevel));

        // Exact spelling: flags, then order, then scope.
        Assert.Equal(
            "atomic_thread_fence(mem_flags::mem_device, " +
            "memory_order_seq_cst, thread_scope_device)",
            call);
    }

    /// <summary>
    /// The group-level fence narrows BOTH the window and the scope.
    /// </summary>
    [Fact]
    public void GroupLevelFence_NarrowsWindowAndScopeTogether()
    {
        var call = FencedCall(Fence(MemoryBarrierKind.GroupLevel));

        Assert.Equal(
            "atomic_thread_fence(mem_flags::mem_threadgroup, " +
            "memory_order_seq_cst, thread_scope_threadgroup)",
            call);
    }

    /// <summary>
    /// Neither arm drops the flags argument, which MSL requires.
    /// </summary>
    /// <remarks>
    /// Guards the specific regression this file documents: a fence spelled
    /// WITHOUT a leading <c>mem_flags</c> argument fails to compile, so the
    /// absence of that argument is treated as a defect rather than a cleanup.
    /// </remarks>
    [Theory]
    [InlineData(MemoryBarrierKind.DeviceLevel)]
    [InlineData(MemoryBarrierKind.SystemLevel)]
    internal void NoArm_OmitsRequiredMemFlagsArgument(MemoryBarrierKind kind)
    {
        var call = FencedCall(Fence(kind));

        Assert.StartsWith("atomic_thread_fence(mem_flags::", call);
    }

    /// <summary>
    /// The legacy <c>#else</c> arm keeps the collective barrier WITH its flags,
    /// since <c>threadgroup_barrier</c> takes a <c>mem_flags</c> argument.
    /// </summary>
    [Fact]
    public void LegacyFallback_ArmsCollectiveBarrierWithFlags()
    {
        var emitted = Fence(MemoryBarrierKind.DeviceLevel);

        Assert.Contains("#if __METAL_VERSION__ >= 320", emitted);
        Assert.Contains("threadgroup_barrier(mem_flags::mem_device);", emitted);
        Assert.Contains("#else", emitted);
        Assert.Contains("#endif", emitted);
    }

    /// <summary>
    /// The scope-blind legacy fence still spells the barrier with flags.
    /// </summary>
    [Fact]
    public void ScopeBlindLegacyFence_KeepsBarrierSpelling()
    {
        var emitted = new MetalIntrinsicEmitter().EmitMemoryFence();

        Assert.Equal(
            "threadgroup_barrier(mem_flags::mem_device)", emitted.TrimEnd(';'));
    }
}
