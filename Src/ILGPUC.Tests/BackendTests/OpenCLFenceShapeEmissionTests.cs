// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: OpenCLFenceShapeEmissionTests.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.Backends.OpenCL;
using ILGPUC.IR.BasicBlockValues;
using Xunit;

namespace ILGPUC.Tests.BackendTests;

/// <summary>
/// Pins the OpenCL <c>mem_fence</c> spelling per memory-barrier KIND.
/// </summary>
/// <remarks>
/// <para>WHAT IS ACTUALLY UNDER TEST.</para>
/// <c>EmitMemoryFenceStatement</c> is NEW on this branch — <c>master</c> has no
/// such method, only the scope-blind <c>EmitMemoryFence()</c>. There is
/// therefore no older spelling to regress FROM, and the interesting property is
/// not backward compatibility but INTERNAL CONSISTENCY: the group level keeps
/// the dual window while the device level narrows to global memory, and the
/// SystemLevel arm degrades to the same union because OpenCL offers nothing
/// stronger. Those distinctions are easy to flatten by accident, so each arm is
/// asserted individually.
/// <para>REGISTERED-KERNEL FREE.</para>
/// The emitter is constructed directly and queried for text; no kernel joins
/// <c>KernelRegistry</c>, so no IR snapshot needs regenerating.
/// </remarks>
public sealed class OpenCLFenceShapeEmissionTests
{
    private static string Fence(MemoryBarrierKind kind) =>
        new CLIntrinsicEmitter(CLVendor.Amd).EmitMemoryFenceStatement(kind);

    /// <summary>
    /// The group level fences BOTH memory windows, preserving the blanket
    /// ordering that kernels historically relied on.
    /// </summary>
    [Fact]
    public void GroupLevelFences_LocalAndGlobalWindows()
    {
        Assert.Equal(
            "mem_fence(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);",
            Fence(MemoryBarrierKind.GroupLevel));
    }

    /// <summary>
    /// The device level restricts to the GLOBAL window only.
    /// </summary>
    /// <remarks>
    /// Deliberately narrower than the group level: a device-scope fence concerns
    /// global traffic, and widening it back to the dual window would erase the
    /// distinction the barrier kind exists to express.
    /// </remarks>
    [Fact]
    public void DeviceLevelFences_GlobalWindowOnly()
    {
        Assert.Equal(
            "mem_fence(CLK_GLOBAL_MEM_FENCE);",
            Fence(MemoryBarrierKind.DeviceLevel));
    }

    /// <summary>
    /// The system level degrades to the dual window, since OpenCL exposes no
    /// stronger fence than the union of its two windows.
    /// </summary>
    [Fact]
    public void SystemLevelDegradesToDualWindowUnion()
    {
        Assert.Equal(
            "mem_fence(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);",
            Fence(MemoryBarrierKind.SystemLevel));
    }

    /// <summary>
    /// Every arm terminates its statement with a semicolon.
    /// </summary>
    /// <remarks>
    /// Cheap but load-bearing: these strings are concatenated into a statement
    /// position, so a missing terminator would fuse the fence with whatever
    /// follows it.
    /// </remarks>
    [Theory]
    [InlineData(MemoryBarrierKind.GroupLevel)]
    [InlineData(MemoryBarrierKind.DeviceLevel)]
    [InlineData(MemoryBarrierKind.SystemLevel)]
    internal void EveryArm_TerminatesTheStatement(MemoryBarrierKind kind)
    {
        Assert.EndsWith(";", Fence(kind));
    }

    /// <summary>
    /// The scope-blind legacy fence keeps the dual window.
    /// </summary>
    [Fact]
    public void ScopeBlindLegacyFence_KeepsDualWindow()
    {
        Assert.Equal(
            "mem_fence(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)",
            new CLIntrinsicEmitter(CLVendor.Amd).EmitMemoryFence());
    }
}
