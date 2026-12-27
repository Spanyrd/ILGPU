// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: LowerCustomAtomic.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using ILGPUC.IR.BasicBlockValues;
using ILGPUC.IR.MethodValues;
using ILGPUC.IR.ModuleValues;
using ILGPUC.IR.PureValues;
using System;
using System.Collections.Generic;

namespace ILGPUC.IR.Transformations;

/// <summary>
/// Lowers <see cref="CustomAtomic"/> nodes into an explicit CAS loop, using
/// a local alloca to carry <c>current</c> across the loop back-edge. A
/// subsequent <see cref="SSAConstruction"/> + <see cref="SSACleanup"/> pair
/// promotes the alloca to a proper phi — this avoids having to construct
/// the loop phi with a forward reference to the CAS result that does not
/// yet exist when the loop body begins.
///
/// <para>CFG shape per site:</para>
/// <code>
///   preHeader:               // original block, truncated at the site
///     currentVar = alloca(T)
///     initial    = load(target)
///     store currentVar &lt;- initial
///     br loop
///
///   loop:
///     current  = load(currentVar)
///     newValue = call operation(current, value)
///     casRes   = AtomicCAS(target, newValue, compare = current)
///     store currentVar &lt;- casRes
///     same     = casRes == current
///     br.cond same, exit, loop
///
///   exit:                    // receives the rest of the original block
///     result   = load(currentVar)
///     ...downstream users of the CustomAtomic site receive result...
/// </code>
/// </summary>
/// <remarks>
/// Only sites whose result is discarded are supported. A site whose result has
/// uses is rejected with <see cref="NotSupportedException"/> for every element
/// type, before any site of the method is rewritten.
/// </remarks>
/// <param name="args">The transformation args.</param>
sealed class LowerCustomAtomic(TransformationArgs args) : Transformation(args)
{
    /// <summary>
    /// Labels the float-to-internally-supported-type bit-cast in diagnostics.
    /// </summary>
    /// <remarks>
    /// Names the pass rather than a single intrinsic: what is lowered here is a
    /// custom atomic decomposed into a compare-exchange loop.
    /// </remarks>
    private const string OperationLabel = "LowerCustomAtomic";

    /// <inheritdoc/>
    protected override void OnTransform(MethodTransform transform)
    {
        base.OnTransform(transform);

        var sites = new List<CustomAtomic>();
        foreach (var block in transform.OldMethod.Blocks)
            foreach (var value in block.Values)
                if (value is CustomAtomic ca) sites.Add(ca);

        if (sites.Count == 0) return;

        // Reject before rewriting anything, so no method is left half split.
        // INTENTIONALLY FIXED CHECK ORDER, INDEPENDENT OF SITE VISIT ORDER:
        //   1. Result-is-used (cheapest, clearest API misuse).
        //   2. Duplicate site in the same basic block (structural conflict).
        //   3. Block feeding a merged value (CFG-shape limitation).
        // Checking in this priority sequence ensures a doubly-defective site
        // always reports the most fundamental violation first, making the
        // diagnostic stable and predictable regardless of traversal order.
        foreach (var site in sites)
            EnsureResultIsUnused(site);

        var splitBlocks = new HashSet<BasicBlock>();
        foreach (var site in sites)
            EnsureSplitIsSupported(site, splitBlocks);

        foreach (var site in sites)
            LowerOne(transform, site);
    }

    /// <summary>
    /// Rejects the sites whose result is consumed.
    /// </summary>
    /// <param name="site">The site to check.</param>
    private static void EnsureResultIsUnused(CustomAtomic site)
    {
        if (!site.HasUses) return;

        throw new NotSupportedException(
            $"{OperationLabel}: the result of Atomic.MakeAtomic is used, which is " +
            "not supported yet. Call it as a statement and discard the result.");
    }

    /// <summary>
    /// Rejects the sites whose block cannot be split.
    /// </summary>
    /// <remarks>
    /// Splitting moves the block's outgoing edges to a new exit block. This pass
    /// neither retargets successor phis to that block nor resumes a second site
    /// there: the former leaves invalid IR and the latter silently drops an
    /// exchange. Called only AFTER every site has passed
    /// <see cref="EnsureResultIsUnused"/>, so the duplicate-block and
    /// merged-value diagnostics fire in a fixed order irrespective of the order
    /// in which individual sites happen to be visited.
    /// </remarks>
    /// <param name="site">The site to check.</param>
    /// <param name="splitBlocks">The blocks already claimed by other sites.</param>
    private static void EnsureSplitIsSupported(
        CustomAtomic site,
        HashSet<BasicBlock> splitBlocks)
    {
        var block = site.BasicBlock;
        if (!splitBlocks.Add(block))
        {
            throw new NotSupportedException(
                $"{OperationLabel}: more than one Atomic.MakeAtomic call in the same " +
                "basic block is not supported. Use a single call per block.");
        }

        foreach (var successor in block.Successors)
        {
            foreach (var phi in successor.PhiValues)
            {
                foreach (var source in phi.Sources)
                {
                    if (source != block) continue;

                    throw new NotSupportedException(
                        $"{OperationLabel}: Atomic.MakeAtomic is not supported in a " +
                        "block that feeds a merged value, such as a loop body or a " +
                        "branch that assigns a variable read afterwards.");
                }
            }
        }
    }

    /// <summary>
    /// Lowers a single <see cref="CustomAtomic"/> site into a CAS loop.
    /// </summary>
    private static void LowerOne(MethodTransform transform, CustomAtomic site)
    {
        var location = site.Location;
        var oldBlock = site.BasicBlock;
        var preHeader = transform.GetBasicBlockTransform(oldBlock);

        // Create NEW blocks for the loop body and exit continuation.
        // Pass `null` as the third (oldBlock) argument — these blocks are
        // genuinely new, not generational replacements of oldBlock.
        // (oldBlock remains represented by `preHeader`, via GetBasicBlockTransform.)
        var loopBuilder = transform.CreateBasicBlock(
            location, "customAtomicLoop")
            .AsNotNullCast<BasicBlockTransform>();
        var exitBuilder = transform.CreateBasicBlock(
            location, "customAtomicExit")
            .AsNotNullCast<BasicBlockTransform>();

        // Split the current block at the site: truncate the forward chain
        // at the site and move everything past the site into the exit block.
        // Note: termination is NOT copied yet — we first append the exit
        // block's own values (load final, bit-cast back) so they end up
        // before the terminator.
        preHeader.UpdateLastByTerminatingAfter(site);
        transform.AppendTo(exitBuilder, toAppend: site.Next);

        var (castPtr, castValue, isBitcast) = BitCastForAtomic(
            preHeader, location, OperationLabel, site.Target, site.Value);

        var intElemType = ((PointerType)castPtr.Type).ElementType;

        // preHeader: allocate slot, load initial, store, branch.
        var currentVar = preHeader.CreateAlloca(location, intElemType)
            .AsNotNull();
        var initial = (Value)preHeader.CreateLoad(location, castPtr)
            .AsNotNull();
        preHeader.CreateStore(location, currentVar, initial);
        preHeader.CreateUnconditionalTermination(loopBuilder.BasicBlock);

        // loop body
        var current = (Value)loopBuilder.CreateLoad(location, currentVar)
            .AsNotNull();
        var currentTyped = isBitcast
            ? loopBuilder.CreateIntAsFloatCast(location, current).AsNotNull()
            : current;

        // Call the user's binary operation via the MethodCall.Builder API.
        var operationMethod = site.Operation.AsNotNullCast<Method>();
        var callBuilder = loopBuilder.CreateCall(location, operationMethod);
        callBuilder.Add(currentTyped);
        callBuilder.Add(castValue is var cv && isBitcast
            ? loopBuilder.CreateIntAsFloatCast(location, cv).AsNotNull()
            : site.Value);
        Value newValueTyped = callBuilder.Seal();

        var newValueInt = isBitcast
            ? loopBuilder.CreateFloatAsIntCast(location, newValueTyped).AsNotNull()
            : newValueTyped;

        // FORCE NONE WHEN BITCAST, MATCHING AtomicBitCast. Forwarding site.Flags
        // stamps Unsigned onto the integer CAS purely because ANOTHER parameter
        // of the enclosing method is a uint — InvocationContext scans every
        // parameter, not the one being exchanged. The underlying exchange
        // compares raw bits, where signedness is meaningless, so an unwanted
        // Unsigned flag projects the float onto an unsigned integer type and
        // widens the wrong width. Integer exchanges keep their flags untouched.
        var casResult = loopBuilder.CreateAtomicCAS(
            location, castPtr, newValueInt, current,
            isBitcast ? AtomicFlags.None : site.Flags)
            .AsNotNull();

        loopBuilder.CreateStore(location, currentVar, casResult);

        // Continue the loop while CAS failed (current != casResult).
        // The CPU vectorized backend translates conditional terminations
        // with the TRUE target as the loop-continuation and FALSE target as
        // the loop-exit, so we express the condition as "not-equal →
        // continue, equal → exit".
        var notSame = loopBuilder.CreateCompare(
            location,
            casResult,
            current,
            CompareKind.NotEqual,
            CompareFlags.None)
            .AsNotNull();

        loopBuilder.CreateConditionalTermination(
            notSame, loopBuilder.BasicBlock, exitBuilder.BasicBlock);

        // exit block: insert the "load final result" and bit-cast-back
        // values at the START of the exit block (before any values we
        // moved here from the original block's tail, and before the
        // terminator we're about to copy).
        // Since AppendTo put the tail values after preHeader's current Last
        // (which is site, now replaced), and exit's Last currently points
        // to the LAST of those moved values (or is null if there were none),
        // we need to inject our final-result values at the HEAD of exit.
        //
        // Simpler: add the final-result load BEFORE the tail values by
        // temporarily clearing exit, building our values, then re-appending
        // the tail. But that's brittle. Instead: the common case has no
        // tail (site was last non-terminator in block), so just append here.
        var finalInt = (Value)exitBuilder.CreateLoad(location, currentVar)
            .AsNotNull();
        var finalTyped = isBitcast
            ? exitBuilder.CreateIntAsFloatCast(location, finalInt).AsNotNull()
            : finalInt;

        // Now copy the termination from the original block to the exit block.
        exitBuilder.CopyTerminationFrom(oldBlock);

        transform.Replace(site, finalTyped);
    }

    /// <summary>
    /// Emits bit-casts for float/double atomics. AtomicCAS on most backends
    /// is integer-only; reinterpret the pointer and the operand as the
    /// corresponding integer width.
    /// </summary>
    /// <remarks>
    /// Width derivation delegates to <see cref="AtomicBitCast"/>, the single
    /// authority shared with the frontend CAS handlers, so the two cannot drift
    /// apart. Like the frontend path, a bit-cast exchange carries no
    /// <see cref="AtomicValue.Flags"/>. Unlike it, this pass performs the operand
    /// casts inside the loop body, so it reuses the counterpart lookup rather than
    /// <c>TryLowerFloatCas</c>, which seals a whole CAS node.
    /// <para>
    /// THERE IS EXACTLY ONE DERIVATION OF THE WIDTH RULE HERE, INSIDE THE LOOKUP.
    /// Deriving the width locally FROM Float32/Float64 AND THEN consulting the
    /// lookup would state the rule twice: the local narrowing admits only widths
    /// the lookup always accepts, so the lookup's <c>false</c> branch becomes
    /// unreachable and the two copies invite disagreement. Delegating outright
    /// lets the lookup decide, which is what makes the delegation claimed above
    /// literally true rather than aspirational.
    /// </para>
    /// <para>
    /// NON-FLOAT LOCATIONS PASS THROUGH UNTOUCHED. The lookup answers
    /// <see langword="false"/> for integers, structures, arrays, views and
    /// handles alike, so this pass leaves their operands untouched.
    /// </para>
    /// <para>
    /// A FLOAT WITH NO INTEGER COUNTERPART (HALF) THROWS. That is the deliberate
    /// polarity of <see cref="AtomicBitCast"/>: a float is lowered or diagnosed,
    /// never handed to the integer path. <c>Half</c> satisfies the constraints on
    /// <c>Atomic.MakeAtomic&lt;T&gt;</c>, so such a kernel meets the diagnostic
    /// rather than a corrupted exchange.
    /// </para>
    /// </remarks>
    private static (Value CastPtr, Value CastValue, bool Bitcast)
        BitCastForAtomic(
        BasicBlockTransform preHeader,
        Location location,
        string operation,
        Value targetPtr,
        Value value)
    {
        // Sole width derivation: the lookup decides whether this location is an
        // emulatable float. Anything else — integer, structure, array, view,
        // handle — answers false and leaves the operand untouched.
        if (!AtomicBitCast.TryGetIntegerCounterpart(
                preHeader, location, operation, targetPtr,
                out var intElem, out _))
        {
            return (targetPtr, value, false);
        }

        // CreatePointerCast takes the target ELEMENT type (it wraps it in a
        // PointerType internally, preserving the source address space).
        var castPtr = preHeader.CreatePointerCast(
            location, targetPtr, intElem).AsNotNull();
        var castValue = preHeader.CreateFloatAsIntCast(
            location, value).AsNotNull();
        return (castPtr, castValue, true);
    }
}
