// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: AtomicBitCast.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using ILGPUC.IR.BasicBlockValues;
using ILGPUC.IR.BasicBlockValues.Construction;
using ILGPUC.IR.ModuleValues;
using ILGPUC.IR.PureValues.Construction;
using ILGPUC.Util;

namespace ILGPUC.IR;

/// <summary>
/// Lowers a float-typed compare-exchange onto the integer compare-exchange
/// every backend implements natively, by reinterpreting the location and both
/// operands as the correspondingly-widthed signed integer.
/// </summary>
/// <remarks>
/// There is no portable float compare-exchange: MSL restricts
/// <c>atomic&lt;float&gt;</c> to add/exchange/compare-exchange and forbids the
/// bitwise operations outright, OpenCL and CUDA offer no float CAS at all, and
/// IEEE-754 makes a value-based comparison unusable (-0.0 equals +0.0, NaN
/// never equals itself). Bitwise equality is the only universally-defined
/// predicate, so the exchange is expressed on the raw bits.
///
/// <para>ENUMERATION DUTY.</para>
/// Any future producer of a float-typed <see cref="AtomicCAS"/> MUST route
/// through <see cref="TryLowerFloatCas"/>. The backend passes assume an
/// <see cref="AtomicCAS"/> whose target is already an integer pointer:
/// <c>LowerCustomAtomic</c> selects strictly on <see cref="CustomAtomic"/>, so
/// it never revisits a frontend-minted CAS, and the emitters enumerate integer
/// widths only. A float CAS that escapes this helper therefore reaches code
/// generation undetected and is caught solely by
/// <see cref="RejectFloatCasInBackendPhase"/>. Adding a new intrinsic that can
/// mint a CAS is thus incomplete until it calls this helper.
/// <para>PRECONDITION ON CUSTOM ATOMIC SITES.</para>
/// <c>LowerCustomAtomic</c>'s exemption rests on rejecting every
/// <see cref="CustomAtomic"/> site whose result is USED
/// (<c>EnsureResultIsUnused</c>) before any rewriting: a used result would give
/// the site successors that observe the exchange outcome, whereas a discarded
/// result leaves the CAS loop free of observers. Should that restriction ever
/// lift, the pass would begin consuming exchange results and would owe callers
/// the properly-typed value — routing through this helper, not emitting a raw
/// float CAS.
/// </remarks>
static class AtomicBitCast
{
    /// <summary>
    /// Attempts to lower a float compare-exchange into its integer-equivalent
    /// form, returning the exchanged ORIGINAL value.
    /// </summary>
    /// <param name="builder">The builder appending the cast nodes.</param>
    /// <param name="location">The current location, for diagnostics.</param>
    /// <param name="operation">
    /// Diagnostic name of the calling handler, so a rejection blames the
    /// construct the user actually wrote.
    /// </param>
    /// <param name="target">The pulled ref-T location.</param>
    /// <param name="value">The pulled new value.</param>
    /// <param name="comparand">The pulled expected value.</param>
    /// <param name="result">
    /// The lowered CAS yielding the original value, or <see langword="false"/>
    /// when the location is not a supported float width and the caller should
    /// fall through to the ordinary integer path.
    /// </param>
    /// <returns>
    /// Whether a lowering was emitted. <see langword="false"/> means the caller
    /// should fall through to the ordinary integer path, and it covers MORE than
    /// "recognized a float we chose not to lower": the location is declined
    /// outright when it is not a <see cref="PointerType"/> at all, or when the
    /// element behind the pointer is not a <see cref="PrimitiveType"/> (a
    /// structure, array, view or handle element). Those shapes are simply not
    /// candidates for bit-cast lowering, so <see langword="false"/> here does NOT
    /// license assuming the location holds a recognised non-float primitive.
    /// Conversely, a location that IS a float NEVER answers
    /// <see langword="false"/> — an unemulatable width throws instead.
    /// </returns>
    /// <exception cref="InternalCompilerException">
    /// Thrown when the location IS a float but of a width no backend can
    /// emulate (currently <c>Half</c>: there is no 16-bit integer CAS).
    /// </exception>
    public static bool TryLowerFloatCas(
        BasicBlockBuilder builder,
        Location location,
        string operation,
        Value target,
        Value value,
        Value comparand,
        out Value result)
    {
        result = null!;

        // No counterpart means "not a float" — proceed down the integer path.
        // A float width without an integer counterpart throws instead of falling
        // through, so a float CAS can never reach the backend unlowered.
        if (!TryGetIntegerCounterpart(
                builder, location, operation, target, out var intElementType,
                out var floatElementType))
        {
            return false;
        }

        // OPERAND WIDTHS ARE ENFORCED HERE, NOT MERELY ASSUMED. Both current
        // frontend handlers run RequireOperandElementType (exact element-type
        // equality) beforehand, so today no operand can be wider than the
        // location. But this helper is PUBLIC and its ENUMERATION DUTY remark
        // invites new producers, which owe themselves no such discipline. Left
        // unguarded, a mismatched operand sails through CreateFloatAsIntCast and
        // is silently truncated or sign-extended — corrupting the exchange with
        // no diagnostic at all. Fail loudly instead, in the same vocabulary the
        // frontend validators use.
        //
        // THE BASIS IS THE FLOAT ELEMENT TYPE, NOT THE INTEGER COUNTERPART.
        // Operands arrive carrying the LOCATION'S OWN float type — that is exactly
        // what the handlers' RequireOperandElementType demanded — and the
        // bit-cast below is what converts them. Comparing them against
        // intElementType would reject every legitimate float CAS, which is what
        // an early revision of this guard did.
        RequireMatchingOperands(location, operation, floatElementType,
            value, "new value");
        RequireMatchingOperands(location, operation, floatElementType,
            comparand, "comparand");

        // CreatePointerCast takes the target ELEMENT type and preserves the
        // source address space, so a shared-memory location keeps its
        // threadgroup qualification.
        var castTarget = builder.CreatePointerCast(
            location, target, intElementType).AsNotNull();
        var castValue = builder.CreateFloatAsIntCast(
            location, value).AsNotNull();
        var castComparand = builder.CreateFloatAsIntCast(
            location, comparand).AsNotNull();

        // Force AtomicFlags.None: a float location is definitively signed, and
        // doing so here shields the CAS from InvocationContext.HasUnsignedArguments,
        // which inspects EVERY parameter of the enclosing method and can stamp
        // Unsigned onto an unrelated location merely because some OTHER parameter
        // is a uint. The integer CAS underneath compares raw bits, where
        // signedness is meaningless.
        var casResult = builder.CreateAtomicCAS(
            location, castTarget, castValue, castComparand, AtomicFlags.None)
            .AsNotNull();

        // Recast the OBSERVED BITS back to the float type. Skipping this hands
        // the caller an integer where a float is expected, and the implicit
        // widening the store then applies is a VALUE conversion (sitofp /
        // Convert<int,float>), which destroys the very bit pattern the exchange
        // preserved — 1.5f's bits read back as 1.5e9.
        result = builder.CreateIntAsFloatCast(location, casResult).AsNotNull();
        return true;
    }

    /// <summary>
    /// Verifies an operand carries the location's own element type before a
    /// bit-cast node is minted for it.
    /// </summary>
    /// <remarks>
    /// Deliberately a NAMED THROW rather than a <c>Debug.Assert</c>: assertions
    /// vanish in Release builds, which would reintroduce the silent
    /// truncation/sign-extension this guard exists to prevent. The wording mirrors
    /// <c>RequireOperandElementType</c> in <c>Frontend/Intrinsic/Atomic.cs</c> so
    /// a reader sees one vocabulary whichever layer caught the mismatch.
    /// </remarks>
    /// <param name="location">The location of the offending node.</param>
    /// <param name="operation">Diagnostic name of the calling handler.</param>
    /// <param name="elementType">The location's FLOAT element type.</param>
    /// <param name="operand">The operand to check.</param>
    /// <param name="operandName">Human-readable operand role, for the message.</param>
    private static void RequireMatchingOperands(
        Location location,
        string operation,
        PrimitiveType elementType,
        Value operand,
        string operandName)
    {
        if (operand.Type is not PrimitiveType operandPrimitive)
            throw location.GetNotSupportedException(
                "{0} requires the {1}'s type '{2}' to match the location's " +
                "element type '{3}'.",
                operation, operandName,
                operand.Type?.ToString() ?? "null",
                elementType);

        if (operandPrimitive.BasicValueType != elementType.BasicValueType)
            throw location.GetNotSupportedException(
                "{0} requires the {1}'s type '{2}' to match the location's " +
                "element type '{3}'. A differing width would truncate or " +
                "sign-extend the operand through the bit-cast, exchanging " +
                "different bits than the caller supplied.",
                operation, operandName, operandPrimitive, elementType);
    }

    /// <summary>
    /// Attempts to resolve the integer element type emulating a float location,
    /// following the <c>TryXxx</c> convention: <see langword="true"/> means a
    /// counterpart WAS produced and <paramref name="intElementType"/> is valid.
    /// </summary>
    /// <param name="builder">Supplies the module resolving the integer type.</param>
    /// <param name="location">The current location, for diagnostics.</param>
    /// <param name="operation">
    /// Diagnostic name of the calling handler, so a rejection blames the
    /// construct the user actually wrote.
    /// </param>
    /// <param name="target">The candidate ref-T location.</param>
    /// <param name="intElementType">
    /// The integer element type of equal width, when the result is
    /// <see langword="true"/>.
    /// </param>
    /// <param name="floatElementType">
    /// The FLOAT element type the location carries, when the result is
    /// <see langword="true"/>. Surfaced so callers validating operands compare
    /// against the type the operands ACTUALLY bear, rather than re-deriving it
    /// from the target with a cast of their own.
    /// </param>
    /// <returns>
    /// Whether an integer counterpart was produced. <see langword="false"/> means
    /// the location is not an emulatable float — the caller proceeds down the
    /// ordinary integer path.
    /// </returns>
    /// <remarks>
    /// POLARITY. <see langword="true"/> means an integer counterpart WAS
    /// produced, matching the <c>TryXxx</c> convention every other reader of
    /// this codebase assumes; callers that proceed on the absence of a
    /// counterpart negate it explicitly at the call site.
    ///
    /// <para>A float location ALWAYS resolves to an integer counterpart or
    /// throws — it never answers <see langword="false"/>.</para>
    /// </remarks>
    /// <exception cref="InternalCompilerException">
    /// Raised when the location is a float width no backend can emulate
    /// (currently <c>Half</c>: there is no 16-bit integer CAS).
    /// </exception>
    public static bool TryGetIntegerCounterpart(
        PureValueBuilder builder,
        Location location,
        string operation,
        Value target,
        out PrimitiveType intElementType,
        out PrimitiveType floatElementType)
    {
        intElementType = null!;
        floatElementType = null!;

        // Width comes from the TARGET's element type, never from an operand's
        // type: an implicitly-widened or Unsafe.As-reinterpreted operand would
        // otherwise dictate the bit width and desynchronise the pointer cast
        // from the operand casts.
        if (target.Type is not PointerType pointerType) return false;
        if (pointerType.ElementType is not PrimitiveType elementType) return false;

        var floatWidth = elementType.BasicValueType;
        if (!floatWidth.IsFloat()) return false;

        floatElementType = elementType;

        // Exhaustive over the emulatable float widths; anything else is a float
        // the caller must NOT be allowed to treat as an integer.
        var intWidth = floatWidth switch
        {
            BasicValueType.Float32 => BasicValueType.Int32,
            BasicValueType.Float64 => BasicValueType.Int64,
            _ => throw location.GetNotSupportedException(
                "{0} does not support compare-exchange on '{1}': no backend " +
                "provides a 16-bit integer exchange to emulate it with.",
                operation, elementType),
        };

        intElementType = builder.ModuleBuilder.GetPrimitiveType(intWidth);
        return true;
    }

    /// <summary>
    /// Rejects a compare-exchange that survived into the backend phase and that
    /// no emitter can honour: a float-typed exchange, an exchange over a
    /// non-primitive element type, or a node whose target is not a pointer.
    /// </summary>
    /// <remarks>
    /// Defensive: <see cref="TryLowerFloatCas"/> removes every float CAS at
    /// frontend time, so reaching this point means a producer bypassed it.
    /// Fail loudly rather than letting an emitter coerce the float into an
    /// integer width and silently corrupt the exchange.
    /// <para>
    /// NON-PRIMITIVE ELEMENT TYPES ARE ALSO REJECTED, LOUDLY. The guard used to
    /// return silently whenever the element behind the pointer was not a
    /// <see cref="PrimitiveType"/>, on the assumption that only floats matter.
    /// That assumption is unfounded: a float CAS sitting behind a structure,
    /// array, view or handle element is exactly the shape the frontend lowering
    /// DECLINES (<see cref="TryGetIntegerCounterpart"/> answers
    /// <see langword="false"/> for a non-primitive element), so it fell through
    /// to a raw <c>CreateAtomicCAS</c> and arrived here unrecognised. Silently
    /// accepting it handed an unsupported exchange to an emitter that enumerates
    /// integer widths only — the opaque failure this guard exists to prevent.
    /// Such a node is rejected by name instead. Legitimate integer exchanges are
    /// unaffected: they arrive with a primitive element type and pass through.
    /// </para>
    /// <para>
    /// The LAST of those is a distinct malformation from the middle one and gets
    /// its OWN diagnostic. Folding a non-pointer target into the element-type
    /// branch printed the literal string "unknown" and prescribed widening an
    /// element type that does not exist, sending the reader hunting for an
    /// aggregate that was never the problem.
    /// </para>
    /// </remarks>
    /// <param name="location">The location of the offending node.</param>
    /// <param name="cas">The surviving compare-exchange.</param>
    public static void RejectFloatCasInBackendPhase(
        Location location, AtomicCAS cas)
    {
        var targetType = cas.Target.Type;

        // MALFORMED NODE, NOT AN AGGREGATE ELEMENT. A CAS whose target is not a
        // POINTER at all is a construction fault, and folding it into the
        // element-type diagnostic below printed the literal string "unknown" and
        // advised widening an element type that does not exist. Conflating the
        // two sent the reader looking for an aggregate where the real defect is
        // the missing pointer. Name the actual target type instead.
        if (targetType is not PointerType pointerType)
        {
            throw location.GetNotSupportedException(
                "A compare-exchange whose target is not a pointer " +
                "('{0}') reached the backend phase. Every backend addresses " +
                "an exchange through a pointer to its location, so a target of " +
                "another kind denotes a malformed node rather than an " +
                "aggregate element. Producers must supply a pointer-typed " +
                "target; no backend can interpret a non-pointer location.",
                targetType?.ToString() ?? "null");
        }

        var elementType = pointerType.ElementType;

        if (elementType is not PrimitiveType primitive)
        {
            throw location.GetNotSupportedException(
                "A compare-exchange on a non-primitive element type " +
                "('{0}') reached the backend phase. Every backend expresses " +
                "exchange on integer widths only, and the float lowering in " +
                "AtomicBitCast.TryLowerFloatCas recognizes PRIMITIVE float " +
                "locations exclusively — it declines this shape rather than " +
                "recasting it, so the node arrives here unlowered. Producers " +
                "minting an exchange over a structure, array, view or handle " +
                "element must widen the location to a primitive element type " +
                "at the source; no backend can honour the aggregate form.",
                elementType?.ToString() ?? "null");
        }

        if (!primitive.BasicValueType.IsFloat())
        {
            return;
        }

        // NAME THE WIDTH, because the remedy DEPENDS on it and a blanket
        // "route through TryLowerFloatCas" sends the reader down a fatal path
        // for Half: that helper admits only Float32/Float64 and throws for a
        // 16-bit float, so routing a Half CAS through it trades this diagnostic
        // for "no backend provides a 16-bit integer exchange to emulate it
        // with". Say so rather than chase a producer that cannot exist.
        var width = primitive.BasicValueType;
        var remedy = width == BasicValueType.Float16
            ? "'Half' has NO emulatable integer exchange at all — no backend " +
              "offers a 16-bit integer compare-exchange, so no producer can " +
              "express it. There is NO workaround route: " +
              "AtomicBitCast.TryLowerFloatCas rejects Half the same way, so " +
              "routing through it only swaps this diagnostic for the same " +
              "limitation. The honest outcome is that a Half compare-exchange " +
              "cannot be supported; spin on an integer-valued auxiliary slot " +
              "instead."
            : $"width '{width}' IS emulatable: route the producer through " +
              "AtomicBitCast.TryLowerFloatCas, which recasts the location and " +
              "both operands onto that integer width.";

        throw location.GetNotSupportedException(
            "A float-typed compare-exchange reached the backend phase. " +
            "Float compare-exchange is lowered to an integer exchange by " +
            "AtomicBitCast.TryLowerFloatCas at frontend time; a producer " +
            "that mints a float AtomicCAS must route through that helper. " +
            remedy);
    }
}
