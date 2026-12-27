// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: ParallelPhiCopy.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.IR;
using ILGPUC.IR.BasicBlockValues;
using ILGPUC.IR.PureValues;
using System;
using System.Collections.Generic;

namespace ILGPUC.Backends;

/// <summary>
/// Analyzes the phi updates of one control-flow edge.
/// </summary>
/// <remarks>
/// The phis of a block change simultaneously, whereas a backend writes them one
/// after the other. An update that reads a phi which an earlier update of the same
/// edge has already overwritten therefore needs the phi's previous value.
/// </remarks>
static class ParallelPhiCopy
{
    /// <summary>
    /// Returns the phis whose previous value is read after they were overwritten.
    /// </summary>
    /// <param name="updates">The updates in emission order.</param>
    /// <param name="hasVariable">
    /// Returns true if a value lives in its own variable. Such a value was computed
    /// before the updates, so its operands are not read again.
    /// </param>
    /// <param name="getReads">
    /// Returns the values an update reads. Defaults to the incoming value.
    /// </param>
    public static List<PhiValue> FindOverwrittenReads(
        IReadOnlyList<(PhiValue Phi, Value Incoming)> updates,
        Func<Value, bool> hasVariable,
        Func<Value, IEnumerable<Value>>? getReads = null)
    {
        var result = new List<PhiValue>();
        if (updates.Count < 2)
            return result;

        var written = new HashSet<Value>();
        foreach (var (phi, incoming) in updates)
        {
            var visited = new HashSet<Value>();
            foreach (var read in getReads?.Invoke(incoming) ?? [incoming])
                Collect(read, phi, visited);
            written.Add(phi);
        }
        return result;

        void Collect(Value value, PhiValue target, HashSet<Value> visited)
        {
            if (!visited.Add(value))
                return;
            if (value is PhiValue phi)
            {
                if (phi != target && written.Contains(phi) && !result.Contains(phi))
                    result.Add(phi);
                return;
            }
            if (hasVariable(value))
                return;
            foreach (var operand in value.Values)
            {
                if (operand is PureValue or BasicBlockValue)
                    Collect(operand, target, visited);
            }
        }
    }
}
