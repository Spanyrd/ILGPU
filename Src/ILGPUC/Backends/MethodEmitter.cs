// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: MethodEmitter.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPUC.IR;
using ILGPUC.IR.Analyses;
using ILGPUC.IR.BasicBlockValues;
using ILGPUC.IR.MethodValues;
using ILGPUC.IR.ModuleValues;
using ILGPUC.IR.PureValues;
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;

namespace ILGPUC.Backends;

/// <summary>
/// Handles emission of method declarations and implementations.
/// </summary>
/// <remarks>
/// Constructs a new method emitter.
/// </remarks>
sealed class MethodEmitter(
    GenerationContext context,
    TypeEmitter typeEmitter,
    ExpressionEmitter expressionEmitter)
{
    /// <summary>
    /// Tracks the current loop being emitted, for break detection.
    /// </summary>
    private LoopStatement? _currentLoop;
    private readonly HashSet<BasicBlock> _activeHeaders = [];

    /// <summary>
    /// Emits method declarations (forward declarations).
    /// </summary>
    public void EmitMethodDeclarations()
    {
        var entryPoint = context.Module.EntryPoint;

        foreach (var method in context.Module.MethodsInReversePostOrder)
        {
            if (method == entryPoint)
            {
                // The entry point is emitted elsewhere as the kernel signature.
                // A bodiless entry would silently delete the kernel from the
                // generated source, so refuse loudly instead.
                RejectBodilessEntryPoint(entryPoint, method);
                continue; // Entry point declaration is different
            }

            // Mirror the implementation roster exactly: a declaration-only stub
            // invites link errors from any reference path that bypasses the
            // call-site guard, and no retained method can reference a withheld
            // one because the guard trips first.
            if (!method.HasEmittableBody)
                continue;

            // Prepend the device-function attribute (CUDA/HIP __device__)
            // so the forward declaration matches the definition. nvcc
            // rejects mismatched function attributes between decl and def.
            var deviceAttr = context.LanguageConfig.DeviceFunctionAttribute;
            if (!string.IsNullOrEmpty(deviceAttr))
                context.Write(deviceAttr + " ");

            EmitMethodSignature(method);
            context.WriteLine(";");
            context.WriteLine();
        }
    }

    /// <summary>
    /// Emits all method implementations.
    /// </summary>
    public void EmitMethodImplementations()
    {
        var entryPoint = context.Module.EntryPoint;

        foreach (var method in context.Module.MethodsInReversePostOrder)
        {
            // The entry point rides this roster as well. Not every backend emits
            // declarations — the CPU generator implements only — so a guard
            // confined to EmitMethodDeclarations would leave this path free to
            // withhold the kernel and emit an empty module.
            RejectBodilessEntryPoint(entryPoint, method);

            // Withhold the definition for methods with no emittable body —
            // the same predicate ExpressionEmitter.EmitMethodCall uses to
            // reject call sites — so a bodiless definition never reaches the
            // generated source. EmitMethodDeclarations mirrors this roster, so
            // no declaration-only stub reaches a linker either.
            if (!method.HasEmittableBody)
                continue;

            EmitMethod(method);
            context.WriteLine();
        }
    }

    /// <summary>
    /// Refuses an entry point that has no emittable body.
    /// </summary>
    /// <remarks>
    /// Such a method is filtered out of the generated source by the roster
    /// predicates, which would delete the kernel without a diagnostic. Every
    /// emission roster calls this — both of the ones above AND
    /// <c>CPUMethodEmitter.EmitMethodImplementations</c>, which is a THIRD
    /// roster the CPU backend reaches instead of either of these — so guarding
    /// a subset leaves the unguarded roster free to emit an empty module.
    /// Resolution of <paramref name="entryPoint"/> belongs to the caller: it
    /// is constant across a whole emission pass, so hoisting it out of the
    /// loop saves a module lookup per method.
    /// </remarks>
    /// <param name="entryPoint">The module's entry point, resolved once by
    /// the caller.</param>
    /// <param name="method">The method currently being considered.</param>
    internal static void RejectBodilessEntryPoint(
        Method entryPoint, Method method)
    {
        if (method != entryPoint || method.HasEmittableBody)
            return;

        throw new NotSupportedException(
            $"Entry point '{method.Name}' has no emittable body; " +
            "the generated module would contain no kernel.");
    }

    /// <summary>
    /// Emits a complete method implementation.
    /// </summary>
    private void EmitMethod(Method method)
    {
        // Add kernel attribute for the entry point, device attribute for
        // every other method. CUDA / HIP need __device__ on non-entry
        // functions so the kernel can call them; Metal / OpenCL / CPU
        // return empty here and behave as before.
        if (method == context.Module.EntryPoint)
            context.Write(context.LanguageConfig.KernelAttribute + " ");
        else
        {
            var deviceAttr = context.LanguageConfig.DeviceFunctionAttribute;
            if (!string.IsNullOrEmpty(deviceAttr))
                context.Write(deviceAttr + " ");
        }

        // Emit signature
        EmitMethodSignature(method);
        context.WriteLine();
        context.OpenScope();

        // Emit the method body unconditionally: admission is governed solely
        // by the HasEmittableBody roster filter in
        // EmitMethodImplementations, which already skipped every method that
        // fails the predicate before reaching here.
        EmitMethodBody(method);

        context.CloseScope();
    }

    /// <summary>
    /// Emits a method signature.
    /// For the kernel entry point, this also appends language-specific thread
    /// built-in parameters (Metal only).
    /// </summary>
    private void EmitMethodSignature(Method method)
    {
        bool isEntryPoint = method == context.Module.EntryPoint;

        var returnType = typeEmitter.GetTypeName(method.Type);
        var methodName = context.GetValueName(method);

        context.Write($"{returnType} {methodName}(");

        bool first = true;
        int bufferIndex = 0;
        bool skipsIndex = isEntryPoint
            && context.LanguageConfig.SkipsIndexParameter;

        foreach (var param in method.Parameters)
        {
            // GPU backends: skip the first parameter (thread index) —
            // it will be computed from built-in thread attributes
            if (skipsIndex && param.Index == 0)
                continue;

            if (!first) context.Write(", ");
            first = false;
            EmitParameter(param, isEntryPoint, ref bufferIndex);
        }

        // Append language-specific built-in parameters (Metal thread position, etc.)
        if (isEntryPoint)
        {
            foreach (var builtIn in
                context.LanguageConfig.GetKernelBuiltInParameters())
            {
                if (!first) context.Write(", ");
                first = false;
                context.Write(builtIn);
            }
        }

        context.Write(")");
    }

    /// <summary>
    /// Emits a parameter declaration.
    /// When emitting the kernel entry point and the backend requires buffer index
    /// attributes (Metal), delegates to
    /// <see cref="LanguageConfiguration.EmitNonFlattenedKernelParam"/>.
    /// </summary>
    private void EmitParameter(Parameter param, bool isEntryPoint, ref int bufferIndex)
    {
        var typeName = typeEmitter.GetTypeName(param.Type);
        var paramName = context.GetValueName(param);

        if (isEntryPoint)
        {
            var paramCode = context.LanguageConfig.EmitNonFlattenedKernelParam(
                param.Type,
                typeName,
                paramName,
                bufferIndex);
            context.Write(paramCode);
            ++bufferIndex;
        }
        else
        {
            context.Write($"{typeName} {paramName}");
        }
    }

    /// <summary>
    /// Emits the body of a method.
    /// </summary>
    private void EmitMethodBody(Method method)
    {
        // GPU backends: compute the thread index from built-in attributes
        // instead of receiving it as a buffer parameter.
        if (method == context.Module.EntryPoint
            && context.LanguageConfig.SkipsIndexParameter
            && method.NumParameters > 0)
        {
            var indexParam = method.Parameters[0];
            var typeName = typeEmitter.GetTypeName(indexParam.Type);
            var paramName = context.GetValueName(indexParam);
            var computation = context.LanguageConfig.EmitIndexComputation(
                typeName, paramName, indexParam.Type);
            if (computation != null)
                context.WriteLine(computation);
        }

        // Emit function-scoped globals (e.g. Metal thread/threadgroup arrays).
        // These can't be at file scope in some languages.
        EmitFunctionScopedGlobals(method);

        // Create code placement analysis to order values correctly
        var codePlacement = method.CreateCodePlacement();

        // Reconstruct control flow
        var reconstructor = new ControlFlowReconstructor(method);
        var controlFlow = reconstructor.ReconstructControlFlow();

        // Allocate variables for SSA values that need them
        var ssaAllocator = new SSAVariableAllocator(context, method);
        ssaAllocator.AllocateVariables();

        // Emit the control flow structure
        EmitControlFlow(controlFlow, codePlacement);
    }

    /// <summary>
    /// Emits global variable declarations that must be function-scoped
    /// for this backend (e.g. Metal thread/threadgroup variables).
    /// </summary>
    private void EmitFunctionScopedGlobals(Method method)
    {
        // Only the entry point owns the globals
        if (method != context.Module.EntryPoint)
            return;

        foreach (var global in context.Module.Globals)
        {
            if (context.LanguageConfig.IsFileScopeAddressSpace(global.AddressSpace))
                continue;
            CodeGenerator.EmitGlobalDeclaration(context, typeEmitter, global);
        }
    }

    /// <summary>
    /// Emits a control flow structure.
    /// </summary>
    /// <param name="structure">The structure to emit.</param>
    /// <param name="placement">The code placement.</param>
    /// <param name="skipBlock">An already emitted block to leave out.</param>
    private void EmitControlFlow(
        ControlFlowStructure structure,
        CodePlacement placement,
        BasicBlock? skipBlock = null)
    {
        foreach (var element in structure.Elements)
        {
            switch (element)
            {
                case BasicBlock block when block == skipBlock:
                    break;

                case BasicBlock block:
                    EmitBasicBlock(block, placement);
                    break;

                case IfStatement ifStmt:
                    EmitIfStatement(ifStmt, placement);
                    break;

                case LoopStatement loopStmt:
                    EmitLoopStatement(loopStmt, placement);
                    break;

                case SwitchStatement switchStmt:
                    EmitSwitchStatement(switchStmt, placement);
                    break;

                case UnstructuredRegion region:
                    EmitUnstructuredRegion(region, placement);
                    break;
            }
        }
    }

    /// <summary>
    /// Emits a basic block's contents (without control flow).
    /// Labels are only emitted for backends that support labeled statements
    /// (CUDA/HIP/OpenCL); Metal MSL does not permit them.
    /// Note: no <c>goto</c> is ever generated, so labels are dead code in all backends;
    /// but only Metal rejects them as a compile error.
    /// </summary>
    private void EmitBasicBlock(BasicBlock block, CodePlacement placement)
    {
        if (context.LanguageConfig.SupportsFeature(LanguageFeature.LabeledStatements))
        {
            var blockName = context.GetValueName(block);
            context.WriteLine($"{blockName}:");
        }

        // Get the placed block with all values in correct order
        var placedBlock = placement.GetPlacedBlock(block);

        // Emit all values in placement order (excluding phi values)
        foreach (var value in placedBlock)
        {
            // Skip phi values (handled separately below)
            if (value is PhiValue)
                continue;

            EmitValue(value);
        }

        // Emit return statement if this block has return termination
        if (block.TerminationKind == BlockTerminationKind.Return)
        {
            var returnView = block.AsReturnView();
            if (returnView.IsVoidReturn)
                context.WriteLine("return;");
            else
            {
                var returnExpr = expressionEmitter.EmitExpression(returnView.ReturnValue);
                context.WriteLine($"return {returnExpr};");
            }
        }
    }

    /// <summary>
    /// Emits a value (either BasicBlockValue or PureValue).
    /// </summary>
    private void EmitValue(Value<Method> value)
    {
        // Pure values are typically inlined, but if they're placed explicitly,
        // we may need to emit them as variable assignments
        if (value is PureValue pureValue)
        {
            EmitPureValue(pureValue);
            return;
        }

        // Handle basic block values
        if (value is BasicBlockValue bbValue)
        {
            EmitBasicBlockValue(bbValue);
        }
    }

    /// <summary>
    /// Emits a pure value as a variable assignment if needed.
    /// </summary>
    private void EmitPureValue(PureValue value)
    {
        // Only emit assignment if this value was declared as a variable
        if (!context.NeedsVariable(value))
            return;

        var varName = context.GetValueName(value);
        var expr = expressionEmitter.EmitDefinition(value);
        EmitVariableAssignment(value, varName, expr);
    }

    /// <summary>
    /// Emits a basic block value (instruction).
    /// </summary>
    private void EmitBasicBlockValue(BasicBlockValue value)
    {
        // Alloca needs special handling: emit as array + pointer pair
        if (value is Alloca alloca)
        {
            var decl = expressionEmitter.EmitAllocaDeclaration(alloca);
            foreach (var line in decl.Split('\n'))
                context.WriteLine(line);
            return;
        }

        // Check if this value produces a result that needs to be stored
        if (value.Type is not VoidType && context.NeedsVariable(value))
        {
            var varName = context.GetValueName(value);
            var expr = expressionEmitter.EmitDefinition(value);
            EmitVariableAssignment(value, varName, expr);
        }
        else
        {
            // Statement-only instruction (e.g., store, barrier)
            var stmt = expressionEmitter.EmitStatement(value);
            if (!string.IsNullOrEmpty(stmt))
                context.WriteLine(stmt);
        }
    }

    /// <summary>
    /// Emits a variable assignment. All variables are pre-declared at
    /// function scope by SSAVariableAllocator, so this only emits the
    /// assignment. Alloca values never reach this path (they use
    /// ExpressionEmitter.EmitAllocaDeclaration instead).
    /// </summary>
    private void EmitVariableAssignment(Value value, string varName, string expr) =>
        context.WriteLine($"{varName} = {expr};");

    /// <summary>
    /// Emits an if-statement.
    /// </summary>
    private void EmitIfStatement(IfStatement ifStmt, CodePlacement placement)
    {
        var view = ifStmt.Block.AsConditionalView();
        var condition = expressionEmitter.EmitExpression(ifStmt.Condition);
        context.WriteLine($"if ({condition})");
        context.OpenScope();
        EmitControlFlow(ifStmt.TrueBranch, placement);
        EmitBranchPhiTransitions(ifStmt.TrueBranch, ifStmt.Block, view.TrueTarget);
        EmitBreakIfExitsLoop(ifStmt.TrueBranch, ifStmt.Block, view.TrueTarget);
        context.CloseScope();

        // Always emit the else block if it has body, phi transitions,
        // or an exit edge (break). Empty false branches (e.g., from
        // `continue`) can still need phi assignments at the merge block.
        bool hasElseBody = ifStmt.FalseBranch.Elements.Count > 0;
        bool hasElsePhis = HasBranchPhiTransitions(
            ifStmt.FalseBranch, ifStmt.Block, view.FalseTarget);
        bool hasElseBreak = BranchExitsLoop(
            ifStmt.FalseBranch, ifStmt.Block, view.FalseTarget);
        if (hasElseBody || hasElsePhis || hasElseBreak)
        {
            context.WriteLine("else");
            context.OpenScope();
            EmitControlFlow(ifStmt.FalseBranch, placement);
            EmitBranchPhiTransitions(
                ifStmt.FalseBranch, ifStmt.Block, view.FalseTarget);
            EmitBreakIfExitsLoop(ifStmt.FalseBranch, ifStmt.Block, view.FalseTarget);
            context.CloseScope();
        }
    }

    /// <summary>
    /// Returns the control-flow edges on which a branch ends. An empty branch is the
    /// edge from the condition block to its target. A branch that ends in a nested
    /// statement has none, because that statement emits its own edges.
    /// </summary>
    private static List<(BasicBlock Source, BasicBlock Target)> GetBranchEdges(
        ControlFlowStructure branch,
        BasicBlock conditionBlock,
        BasicBlock branchTarget)
    {
        var edges = new List<(BasicBlock, BasicBlock)>();
        if (branch.Elements.Count == 0)
        {
            edges.Add((conditionBlock, branchTarget));
        }
        else if (branch.Elements[^1] is BasicBlock lastBlock)
        {
            foreach (var succ in lastBlock.Successors)
                edges.Add((lastBlock, succ));
        }
        return edges;
    }

    /// <summary>
    /// Returns true if a branch exits the current loop (break edge).
    /// </summary>
    private bool BranchExitsLoop(
        ControlFlowStructure branch,
        BasicBlock conditionBlock,
        BasicBlock branchTarget)
    {
        if (_currentLoop == null) return false;

        foreach (var (_, target) in
            GetBranchEdges(branch, conditionBlock, branchTarget))
        {
            if (!_currentLoop.Loop.AllMembers.Contains(target))
                return true;
        }
        return false;
    }

    /// <summary>
    /// Emits a <c>break;</c> statement if a branch exits the current loop. The
    /// caller has already emitted the phi transitions of the exit edge.
    /// </summary>
    private void EmitBreakIfExitsLoop(
        ControlFlowStructure branch,
        BasicBlock conditionBlock,
        BasicBlock branchTarget)
    {
        if (BranchExitsLoop(branch, conditionBlock, branchTarget))
            context.WriteLine("break;");
    }

    /// <summary>
    /// Returns true if the given branch has phi transitions to emit.
    /// </summary>
    private static bool HasBranchPhiTransitions(
        ControlFlowStructure branch,
        BasicBlock conditionBlock,
        BasicBlock branchTarget)
    {
        foreach (var (source, target) in
            GetBranchEdges(branch, conditionBlock, branchTarget))
        {
            foreach (var phi in target.PhiValues)
            {
                for (int i = 0; i < phi.NumArguments; i++)
                {
                    if (phi.Sources[i] == source)
                        return true;
                }
            }
        }
        return false;
    }

    /// <summary>
    /// Emits phi assignments for the edges on which a branch ends.
    /// </summary>
    private void EmitBranchPhiTransitions(
        ControlFlowStructure branch,
        BasicBlock conditionBlock,
        BasicBlock branchTarget)
    {
        foreach (var (source, target) in
            GetBranchEdges(branch, conditionBlock, branchTarget))
        {
            // The loop emitters update header phis on their back edges
            if (!_activeHeaders.Contains(target))
                EmitStructuredPhiTransitions(source, target);
        }
    }

    /// <summary>
    /// Emits a loop statement with proper classification (for or general loop).
    /// </summary>
    private void EmitLoopStatement(LoopStatement loopStmt, CodePlacement placement)
    {
        var previousLoop = _currentLoop;
        _currentLoop = loopStmt;
        _activeHeaders.Add(loopStmt.Loop.Headers[0]);

        switch (loopStmt)
        {
            case ForLoop forLoop:
                EmitForLoop(forLoop, placement);
                break;

            default:
                EmitGeneralLoop(loopStmt, placement);
                break;
        }

        _activeHeaders.Remove(loopStmt.Loop.Headers[0]);
        _currentLoop = previousLoop;
    }

    /// <summary>
    /// Emits a for-loop with induction variable.
    /// </summary>
    private void EmitForLoop(ForLoop forLoop, CodePlacement placement)
    {
        // A for statement can only repeat the header as its inlined condition. A
        // header that also defines values must run as a block before each test:
        // code after the loop may read those values, and an atomic or a load must
        // not be evaluated twice. The same holds for phi transitions on the exit
        // edge. A self-loop's header is the whole loop body.
        var header = forLoop.Loop.Headers[0];
        if (forLoop.IsSelfLoop
            || DefinesValues(header, placement)
            || HasExitPhis(header, forLoop.Loop))
        {
            EmitGeneralLoop(forLoop, placement);
            return;
        }

        var inductionVar = forLoop.InductionVariable;
        var condition = expressionEmitter.EmitFullyInlined(forLoop.Condition);
        if (!ContinuesOnTrue(header, forLoop.Loop))
            condition = $"!({condition})";

        // Build the initializer: var = initialValue
        var varName = context.GetValueName(inductionVar.Phi);
        var initial = expressionEmitter.EmitExpression(inductionVar.InitialValue);

        // Build the increment: var += step or var -= step
        var step = expressionEmitter.EmitExpression(inductionVar.StepValue);
        var incrementOp = inductionVar.IsIncrement ? "+=" : "-=";
        var increment = $"{varName} {incrementOp} {step}";

        // Emit initial values for non-induction header phis before the loop
        EmitLoopPhiInitializers(header, forLoop.Loop, inductionVar.Phi);

        context.WriteLine($"for ({varName} = {initial}; {condition}; {increment})");
        context.OpenScope();
        EmitControlFlow(forLoop.Body, placement);

        // The for increment runs last, so these updates still read the current
        // value of the induction variable.
        EmitLoopBackEdgePhis(header, forLoop.Loop, inductionVar.Phi);

        context.CloseScope();
    }

    /// <summary>
    /// Emits any single-header loop. The header runs once per iteration, followed
    /// by the exit test, the rest of the body, and the phi updates.
    /// </summary>
    /// <remarks>
    /// Leaving the loop before the phi updates is essential: code after the loop
    /// reads the phis as the header saw them. The same form covers loops that test
    /// at the top and self-loops, whose header is the entire body.
    /// </remarks>
    private void EmitGeneralLoop(LoopStatement loopStmt, CodePlacement placement)
    {
        var loop = loopStmt.Loop;
        var header = loop.Headers[0];
        EmitLoopPhiInitializers(header, loop);

        context.WriteLine("while (true)");
        context.OpenScope();
        EmitBasicBlock(header, placement);

        if (header.TerminationKind == BlockTerminationKind.Conditional)
        {
            var view = header.AsConditionalView();
            bool trueExits = !loop.AllMembers.Contains(view.TrueTarget);
            bool falseExits = !loop.AllMembers.Contains(view.FalseTarget);
            if (trueExits || falseExits)
            {
                var condition = expressionEmitter.EmitExpression(view.Condition);
                context.WriteLine(
                    trueExits ? $"if ({condition})" : $"if (!({condition}))");
                context.OpenScope();
                var exit = trueExits ? view.TrueTarget : view.FalseTarget;
                if (!_activeHeaders.Contains(exit))
                    EmitStructuredPhiTransitions(header, exit);
                context.WriteLine("break;");
                context.CloseScope();
            }
        }

        EmitControlFlow(loopStmt.Body, placement, header);
        EmitLoopBackEdgePhis(header, loop);
        context.CloseScope();
    }

    /// <summary>
    /// Returns true if the block emits anything besides its phis.
    /// </summary>
    private bool DefinesValues(BasicBlock block, CodePlacement placement)
    {
        foreach (var value in placement.GetPlacedBlock(block))
        {
            if (value is PhiValue)
                continue;
            if (value is BasicBlockValue || context.NeedsVariable(value))
                return true;
        }
        return false;
    }

    /// <summary>
    /// Returns true if leaving the loop at its header updates a phi.
    /// </summary>
    private static bool HasExitPhis(
        BasicBlock header,
        Loops<ReversePostOrder<BasicBlock>, Forwards>.Node loop)
    {
        foreach (var succ in header.Successors)
        {
            if (loop.AllMembers.Contains(succ))
                continue;
            foreach (var phi in succ.PhiValues)
            {
                for (int i = 0; i < phi.NumArguments; i++)
                {
                    if (phi.Sources[i] == header)
                        return true;
                }
            }
        }
        return false;
    }

    /// <summary>
    /// Returns true if the loop continues when the header condition holds.
    /// </summary>
    private static bool ContinuesOnTrue(
        BasicBlock header,
        Loops<ReversePostOrder<BasicBlock>, Forwards>.Node loop) =>
        header.TerminationKind != BlockTerminationKind.Conditional ||
        loop.AllMembers.Contains(header.AsConditionalView().TrueTarget);

    /// <summary>
    /// Emits phi assignments for back-edge transitions into the loop header.
    /// The back-edge transition is not part of the emitted loop body.
    /// </summary>
    private void EmitLoopBackEdgePhis(
        BasicBlock header,
        Loops<ReversePostOrder<BasicBlock>, Forwards>.Node loop,
        PhiValue? skipPhi = null)
    {
        var updates = new List<(PhiValue Phi, Value Incoming)>();
        foreach (var value in header.PhiValues)
        {
            if (value == skipPhi) continue;

            for (int i = 0; i < value.NumArguments; i++)
            {
                foreach (var backEdge in loop.BackEdges)
                {
                    if (backEdge != value.Sources[i]) continue;
                    updates.Add((value, value.Arguments[i]));
                    break;
                }
            }
        }
        EmitPhiUpdates(updates);
    }

    /// <summary>
    /// Emits the phi updates of one control-flow edge as if they happened at once.
    /// </summary>
    private void EmitPhiUpdates(List<(PhiValue Phi, Value Incoming)> updates)
    {
        var overwritten = ParallelPhiCopy.FindOverwrittenReads(
            updates, context.NeedsVariable);
        if (overwritten.Count > 0)
            context.OpenScope();

        var names = new Dictionary<PhiValue, string>(overwritten.Count);
        foreach (var phi in overwritten)
        {
            var name = context.GetValueName(phi);
            names.Add(phi, name);
            context.WriteLine(
                $"{typeEmitter.GetTypeName(phi.Type)} {name}_prev = {name};");
        }
        foreach (var (phi, name) in names)
            context.SetValueName(phi, $"{name}_prev");

        // The redirection and its restoration bracket expressions that can throw.
        // Restoring in a finally keeps a failed emission from leaking *_prev names
        // into the module-scoped value table, where later methods would inherit
        // them; the scope opened above is released on the same path.
        try
        {
            foreach (var (phi, value) in updates)
            {
                var phiVar = names.TryGetValue(phi, out var name)
                    ? name
                    : context.GetValueName(phi);
                var incoming = expressionEmitter.EmitExpression(value);
                context.WriteLine($"{phiVar} = {incoming};");
            }
        }
        finally
        {
            foreach (var (phi, name) in names)
                context.SetValueName(phi, name);
            if (overwritten.Count > 0)
                context.CloseScope();
        }
    }

    /// <summary>
    /// Emits a switch statement.
    /// </summary>
    private void EmitSwitchStatement(SwitchStatement switchStmt, CodePlacement placement)
    {
        var switchView = switchStmt.Block.AsSwitchView();
        var condition = expressionEmitter.EmitExpression(switchStmt.Condition);
        context.WriteLine($"switch ({condition})");
        context.OpenScope();

        // Emit each case
        foreach (var (caseValue, body) in switchStmt.Cases)
        {
            context.WriteLine($"case {caseValue}:");
            context.PushIndent();
            EmitControlFlow(body, placement);
            // Emit phi transitions for case → merge block
            EmitBranchPhiTransitions(
                body, switchStmt.Block, switchView.GetCaseTarget(caseValue));
            context.WriteLine("break;");
            context.PopIndent();
        }

        // Emit default case, which can be empty and still update a merge phi
        if (switchStmt.DefaultCase.Elements.Count > 0
            || HasBranchPhiTransitions(
                switchStmt.DefaultCase, switchStmt.Block, switchView.DefaultTarget))
        {
            context.WriteLine("default:");
            context.PushIndent();
            EmitControlFlow(switchStmt.DefaultCase, placement);
            // Emit phi transitions for default case → merge block
            EmitBranchPhiTransitions(
                switchStmt.DefaultCase, switchStmt.Block, switchView.DefaultTarget);
            context.WriteLine("break;");
            context.PopIndent();
        }

        context.CloseScope();
    }

    #region Unstructured Region (State Machine)

    /// <summary>
    /// Emits an unstructured region as a while+switch state machine.
    /// Works on all GPU backends (Metal/OpenCL/CUDA/ROCm) without goto.
    /// </summary>
    private void EmitUnstructuredRegion(
        UnstructuredRegion region,
        CodePlacement placement)
    {
        int entryId = region.BlockIds[region.EntryBlock];

        // Initialize phis with external (pre-region) sources
        foreach (var block in region.Blocks)
            EmitRegionExternalPhiInits(block, region);

        context.WriteLine($"int _state = {entryId};");
        context.WriteLine("bool _done = false;");
        context.WriteLine("while (!_done)");
        context.OpenScope();
        context.WriteLine("switch (_state)");
        context.OpenScope();

        foreach (var block in region.Blocks)
        {
            int stateId = region.BlockIds[block];
            context.WriteLine($"case {stateId}:");
            context.OpenScope();
            EmitRegionBlock(block, placement);
            EmitRegionTransition(block, region);
            context.WriteLine("break;");
            context.CloseScope();
        }

        // Exit sentinel cases → _done = true
        foreach (var (_, sentinel) in region.ExitSentinels)
        {
            context.WriteLine($"case {sentinel}:");
            context.PushIndent();
            context.WriteLine("_done = true;");
            context.WriteLine("break;");
            context.PopIndent();
        }

        context.CloseScope(); // switch
        context.CloseScope(); // while
        context.WriteLine();
    }

    /// <summary>
    /// Emits a block's non-phi values within an unstructured region.
    /// </summary>
    private void EmitRegionBlock(BasicBlock block, CodePlacement placement)
    {
        var blockName = context.GetValueName(block);
        context.WriteLine($"// {blockName}");

        var placedBlock = placement.GetPlacedBlock(block);
        foreach (var value in placedBlock)
        {
            if (value is PhiValue) continue;
            EmitValue(value);
        }
    }

    /// <summary>
    /// Emits state transition logic for a block within an unstructured region.
    /// Handles unconditional, conditional, switch, and return termination kinds.
    /// </summary>
    private void EmitRegionTransition(
        BasicBlock block,
        UnstructuredRegion region)
    {
        switch (block.TerminationKind)
        {
            case BlockTerminationKind.Unconditional:
                {
                    var succ = block.Successors[0];
                    EmitPhiTransitions(block, succ, region);
                    context.WriteLine($"_state = {region.GetTargetState(succ)};");
                    break;
                }

            case BlockTerminationKind.Conditional:
                {
                    var view = block.AsConditionalView();
                    var condition = expressionEmitter.EmitExpression(view.Condition);
                    context.WriteLine($"if ({condition})");
                    context.OpenScope();
                    EmitPhiTransitions(block, view.TrueTarget, region);
                    context.WriteLine(
                        $"_state = {region.GetTargetState(view.TrueTarget)};");
                    context.CloseScope();
                    context.WriteLine("else");
                    context.OpenScope();
                    EmitPhiTransitions(block, view.FalseTarget, region);
                    context.WriteLine(
                        $"_state = {region.GetTargetState(view.FalseTarget)};");
                    context.CloseScope();
                    break;
                }

            case BlockTerminationKind.Switch:
                {
                    var view = block.AsSwitchView();
                    var condition = expressionEmitter.EmitExpression(view.Condition);
                    context.WriteLine($"switch ({condition})");
                    context.OpenScope();
                    for (int i = 0; i < view.NumCases; i++)
                    {
                        var target = view.GetCaseTarget(i);
                        context.WriteLine($"case {i}:");
                        context.PushIndent();
                        EmitPhiTransitions(block, target, region);
                        context.WriteLine(
                            $"_state = {region.GetTargetState(target)};");
                        context.WriteLine("break;");
                        context.PopIndent();
                    }
                    context.WriteLine("default:");
                    context.PushIndent();
                    EmitPhiTransitions(block, view.DefaultTarget, region);
                    context.WriteLine(
                        $"_state = {region.GetTargetState(view.DefaultTarget)};");
                    context.WriteLine("break;");
                    context.PopIndent();
                    context.CloseScope();
                    break;
                }

            case BlockTerminationKind.Return:
                {
                    var returnView = block.AsReturnView();
                    if (returnView.IsVoidReturn)
                        context.WriteLine("return;");
                    else
                    {
                        var retExpr =
                            expressionEmitter.EmitExpression(returnView.ReturnValue);
                        context.WriteLine($"return {retExpr};");
                    }
                    break;
                }
        }
    }

    /// <summary>
    /// Emits phi assignments for the transition edge source → target within
    /// an unstructured region.
    /// </summary>
    private void EmitPhiTransitions(
        BasicBlock source,
        BasicBlock target,
        UnstructuredRegion region)
    {
        // Only emit phis for blocks inside the region
        if (region.IsExit(target))
            return;

        var updates = new List<(PhiValue Phi, Value Incoming)>();
        foreach (var value in target.Values)
        {
            if (value is not PhiValue phi) continue;

            for (int i = 0; i < phi.NumArguments; i++)
            {
                if (phi.Sources[i] != source) continue;

                updates.Add((phi, phi.Arguments[i]));
            }
        }
        EmitPhiUpdates(updates);
    }

    /// <summary>
    /// Emits phi assignments for a transition edge from source to target
    /// in structured control flow. Unlike the region-specific variant, this
    /// has no region membership check.
    /// </summary>
    private void EmitStructuredPhiTransitions(BasicBlock source, BasicBlock target)
    {
        var updates = new List<(PhiValue Phi, Value Incoming)>();
        foreach (var value in target.PhiValues)
        {
            for (int i = 0; i < value.NumArguments; i++)
            {
                if (value.Sources[i] == source)
                    updates.Add((value, value.Arguments[i]));
            }
        }
        EmitPhiUpdates(updates);
    }

    /// <summary>
    /// Emits phi initial-value assignments for a loop header's phis,
    /// using values from sources outside the loop (pre-header edges).
    /// </summary>
    private void EmitLoopPhiInitializers(
        BasicBlock header,
        Loops<ReversePostOrder<BasicBlock>, Forwards>.Node loop,
        PhiValue? skipPhi = null)
    {
        foreach (var value in header.PhiValues)
        {
            if (value == skipPhi) continue;

            for (int i = 0; i < value.NumArguments; i++)
            {
                // Only emit for sources OUTSIDE the loop
                bool isInternal = false;
                foreach (var member in loop.AllMembers)
                {
                    if (member == value.Sources[i])
                    { isInternal = true; break; }
                }
                if (isInternal) continue;

                var phiVar = context.GetValueName(value);
                var incoming = expressionEmitter.EmitExpression(
                    value.Arguments[i]);
                context.WriteLine($"{phiVar} = {incoming};");
            }
        }
    }

    /// <summary>
    /// Emits initial assignments for phis in a block whose sources are outside
    /// the unstructured region. These run before the state machine loop.
    /// </summary>
    private void EmitRegionExternalPhiInits(
        BasicBlock block,
        UnstructuredRegion region)
    {
        foreach (var value in block.Values)
        {
            if (value is not PhiValue phi) continue;

            for (int i = 0; i < phi.NumArguments; i++)
            {
                if (region.BlockIds.ContainsKey(phi.Sources[i]))
                    continue;

                var phiVar = context.GetValueName(phi);
                var incoming = expressionEmitter.EmitExpression(phi.Arguments[i]);
                context.WriteLine($"{phiVar} = {incoming};");
            }
        }
    }

    #endregion

}
