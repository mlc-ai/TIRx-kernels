# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Validate the pre-lowering IR contract for low-level TIRx kernels."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from tvm_ffi import structural_visit

import tvm_tirx
from tvm_tirx import tirx

_FORBIDDEN_SCOPE_ROOTS = ("global", "shared")
_ADDRESS_OF_OP = "tirx.address_of"
_FUNC_CALL_OP = "tirx.cuda.func_call"
_SETMAXNREG_OP = "tirx.ptx.setmaxnreg"


def _is_forbidden_scope(scope: str) -> bool:
    return any(scope == root or scope.startswith(f"{root}.") for root in _FORBIDDEN_SCOPE_ROOTS)


def _node_name(node: Any) -> str:
    return type(node).__name__.removesuffix("Node")


def _span_text(node: Any) -> str | None:
    span = getattr(node, "loc", None)
    if span is None or isinstance(span, tvm_tirx.ir.UnknownLoc):
        return None

    source_name = getattr(span, "source_name", None)
    source = getattr(source_name, "name", None)
    line = getattr(span, "start_line", None)
    column = getattr(span, "start_column", None)
    end_line = getattr(span, "end_line", None)
    end_column = getattr(span, "end_column", None)
    if source is not None and line is not None and column is not None:
        start = f"{source}:{line}:{column}"
        if end_line is not None and end_column is not None:
            return f"{start}-{end_line}:{end_column}"
        return start
    return str(span)


@dataclass(frozen=True)
class LowLevelIRFinding:
    """One observable contract finding in a particular TIRx function."""

    function: str
    kind: str
    node_type: str
    scope: str | None
    callee: str | None
    span: str | None


@dataclass(frozen=True)
class LowLevelIRReport:
    """Structured result of inspecting one kernel return value."""

    checked_functions: tuple[str, ...]
    violations: tuple[LowLevelIRFinding, ...]
    func_calls: tuple[LowLevelIRFinding, ...]
    address_only_loads: tuple[LowLevelIRFinding, ...]

    @property
    def ok(self) -> bool:
        """Whether every visited function satisfies the low-level IR contract."""
        return not self.violations

    def summary(self) -> str:
        """Return a compact human-readable result."""
        address_count = len(self.address_only_loads)
        func_call_count = len(self.func_calls)
        if self.ok:
            return (
                f"low-level IR contract passed for {len(self.checked_functions)} function(s); "
                f"recorded {func_call_count} func_call(s) and "
                f"{address_count} address-only load(s)"
            )

        lines = [
            f"low-level IR contract failed with {len(self.violations)} violation(s) "
            f"across {len(self.checked_functions)} function(s); "
            f"recorded {func_call_count} func_call(s) and "
            f"{address_count} address-only load(s)"
        ]
        for finding in self.violations:
            scope = f", scope={finding.scope}" if finding.scope is not None else ""
            callee = f", callee={finding.callee}" if finding.callee is not None else ""
            span = f", span={finding.span}" if finding.span is not None else ""
            lines.append(
                f"- {finding.function}: {finding.kind} ({finding.node_type}{scope}{callee}{span})"
            )
        return "\n".join(lines)


class LowLevelIRContractError(ValueError):
    """Raised when pre-lowering TIRx violates the low-level IR contract."""

    def __init__(self, report: LowLevelIRReport):
        self.report = report
        super().__init__(report.summary())


class _LowLevelIRInspector:
    """Collect forbidden operations from one pre-lowering ``Function`` body."""

    def __init__(self, function: str, allowed_func_calls: frozenset[str]):
        self.function = function
        self.allowed_func_calls = allowed_func_calls
        self.violations: list[LowLevelIRFinding] = []
        self.func_calls: list[LowLevelIRFinding] = []
        self.address_only_loads: list[LowLevelIRFinding] = []
        self.setmaxnreg_calls: list[LowLevelIRFinding] = []
        self.has_min_blocks_per_sm = False
        # Python code that uses a value twice gives an expression that shares the node.
        # Visiting it once per use takes exponential time in a chain of such values.
        self._visited: set[Any] = set()

    def __call__(self, body: tvm_tirx.ir.Stmt) -> None:
        structural_visit(
            body,
            [
                (tvm_tirx.ir.TensorLoad, self._once(self._visit_load)),
                (tvm_tirx.ir.TensorStore, self._visit_store),
                (tvm_tirx.ir.Call, self._once(self._visit_call)),
                (tvm_tirx.ir.RegionStmt, self._visit_region),
                (tvm_tirx.ir.Expr, self._once(lambda op, visitor: visitor.default_visit(op))),
            ],
        )

    def _once(self, visit: Any) -> Any:
        """Skip a node that this function already visited, which has the same findings."""

        def visit_once(op: Any, visitor: Any) -> None:
            if op not in self._visited:
                self._visited.add(op)
                visit(op, visitor)

        return visit_once

    def _visit_region(self, op, visitor):
        kernel_attrs = op.attrs.get("cuda.kernel_attrs", {})
        if kernel_attrs.get("min_blocks_per_sm", 0):
            self.has_min_blocks_per_sm = True
        visitor.default_visit(op)

    def _finding(
        self, node: Any, kind: str, scope: str | None = None, callee: str | None = None
    ) -> LowLevelIRFinding:
        return LowLevelIRFinding(
            function=self.function,
            kind=kind,
            node_type=_node_name(node),
            scope=scope,
            callee=callee,
            span=_span_text(node),
        )

    def _visit_load(self, op: tvm_tirx.ir.TensorLoad, visitor: Any) -> None:
        scope = str(op.source.scope())
        if _is_forbidden_scope(scope):
            self.violations.append(self._finding(op, "buffer_load", scope))
        for index in op.indices:
            visitor.visit(index)

    def _visit_store(self, op: tvm_tirx.ir.TensorStore, visitor: Any) -> None:
        scope = str(op.dest.scope())
        if _is_forbidden_scope(scope):
            self.violations.append(self._finding(op, "buffer_store", scope))
        visitor.visit(op.value)
        for index in op.indices:
            visitor.visit(index)

    def _visit_call(self, op: tvm_tirx.ir.Call, visitor: Any) -> None:
        op_name = getattr(op.op, "name", None)
        if (
            isinstance(op.op, tvm_tirx.ir.Op)
            and op.op.has_attr("FTileOpDispatch")
            and op.op.get_attr("FTileOpDispatch") is not None
        ):
            self.violations.append(self._finding(op, "tile_op", callee=op_name))
        if op_name == _SETMAXNREG_OP:
            self.setmaxnreg_calls.append(self._finding(op, "setmaxnreg_without_min_blocks_per_sm"))
        if op_name == _FUNC_CALL_OP:
            callee = str(getattr(op.args[0], "value", op.args[0])) if op.args else "<missing>"
            finding = self._finding(op, "func_call", callee=callee)
            self.func_calls.append(finding)
            if callee not in self.allowed_func_calls:
                self.violations.append(finding)
        if op_name == _ADDRESS_OF_OP and len(op.args) == 1:
            addressed = op.args[0]
            if isinstance(addressed, tvm_tirx.ir.TensorLoad):
                scope = str(addressed.source.scope())
                if _is_forbidden_scope(scope):
                    self.address_only_loads.append(
                        self._finding(addressed, "address_only_buffer_load", scope)
                    )
                # The TensorLoad is pointer syntax rather than a memory read.  Its
                # indices are still expressions, and any loads inside them remain
                # real accesses that must be checked normally.
                for index in addressed.indices:
                    visitor.visit(index)
                return
        visitor.default_visit(op)


def _global_name(global_var: Any) -> str:
    return str(getattr(global_var, "name_hint", global_var))


def _iter_functions(value: Any, path: str = "root") -> Iterator[tuple[str, tirx.Function]]:
    if isinstance(value, tirx.Function):
        yield path, value
        return

    if isinstance(value, tvm_tirx.IRModule):
        for global_var, base_func in value.functions.items():
            function_path = f"{path}.{_global_name(global_var)}"
            if not isinstance(base_func, tirx.Function):
                raise TypeError(
                    f"{function_path} is {_node_name(base_func)}, expected tvm_tirx.tirx.Function"
                )
            yield function_path, base_func
        return

    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _iter_functions(item, f"{path}[{key!r}]")
        return

    if isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _iter_functions(item, f"{path}[{index}]")
        return

    raise TypeError(
        f"{path} is {_node_name(value)}, expected a TIRx Function, IRModule, "
        "or a list/tuple/dict containing them"
    )


def inspect_low_level_ir(
    value: Any, *, allowed_func_calls: frozenset[str] | set[str] | tuple[str, ...] = ()
) -> LowLevelIRReport:
    """Inspect a public ``get_kernel`` return value without lowering it.

    ``value`` may be a TIRx ``Function``, ``IRModule``, or nested list, tuple,
    or mapping containing those objects.  Direct ``tirx.address_of`` operands
    are reported separately and do not count as memory reads.
    """
    checked_functions: list[str] = []
    violations: list[LowLevelIRFinding] = []
    func_calls: list[LowLevelIRFinding] = []
    address_only_loads: list[LowLevelIRFinding] = []
    allowed_func_calls = frozenset(allowed_func_calls)

    for path, prim_func in _iter_functions(value):
        checked_functions.append(path)
        visitor = _LowLevelIRInspector(path, allowed_func_calls)
        visitor(prim_func.body)
        if visitor.setmaxnreg_calls and not visitor.has_min_blocks_per_sm:
            visitor.violations.extend(visitor.setmaxnreg_calls)
        violations.extend(visitor.violations)
        func_calls.extend(visitor.func_calls)
        address_only_loads.extend(visitor.address_only_loads)

    if not checked_functions:
        raise TypeError("root must contain at least one TIRx Function")

    return LowLevelIRReport(
        checked_functions=tuple(checked_functions),
        violations=tuple(violations),
        func_calls=tuple(func_calls),
        address_only_loads=tuple(address_only_loads),
    )


def check_low_level_ir(
    value: Any, *, allowed_func_calls: frozenset[str] | set[str] | tuple[str, ...] = ()
) -> LowLevelIRReport:
    """Return a report for valid IR, or raise ``LowLevelIRContractError``."""
    report = inspect_low_level_ir(value, allowed_func_calls=allowed_func_calls)
    if not report.ok:
        raise LowLevelIRContractError(report)
    return report


__all__ = [
    "LowLevelIRContractError",
    "LowLevelIRFinding",
    "LowLevelIRReport",
    "check_low_level_ir",
    "inspect_low_level_ir",
]
