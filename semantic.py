
"""Semantic analyzer for TinyScript (Track C)."""

from __future__ import annotations

from typing import List

from ast_nodes import (
    ASTNode,
    AssignStmt,
    BinaryExpr,
    CallExpr,
    Expr,
    ExprStmt,
    IdentifierExpr,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    ListLiteralExpr,
    LiteralExpr,
    PrintStmt,
    Program,
    Stmt,
    UnaryExpr,
    WhileStmt,
)
from symbol_table import SymbolTable


class SemanticError(Exception):
    """Raised when a semantic or type rule is violated."""

    def __init__(self, message: str, line: int = 0, column: int = 0) -> None:
        loc = f"Line {line}, Col {column}: " if line else ""
        super().__init__(f"[Semantic Error] {loc}{message}")
        self.line = line
        self.column = column


class SemanticAnalyzer:
    """Walks the AST, populates the symbol table, and validates types/operations."""

    def __init__(self) -> None:
        self.symbol_table = SymbolTable()
        self.recorded_symbols = []

    def analyze(self, program: Program) -> SymbolTable:
        """Run semantic analysis over a parsed Program AST."""
        self.symbol_table = SymbolTable()
        self.recorded_symbols = []

        for stmt in program.statements:
            self._visit_stmt(stmt)

        # Keep a snapshot of global/outer symbols for reporting
        self.recorded_symbols = list(self.symbol_table.all_symbols())
        return self.symbol_table

    def _record_snapshot(
        self, name: str, var_type: str, scope_level: int, line: int
    ) -> None:
        from symbol_table import Symbol

        self.recorded_symbols.append(
            Symbol(
                name=name,
                var_type=var_type,
                scope_level=scope_level,
                line=line,
            )
        )

    def _visit_stmt(self, stmt: Stmt) -> None:
        if isinstance(stmt, AssignStmt):
            val_type = self._visit_expr(stmt.value)

            if stmt.is_declaration:
                sym = self.symbol_table.define(
                    stmt.name, val_type, stmt.line
                )
                self._record_snapshot(
                    sym.name, sym.var_type, sym.scope_level, stmt.line
                )
            else:
                sym = self.symbol_table.assign(
                    stmt.name, val_type, stmt.line
                )

                if sym is None:
                    raise SemanticError(
                        f"Variable '{stmt.name}' assigned before being declared with 'let'.",
                        stmt.line,
                        stmt.column,
                    )

                self._record_snapshot(
                    sym.name, sym.var_type, sym.scope_level, stmt.line
                )

        elif isinstance(stmt, IndexAssignStmt):
            target_type = self._visit_expr(stmt.target)
            index_type = self._visit_expr(stmt.index)
            val_type = self._visit_expr(stmt.value)

            if target_type not in ("list", "any"):
                raise SemanticError(
                    f"Cannot index-assign into type '{target_type}'; expected 'list'.",
                    stmt.line,
                    stmt.column,
                )

            if index_type not in ("int", "any"):
                raise SemanticError(
                    f"List index must be 'int', got '{index_type}'.",
                    stmt.line,
                    stmt.column,
                )

            _ = val_type

        elif isinstance(stmt, PrintStmt):
            self._visit_expr(stmt.value)

        elif isinstance(stmt, ExprStmt):
            self._visit_expr(stmt.expr)

        elif isinstance(stmt, IfStmt):
            cond_type = self._visit_expr(stmt.condition)
            self._validate_condition(cond_type, stmt.condition)

            self.symbol_table.enter_scope()

            for s in stmt.then_body:
                self._visit_stmt(s)

            self.symbol_table.exit_scope()

            if stmt.else_body is not None:
                self.symbol_table.enter_scope()

                for s in stmt.else_body:
                    self._visit_stmt(s)

                self.symbol_table.exit_scope()

        elif isinstance(stmt, WhileStmt):
            cond_type = self._visit_expr(stmt.condition)
            self._validate_condition(cond_type, stmt.condition)

            self.symbol_table.enter_scope()

            for s in stmt.body:
                self._visit_stmt(s)

            self.symbol_table.exit_scope()

        else:
            raise SemanticError(
                f"Unsupported statement node: {type(stmt).__name__}",
                stmt.line,
                stmt.column,
            )

    def _validate_condition(self, cond_type: str, node: ASTNode) -> None:
        if cond_type not in (
            "bool", "int", "float", "str", "list", "any"
        ):
            raise SemanticError(
                f"Invalid condition type '{cond_type}'.",
                node.line,
                node.column,
            )

    def _visit_expr(self, expr: Expr) -> str:
        if isinstance(expr, LiteralExpr):
            val = expr.value

            if isinstance(val, bool):
                return "bool"

            if isinstance(val, int):
                return "int"

            if isinstance(val, float):
                return "float"

            if isinstance(val, str):
                return "str"

            return "any"

        if isinstance(expr, IdentifierExpr):
            sym = self.symbol_table.resolve(expr.name)

            if sym is None:
                raise SemanticError(
                    f"Undeclared variable '{expr.name}'.",
                    expr.line,
                    expr.column,
                )

            return sym.var_type

        if isinstance(expr, ListLiteralExpr):
            for elem in expr.elements:
                self._visit_expr(elem)

            return "list"

        if isinstance(expr, IndexExpr):
            target_type = self._visit_expr(expr.target)
            index_type = self._visit_expr(expr.index)

            if index_type not in ("int", "any"):
                raise SemanticError(
                    f"Index must be 'int', got '{index_type}'.",
                    expr.line,
                    expr.column,
                )

            if target_type == "list":
                return "any"

            if target_type == "str":
                return "str"

            if target_type == "any":
                return "any"

            raise SemanticError(
                f"Type '{target_type}' is not indexable.",
                expr.line,
                expr.column,
            )

        if isinstance(expr, CallExpr):
            return self._visit_call(expr)

        if isinstance(expr, UnaryExpr):
            operand_type = self._visit_expr(expr.operand)

            if expr.op == "-":
                if operand_type not in ("int", "float", "any"):
                    raise SemanticError(
                        f"Unary '-' cannot be applied to type '{operand_type}'.",
                        expr.line,
                        expr.column,
                    )

                return operand_type

            if expr.op == "!":
                return "bool"

            raise SemanticError(
                f"Unknown unary operator '{expr.op}'.",
                expr.line,
                expr.column,
            )

        if isinstance(expr, BinaryExpr):
            return self._visit_binary(expr)

        raise SemanticError(
            f"Unsupported expression node: {type(expr).__name__}",
            expr.line,
            expr.column,
        )

    def _visit_call(self, call: CallExpr) -> str:
        arg_types: List[str] = [
            self._visit_expr(arg) for arg in call.args
        ]

        # len(value): returns the length of a list or string
        if call.callee == "len":
            if len(arg_types) != 1:
                raise SemanticError(
                    f"'len()' expects exactly 1 argument, got {len(arg_types)}.",
                    call.line,
                    call.column,
                )

            if arg_types[0] not in ("list", "str", "any"):
                raise SemanticError(
                    f"'len()' does not support type '{arg_types[0]}'.",
                    call.line,
                    call.column,
                )

            return "int"

        # append(list, item): adds an item to a list
        if call.callee == "append":
            if len(arg_types) != 2:
                raise SemanticError(
                    f"'append(list, item)' expects exactly 2 arguments, got {len(arg_types)}.",
                    call.line,
                    call.column,
                )

            if arg_types[0] not in ("list", "any"):
                raise SemanticError(
                    f"First argument of 'append()' must be 'list', got '{arg_types[0]}'.",
                    call.line,
                    call.column,
                )

            return "list"

        # str(value): converts a value into a string
        if call.callee == "str":
            if len(arg_types) != 1:
                raise SemanticError(
                    f"'str()' expects exactly 1 argument, got {len(arg_types)}.",
                    call.line,
                    call.column,
                )

            return "str"

        raise SemanticError(
            f"Unknown built-in function '{call.callee}'.",
            call.line,
            call.column,
        )

    def _visit_binary(self, expr: BinaryExpr) -> str:
        left_t = self._visit_expr(expr.left)
        right_t = self._visit_expr(expr.right)
        op = expr.op

        if op in ("==", "!="):
            return "bool"

        if op in ("&&", "||"):
            return "bool"

        if op in ("<", "<=", ">", ">="):
            numeric = {"int", "float", "any"}

            if left_t not in numeric or right_t not in numeric:
                raise SemanticError(
                    f"Comparison '{op}' requires numeric operands, got '{left_t}' and '{right_t}'.",
                    expr.line,
                    expr.column,
                )

            return "bool"

        if op == "+":
            if left_t == "str" or right_t == "str":
                if (
                    left_t not in ("str", "any")
                    or right_t not in ("str", "any")
                ):
                    raise SemanticError(
                        f"Cannot concatenate 'str' with '{right_t if left_t == 'str' else left_t}'.",
                        expr.line,
                        expr.column,
                    )

                return "str"

            if left_t == "list" or right_t == "list":
                if (
                    left_t not in ("list", "any")
                    or right_t not in ("list", "any")
                ):
                    raise SemanticError(
                        f"Cannot concatenate 'list' with '{right_t if left_t == 'list' else left_t}'.",
                        expr.line,
                        expr.column,
                    )

                return "list"

            if (
                left_t in ("int", "float", "any")
                and right_t in ("int", "float", "any")
            ):
                if "float" in (left_t, right_t):
                    return "float"

                if "any" in (left_t, right_t):
                    return "any"

                return "int"

            raise SemanticError(
                f"Unsupported '+' operands: '{left_t}' and '{right_t}'.",
                expr.line,
                expr.column,
            )

        if op in ("-", "*", "/"):
            numeric = {"int", "float", "any"}

            if left_t not in numeric or right_t not in numeric:
                raise SemanticError(
                    f"Operator '{op}' requires numeric operands, got '{left_t}' and '{right_t}'.",
                    expr.line,
                    expr.column,
                )

            if op == "/" or "float" in (left_t, right_t):
                return "float"

            if "any" in (left_t, right_t):
                return "any"

            return "int"

        raise SemanticError(
            f"Unknown binary operator '{op}'.",
            expr.line,
            expr.column,
        )
