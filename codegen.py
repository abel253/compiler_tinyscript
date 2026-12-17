"""Bytecode & Three-Address Code (TAC) generator for TinyScript (Track C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ast_nodes import (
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


@dataclass(frozen=True)
class Instruction:
    """Single bytecode instruction."""

    op: str
    arg: object = None

    def format(self, index: int) -> str:
        if self.arg is None:
            return f"{index:04d}: {self.op}"
        return f"{index:04d}: {self.op} {self.arg!r}"


class CodeGenerator:
    """Compiles a TinyScript Program AST into stack-based bytecode instructions."""

    def __init__(self) -> None:
        self.instructions: List[Instruction] = []
        self.tac_lines: List[str] = []
        self._temp_counter = 0
        self._label_counter = 0

    def _emit(self, op: str, arg: object = None) -> int:
        idx = len(self.instructions)
        self.instructions.append(Instruction(op=op, arg=arg))
        return idx

    def _patch_jump(self, instr_index: int, target: int) -> None:
        inst = self.instructions[instr_index]
        self.instructions[instr_index] = Instruction(op=inst.op, arg=target)

    def _new_temp(self) -> str:
        self._temp_counter += 1
        return f"t{self._temp_counter}"

    def _new_label(self, prefix: str = "L") -> str:
        self._label_counter += 1
        return f"{prefix}_{self._label_counter}"

    def generate(self, program: Program) -> List[Instruction]:
        """Generate bytecode and readable TAC from AST."""
        self.instructions = []
        self.tac_lines = []
        self._temp_counter = 0
        self._label_counter = 0

        for stmt in program.statements:
            self._gen_stmt(stmt)

        self._emit("HALT")
        self.tac_lines.append("HALT")
        return self.instructions

    def _gen_stmt(self, stmt: Stmt) -> None:
        if isinstance(stmt, AssignStmt):
            val_place = self._gen_expr(stmt.value)
            self._emit("STORE", stmt.name)
            self.tac_lines.append(f"{stmt.name} = {val_place}")

        elif isinstance(stmt, IndexAssignStmt):
            target_place = self._gen_expr(stmt.target)
            idx_place = self._gen_expr(stmt.index)
            val_place = self._gen_expr(stmt.value)
            self._emit("STORE_INDEX")
            self.tac_lines.append(f"{target_place}[{idx_place}] = {val_place}")

        elif isinstance(stmt, PrintStmt):
            val_place = self._gen_expr(stmt.value)
            self._emit("PRINT")
            self.tac_lines.append(f"print {val_place}")

        elif isinstance(stmt, ExprStmt):
            place = self._gen_expr(stmt.expr)
            self._emit("POP")
            self.tac_lines.append(f"_ = {place}")

        elif isinstance(stmt, IfStmt):
            else_label = self._new_label("ELSE")
            end_label = self._new_label("ENDIF")

            cond_place = self._gen_expr(stmt.condition)
            jump_to_else = self._emit("JUMP_IF_FALSE", 0)
            self.tac_lines.append(f"ifFalse {cond_place} goto {else_label}")

            for s in stmt.then_body:
                self._gen_stmt(s)

            if stmt.else_body is not None:
                jump_to_end = self._emit("JUMP", 0)
                self.tac_lines.append(f"goto {end_label}")
                else_target = len(self.instructions)
                self._patch_jump(jump_to_else, else_target)
                self.tac_lines.append(f"{else_label}:")

                for s in stmt.else_body:
                    self._gen_stmt(s)

                end_target = len(self.instructions)
                self._patch_jump(jump_to_end, end_target)
                self.tac_lines.append(f"{end_label}:")
            else:
                else_target = len(self.instructions)
                self._patch_jump(jump_to_else, else_target)
                self.tac_lines.append(f"{else_label}:")

        elif isinstance(stmt, WhileStmt):
            loop_start = len(self.instructions)
            start_label = self._new_label("WHILE_START")
            end_label = self._new_label("WHILE_END")
            self.tac_lines.append(f"{start_label}:")

            cond_place = self._gen_expr(stmt.condition)
            exit_jump = self._emit("JUMP_IF_FALSE", 0)
            self.tac_lines.append(f"ifFalse {cond_place} goto {end_label}")

            for s in stmt.body:
                self._gen_stmt(s)

            self._emit("JUMP", loop_start)
            self.tac_lines.append(f"goto {start_label}")

            end_target = len(self.instructions)
            self._patch_jump(exit_jump, end_target)
            self.tac_lines.append(f"{end_label}:")

    def _gen_expr(self, expr: Expr) -> str:
        if isinstance(expr, LiteralExpr):
            self._emit("PUSH_CONST", expr.value)
            t = self._new_temp()
            self.tac_lines.append(f"{t} = {expr.value!r}")
            return t

        if isinstance(expr, IdentifierExpr):
            self._emit("LOAD", expr.name)
            return expr.name

        if isinstance(expr, ListLiteralExpr):
            for elem in expr.elements:
                self._gen_expr(elem)
            self._emit("BUILD_LIST", len(expr.elements))
            t = self._new_temp()
            self.tac_lines.append(f"{t} = list(len={len(expr.elements)})")
            return t

        if isinstance(expr, IndexExpr):
            target_p = self._gen_expr(expr.target)
            idx_p = self._gen_expr(expr.index)
            self._emit("LOAD_INDEX")
            t = self._new_temp()
            self.tac_lines.append(f"{t} = {target_p}[{idx_p}]")
            return t

        if isinstance(expr, CallExpr):
            arg_places = [self._gen_expr(arg) for arg in expr.args]
            self._emit("CALL", (expr.callee, len(expr.args)))
            t = self._new_temp()
            self.tac_lines.append(f"{t} = {expr.callee}({', '.join(arg_places)})")
            return t

        if isinstance(expr, UnaryExpr):
            op_p = self._gen_expr(expr.operand)
            op_map = {"-": "NEG", "!": "NOT"}
            self._emit(op_map[expr.op])
            t = self._new_temp()
            self.tac_lines.append(f"{t} = {expr.op}{op_p}")
            return t

        if isinstance(expr, BinaryExpr):
            left_p = self._gen_expr(expr.left)
            right_p = self._gen_expr(expr.right)
            op_map = {
                "+": "ADD",
                "-": "SUB",
                "*": "MUL",
                "/": "DIV",
                "==": "EQ",
                "!=": "NEQ",
                "<": "LT",
                "<=": "LTE",
                ">": "GT",
                ">=": "GTE",
                "&&": "AND",
                "||": "OR",
            }
            self._emit(op_map[expr.op])
            t = self._new_temp()
            self.tac_lines.append(f"{t} = {left_p} {expr.op} {right_p}")
            return t

        raise RuntimeError(f"Unhandled expression in codegen: {type(expr).__name__}")
