"""Abstract Syntax Tree (AST) node definitions for TinyScript (Track C)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(kw_only=True)
class ASTNode:
    """Base class for all AST nodes."""

    line: int = 0
    column: int = 0


# --- Expressions ---


@dataclass
class Expr(ASTNode):
    """Base class for expressions."""


@dataclass
class LiteralExpr(Expr):
    """Literal value: int, float, str, or bool."""

    value: object


@dataclass
class IdentifierExpr(Expr):
    """Variable reference."""

    name: str


@dataclass
class ListLiteralExpr(Expr):
    """List literal expression, e.g., [1, 2, 'a']."""

    elements: List[Expr] = field(default_factory=list)


@dataclass
class IndexExpr(Expr):
    """Indexing expression, e.g., arr[0]."""

    target: Expr = field(default_factory=lambda: LiteralExpr(value=None))
    index: Expr = field(default_factory=lambda: LiteralExpr(value=0))


@dataclass
class CallExpr(Expr):
    """Built-in function call, e.g., len(arr) or append(arr, val)."""

    callee: str = ""
    args: List[Expr] = field(default_factory=list)


@dataclass
class UnaryExpr(Expr):
    """Unary operator expression, e.g., -x or !flag."""

    op: str = ""
    operand: Expr = field(default_factory=lambda: LiteralExpr(value=0))


@dataclass
class BinaryExpr(Expr):
    """Binary operator expression, e.g., a + b, x < 10."""

    left: Expr = field(default_factory=lambda: LiteralExpr(value=0))
    op: str = ""
    right: Expr = field(default_factory=lambda: LiteralExpr(value=0))


# --- Statements ---


@dataclass
class Stmt(ASTNode):
    """Base class for statements."""


@dataclass
class AssignStmt(Stmt):
    """Variable declaration/assignment: let x = expr or x = expr."""

    name: str = ""
    value: Expr = field(default_factory=lambda: LiteralExpr(value=0))
    is_declaration: bool = False


@dataclass
class IndexAssignStmt(Stmt):
    """Index assignment: arr[i] = expr."""

    target: Expr = field(default_factory=lambda: LiteralExpr(value=0))
    index: Expr = field(default_factory=lambda: LiteralExpr(value=0))
    value: Expr = field(default_factory=lambda: LiteralExpr(value=0))


@dataclass
class PrintStmt(Stmt):
    """Print statement: print(expr)."""

    value: Expr = field(default_factory=lambda: LiteralExpr(value=0))


@dataclass
class IfStmt(Stmt):
    """Conditional statement: if cond { ... } else { ... }."""

    condition: Expr = field(default_factory=lambda: LiteralExpr(value=False))
    then_body: List[Stmt] = field(default_factory=list)
    else_body: Optional[List[Stmt]] = None


@dataclass
class WhileStmt(Stmt):
    """Loop statement: while cond { ... }."""

    condition: Expr = field(default_factory=lambda: LiteralExpr(value=False))
    body: List[Stmt] = field(default_factory=list)


@dataclass
class ExprStmt(Stmt):
    """Standalone expression statement, e.g., append(nums, 4)."""

    expr: Expr = field(default_factory=lambda: LiteralExpr(value=0))


@dataclass
class Program(ASTNode):
    """Root AST node containing all top-level statements."""

    statements: List[Stmt] = field(default_factory=list)
