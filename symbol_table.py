"""Symbol table implementation for TinyScript (Track C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class Symbol:
    """Represents a variable entry in the symbol table."""

    name: str
    var_type: str  # e.g., "int", "float", "str", "bool", "list", "any"
    scope_level: int
    line: int
    initialized: bool = True


class SymbolTable:
    """Scoped symbol table for tracking declared variables and inferred types."""

    def __init__(self) -> None:
        self._scopes: List[Dict[str, Symbol]] = [{}]

    @property
    def current_scope_level(self) -> int:
        """Return current nesting depth (0 is global scope)."""
        return len(self._scopes) - 1

    def enter_scope(self) -> None:
        """Push a new nested scope (e.g., entering if/else or while block)."""
        self._scopes.append({})

    def exit_scope(self) -> None:
        """Pop the innermost scope when leaving a block."""
        if len(self._scopes) > 1:
            self._scopes.pop()

    def define(self, name: str, var_type: str, line: int) -> Symbol:
        """Define or update a variable in the current scope."""
        scope = self._scopes[-1]
        symbol = Symbol(
            name=name,
            var_type=var_type,
            scope_level=self.current_scope_level,
            line=line,
            initialized=True,
        )
        scope[name] = symbol
        return symbol

    def resolve(self, name: str) -> Optional[Symbol]:
        """Look up a variable from innermost scope outward to global scope."""
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        return None

    def assign(self, name: str, var_type: str, line: int) -> Optional[Symbol]:
        """Update an existing variable's dynamic type; returns None if undeclared."""
        symbol = self.resolve(name)
        if symbol is None:
            return None
        symbol.var_type = var_type
        symbol.initialized = True
        return symbol

    def all_symbols(self) -> List[Symbol]:
        """Return all recorded symbols across scopes for inspection/printing."""
        collected: List[Symbol] = []
        for scope in self._scopes:
            collected.extend(scope.values())
        return collected
