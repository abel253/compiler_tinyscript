"""CLI entry point for the TinyScript Dynamic Language Compiler (Track C)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from codegen import CodeGenerator
from lexer import Lexer, LexerError
from parser import ParseError, Parser
from semantic import SemanticAnalyzer, SemanticError
from vm import RuntimeVMError, VirtualMachine


def print_symbol_table(analyzer: SemanticAnalyzer) -> None:
    """Display symbol table entries in a readable table."""
    print("\n=== PHASE 3: SYMBOL TABLE ===")
    if not analyzer.recorded_symbols:
        print("  (empty)")
        return
    print(f"  {'Variable':<15} {'Type':<10} {'Scope':<8} {'Line':<6}")
    print(f"  {'-' * 15} {'-' * 10} {'-' * 8} {'-' * 6}")
    for sym in analyzer.recorded_symbols:
        print(f"  {sym.name:<15} {sym.var_type:<10} {sym.scope_level:<8} {sym.line:<6}")


def compile_and_run(source_path: Path, trace_vm: bool = False) -> int:
    """Run Lexer, Parser, Semantic Analyzer, Code Generator, and VM on a file."""
    if not source_path.exists():
        print(f"Error: File not found -> {source_path}", file=sys.stderr)
        return 1

    source = source_path.read_text(encoding="utf-8")

    try:
        # Phase 1: Lexical Analysis
        lexer = Lexer(source)
        tokens = lexer.tokenize()
        print("=== PHASE 1: TOKENS ===")
        for tok in tokens:
            if tok.type.name != "EOF":
                print(f"  Line {tok.line:<2} Col {tok.column:<2} | {tok.type.name:<12} | {tok.lexeme!r}")

        # Phase 2: Syntax Analysis & AST
        parser = Parser(tokens)
        ast = parser.parse()
        print("\n=== PHASE 2: AST ===")
        print(f"  {ast}")

        # Phase 3: Semantic Analysis & Symbol Table
        analyzer = SemanticAnalyzer()
        analyzer.analyze(ast)
        print_symbol_table(analyzer)

        # Phase 4: Code Generation (TAC + Bytecode) & Execution
        codegen = CodeGenerator()
        instructions = codegen.generate(ast)

        print("\n=== PHASE 4A: THREE-ADDRESS CODE (TAC) ===")
        for line in codegen.tac_lines:
            print(f"  {line}")

        print("\n=== PHASE 4B: BYTECODE INSTRUCTIONS ===")
        for idx, inst in enumerate(instructions):
            print(f"  {inst.format(idx)}")

        print("\n=== EXECUTION OUTPUT ===")
        vm = VirtualMachine(trace=trace_vm)
        vm.run(instructions)
        return 0

    except (LexerError, ParseError, SemanticError, RuntimeVMError) as err:
        print(f"\nCompilation/Execution Failed:\n  {err}", file=sys.stderr)
        return 1


def main() -> int:
    arg_parser = argparse.ArgumentParser(
        description="TinyScript Dynamic Language Compiler (Group 3 - Track C)"
    )
    arg_parser.add_argument("file", type=Path, help="Path to the .tiny source file")
    arg_parser.add_argument(
        "--trace", action="store_true", help="Print stack/PC trace during VM execution"
    )
    args = arg_parser.parse_args()
    return compile_and_run(args.file, trace_vm=args.trace)


if __name__ == "__main__":
    raise SystemExit(main())
