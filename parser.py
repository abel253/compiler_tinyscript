"""Recursive-descent parser for TinyScript (Track C)."""

from __future__ import annotations

from typing import List, Optional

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
from lexer import Token, TokenType


class ParseError(Exception):
    """Raised when a syntax error is detected during parsing."""

    def __init__(self, message: str, token: Token) -> None:
        super().__init__(
            f"[Parse Error] Line {token.line}, Col {token.column} near '{token.lexeme}': {message}"
        )
        self.token = token


class Parser:
    """Builds an Abstract Syntax Tree from a list of tokens."""

    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.current = 0

    def _peek(self, offset: int = 0) -> Token:
        idx = self.current + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def _previous(self) -> Token:
        return self.tokens[max(0, self.current - 1)]

    def _is_at_end(self) -> bool:
        return self._peek().type == TokenType.EOF

    def _check(self, token_type: TokenType) -> bool:
        return not self._is_at_end() and self._peek().type == token_type

    def _advance(self) -> Token:
        if not self._is_at_end():
            self.current += 1
        return self._previous()

    def _match(self, *types: TokenType) -> bool:
        for t in types:
            if self._check(t):
                self._advance()
                return True
        return False

    def _consume(self, token_type: TokenType, message: str) -> Token:
        if self._check(token_type):
            return self._advance()
        raise ParseError(message, self._peek())

    def _consume_optional_semicolon(self) -> None:
        while self._match(TokenType.SEMICOLON):
            pass

    def parse(self) -> Program:
        """Parse all statements until EOF."""
        statements: List[Stmt] = []
        self._consume_optional_semicolon()
        while not self._is_at_end():
            statements.append(self._statement())
            self._consume_optional_semicolon()
        first = self.tokens[0] if self.tokens else Token(TokenType.EOF, "", None, 1, 1)
        return Program(statements=statements, line=first.line, column=first.column)

    def _block(self) -> List[Stmt]:
        self._consume(TokenType.LBRACE, "Expected '{' to start block.")
        stmts: List[Stmt] = []
        self._consume_optional_semicolon()
        while not self._check(TokenType.RBRACE) and not self._is_at_end():
            stmts.append(self._statement())
            self._consume_optional_semicolon()
        self._consume(TokenType.RBRACE, "Expected '}' to close block.")
        return stmts

    def _statement(self) -> Stmt:
        tok = self._peek()

        if self._match(TokenType.LET):
            name_tok = self._consume(TokenType.IDENT, "Expected variable name after 'let'.")
            self._consume(TokenType.ASSIGN, "Expected '=' after variable name.")
            val_expr = self._expression()
            return AssignStmt(
                name=name_tok.lexeme,
                value=val_expr,
                is_declaration=True,
                line=tok.line,
                column=tok.column,
            )

        if self._match(TokenType.PRINT):
            self._consume(TokenType.LPAREN, "Expected '(' after 'print'.")
            expr = self._expression()
            self._consume(TokenType.RPAREN, "Expected ')' after print argument.")
            return PrintStmt(value=expr, line=tok.line, column=tok.column)

        if self._match(TokenType.IF):
            self._consume(TokenType.LPAREN, "Expected '(' after 'if'.")
            cond = self._expression()
            self._consume(TokenType.RPAREN, "Expected ')' after if condition.")
            then_body = self._block()
            else_body: Optional[List[Stmt]] = None
            if self._match(TokenType.ELSE):
                if self._check(TokenType.IF):
                    else_body = [self._statement()]
                else:
                    else_body = self._block()
            return IfStmt(
                condition=cond,
                then_body=then_body,
                else_body=else_body,
                line=tok.line,
                column=tok.column,
            )

        if self._match(TokenType.WHILE):
            self._consume(TokenType.LPAREN, "Expected '(' after 'while'.")
            cond = self._expression()
            self._consume(TokenType.RPAREN, "Expected ')' after while condition.")
            body = self._block()
            return WhileStmt(condition=cond, body=body, line=tok.line, column=tok.column)

        # Assignment or index assignment or expression statement
        expr = self._expression()

        if self._match(TokenType.ASSIGN):
            rhs = self._expression()
            if isinstance(expr, IdentifierExpr):
                return AssignStmt(
                    name=expr.name,
                    value=rhs,
                    is_declaration=False,
                    line=tok.line,
                    column=tok.column,
                )
            if isinstance(expr, IndexExpr):
                return IndexAssignStmt(
                    target=expr.target,
                    index=expr.index,
                    value=rhs,
                    line=tok.line,
                    column=tok.column,
                )
            raise ParseError("Invalid assignment target.", tok)

        return ExprStmt(expr=expr, line=tok.line, column=tok.column)

    def _expression(self) -> Expr:
        return self._or()

    def _or(self) -> Expr:
        expr = self._and()
        while self._match(TokenType.OR):
            op = self._previous().lexeme
            right = self._and()
            expr = BinaryExpr(left=expr, op=op, right=right, line=expr.line, column=expr.column)
        return expr

    def _and(self) -> Expr:
        expr = self._equality()
        while self._match(TokenType.AND):
            op = self._previous().lexeme
            right = self._equality()
            expr = BinaryExpr(left=expr, op=op, right=right, line=expr.line, column=expr.column)
        return expr

    def _equality(self) -> Expr:
        expr = self._comparison()
        while self._match(TokenType.EQ, TokenType.NEQ):
            op = self._previous().lexeme
            right = self._comparison()
            expr = BinaryExpr(left=expr, op=op, right=right, line=expr.line, column=expr.column)
        return expr

    def _comparison(self) -> Expr:
        expr = self._term()
        while self._match(TokenType.LT, TokenType.LTE, TokenType.GT, TokenType.GTE):
            op = self._previous().lexeme
            right = self._term()
            expr = BinaryExpr(left=expr, op=op, right=right, line=expr.line, column=expr.column)
        return expr

    def _term(self) -> Expr:
        expr = self._factor()
        while self._match(TokenType.PLUS, TokenType.MINUS):
            op = self._previous().lexeme
            right = self._factor()
            expr = BinaryExpr(left=expr, op=op, right=right, line=expr.line, column=expr.column)
        return expr

    def _factor(self) -> Expr:
        expr = self._unary()
        while self._match(TokenType.STAR, TokenType.SLASH):
            op = self._previous().lexeme
            right = self._unary()
            expr = BinaryExpr(left=expr, op=op, right=right, line=expr.line, column=expr.column)
        return expr

    def _unary(self) -> Expr:
        if self._match(TokenType.BANG, TokenType.MINUS):
            op_tok = self._previous()
            operand = self._unary()
            return UnaryExpr(op=op_tok.lexeme, operand=operand, line=op_tok.line, column=op_tok.column)
        return self._postfix()

    def _postfix(self) -> Expr:
        expr = self._primary()
        while True:
            if self._match(TokenType.LBRACKET):
                idx_tok = self._previous()
                index_expr = self._expression()
                self._consume(TokenType.RBRACKET, "Expected ']' after index expression.")
                expr = IndexExpr(
                    target=expr,
                    index=index_expr,
                    line=idx_tok.line,
                    column=idx_tok.column,
                )
            else:
                break
        return expr

    def _primary(self) -> Expr:
        tok = self._peek()

        if self._match(TokenType.INT, TokenType.FLOAT, TokenType.STRING, TokenType.TRUE, TokenType.FALSE):
            return LiteralExpr(value=tok.literal, line=tok.line, column=tok.column)

        if self._match(TokenType.LBRACKET):
            elements: List[Expr] = []
            if not self._check(TokenType.RBRACKET):
                elements.append(self._expression())
                while self._match(TokenType.COMMA):
                    if self._check(TokenType.RBRACKET):
                        break
                    elements.append(self._expression())
            self._consume(TokenType.RBRACKET, "Expected ']' to close list literal.")
            return ListLiteralExpr(elements=elements, line=tok.line, column=tok.column)

        if self._match(TokenType.IDENT):
            if self._check(TokenType.LPAREN):
                self._advance()  # consume '('
                args: List[Expr] = []
                if not self._check(TokenType.RPAREN):
                    args.append(self._expression())
                    while self._match(TokenType.COMMA):
                        args.append(self._expression())
                self._consume(TokenType.RPAREN, "Expected ')' after function arguments.")
                return CallExpr(callee=tok.lexeme, args=args, line=tok.line, column=tok.column)
            return IdentifierExpr(name=tok.lexeme, line=tok.line, column=tok.column)

        if self._match(TokenType.LPAREN):
            inner = self._expression()
            self._consume(TokenType.RPAREN, "Expected ')' after expression.")
            return inner

        raise ParseError("Expected expression.", tok)
