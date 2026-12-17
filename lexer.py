"""Lexical analyzer (Scanner) for TinyScript (Track C)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import List


class TokenType(Enum):
    """All token types supported by TinyScript."""

    # Keywords
    LET = auto()
    IF = auto()
    ELSE = auto()
    WHILE = auto()
    PRINT = auto()
    TRUE = auto()
    FALSE = auto()

    # Identifiers & Literals
    IDENT = auto()
    INT = auto()
    FLOAT = auto()
    STRING = auto()

    # Operators
    PLUS = auto()
    MINUS = auto()
    STAR = auto()
    SLASH = auto()
    ASSIGN = auto()
    EQ = auto()
    NEQ = auto()
    LT = auto()
    GT = auto()
    LTE = auto()
    GTE = auto()
    BANG = auto()
    AND = auto()
    OR = auto()

    # Delimiters
    LPAREN = auto()
    RPAREN = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    LBRACE = auto()
    RBRACE = auto()
    COMMA = auto()
    SEMICOLON = auto()

    # Special
    EOF = auto()


KEYWORDS = {
    "let": TokenType.LET,
    "if": TokenType.IF,
    "else": TokenType.ELSE,
    "while": TokenType.WHILE,
    "print": TokenType.PRINT,
    "true": TokenType.TRUE,
    "false": TokenType.FALSE,
}


@dataclass(frozen=True)
class Token:
    """Represents a lexical token with source position."""

    type: TokenType
    lexeme: str
    literal: object
    line: int
    column: int


class LexerError(Exception):
    """Raised when an unrecognized character or malformed literal is encountered."""

    def __init__(self, message: str, line: int, column: int) -> None:
        super().__init__(f"[Lexer Error] Line {line}, Col {column}: {message}")
        self.line = line
        self.column = column


class Lexer:
    """Character-by-character scanner for TinyScript source code."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.pos = 0
        self.line = 1
        self.column = 1
        self.tokens: List[Token] = []

    def _peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        if idx >= len(self.source):
            return "\0"
        return self.source[idx]

    def _advance(self) -> str:
        ch = self._peek()
        if ch == "\0":
            return ch
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.column = 1
        else:
            self.column += 1
        return ch

    def _match(self, expected: str) -> bool:
        if self._peek() == expected:
            self._advance()
            return True
        return False

    def _skip_whitespace_and_comments(self) -> None:
        while self.pos < len(self.source):
            ch = self._peek()
            if ch in " \t\r\n":
                self._advance()
            elif ch == "#" or (ch == "/" and self._peek(1) == "/"):
                while self._peek() not in ("\n", "\0"):
                    self._advance()
            else:
                break

    def _read_string(self, start_line: int, start_col: int) -> Token:
        quote = self._advance()  # consume opening ' or "
        chars: List[str] = []
        escapes = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}

        while self._peek() != quote:
            if self._peek() == "\0":
                raise LexerError("Unterminated string literal.", start_line, start_col)
            ch = self._advance()
            if ch == "\\":
                esc = self._advance()
                if esc not in escapes:
                    raise LexerError(f"Invalid escape sequence '\\{esc}'.", self.line, self.column)
                chars.append(escapes[esc])
            else:
                chars.append(ch)

        self._advance()  # consume closing quote
        value = "".join(chars)
        return Token(TokenType.STRING, f"{quote}{value}{quote}", value, start_line, start_col)

    def _read_number(self, start_line: int, start_col: int) -> Token:
        start_pos = self.pos
        is_float = False

        while self._peek().isdigit():
            self._advance()

        if self._peek() == "." and self._peek(1).isdigit():
            is_float = True
            self._advance()  # consume '.'
            while self._peek().isdigit():
                self._advance()

        lexeme = self.source[start_pos : self.pos]
        literal: object = float(lexeme) if is_float else int(lexeme)
        tok_type = TokenType.FLOAT if is_float else TokenType.INT
        return Token(tok_type, lexeme, literal, start_line, start_col)

    def _read_identifier(self, start_line: int, start_col: int) -> Token:
        start_pos = self.pos
        while self._peek().isalnum() or self._peek() == "_":
            self._advance()
        lexeme = self.source[start_pos : self.pos]
        tok_type = KEYWORDS.get(lexeme, TokenType.IDENT)

        literal: object = lexeme
        if tok_type == TokenType.TRUE:
            literal = True
        elif tok_type == TokenType.FALSE:
            literal = False

        return Token(tok_type, lexeme, literal, start_line, start_col)

    def tokenize(self) -> List[Token]:
        """Scan the entire source string and return all tokens."""
        self.tokens = []

        while True:
            self._skip_whitespace_and_comments()
            start_line = self.line
            start_col = self.column
            ch = self._peek()

            if ch == "\0":
                self.tokens.append(Token(TokenType.EOF, "", None, start_line, start_col))
                break

            if ch in ('"', "'"):
                self.tokens.append(self._read_string(start_line, start_col))
            elif ch.isdigit():
                self.tokens.append(self._read_number(start_line, start_col))
            elif ch.isalpha() or ch == "_":
                self.tokens.append(self._read_identifier(start_line, start_col))
            else:
                self._advance()
                two_char = {
                    ("=", "="): (TokenType.EQ, "=="),
                    ("!", "="): (TokenType.NEQ, "!="),
                    ("<", "="): (TokenType.LTE, "<="),
                    (">", "="): (TokenType.GTE, ">="),
                    ("&", "&"): (TokenType.AND, "&&"),
                    ("|", "|"): (TokenType.OR, "||"),
                }
                single_char = {
                    "+": (TokenType.PLUS, "+"),
                    "-": (TokenType.MINUS, "-"),
                    "*": (TokenType.STAR, "*"),
                    "/": (TokenType.SLASH, "/"),
                    "=": (TokenType.ASSIGN, "="),
                    "<": (TokenType.LT, "<"),
                    ">": (TokenType.GT, ">"),
                    "!": (TokenType.BANG, "!"),
                    "(": (TokenType.LPAREN, "("),
                    ")": (TokenType.RPAREN, ")"),
                    "[": (TokenType.LBRACKET, "["),
                    "]": (TokenType.RBRACKET, "]"),
                    "{": (TokenType.LBRACE, "{"),
                    "}": (TokenType.RBRACE, "}"),
                    ",": (TokenType.COMMA, ","),
                    ";": (TokenType.SEMICOLON, ";"),
                }

                matched = False
                for (first, second), (t_type, lex) in two_char.items():
                    if ch == first and self._peek() == second:
                        self._advance()
                        self.tokens.append(Token(t_type, lex, lex, start_line, start_col))
                        matched = True
                        break

                if not matched:
                    if ch in single_char:
                        t_type, lex = single_char[ch]
                        self.tokens.append(Token(t_type, lex, lex, start_line, start_col))
                    else:
                        raise LexerError(f"Unexpected character '{ch}'.", start_line, start_col)

        return self.tokens
