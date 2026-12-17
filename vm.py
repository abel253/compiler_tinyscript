
"""Stack-based Virtual Machine for executing TinyScript bytecode (Track C)."""

from __future__ import annotations

from typing import Any, Dict, List

from codegen import Instruction


class RuntimeVMError(Exception):
    """Raised when an error occurs during bytecode execution."""


class VirtualMachine:
    """Executes compiled TinyScript bytecode instructions."""

    def __init__(self, trace: bool = False) -> None:
        self.trace = trace
        self.stack: List[Any] = []
        self.globals: Dict[str, Any] = {}
        self.pc: int = 0
        self.outputs: List[str] = []

    def _pop(self) -> Any:
        if not self.stack:
            raise RuntimeVMError("Stack underflow during execution.")
        return self.stack.pop()

    def _peek(self) -> Any:
        if not self.stack:
            raise RuntimeVMError("Stack is empty.")
        return self.stack[-1]

    def _is_truthy(self, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, (str, list)):
            return len(value) > 0
        return bool(value)

    def run(self, instructions: List[Instruction]) -> Dict[str, Any]:
        """Execute bytecode instructions until HALT."""

        self.stack = []
        self.globals = {}
        self.pc = 0
        self.outputs = []

        while self.pc < len(instructions):
            inst = instructions[self.pc]

            if self.trace:
                print(f"  [TRACE] {inst.format(self.pc)} | stack={self.stack}")

            op = inst.op
            arg = inst.arg

            if op == "PUSH_CONST":
                self.stack.append(arg)
                self.pc += 1

            elif op == "POP":
                self._pop()
                self.pc += 1

            elif op == "LOAD":
                if arg not in self.globals:
                    raise RuntimeVMError(
                        f"Undefined variable at runtime: '{arg}'."
                    )
                self.stack.append(self.globals[arg])
                self.pc += 1

            elif op == "STORE":
                val = self._pop()
                self.globals[arg] = val
                self.pc += 1

            elif op == "BUILD_LIST":
                count = int(arg)

                if count > len(self.stack):
                    raise RuntimeVMError(
                        "Not enough elements on stack to build list."
                    )

                items = self.stack[-count:] if count > 0 else []

                if count > 0:
                    del self.stack[-count:]

                self.stack.append(list(items))
                self.pc += 1

            elif op == "LOAD_INDEX":
                index = self._pop()
                target = self._pop()

                if not isinstance(index, int) or isinstance(index, bool):
                    raise RuntimeVMError(
                        f"Index must be an integer, got {type(index).__name__}."
                    )

                if not isinstance(target, (list, str)):
                    raise RuntimeVMError(
                        f"Cannot index type {type(target).__name__}."
                    )

                try:
                    self.stack.append(target[index])
                except IndexError as exc:
                    raise RuntimeVMError(
                        f"Index {index} out of range."
                    ) from exc

                self.pc += 1

            elif op == "STORE_INDEX":
                value = self._pop()
                index = self._pop()
                target = self._pop()

                if not isinstance(index, int) or isinstance(index, bool):
                    raise RuntimeVMError(
                        f"Index must be an integer, got {type(index).__name__}."
                    )

                if not isinstance(target, list):
                    raise RuntimeVMError(
                        f"Index assignment requires a list, got {type(target).__name__}."
                    )

                try:
                    target[index] = value
                except IndexError as exc:
                    raise RuntimeVMError(
                        f"Index {index} out of range for assignment."
                    ) from exc

                self.pc += 1

            elif op == "CALL":
                func_name, arg_count = arg

                args = [self._pop() for _ in range(arg_count)]
                args.reverse()

                if func_name == "len":
                    if (
                        len(args) != 1
                        or not isinstance(args[0], (list, str))
                    ):
                        raise RuntimeVMError(
                            "Invalid arguments to built-in 'len()'."
                        )

                    self.stack.append(len(args[0]))

                elif func_name == "append":
                    if (
                        len(args) != 2
                        or not isinstance(args[0], list)
                    ):
                        raise RuntimeVMError(
                            "Invalid arguments to built-in 'append()'."
                        )

                    args[0].append(args[1])
                    self.stack.append(args[0])

                elif func_name == "str":
                    if len(args) != 1:
                        raise RuntimeVMError(
                            "Invalid arguments to built-in 'str()'."
                        )

                    value = args[0]

                    if isinstance(value, bool):
                        self.stack.append(str(value).lower())
                    else:
                        self.stack.append(str(value))

                else:
                    raise RuntimeVMError(
                        f"Unknown built-in function '{func_name}'."
                    )

                self.pc += 1

            elif op == "NEG":
                val = self._pop()

                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    raise RuntimeVMError(
                        f"Cannot negate type {type(val).__name__}."
                    )

                self.stack.append(-val)
                self.pc += 1

            elif op == "NOT":
                val = self._pop()
                self.stack.append(not self._is_truthy(val))
                self.pc += 1

            elif op == "ADD":
                b = self._pop()
                a = self._pop()

                if isinstance(a, str) or isinstance(b, str):
                    if not (isinstance(a, str) and isinstance(b, str)):
                        raise RuntimeVMError(
                            "Cannot add string and non-string."
                        )

                    self.stack.append(a + b)

                elif isinstance(a, list) or isinstance(b, list):
                    if not (isinstance(a, list) and isinstance(b, list)):
                        raise RuntimeVMError(
                            "Cannot add list and non-list."
                        )

                    self.stack.append(a + b)

                else:
                    self.stack.append(a + b)

                self.pc += 1

            elif op == "SUB":
                b = self._pop()
                a = self._pop()

                self._ensure_numeric(a, b, "-")
                self.stack.append(a - b)
                self.pc += 1

            elif op == "MUL":
                b = self._pop()
                a = self._pop()

                self._ensure_numeric(a, b, "*")
                self.stack.append(a * b)
                self.pc += 1

            elif op == "DIV":
                b = self._pop()
                a = self._pop()

                self._ensure_numeric(a, b, "/")

                if b == 0:
                    raise RuntimeVMError("Division by zero.")

                self.stack.append(a / b)
                self.pc += 1

            elif op == "EQ":
                b = self._pop()
                a = self._pop()

                self.stack.append(a == b)
                self.pc += 1

            elif op == "NEQ":
                b = self._pop()
                a = self._pop()

                self.stack.append(a != b)
                self.pc += 1

            elif op == "LT":
                b = self._pop()
                a = self._pop()

                self._ensure_numeric(a, b, "<")
                self.stack.append(a < b)
                self.pc += 1

            elif op == "LTE":
                b = self._pop()
                a = self._pop()

                self._ensure_numeric(a, b, "<=")
                self.stack.append(a <= b)
                self.pc += 1

            elif op == "GT":
                b = self._pop()
                a = self._pop()

                self._ensure_numeric(a, b, ">")
                self.stack.append(a > b)
                self.pc += 1

            elif op == "GTE":
                b = self._pop()
                a = self._pop()

                self._ensure_numeric(a, b, ">=")
                self.stack.append(a >= b)
                self.pc += 1

            elif op == "AND":
                b = self._pop()
                a = self._pop()

                self.stack.append(
                    self._is_truthy(a) and self._is_truthy(b)
                )
                self.pc += 1

            elif op == "OR":
                b = self._pop()
                a = self._pop()

                self.stack.append(
                    self._is_truthy(a) or self._is_truthy(b)
                )
                self.pc += 1

            elif op == "JUMP":
                self.pc = int(arg)

            elif op == "JUMP_IF_FALSE":
                cond = self._pop()

                if not self._is_truthy(cond):
                    self.pc = int(arg)
                else:
                    self.pc += 1

            elif op == "PRINT":
                val = self._pop()

                rendered = (
                    str(val).lower()
                    if isinstance(val, bool)
                    else str(val)
                )

                self.outputs.append(rendered)
                print(rendered)
                self.pc += 1

            elif op == "HALT":
                break

            else:
                raise RuntimeVMError(
                    f"Unknown bytecode opcode: '{op}'."
                )

        return self.globals

    @staticmethod
    def _ensure_numeric(a: Any, b: Any, op: str) -> None:
        valid = (int, float)

        if (
            isinstance(a, bool)
            or isinstance(b, bool)
            or not (
                isinstance(a, valid)
                and isinstance(b, valid)
            )
        ):
            raise RuntimeVMError(
                f"Operator '{op}' requires numeric operands, "
                f"got {type(a).__name__} and {type(b).__name__}."
            )
