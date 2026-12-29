"""A safe calculator: evaluates arithmetic only, by walking the expression's syntax tree.

Never use eval() on text from a model: eval("__import__('os').remove('data/finsight.duckdb')")
would run. Here, anything that isn't explicitly allowed is rejected (an allowlist).
"""

import ast
import math
import operator

MAX_LENGTH = 300  # characters
MAX_EXPONENT = 100  # stops 10 ** 10 ** 10 from freezing the program

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
FUNCTIONS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt}


def evaluate(expression: str) -> float:
    """The value of an arithmetic expression, or ValueError if it isn't plain arithmetic."""
    if len(expression) > MAX_LENGTH:
        raise ValueError(f"Expression longer than {MAX_LENGTH} characters.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Not a valid expression: {exc.msg}") from None
    return float(_eval(tree.body))


def _eval(node: ast.AST) -> float:
    match node:
        case ast.Constant(value=value) if type(value) in (int, float):  # bool excluded
            return value
        case ast.BinOp(left=left, op=op, right=right) if type(op) in BINARY:
            a, b = _eval(left), _eval(right)
            if isinstance(op, ast.Pow) and abs(b) > MAX_EXPONENT:
                raise ValueError(f"Exponent larger than {MAX_EXPONENT}.")
            return BINARY[type(op)](a, b)
        case ast.UnaryOp(op=op, operand=operand) if type(op) in UNARY:
            return UNARY[type(op)](_eval(operand))
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in FUNCTIONS:
            return FUNCTIONS[name](*(_eval(arg) for arg in args))
        case ast.Tuple():
            raise ValueError("Write numbers without thousands separators: 281724, not 281,724.")
    allowed = ", ".join(FUNCTIONS)
    raise ValueError(
        f"{type(node).__name__} is not allowed. Use numbers, + - * / ** ( ) and {allowed}."
    )
