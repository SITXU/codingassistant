import ast
import re


def normalize_python_code(raw: str) -> str:
    """Return Python code without surrounding markdown fences."""
    text = raw.strip()
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    return text.strip()


def _is_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False

    test = node.test
    if not isinstance(test, ast.Compare):
        return False
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    if len(test.comparators) != 1:
        return False

    left = test.left
    right = test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    )


def validate_python_code(raw: str) -> str:
    """Normalize code, remove executable main guards, and verify syntax."""
    code = normalize_python_code(raw)
    tree = ast.parse(code)

    kept_nodes = [node for node in tree.body if not _is_main_guard(node)]
    tree.body = kept_nodes
    ast.fix_missing_locations(tree)

    normalized = ast.unparse(tree).strip()
    ast.parse(normalized)
    return normalized
