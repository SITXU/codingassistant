import pytest

from code_validation import normalize_python_code, validate_python_code


def test_normalize_python_code_strips_markdown_fences():
    raw = """
```python
print('hi')
```
"""

    assert normalize_python_code(raw) == "print('hi')"


def test_validate_python_code_accepts_valid_snippet():
    code = """

def greet(name):
    return f'hello {name}'
"""

    validate_python_code(code)


def test_validate_python_code_rejects_indentation_error():
    code = """

def test_empty_array():
"""

    with pytest.raises(SyntaxError):
        validate_python_code(code)


def test_validate_python_code_removes_main_guard_in_test_snippets():
    code = """

def test_hello_world_main(capsys):
    def main():
        print("Hello, World!")

    if __name__ == "__main__":
        main()

    captured = capsys.readouterr()
    assert captured.out.strip() == "Hello, World!"
"""

    normalized = validate_python_code(code)

    assert 'if __name__ == "__main__":' not in normalized
    assert 'main()' in normalized
