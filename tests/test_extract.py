"""python3 -m pytest tests/test_extract.py  (or run directly)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hunt.extract import functions, language_of  # noqa: E402

C = """#include <stdlib.h>
static int *(*getter(void))(int);
static int add(int a, int b) { return a + b; }
char *dup(const char *s)
{
    /* kept */
    return 0;
}
int (*pick(int k))(int, int) { return k ? add : 0; }
"""

CPP = """namespace ns {
template <typename T> T Box<T>::get() const { return v; }
struct S { S() : x(0) {} ~S() { delete p; } bool operator==(const S& o) const { return x == o.x; } int x; int *p; };
}
void ns::Foo::bar(int n) { auto f = [&](int i) { return i + n; }; f(1); }
"""


def test_c():
    fs = functions(C, "c")
    assert [(f.name, f.start_line, f.end_line) for f in fs] == [("add", 3, 3), ("dup", 4, 8), ("pick", 9, 9)]
    assert "/* kept */" in fs[1].text and fs[1].text.startswith("char *dup")


def test_cpp():
    assert [f.name for f in functions(CPP, "cpp")] == ["Box<T>::get", "S", "~S", "operator==", "ns::Foo::bar"]


def test_languages():
    assert language_of("a.c") == "c" and language_of("x/y.HPP") == "cpp" and language_of("m.py") is None


if __name__ == "__main__":
    test_c(); test_cpp(); test_languages(); print("ok")
