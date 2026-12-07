"""The memsafe label set and the CWE -> class map. Single source of truth:
the audit, prepare_data.py and the CLI all import from here.

A CWE that maps to no class is NOT "safe". A vulnerable function with an
unmapped CWE (CWE-20, CWE-200, ...) is a real vulnerability of another kind and
must never be used as a negative example. See reports/code_data_audit.md.
"""

CLASSES = ["safe", "oob", "uaf", "double_free", "null_deref", "int_overflow"]

CWE_TO_CLASS = {}
for _cls, _cwes in {
    # out-of-bounds read/write, incl. Juliet's stack/heap/under/over-read variants
    "oob": [119, 120, 121, 122, 124, 125, 126, 127, 129, 131, 193, 785, 786, 787, 788, 805, 806],
    "uaf": [416, 825],
    "double_free": [415],
    # 690: unchecked return value -> NULL dereference (Juliet)
    "null_deref": [476, 690],
    # integer errors; 189 is the old NVD umbrella "numeric errors"
    "int_overflow": [189, 190, 191, 194, 195, 196, 197, 680],
}.items():
    for _c in _cwes:
        CWE_TO_CLASS[_c] = _cls


def cwe_num(cwe):
    """'CWE-787' / 'CWE787' / 787 -> 787; anything else -> None."""
    if isinstance(cwe, int):
        return cwe
    s = str(cwe).upper().replace("CWE", "").lstrip("-_ ")
    return int(s) if s.isdigit() else None


def classify(cwes):
    """Map a vulnerable sample's CWE list to one memsafe class.

    Returns the class name, 'multi' if the CWEs map to more than one class,
    or 'other' if none map (a non-memory vulnerability: not usable as 'safe').
    """
    hit = {CWE_TO_CLASS[n] for c in (cwes or []) if (n := cwe_num(c)) in CWE_TO_CLASS}
    if len(hit) == 1:
        return hit.pop()
    return "multi" if hit else "other"
