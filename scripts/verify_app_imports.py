"""Check the multipage app's shared-helper imports before deployment.

This standard-library-only test catches missing helpers such as `chart` even on
systems without Streamlit installed. It does not replace real browser testing.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
shared = ast.parse((ROOT / "app_shared.py").read_text(encoding="utf-8"))
exports = set()
for node in shared.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        exports.add(node.name)
    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        exports.update(target.id for target in targets if isinstance(target, ast.Name))

missing = {}
for path in [ROOT / "app.py", *sorted((ROOT / "pages").glob("*.py"))]:
    content = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    requested = {
        alias.name
        for node in ast.walk(content)
        if isinstance(node, ast.ImportFrom) and node.module == "app_shared"
        for alias in node.names
    }
    absent = requested - exports
    if absent:
        missing[str(path.relative_to(ROOT))] = sorted(absent)

if missing:
    for path, names in missing.items():
        print(f"FAIL {path}: app_shared is missing {names}")
    raise SystemExit(1)
print("PASS: every page's app_shared imports are defined, including chart")
