"""Run only inside an isolated Python job. Never import candidate modules."""
import sys

if __name__ == "__main__":
    sys.path[:] = [part for part in sys.path if part and not part.startswith("/workspace")]

    import json  # noqa: E402
    from pathlib import Path  # noqa: E402

    from importlib.util import find_spec

    pdf_version = None
    if find_spec("pypdf"):
        import pypdf
        pdf_version = pypdf.__version__
    errors = []
    for path in sorted(Path(".").rglob("*.py")):
        if path.name == "medha_factory_compile.py":
            continue
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec", dont_inherit=True)
        except SyntaxError as exc:
            errors.append({"path": str(path), "line": exc.lineno or 0, "column": exc.offset or 0})
            if len(errors) >= 8:
                break
    print(json.dumps({"version": sys.version.split()[0], "diagnostics": errors, "pypdf": pdf_version}))
    raise SystemExit(int(bool(errors)))
