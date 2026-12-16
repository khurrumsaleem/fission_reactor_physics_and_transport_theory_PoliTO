"""Public notebook adapter for the compiled SimpleCRONO wheel.

This file contains no solver implementation. It runs SimpleCRONO's command-line
entry point against an in-memory parameter dictionary and reads named results.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def load_case(filename: str) -> dict:
    """Load a teaching input beside this adapter and return a private copy."""
    path = Path(__file__).resolve().parent / "input_files" / filename
    return deepcopy(json.loads(path.read_text(encoding="utf-8")))


def run_case(parameters: dict):
    """Run one case and return SimpleCRONO's named Results object.

    A fresh directory is used for each run. Input errors are shown with the
    relevant SimpleCRONO message instead of ending the notebook kernel.
    """
    import main
    from tools.read_results import read_results

    with TemporaryDirectory(prefix="simplecrono-") as temporary:
        root = Path(temporary)
        input_path = root / "input.json"
        output_path = root / "results"
        input_path.write_text(json.dumps(parameters), encoding="utf-8")
        old_argv = sys.argv
        sys.argv = ["SimpleCRONO", "--input", str(input_path), "--output", str(output_path)]
        try:
            main.main()
        except SystemExit as exc:
            if exc.code not in (0, None):
                log_path = output_path.with_suffix(".log")
                detail = log_path.read_text(encoding="utf-8")[-3500:] if log_path.exists() else str(exc)
                raise ValueError(detail) from exc
        finally:
            sys.argv = old_argv
        result = read_results(output_path)
        # read_results loads the NumPy array before the temporary files vanish.
        return result
