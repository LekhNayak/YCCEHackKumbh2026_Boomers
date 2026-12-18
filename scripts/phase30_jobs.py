"""Run both Phase 3.0 workers in the local scoring environment."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from phase25_jobs import main


if __name__ == "__main__":
    if importlib.util.find_spec("cell_eval2") is None and "status" not in sys.argv:
        root = Path(__file__).resolve().parents[1]
        exe = root / ".venv/Scripts/python.exe"
        if not exe.exists() or Path(sys.executable).resolve() == exe.resolve():
            raise SystemExit("Install cell-eval2==0.22.0 in your environment.")
        sys.exit(subprocess.call([str(exe), "-B", "-u", __file__, *sys.argv[1:]]))
    main("phase30")
