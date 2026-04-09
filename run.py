import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"


def _reexec_with_project_venv() -> None:
    # Windows app alias/python path 혼선을 피하기 위해 프로젝트 venv를 우선 사용한다.
    if os.environ.get("URDF_VIEWER_VENV_REEXECED") == "1":
        return

    venv_python = (PROJECT_ROOT / ".venv" / "Scripts" / "python.exe").resolve()
    if not venv_python.exists():
        return

    try:
        current = Path(sys.executable).resolve()
    except Exception:
        return

    if current == venv_python:
        return

    os.environ["URDF_VIEWER_VENV_REEXECED"] = "1"
    try:
        os.execv(str(venv_python), [str(venv_python), str(PROJECT_ROOT / "run.py"), *sys.argv[1:]])
    except OSError:
        # Re-exec 실패 시 현재 인터프리터로 계속 시도한다.
        return


_reexec_with_project_venv()
sys.path.insert(0, str(SRC_DIR))

from urdf_viewer.app import run_app


if __name__ == "__main__":
    raise SystemExit(run_app())
