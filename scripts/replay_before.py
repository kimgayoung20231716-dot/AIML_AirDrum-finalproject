"""초기 자동 라벨 실험을 별도 폴더에서 재현한다. 최종 모델과 데이터는 보존한다."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    with TemporaryDirectory() as folder:
        base = Path(folder) / "original_labels"
        shutil.copytree(
            ROOT / "scripts", base / "scripts", ignore=shutil.ignore_patterns("__pycache__")
        )
        for kind in ("raw_keypoints", "test_keypoints"):
            shutil.copytree(ROOT / "data" / kind, base / "data" / kind)
        # 검수표가 없는 사본은 촬영기에서 부여한 라벨에 따라 계산한다.
        env = dict(
            os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"
        )
        subprocess.run(
            [sys.executable, "-X", "utf8", "scripts/run_study.py"], cwd=base, env=env, check=True
        )
        for foldername in ("results", "checkpoints"):
            dst = ROOT / foldername / "before"
            shutil.copytree(base / foldername, dst, dirs_exist_ok=True)
        print(
            "초기 선택 모델",
            json.loads((base / "results/selection.json").read_text(encoding="utf-8"))["model"],
        )


if __name__ == "__main__":
    main()
