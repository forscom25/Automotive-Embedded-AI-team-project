"""
label_web.py 의 DG 사용자 — L (LEFT) 재라벨링 전용 wrapper.

DG 가 이미 L 로 라벨한 페어만 순회하면서 다시 라벨링/수정.
기본 intent = L 로 세팅.

USER_TAG="DG", PORT=8084.

저장 파일: dataset/annotations/annotation_dual_<ts>_DG.txt
  (--tag DG 의 일반 라벨링과 동일한 파일에 write — 같은 페어의 L 엔트리를 덮어씀.)

실행:
  $ python3 "project/label_web DG L.py"
  $ python3 "project/label_web DG L.py" --reverse        # 페어 역순
  브라우저: http://192.168.0.42:8084/
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
sys.exit(subprocess.call(
    [sys.executable, os.path.join(HERE, "label_web.py"),
     "--tag", "DG", "--port", "8084",
     "--only-own-intent", "L",
     "--image-dir", os.path.join(PROJECT_DIR, "dataset", "images_DG")] + sys.argv[1:]
))
