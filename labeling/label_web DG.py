"""
label_web.py 의 DG 사용자 wrapper.

새 다점(5점) + intent (L/S/R) + visibility 라벨링 도구를
USER_TAG="DG", PORT=8083 으로 실행. 로직은 모두 label_web.py 가 담당.

저장 파일: dataset/annotations/annotation_dual_<ts>_DG.txt

실행:
  $ python3 "project/label_web DG.py"
  $ python3 "project/label_web DG.py" --reverse        # 페어 역순
  브라우저: http://192.168.0.42:8083/
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
sys.exit(subprocess.call(
    [sys.executable, os.path.join(HERE, "label_web.py"),
     "--tag", "DG", "--port", "8083",
     "--image-dir", os.path.join(PROJECT_DIR, "dataset", "images_DG")] + sys.argv[1:]
))
