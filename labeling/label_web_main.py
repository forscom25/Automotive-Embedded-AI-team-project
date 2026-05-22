"""
label_web.py 의 main (owner) 사용자 wrapper.

새 다점(5점) + intent (L/S/R) + visibility 라벨링 도구를
USER_TAG="" (no tag), PORT=8081, IMAGE_DIR=dataset/images_main 으로 실행.

저장 파일: dataset/annotations/annotation_dual_<ts>.txt   (tag 없음)

실행:
  $ python3 project/label_web_main.py
  $ python3 project/label_web_main.py --reverse        # 페어 역순
  브라우저: http://192.168.0.42:8081/
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
sys.exit(subprocess.call(
    [sys.executable, os.path.join(HERE, "label_web.py"),
     "--port", "8081",
     "--image-dir", os.path.join(PROJECT_DIR, "dataset", "images_main")] + sys.argv[1:]
))
