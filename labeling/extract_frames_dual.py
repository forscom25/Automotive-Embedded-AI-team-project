"""
페어 mp4 (record_cam0_<ts>.mp4 + record_cam1_<ts>.mp4) 에서
동시점 프레임을 추출해 dataset/images/dual_<ts>/{cam0,cam1}/ 에 저장.

같은 인덱스 (frame_NNNNN.jpg) 가 두 폴더에 대응 = 같은 시점의 페어.
(camera_record_dual.py 가 같은 루프에서 두 카메라를 순차 읽어 거의 동시 캡처)

실행:
  $ python3 project/extract_frames_dual.py

설정은 파일 상단 SAMPLE_FPS, JPEG_QUALITY.
"""

import argparse
import glob
import os
import re
import time

import cv2


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
VIDEO_DIR = os.path.join(PROJECT_DIR, "dataset", "videos")
IMAGE_DIR = os.path.join(PROJECT_DIR, "dataset", "images")

# ---- 명시적 비디오 경로 지정 (선택) ----
# 둘 다 채우면 이 페어 하나만 추출. 둘 다 비우면 VIDEO_DIR 안에서 자동 탐색.
# 절대경로, 상대경로(현재 스크립트 위치 기준) 둘 다 OK.
CAM0_VIDEO = "dataset/videos/record_cam0_20260525-192015.mp4"   # 예: "dataset/videos/record_cam0_20260515-163830.mp4"
CAM1_VIDEO = "dataset/videos/record_cam1_20260525-192015.mp4"   # 예: "dataset/videos/record_cam1_20260515-163830.mp4"
# 명시 경로 사용 시 출력 폴더 태그 (dual_<TAG>). 비우면 cam0 파일명에서 timestamp 자동 추출 시도.
OUTPUT_TAG = ""

SAMPLE_FPS = 3          # 원본 30fps -> 6 프레임마다 1장
JPEG_QUALITY = 90


PAIR_RE = re.compile(r"record_cam([01])_(.+?)\.mp4$")


def _resolve(p):
    """상대경로면 PROJECT_DIR 기준 절대경로로."""
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(PROJECT_DIR, p))


def _derive_ts(cam0_path):
    """cam0 파일명에서 timestamp 추출. 못 찾으면 파일명(확장자 제외) 통째로."""
    name = os.path.basename(cam0_path)
    m = PAIR_RE.match(name)
    if m:
        return m.group(2)
    return os.path.splitext(name)[0]


def find_pairs(cam0_video="", cam1_video="", output_tag="", ts_prefix=""):
    """video 페어 목록 반환. CAM0_VIDEO/CAM1_VIDEO 가 지정되어 있으면 그 페어만."""
    # ---- 명시적 지정 모드 ----
    if cam0_video and cam1_video:
        p0 = _resolve(cam0_video)
        p1 = _resolve(cam1_video)
        missing = [p for p in (p0, p1) if not os.path.exists(p)]
        if missing:
            print(f"[error] 지정한 비디오를 찾을 수 없음: {missing}")
            return []
        ts = output_tag.strip() or _derive_ts(p0)
        return [(ts, p0, p1)]

    # ---- 자동 탐색 모드 ----
    ts_map = {}
    for path in sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))):
        name = os.path.basename(path)
        if "_overlay" in name:
            continue
        m = PAIR_RE.match(name)
        if not m:
            continue
        cam, ts = m.groups()
        ts_map.setdefault(ts, {})[cam] = path
    pairs = []
    for ts, d in sorted(ts_map.items()):
        if ts_prefix and not ts.startswith(ts_prefix):
            continue
        if "0" in d and "1" in d:
            pairs.append((ts, d["0"], d["1"]))
        else:
            print(f"[skip] {ts}: 한쪽만 존재 ({list(d.keys())})")
    return pairs


def extract_pair(ts, cam0_path, cam1_path):
    cap0 = cv2.VideoCapture(cam0_path)
    cap1 = cv2.VideoCapture(cam1_path)
    if not cap0.isOpened() or not cap1.isOpened():
        print(f"[skip] {ts}: 영상 열기 실패")
        cap0.release()
        cap1.release()
        return 0

    fps = (cap0.get(cv2.CAP_PROP_FPS) or 30.0)
    total0 = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT))
    total1 = int(cap1.get(cv2.CAP_PROP_FRAME_COUNT))
    total = min(total0, total1)  # 둘 중 짧은 쪽에 맞춤
    step = max(1, round(fps / SAMPLE_FPS))

    out_dir0 = os.path.join(IMAGE_DIR, f"dual_{ts}", "cam0")
    out_dir1 = os.path.join(IMAGE_DIR, f"dual_{ts}", "cam1")
    os.makedirs(out_dir0, exist_ok=True)
    os.makedirs(out_dir1, exist_ok=True)

    print(f"[dual_{ts}] fps={fps:.1f}, 페어 프레임 min={total}, every {step}-th 저장")

    saved = 0
    idx = 0
    while True:
        ok0 = cap0.grab()
        ok1 = cap1.grab()
        if not (ok0 and ok1):
            break
        if idx >= total:
            break
        if idx % step == 0:
            r0, f0 = cap0.retrieve()
            r1, f1 = cap1.retrieve()
            if r0 and r1:
                p0 = os.path.join(out_dir0, f"frame_{saved:05d}.jpg")
                p1 = os.path.join(out_dir1, f"frame_{saved:05d}.jpg")
                cv2.imwrite(p0, f0, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                cv2.imwrite(p1, f1, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                saved += 1
        idx += 1

    cap0.release()
    cap1.release()
    print(f"[dual_{ts}] {saved} 페어 저장 -> dataset/images/dual_{ts}/")
    return saved


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cam0", default=CAM0_VIDEO, help="cam0 mp4 경로")
    p.add_argument("--cam1", default=CAM1_VIDEO, help="cam1 mp4 경로")
    p.add_argument("--output-tag", default=OUTPUT_TAG, help="출력 dual_<TAG> 이름")
    p.add_argument("--ts-prefix", default="", help="자동 탐색 시 timestamp prefix 필터")
    p.add_argument("--sample-fps", type=float, default=SAMPLE_FPS)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(IMAGE_DIR, exist_ok=True)
    explicit = bool(args.cam0 and args.cam1)
    pairs = find_pairs(args.cam0, args.cam1, args.output_tag, args.ts_prefix)
    if not pairs:
        if explicit:
            print("CAM0_VIDEO/CAM1_VIDEO 경로를 확인하세요.")
        else:
            print(f"페어 영상 없음 ({VIDEO_DIR}). camera_record_dual.py 로 record_cam0_*.mp4 + record_cam1_*.mp4 쌍 녹화 필요.")
        return

    mode = "explicit" if explicit else "auto-discover"
    global SAMPLE_FPS
    SAMPLE_FPS = args.sample_fps
    print(f"모드: {mode} | 대상: {len(pairs)} 페어 (SAMPLE_FPS={SAMPLE_FPS})\n")
    t0 = time.time()
    total = 0
    for ts, p0, p1 in pairs:
        total += extract_pair(ts, p0, p1)
    print(f"\n완료: 총 {total} 페어, {time.time() - t0:.1f}s")
    print(f"저장 위치: {IMAGE_DIR}/dual_<ts>/{{cam0,cam1}}/")


if __name__ == "__main__":
    main()
