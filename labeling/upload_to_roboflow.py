import os
import glob
import argparse
from roboflow import Roboflow

WORKSPACE = "chachaping"
PROJECT = "embededlabeling"
IMAGE_GLOB = "/home/ircv13/HYU-ECL3003/rover/project/dataset/images/dual_20260520-*/cam*/*.jpg"
BATCH_NAME = "traffic_lights_20260520"
SAMPLE_STRIDE = int(os.environ.get("SAMPLE_STRIDE", "1"))  # 1=전부, 5=5장마다 1장
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINT = os.path.join(PROJECT_DIR, "logs", "upload_done.txt")


def load_done(path):
    if not os.path.exists(path):
        return set()
    with open(path, "r") as f:
        return {line.strip() for line in f if line.strip()}


def mark_done(path, img):
    with open(path, "a") as f:
        f.write(img + "\n")
        f.flush()
        os.fsync(f.fileno())


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", default=WORKSPACE)
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--image-glob", default=IMAGE_GLOB)
    p.add_argument("--batch-name", default=BATCH_NAME)
    p.add_argument("--sample-stride", type=int, default=SAMPLE_STRIDE)
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--dry-run", action="store_true", help="업로드하지 않고 대상만 출력")
    return p.parse_args()


def main():
    args = parse_args()
    images = sorted(glob.glob(args.image_glob))
    if not images:
        raise SystemExit(f"이미지가 없다: {args.image_glob}")

    if args.sample_stride > 1:
        images = images[::args.sample_stride]
        print(f"샘플링 stride={args.sample_stride} 적용 -> {len(images)}장")

    done = load_done(args.checkpoint)
    remaining = [p for p in images if p not in done]
    print(f"전체 {len(images)}장 중 이미 완료 {len(done & set(images))}장, 남은 {len(remaining)}장 업로드 (batch: {args.batch_name})")
    print(f"이미지 glob: {args.image_glob}")
    print(f"체크포인트: {args.checkpoint}")

    if args.dry_run:
        for img in remaining[:20]:
            cam = os.path.basename(os.path.dirname(img))
            session = os.path.basename(os.path.dirname(os.path.dirname(img)))
            frame = os.path.basename(img)
            print(f"DRY {session}_{cam}_{frame}")
        if len(remaining) > 20:
            print(f"... {len(remaining) - 20}장 더 있음")
        return

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("ROBOFLOW_API_KEY 환경변수가 설정되지 않았다. `export ROBOFLOW_API_KEY=...` 먼저 실행.")

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(args.workspace).project(args.project)

    for i, img in enumerate(remaining, 1):
        cam = os.path.basename(os.path.dirname(img))
        session = os.path.basename(os.path.dirname(os.path.dirname(img)))
        frame = os.path.basename(img)
        unique_name = f"{session}_{cam}_{frame}"
        try:
            project.upload(
                img,
                num_retry_uploads=3,
                batch_name=args.batch_name,
            )
            mark_done(args.checkpoint, img)
            print(f"[{i}/{len(remaining)}] OK  {unique_name}")
        except Exception as e:
            print(f"[{i}/{len(remaining)}] FAIL {unique_name} -> {e}")


if __name__ == "__main__":
    main()
