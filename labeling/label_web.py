"""
듀얼 카메라 페어 도로 경로 라벨링 (다점 + intent)

각 페어에 도로 중심 경로를 5점으로 라벨링.
y 좌표는 5개 가이드라인 (180/210/240/270/300) 에 자동 고정 — x 만 결정하면 됨.
같은 페어를 intent (L/S/R) 별로 다중 라벨링 가능 — 회전교차로 분기용.

결과 파일 (세션별 분리):
  project/dataset/annotations/annotation_dual_<ts>[_<tag>].txt
  포맷:
    <cam0_rel>\t<cam1_rel>\t<intent>\t<pts0>\t<pts1>
    SKIP 라인: <cam0_rel>\t<cam1_rel>\t<intent>\tSKIP
  pts0/pts1: "x1 y1 x2 y2 ... x5 y5" (10 숫자 공백 구분, y 가이드 순서 = 180/210/240/270/300)
  intent ∈ {L, S, R}.
  같은 페어에 intent 만 다른 라벨이 여러 줄 가능 (회전교차로).

기존 6필드 single-point 포맷 (cam0, cam1, x0, y0, x1, y1) 은 자동 무시.
필요하면 그 파일은 그대로 두고 재라벨링하면 됨.

CLI:
  --tag <name>     사용자 구분 (다중 사용자 동시 라벨링용)
  --port <p>       기본 8081
  --reverse        페어 역순

키 단축키:
  1 / 2 / 3        intent = L / S / R
  ← / →            이전/다음 페어
  Z                마지막 점 undo
  S                현재 (페어, intent) 를 SKIP
"""

import argparse
import glob
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
IMAGE_DIR = os.path.join(PROJECT_DIR, "dataset", "images")
ANNOT_DIR = os.path.join(PROJECT_DIR, "dataset", "annotations")
os.makedirs(ANNOT_DIR, exist_ok=True)

# CLI 로 덮어쓰기
USER_TAG = ""
PORT = 8081
REVERSE_ORDER = False
ONLY_OWN_INTENT = ""  # 비어있으면 미적용. 'L'/'S'/'R' 중 하나면 USER_TAG가 그 intent 로
                      # 라벨한 페어만 보여주고 기본 intent 도 그 값으로 세팅 (재라벨링용).

# 5개 가이드라인 y (640x360, 멀리→가까이). 순서 = 클릭 순서.
GUIDE_YS = [180, 210, 240, 270, 300]
N_PTS = len(GUIDE_YS)

INTENTS = ["L", "S", "R"]
DEFAULT_INTENT = "S"


ANNOT_FILE_RE = re.compile(r"annotation_dual_(.+)\.txt$")


def parse_annot_filename(name):
    """annotation_dual_<TS>[_<TAG>].txt -> (ts, tag) 또는 None."""
    m = ANNOT_FILE_RE.match(name)
    if not m:
        return None
    body = m.group(1)
    if "_" in body:
        ts, tag = body.split("_", 1)
    else:
        ts, tag = body, ""
    return ts, tag


def session_of(rel_path):
    folder = rel_path.split("/", 1)[0]
    return folder[len("dual_"):] if folder.startswith("dual_") else folder


def per_session_path(ts):
    suffix = f"_{USER_TAG}" if USER_TAG else ""
    return os.path.join(ANNOT_DIR, f"annotation_dual_{ts}{suffix}.txt")


def serialize_points(pts):
    """pts: [(x,y)]*N -> 'x1 y1 x2 y2 ...' 공백 구분."""
    return " ".join(f"{int(p[0])} {int(p[1])}" for p in pts)


def parse_points(s):
    """공백 구분 문자열 -> [(x,y)]*N. 실패 시 None."""
    toks = s.strip().split()
    if len(toks) != 2 * N_PTS:
        return None
    try:
        nums = [int(t) for t in toks]
    except ValueError:
        return None
    return [(nums[2*i], nums[2*i+1]) for i in range(N_PTS)]


# ---- 페어 디스커버리 ----

def discover_pairs():
    """dataset/images/dual_<ts>/{cam0,cam1}/frame_NNNNN.jpg 페어 목록."""
    pairs = []
    for ts_dir in sorted(glob.glob(os.path.join(IMAGE_DIR, "dual_*"))):
        if not os.path.isdir(ts_dir):
            continue
        cam0_dir = os.path.join(ts_dir, "cam0")
        cam1_dir = os.path.join(ts_dir, "cam1")
        if not (os.path.isdir(cam0_dir) and os.path.isdir(cam1_dir)):
            continue
        for name in sorted(os.listdir(cam0_dir)):
            p0 = os.path.join(cam0_dir, name)
            p1 = os.path.join(cam1_dir, name)
            if not os.path.exists(p1):
                continue
            pairs.append((
                os.path.relpath(p0, IMAGE_DIR),
                os.path.relpath(p1, IMAGE_DIR),
            ))
    if REVERSE_ORDER:
        pairs.reverse()
    return pairs


def load_annotations():
    """모든 annotation 통합 로드.
    annots: {(cam0, cam1, intent): (pts0, pts1) | 'SKIP'}
    own_keys: 자신의 USER_TAG 파일에서 읽힌 keys
    """
    annots = {}
    own_keys = set()
    skipped_old_format = 0
    for path in sorted(glob.glob(os.path.join(ANNOT_DIR, "annotation_dual_*.txt"))):
        parsed = parse_annot_filename(os.path.basename(path))
        if not parsed:
            continue
        ts, tag = parsed
        is_own = (tag == USER_TAG)
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    if len(parts) == 6:   # 옛 single-point 포맷
                        skipped_old_format += 1
                    continue
                cam0, cam1, intent = parts[0], parts[1], parts[2]
                if intent not in INTENTS:
                    # 3번째 필드가 intent 가 아니면 옛 포맷 — 무시
                    skipped_old_format += 1
                    continue
                key = (cam0, cam1, intent)
                if len(parts) == 4 and parts[3] == "SKIP":
                    annots[key] = "SKIP"
                    if is_own:
                        own_keys.add(key)
                elif len(parts) == 5:
                    p0 = parse_points(parts[3])
                    p1 = parse_points(parts[4])
                    if p0 and p1:
                        annots[key] = (p0, p1)
                        if is_own:
                            own_keys.add(key)
    if skipped_old_format > 0:
        print(f"[load] 옛 single-point 포맷 라인 {skipped_old_format} 개 무시. "
              f"필요시 해당 페어 재라벨링.")
    return annots, own_keys


# ---- State ----

class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.pairs = discover_pairs()
        self.annots, self.own_keys = load_annotations()
        if ONLY_OWN_INTENT in INTENTS:
            keep = {(c0, c1) for (c0, c1, it) in self.own_keys
                    if it == ONLY_OWN_INTENT
                    and self.annots.get((c0, c1, it)) != "SKIP"}
            self.pairs = [p for p in self.pairs if p in keep]
            self.current_intent = ONLY_OWN_INTENT
        else:
            self.current_intent = DEFAULT_INTENT
        self.index = self._initial_index()

    def _initial_index(self):
        # 어떤 intent 도 라벨되지 않은 첫 페어로 점프
        for i, (c0, c1) in enumerate(self.pairs):
            if not any((c0, c1, it) in self.annots for it in INTENTS):
                return i
        return 0

    def _pair_intents_labeled(self, pair_index):
        c0, c1 = self.pairs[pair_index]
        return [it for it in INTENTS if (c0, c1, it) in self.annots]

    def _stats(self):
        # 페어 하나라도 라벨된 수, 전체 (페어×intent) 라벨 수
        pairs_any = 0
        total_labels = 0
        for p in range(len(self.pairs)):
            labeled = self._pair_intents_labeled(p)
            if labeled:
                pairs_any += 1
                total_labels += len(labeled)
        return pairs_any, total_labels

    def current(self):
        with self.lock:
            if not self.pairs:
                return None
            i = max(0, min(len(self.pairs) - 1, self.index))
            c0, c1 = self.pairs[i]
            key = (c0, c1, self.current_intent)
            ann = self.annots.get(key)

            ann_data = None
            if ann == "SKIP":
                ann_data = "SKIP"
            elif isinstance(ann, tuple):
                p0, p1 = ann
                ann_data = {
                    "pts0": [{"x": x, "y": y} for x, y in p0],
                    "pts1": [{"x": x, "y": y} for x, y in p1],
                }

            pairs_any, total_labels = self._stats()
            return {
                "index": i,
                "total": len(self.pairs),
                "pairs_any_labeled": pairs_any,
                "total_labels": total_labels,
                "cam0_rel": c0,
                "cam1_rel": c1,
                "guide_ys": GUIDE_YS,
                "current_intent": self.current_intent,
                "intents": INTENTS,
                "intents_labeled_this_pair": self._pair_intents_labeled(i),
                "annotation": ann_data,
                "own_keys_count": len(self.own_keys),
            }

    def go(self, delta):
        with self.lock:
            if not self.pairs:
                return
            self.index = max(0, min(len(self.pairs) - 1, self.index + delta))

    def set_intent(self, intent):
        if intent not in INTENTS:
            return
        with self.lock:
            self.current_intent = intent

    def save_label(self, pts0, pts1):
        """pts0, pts1: [{x,y}]*5. x<0 = invisible (sentinel -1).
        visible 점은 y 가이드로 강제 클램프, invisible 은 (-1, -1) 로 저장.
        카메라당 visible >= 2 강제 (그 이하면 거절 — 클라이언트가 강제하지만 서버에서도 sanity).
        """
        if len(pts0) != N_PTS or len(pts1) != N_PTS:
            return
        def normalize(pts, side):
            out = []
            for i in range(N_PTS):
                x = int(pts[i]["x"])
                if x < 0:
                    out.append((-1, -1))
                else:
                    out.append((x, GUIDE_YS[i]))
            return out
        pts0_t = normalize(pts0, "cam0")
        pts1_t = normalize(pts1, "cam1")
        v0 = sum(1 for x, y in pts0_t if x >= 0)
        v1 = sum(1 for x, y in pts1_t if x >= 0)
        if v0 < 2 or v1 < 2:
            print(f"[save] visible 부족 (cam0={v0}, cam1={v1}) — 무시")
            return
        with self.lock:
            c0, c1 = self.pairs[self.index]
            key = (c0, c1, self.current_intent)
            self.annots[key] = (pts0_t, pts1_t)
            self.own_keys.add(key)
            self._flush_unlocked()

    def save_skip(self):
        with self.lock:
            c0, c1 = self.pairs[self.index]
            key = (c0, c1, self.current_intent)
            self.annots[key] = "SKIP"
            self.own_keys.add(key)
            self._flush_unlocked()

    def clear_current(self):
        with self.lock:
            c0, c1 = self.pairs[self.index]
            key = (c0, c1, self.current_intent)
            if key in self.annots:
                del self.annots[key]
            self.own_keys.discard(key)
            self._flush_unlocked()

    def _flush_unlocked(self):
        # own_keys 만 세션별로 그룹지어 per-session 파일에 write.
        # 같은 페어의 여러 intent 는 같은 라인 다른 entry 로 들어감.
        by_ts = {}
        for key in self.own_keys:
            ann = self.annots.get(key)
            if ann is None:
                continue
            ts = session_of(key[0])
            by_ts.setdefault(ts, []).append((key, ann))

        # 이전에 자신의 tag 로 write 했던 세션 파일 위치
        prev_sessions = set()
        for path in glob.glob(os.path.join(ANNOT_DIR, "annotation_dual_*.txt")):
            parsed = parse_annot_filename(os.path.basename(path))
            if parsed and parsed[1] == USER_TAG:
                prev_sessions.add(parsed[0])

        for ts, entries in by_ts.items():
            # 안정적 정렬: (cam0_rel, intent)
            entries.sort(key=lambda kv: (kv[0][0], kv[0][2]))
            path = per_session_path(ts)
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                for key, ann in entries:
                    c0, c1, intent = key
                    if ann == "SKIP":
                        f.write(f"{c0}\t{c1}\t{intent}\tSKIP\n")
                    else:
                        p0, p1 = ann
                        f.write(
                            f"{c0}\t{c1}\t{intent}\t"
                            f"{serialize_points(p0)}\t{serialize_points(p1)}\n"
                        )
            os.replace(tmp, path)

        # 이전엔 있었으나 지금 비어버린 세션 파일 삭제
        for ts in (prev_sessions - set(by_ts.keys())):
            try:
                os.remove(per_session_path(ts))
            except OSError:
                pass


state = None


# ---- HTTP ----

INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Pair Labeler — Path + Intent</title>
<style>
  body { background:#0f0f0f; color:#eee; font-family: monospace; margin:0; padding:8px; }
  .row { display:flex; gap:8px; }
  .col { flex:1; min-width:0; position:relative; }
  .label { font-size:12px; color:#888; margin-bottom:4px; }
  .canvasWrap { display:inline-block; cursor: crosshair; }
  canvas { display:block; border:1px solid #333; max-width:100%; }
  #status { padding:8px 10px; background:#1a1a1a; margin-top:8px; font-size:13px; line-height:1.6em; }
  button { padding:8px 14px; font-size:13px; margin:4px 4px 4px 0;
           background:#1f6feb; color:white; border:none; border-radius:6px; cursor:pointer;
           font-family: monospace; }
  button.intent { background:#444; min-width: 100px; font-weight:bold; }
  button.intent.active { background:#1f6feb; box-shadow: 0 0 0 2px #fff inset; }
  button.intent.labeled { background:#2ea043; }
  button.intent.active.labeled { background:#1f6feb; box-shadow: 0 0 0 2px #2ea043 inset; }
  button.skip { background:#a86; }
  button.clear { background:#666; }
  .hint { font-size:12px; color:#888; margin-top:8px; line-height:1.6em; }
  .marked { color:#5f5; }
  .nope { color:#f55; }
  .progress { display: inline-block; padding: 2px 8px; background:#222; border-radius:4px; margin: 0 4px; }
</style></head>
<body>
<h2 style="margin:4px 0;">Pair Labeler — Path + Intent
  <span style="color:#888;font-size:13px">(좌:cam1 / 우:cam0)</span></h2>
<div class="row">
  <div class="col">
    <div class="label">cam1 (left)</div>
    <div class="canvasWrap"><canvas id="c1"></canvas></div>
  </div>
  <div class="col">
    <div class="label">cam0 (right)</div>
    <div class="canvasWrap"><canvas id="c0"></canvas></div>
  </div>
</div>
<div id="status">loading...</div>

<div style="margin-top:6px;">
  Intent:
  <button class="intent" id="btn-L" onclick="setIntent('L')">[1] ← LEFT</button>
  <button class="intent" id="btn-S" onclick="setIntent('S')">[2] ↑ STRAIGHT</button>
  <button class="intent" id="btn-R" onclick="setIntent('R')">[3] → RIGHT</button>
</div>
<div>
  <button onclick="prev()">◀ Prev (←)</button>
  <button class="clear" onclick="undo()">Undo (Z)</button>
  <button class="clear" onclick="clearPair()">Clear (현재 intent)</button>
  <button class="skip" onclick="skipPair()">Skip (S)</button>
  <button onclick="next()">Next (→)</button>
</div>
<p class="hint">
  • cam1, cam0 각각 <b>5점 결정</b> 필요. <b>좌클릭</b>=점 찍기 (y 가이드 자동), <b>우클릭</b>=이 가이드 안 보임 (회색 X).<br>
  • <span style="color:#ff5050">빨강 가이드</span> = 다음 결정 라인.  10결정 다 끝나면 자동 저장.<br>
  • 카메라당 visible 점 <b>최소 2개</b> 필요. 그 이하면 도로 자체가 안 보이는 것이므로 <b>S 키로 페어 SKIP</b>.<br>
  • Intent (1/2/3) 바꿔서 같은 페어 재라벨 (회전교차로 분기).  Z = 마지막 결정 취소.<br>
  • 키 단축키: 우클릭 대신 <b>,</b> = cam1 invisible, <b>.</b> = cam0 invisible.<br>
  • Clear = 현재 intent 라벨만 삭제.  S = 페어 자체 SKIP.  녹색 intent 버튼 = 이 페어 라벨됨.
</p>

<script>
let st = null;
let img0 = null, img1 = null;
let pts0 = [];
let pts1 = [];
const c0 = document.getElementById('c0');
const c1 = document.getElementById('c1');
const ctx0 = c0.getContext('2d');
const ctx1 = c1.getContext('2d');

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = url;
  });
}

function draw(canvas, ctx, img, pts) {
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  ctx.drawImage(img, 0, 0);

  const guides = (st && st.guide_ys) || [];
  const nextIdx = pts.length;

  guides.forEach((gy, i) => {
    ctx.save();
    if (i === nextIdx) {
      ctx.strokeStyle = 'rgba(255, 80, 80, 0.95)';
      ctx.lineWidth = 2;
    } else if (i < nextIdx) {
      ctx.strokeStyle = 'rgba(150, 150, 150, 0.45)';
      ctx.lineWidth = 1;
    } else {
      ctx.strokeStyle = 'rgba(255, 220, 0, 0.55)';
      ctx.lineWidth = 1;
    }
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(canvas.width, gy);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = (i === nextIdx) ? 'rgba(255,80,80,0.9)'
                  : 'rgba(255,220,0,0.85)';
    ctx.font = '11px monospace';
    ctx.fillText(`${i+1}: y=${gy}`, 4, gy - 4);
    ctx.restore();
  });

  // polyline — visible 점들만 연결, invisible 에서 끊김
  if (pts.length > 0) {
    ctx.save();
    ctx.strokeStyle = 'rgba(0,255,0,0.85)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    pts.forEach(p => {
      if (p.visible !== false) {
        if (!started) { ctx.moveTo(p.x, p.y); started = true; }
        else { ctx.lineTo(p.x, p.y); }
      } else {
        started = false;   // gap
      }
    });
    ctx.stroke();

    // 점 / 스킵 마커
    pts.forEach((p, i) => {
      if (p.visible !== false) {
        ctx.fillStyle = '#0f0';
        ctx.beginPath();
        ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = '12px monospace';
        ctx.fillText(`${i+1}`, p.x + 8, p.y + 4);
      } else {
        // invisible: 화면 중앙쯤에 회색 X
        const gy = guides[i];
        const cx = Math.floor(canvas.width / 2);
        ctx.strokeStyle = 'rgba(180,180,180,0.85)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx - 8, gy - 8); ctx.lineTo(cx + 8, gy + 8);
        ctx.moveTo(cx + 8, gy - 8); ctx.lineTo(cx - 8, gy + 8);
        ctx.stroke();
        ctx.fillStyle = 'rgba(180,180,180,0.85)';
        ctx.font = '12px monospace';
        ctx.fillText(`${i+1} ─`, cx + 12, gy + 4);
      }
    });
    ctx.restore();
  }
}

function canvasClick(canvas, e) {
  const rect = canvas.getBoundingClientRect();
  const sx = canvas.width  / rect.width;
  const sy = canvas.height / rect.height;
  const x = Math.round((e.clientX - rect.left) * sx);
  const y = Math.round((e.clientY - rect.top ) * sy);
  return {x, y};
}

// 좌클릭 = 점 찍기 (visible)
// 우클릭 = 현재 가이드 invisible 마크 (도로/차선 안 보임)
c1.addEventListener('click', e => {
  if (pts1.length >= 5) return;
  const p = canvasClick(c1, e);
  const gy = st.guide_ys[pts1.length];
  pts1.push({visible: true, x: p.x, y: gy});
  draw(c1, ctx1, img1, pts1);
  trySave();
});
c1.addEventListener('contextmenu', e => {
  e.preventDefault();
  if (pts1.length >= 5) return;
  pts1.push({visible: false});
  draw(c1, ctx1, img1, pts1);
  trySave();
});

c0.addEventListener('click', e => {
  if (pts0.length >= 5) return;
  const p = canvasClick(c0, e);
  const gy = st.guide_ys[pts0.length];
  pts0.push({visible: true, x: p.x, y: gy});
  draw(c0, ctx0, img0, pts0);
  trySave();
});
c0.addEventListener('contextmenu', e => {
  e.preventDefault();
  if (pts0.length >= 5) return;
  pts0.push({visible: false});
  draw(c0, ctx0, img0, pts0);
  trySave();
});

async function trySave() {
  if (pts0.length === 5 && pts1.length === 5) {
    // 카메라당 visible >= 2 강제. 못 채우면 사용자에게 페어 SKIP 안내.
    const v0 = pts0.filter(p => p.visible !== false).length;
    const v1 = pts1.filter(p => p.visible !== false).length;
    if (v0 < 2 || v1 < 2) {
      alert(`visible 점 부족 (cam1=${v1}, cam0=${v0}).\n각 카메라 최소 2점 필요. 도로 자체가 안 보이면 S 키로 페어 SKIP 하세요.\n다시 라벨링해 주세요.`);
      pts0 = []; pts1 = [];
      draw(c0, ctx0, img0, pts0);
      draw(c1, ctx1, img1, pts1);
      return;
    }
    // sentinel 직렬화: invisible -> {x:-1, y:-1}
    const ser0 = pts0.map(p => p.visible !== false ? {x: p.x, y: p.y} : {x: -1, y: -1});
    const ser1 = pts1.map(p => p.visible !== false ? {x: p.x, y: p.y} : {x: -1, y: -1});
    await fetch('/save', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({pts0: ser0, pts1: ser1})
    });
    await loadCurrent();
  }
}

function undo() {
  if (pts1.length > pts0.length) {
    pts1.pop();
    draw(c1, ctx1, img1, pts1);
  } else if (pts0.length > pts1.length) {
    pts0.pop();
    draw(c0, ctx0, img0, pts0);
  } else if (pts0.length > 0) {
    pts0.pop();
    draw(c0, ctx0, img0, pts0);
  }
}

async function setIntent(it) {
  await fetch('/intent', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({intent: it})
  });
  await loadCurrent();
}

async function loadCurrent() {
  st = await (await fetch('/state')).json();
  if (!st || st.total === 0) {
    document.getElementById('status').textContent = '페어가 없습니다.';
    return;
  }
  const u0 = '/img/' + encodeURI(st.cam0_rel);
  const u1 = '/img/' + encodeURI(st.cam1_rel);
  [img1, img0] = await Promise.all([loadImage(u1), loadImage(u0)]);
  pts0 = []; pts1 = [];
  if (st.annotation && st.annotation !== 'SKIP') {
    // 서버가 보낸 점들에서 x<0 = invisible 로 복원
    pts0 = (st.annotation.pts0 || []).map(p =>
      (p.x < 0 ? {visible: false} : {visible: true, x: p.x, y: p.y}));
    pts1 = (st.annotation.pts1 || []).map(p =>
      (p.x < 0 ? {visible: false} : {visible: true, x: p.x, y: p.y}));
  }
  draw(c0, ctx0, img0, pts0);
  draw(c1, ctx1, img1, pts1);
  refreshStatus();
}

function refreshStatus() {
  if (!st) return;
  let mark = '';
  if (st.annotation === 'SKIP') mark = '<span class="nope">SKIP</span>';
  else if (st.annotation) mark = '<span class="marked">labeled (current intent)</span>';
  else mark = '<span style="color:#aaa">unlabeled (current intent)</span>';

  const labeledIntents = (st.intents_labeled_this_pair || []).join(',') || '(none)';
  document.getElementById('status').innerHTML =
    `pair <span class="progress">${st.index+1} / ${st.total}</span>  ` +
    `intent=<b style="color:#ffc800">${st.current_intent}</b>  ${mark}<br>` +
    `<span style="color:#888">이 페어 라벨된 intents: ${labeledIntents}  | ` +
    `총 페어(any intent): ${st.pairs_any_labeled} / ${st.total}  | ` +
    `총 라벨 entry: ${st.total_labels}  | 내 라벨: ${st.own_keys_count}</span><br>` +
    `<span style="color:#666;font-size:11px">cam0: ${st.cam0_rel} | cam1: ${st.cam1_rel}</span>`;

  ['L','S','R'].forEach(it => {
    const b = document.getElementById('btn-' + it);
    b.classList.toggle('active', it === st.current_intent);
    b.classList.toggle('labeled',
      (st.intents_labeled_this_pair || []).includes(it));
  });
}

async function next()  { await fetch('/nav?d=1',  {method:'POST'}); await loadCurrent(); }
async function prev()  { await fetch('/nav?d=-1', {method:'POST'}); await loadCurrent(); }
async function skipPair() { await fetch('/skip', {method:'POST'}); await loadCurrent(); }
async function clearPair() {
  await fetch('/clear', {method:'POST'});
  pts0 = []; pts1 = [];
  await loadCurrent();
}

function skipNextOnCam1() {
  if (pts1.length >= 5) return;
  pts1.push({visible: false});
  draw(c1, ctx1, img1, pts1);
  trySave();
}
function skipNextOnCam0() {
  if (pts0.length >= 5) return;
  pts0.push({visible: false});
  draw(c0, ctx0, img0, pts0);
  trySave();
}

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  if (e.code === 'ArrowRight') { next(); e.preventDefault(); }
  else if (e.code === 'ArrowLeft') { prev(); e.preventDefault(); }
  else if (e.code === 'KeyS') { skipPair(); e.preventDefault(); }
  else if (e.code === 'KeyZ') { undo(); e.preventDefault(); }
  else if (e.code === 'Digit1') { setIntent('L'); e.preventDefault(); }
  else if (e.code === 'Digit2') { setIntent('S'); e.preventDefault(); }
  else if (e.code === 'Digit3') { setIntent('R'); e.preventDefault(); }
  // invisible 단축키 (마우스 우클릭 대안)
  else if (e.code === 'Comma')  { skipNextOnCam1(); e.preventDefault(); }
  else if (e.code === 'Period') { skipNextOnCam0(); e.preventDefault(); }
});

loadCurrent();
</script>
</body></html>
""".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", INDEX_HTML)
            return
        if self.path == "/state":
            self._json(state.current() or {})
            return
        if self.path.startswith("/img/"):
            self._serve_image(self.path[len("/img/"):])
            return
        self.send_error(404)

    def do_POST(self):
        if self.path == "/save":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode())
                state.save_label(data["pts0"], data["pts1"])
                self._json({"ok": True})
            except Exception as e:
                self._json({"ok": False, "error": str(e)})
            return
        if self.path == "/intent":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode())
                state.set_intent(data.get("intent", DEFAULT_INTENT))
                self._json({"ok": True})
            except Exception as e:
                self._json({"ok": False, "error": str(e)})
            return
        if self.path == "/skip":
            state.save_skip()
            state.go(1)
            self._json({"ok": True})
            return
        if self.path == "/clear":
            state.clear_current()
            self._json({"ok": True})
            return
        if self.path.startswith("/nav"):
            q = urllib.parse.urlparse(self.path).query
            d = int(urllib.parse.parse_qs(q).get("d", ["1"])[0])
            state.go(d)
            self._json({"ok": True})
            return
        self.send_error(404)

    def _send(self, status, ctype, body):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self._send(200, "application/json", body)

    def _serve_image(self, rel_url):
        rel = urllib.parse.unquote(rel_url)
        full = os.path.normpath(os.path.join(IMAGE_DIR, rel))
        if not full.startswith(os.path.normpath(IMAGE_DIR) + os.sep):
            self.send_error(403)
            return
        if not os.path.exists(full):
            self.send_error(404)
            return
        with open(full, "rb") as f:
            data = f.read()
        self._send(200, "image/jpeg", data)


def parse_args():
    p = argparse.ArgumentParser(description="페어 다점 경로 라벨링 GUI")
    p.add_argument("--tag", default="",
                   help="user tag (예: forward / reverse). 결과 파일: "
                        "dataset/annotations/annotation_dual_<ts>[_<tag>].txt")
    p.add_argument("--port", type=int, default=None,
                   help=f"HTTP 포트 (기본: {PORT})")
    p.add_argument("--reverse", action="store_true",
                   help="페어 역순")
    p.add_argument("--image-dir", default=None,
                   help="이미지 폴더 경로 (기본: dataset/images). 팀별 분리 라벨링용. "
                        "절대경로 또는 SCRIPT_DIR 기준 상대경로.")
    p.add_argument("--only-own-intent", default="", choices=["", "L", "S", "R"],
                   help="설정 시: 현재 --tag 사용자가 그 intent 로 라벨한 페어만 표시 "
                        "(SKIP 제외). 기본 intent 도 그 값으로 세팅. 재라벨링용.")
    return p.parse_args()


def main():
    global USER_TAG, PORT, REVERSE_ORDER, IMAGE_DIR, ONLY_OWN_INTENT, state
    args = parse_args()
    if args.tag:
        USER_TAG = args.tag
    if args.port:
        PORT = args.port
    if args.reverse:
        REVERSE_ORDER = True
    if args.image_dir:
        # 절대경로 / PROJECT_DIR 기준 상대경로 둘 다 허용
        IMAGE_DIR = (args.image_dir if os.path.isabs(args.image_dir)
                     else os.path.normpath(os.path.join(PROJECT_DIR, args.image_dir)))
        print(f"[image-dir] override: {IMAGE_DIR}")
    if args.only_own_intent:
        if not USER_TAG:
            print("--only-own-intent 사용 시 --tag 도 지정해야 함.")
            sys.exit(2)
        ONLY_OWN_INTENT = args.only_own_intent
        print(f"[filter] {USER_TAG} 가 intent={ONLY_OWN_INTENT} 로 라벨한 페어만 표시")

    state = State()

    if not state.pairs:
        if ONLY_OWN_INTENT:
            print(f"{USER_TAG} 가 intent={ONLY_OWN_INTENT} 로 라벨한 페어가 없음.")
        else:
            print(f"페어 없음. {IMAGE_DIR}/dual_*/ 가 있는지 확인하세요.")
        return

    pairs_any, total_labels = state._stats()
    print("== Pair Labeler — Path + Intent ==")
    print(f"총 페어: {len(state.pairs)}  (방향: {'reverse' if REVERSE_ORDER else 'forward'})")
    print(f"라벨된 페어 (any intent): {pairs_any}  | 총 (페어,intent) 라벨: {total_labels}")
    print(f"내 책임 라벨: {len(state.own_keys)}")
    print(f"가이드라인: {GUIDE_YS}  | intents: {INTENTS}")
    suffix = f"_{USER_TAG}" if USER_TAG else ""
    print(f"저장: {ANNOT_DIR}/annotation_dual_<ts>{suffix}.txt")
    print(f"\n브라우저: http://192.168.0.42:{PORT}/")
    print("종료: Ctrl+C\n")

    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n종료.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
