"""検証・学習の録画を learning/media/ に保存する。

方針: 動画は「名前ごとに最新版 1 本だけ」。同じ名前で保存すると上書きする。
どの版かは (1) 動画の上部に焼き込む文字と (2) learning/media/README.md の一覧 で分かるようにする。
"""
import datetime, json, pathlib, subprocess

import cv2
import imageio.v2 as imageio
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
MEDIA = ROOT / "learning" / "media"


def git_rev():
    try:
        rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--",
                                 "learning/twr", "learning/tools", "learning/train.py", "learning/play.py", "hardware",
                                 "raspi", "firmware"])
        return rev + ("+dirty" if dirty else "")
    except Exception:
        return "nogit"


def stamp(frame, lines):
    """フレーム上部に情報を焼き込む (ASCII のみ)。"""
    f = frame.copy()
    h = 18 * len(lines) + 8
    f[:h] = (f[:h] * 0.35).astype(np.uint8)
    for i, s in enumerate(lines):
        cv2.putText(f, s, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return f


def save_video(name, frames, fps, meta: dict, note=""):
    """learning/media/<name>.mp4 に上書き保存し、README.md の一覧を更新する。"""
    MEDIA.mkdir(parents=True, exist_ok=True)
    meta = {"commit": git_rev(), "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), **meta}
    # 幅に収まるように折り返す
    words, head, line = [f"{name} |"] + [f"{k}={v}" for k, v in meta.items()], [], ""
    max_chars = max(20, frames[0].shape[1] // 9)
    for w in words:
        if line and len(line) + 1 + len(w) > max_chars:
            head.append(line); line = w
        else:
            line = f"{line} {w}".strip()
    head.append(line)
    frames = [stamp(np.ascontiguousarray(fr), head) for fr in frames]
    path = MEDIA / f"{name}.mp4"
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=6, macro_block_size=8)

    idx_path = MEDIA / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    idx[name] = {**meta, "note": note}
    idx_path.write_text(json.dumps(idx, indent=1, ensure_ascii=False))
    rows = ["# 録画 (各名前の最新版のみ)", "", "自動生成 (`learning/tools/media.py`)。同じ名前の動画は上書きされる。", "",
            "| 動画 | 日時 | commit | 条件 | メモ |", "|---|---|---|---|---|"]
    for n, m in sorted(idx.items()):
        cond = ", ".join(f"{k}={v}" for k, v in m.items() if k not in ("commit", "date", "note"))
        rows.append(f"| [{n}.mp4]({n}.mp4) | {m['date']} | {m['commit']} | {cond} | {m.get('note', '')} |")
    (MEDIA / "README.md").write_text("\n".join(rows) + "\n")
    print(f"saved {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} kB)")
    return path
