"""Replay prefix scores with a subject-held-out model. Clip metrics do not apply to these scores."""

import json
import subprocess

import cv2
import numpy as np

from .train_motion import clips, fit, frames, probability, summarize, transition


def train_fold(root):
    x, y = [], []
    for path, row in clips(root, {2, 3, 4}):
        x.append(frames(path))
        y.append(row["target"])
    return fit(np.stack(x), np.array(y))


def timeline(path, params, expected):
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(path),
        ]
    )
    times = [float(r["best_effort_timestamp_time"]) for r in json.loads(probe)["frames"]]
    cap = cv2.VideoCapture(str(path))
    stride = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 6))
    changes, trace = [], []
    prev = None
    try:
        for i, t in enumerate(times):
            if not cap.grab():
                raise ValueError("frame missing")
            if i % stride:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise ValueError("decode error")
            small = cv2.cvtColor(
                cv2.resize(im, (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
            )
            if prev is not None:
                changes.append(transition(prev, small))
            prev = small
            if t - times[0] >= 1 and len(changes) >= 3:
                trace.append(dict(t=t - times[0], score=float(probability(summarize(changes), params))))
        if cap.grab() or not trace or abs(trace[-1]["score"] - expected) > 0.001:
            raise ValueError("replayed fold and evaluation disagree")
    finally:
        cap.release()
    return trace


def first_trigger(trace):
    n = 0
    for r in trace:
        n = n + 1 if r["score"] >= 0.5 else 0
        if n == 3:
            return r["t"]
    return None


def stamp(t):
    cs = round(t * 100)
    return f"0:{cs // 6000:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def render(src, video, trace, overall):
    # Draw labels in an additional band so the source scene stays visible.
    ass = """[Script Info]
ScriptType: v4.00+
PlayResX: 960
PlayResY: 630
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,Malgun Gothic,32,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,7,24,24,8,1
Style: Sub,Malgun Gothic,21,&H00E2D6C1,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,24,24,51,1
Style: Score,Malgun Gothic,24,&H00B5F8A1,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,9,24,24,16,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    def line(start, end, style, text):
        return f"Dialogue: 0,{stamp(start)},{stamp(end)},{style},,0,0,0,,{text}\n"

    when = first_trigger(trace)
    ass += line(0, 60, "Score", f"영상 전체 판정   ·   넘어짐   {overall:.3f}")
    ass += line(0, trace[0]["t"], "Title", "움직임 분석 중")
    ass += line(
        0, trace[0]["t"], "Sub", "첫 1초 관찰 중    /    재생 시점까지의 누적 점수로 신호를 표시합니다"
    )
    for i, r in enumerate(trace):
        t = r["t"]
        end = trace[i + 1]["t"] if i + 1 < len(trace) else 60
        title = "움직임 분석 중"
        if when is not None and t >= when:
            title = r"{\c&H706BFF&}넘어짐 의심   ·   확인 필요"
        ass += line(t, end, "Title", title)
        ass += line(
            t,
            end,
            "Sub",
            f"누적 점수   {r['score']:.3f}     /     실험 기준   0.50 이상 3회 연속     /     발생 시각 추정 제외",
        )
    (video.parent / "review.ass").write_text(ass, encoding="utf8")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(src.resolve()),
            "-an",
            "-vf",
            "scale=960:540,pad=960:630:0:90:color=0x122131,ass=review.ass",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            video.name,
        ],
        cwd=video.parent,
        check=True,
    )
