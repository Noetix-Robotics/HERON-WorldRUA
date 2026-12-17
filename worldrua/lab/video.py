"""Render a lab episode as one annotated video: what the robot saw, what was asked of it, and how each motion ended.

Input is an episode folder of a lab run (``<root>/runs/<label>/<folder>``): ``robodojo/`` holds the evaluator's three
camera videos (one frame per control step; a RoboVoLo episode has them in ``robovolo/``: the shoulder camera, the
front camera and the wrist camera), ``record/execution.jsonl`` every action group with its control steps and
outcome, ``record/rounds/NNN/round.json`` what the planner wrote before acting.

Layout (1280 x 912, 20 frames a second, one frame per control step): a title bar with the task and the official
result; the head camera large, the two wrist cameras beside it; a panel with the planning round, the current
action group (which arm, the gripper command, guarded or not, submitted or executed from the planner's code) and
how it ended; the planner's own words for the round; a timeline of all groups (green: ran to its end, red:
interrupted, a red tick: refused before any motion, grey: holding still); the instruction.

    python -m worldrua.lab.video <episode folder> <out.mp4>
    python -m worldrua.lab.video --root <campaign root> --label <label> --dest <folder> [--workers 8]

The second form renders every evaluated episode of a label and writes ``index.json`` beside the videos.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
W, H = 1280, 912
TITLE = (0, 0, 1280, 64)
HEAD = (0, 64, 960, 784)
LEFT_WRIST = (960, 64, 1280, 304)
RIGHT_WRIST = (960, 304, 1280, 544)
INFO = (960, 544, 1280, 784)
SAY = (0, 784, 1280, 812)
TIMELINE = (16, 820, 1264, 862)
FOOT = (0, 872, 1280, 912)
FPS = 20

GREEN, TEAL, RED, GREY = (46, 160, 67), (30, 150, 160), (214, 48, 49), (90, 90, 90)
BG, TEXT, DIM = (22, 22, 24), (235, 235, 235), (165, 165, 165)

ARMS = {"left": "左臂", "right": "右臂", "both": "双臂", "none": "原地", None: "原地"}
REASONS = (("reads empty during", "手里的东西没了"), ("arrival mismatch", "没到位（被挡住）"),
           ("tracking deviation", "跟踪偏差（被挡住）"), ("not reachable", "够不着"), ("no ik", "够不着"),
           ("inter-arm clearance", "两臂太近"), ("sweeps over", "路径扫动过大"), ("rotation detour", "转动绕远"),
           ("no path", "找不到路径"), ("equivalent joint path", "找不到路径"), ("checkpoint", "检查员否决"),
           ("closed empty", "抓空，后续取消"), ("environment steps", "步数不够"), ("control steps", "步数不够"),
           ("joint limit", "关节到限位"), ("penetrate the table", "会碰桌面"))


def reason_text(reason: str | None) -> str:
    low = (reason or "").lower()
    for key, text in REASONS:
        if key in low:
            return text
    return (reason or "")[:40]


def grip_text(arm: str, result: str | None) -> str:
    """A gripper event's measured result, in the panel's words."""
    import re

    hand, text = ("左爪" if arm == "left" else "右爪"), (result or "")
    m = re.match(r"closed on an object at (\d+) mm(?:, (\d+) mm off-centre)?", text)
    if m:
        return f"{hand}：夹住，宽 {m.group(1)} mm" + (f"，偏心 {m.group(2)} mm" if m.group(2) else "")
    if text.startswith("closed empty"):
        m = re.search(r"thinner than ([\d.]+) mm", text)
        return f"{hand}：合到底（空，或东西比 {m.group(1) if m else '1.5'} mm 薄）"
    m = re.match(r"reached the commanded (\d+) mm", text)
    if m:
        return f"{hand}：到 {m.group(1)} mm，没夹到东西"
    m = re.match(r"opened to (\d+) mm", text)
    if m:
        return f"{hand}：张开到 {m.group(1)} mm"
    m = re.match(r"still opening: fingers at (\d+) mm of the commanded (\d+)", text)
    if m:
        return f"{hand}：还在张开（{m.group(1)} / {m.group(2)} mm）"
    if text.startswith("gap not measured"):
        return f"{hand}：开度没量出来"
    return f"{hand}：{text}"[:40]


def wrap(text: str, width: int) -> list[str]:
    """Lines of at most ``width`` characters, broken after a comma where one fits."""
    lines, rest = [], text
    while len(rest) > width:
        cut = rest.rfind("，", 0, width + 1)
        cut = cut + 1 if cut > 0 else width
        lines.append(rest[:cut])
        rest = rest[cut:]
    return lines + ([rest] if rest else [])


def describe(group: dict) -> str:
    """One line for an action group: which arm, guarded or not, the gripper commands."""
    parts = [ARMS.get(group.get("active_arms"), str(group.get("active_arms")))]
    targets = [group.get(a) for a in ("left", "right") if isinstance(group.get(a), dict)]
    if targets:
        parts.append("慢速下探，碰到即止" if any(t.get("until_contact") for t in targets) else "移动")
    elif group.get("active_arms") in (None, "none"):
        parts.append(f"等待 {group.get('duration_s') or 0:g} 秒")
    for arm, command in (group.get("grippers") or {}).items():
        if not isinstance(command, dict) or command.get("command") in (None, "keep"):
            continue
        what = {"open": "张开", "close": "合拢"}.get(command["command"], f"到 {command.get('width_mm') or 0:.0f} mm")
        when = "先" if command.get("when") == "before" else "到位后"
        parts.append(f"{'左' if arm == 'left' else '右'}爪{when}{what}")
    return "，".join(parts)


def read_groups(record: Path) -> tuple[list[dict], dict[int, int], int]:
    """``(groups, round_at_step, steps)`` from execution.jsonl.

    Each group: ``start``/``end`` (control-step indices, end exclusive), ``text``, ``source`` (submitted or code),
    ``state`` (done, interrupted, refused), ``why``, ``grip`` (the gripper results reported while it ran).
    A refused plan has no steps: it sits at the step where it was refused.

    The log traces the steps of arm motion only; gripper ramps and settling are not in it. The step count is
    therefore taken from where it is exact: the simulation time of a traced step, and ``control_steps_used`` of
    every published observation (one follows each group). A group ends where the next observation says.
    """
    groups, rounds, step, current, source, round_no = [], {}, 0, None, "提交", 0
    started_in_plan, open_ended, dt = 0, [], 0.04
    for line in (record / "execution.jsonl").read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("event")
        if kind == "observation":
            try:
                used = json.loads((record / "observations" / str(event.get("observation_id")) / "observation.json")
                                  .read_text()).get("control_steps_used")
            except (OSError, ValueError):
                used = None
            if isinstance(used, (int, float)):
                step = max(step, int(used))
            for group in open_ended:  # the groups that ended since the last observation end here
                group["end"] = max(group["end"], step)
            open_ended = []
            if event.get("kind") == "plan":
                round_no = int(event.get("round") or round_no)
                rounds[step] = round_no
        elif kind == "plan":
            source, started_in_plan = ("代码" if event.get("source") else "提交"), 0
        elif kind == "group_started":
            started_in_plan += 1
            dt = float(((event.get("timing") or {}).get("control_dt_s")) or dt)
            current = {"start": step, "text": describe(event.get("requested") or {}), "source": source, "grip": [],
                       "round": round_no}
        elif kind == "control_step":
            step = max(step + 1, int(round(event["sim_time_s"] / dt))) if "sim_time_s" in event else step + 1
        elif kind == "gripper" and current is not None:
            for arm, measured in (event.get("measured") or {}).items():
                current["grip"].append(grip_text(arm, (measured or {}).get("result")))
        elif kind == "group_completed" and current is not None:
            groups.append({**current, "end": step, "state": "done", "why": ""})
            open_ended.append(groups[-1])
            current = None
        elif kind == "plan_cancelled":
            why = reason_text(event.get("reason"))
            if current is not None:
                groups.append({**current, "end": step, "state": "interrupted", "why": why})
                open_ended.append(groups[-1])
            elif started_in_plan == 0:
                groups.append({"start": step, "end": step, "text": "（没有执行）", "source": source, "grip": [],
                               "round": round_no, "state": "refused", "why": why})
            current = None
    if current is not None:
        groups.append({**current, "end": step, "state": "interrupted", "why": "本局结束"})
    return groups, rounds, step


def planner_words(record: Path) -> dict[int, str]:
    words = {}
    for path in glob.glob(str(record / "rounds" / "*" / "round.json")):
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            continue
        words[int(data.get("round") or 0)] = " ".join(str(data.get("memory") or "").split())
    return words


def episode_facts(folder: Path) -> dict:
    facts = {"task": "?", "instruction": "", "success": None, "score": None, "layout": None, "seed": None}
    try:
        episode = json.loads((folder / "record" / "episode.json").read_text())
        facts.update(task=episode.get("task") or "?", instruction=episode.get("instruction") or "",
                     seed=episode.get("seed"))
    except (OSError, ValueError):
        pass
    try:
        result = json.loads((folder / "robodojo" / "_result.json").read_text())
        detail = next(iter((result.get("details") or {}).values()), {})
        facts.update(success=bool(detail.get("success")), score=detail.get("score"), layout=detail.get("layout_id"))
    except (OSError, ValueError):
        pass
    try:  # a RoboVoLo episode: RoboLab's verdict (its score is subtask progress, not shown)
        result = json.loads((folder / "robovolo" / "result.json").read_text())
        if result.get("evaluated"):
            facts.update(success=bool(result.get("success")), task=result.get("task") or facts["task"],
                         instruction=result.get("instruction") or facts["instruction"])
    except (OSError, ValueError):
        pass
    return facts


def camera_video(folder: Path, camera: str) -> str | None:
    for platform in ("robodojo", "robovolo"):
        found = sorted(glob.glob(str(folder / platform / f"*{camera}*.mp4")))
        if found:
            return found[0]
    return None


#: The cameras shown, per platform: the large view first, then the two beside it.
ROBODOJO_VIEWS = (("cam_head", "头部相机"), ("cam_left_wrist", "左腕"), ("cam_right_wrist", "右腕"))
ROBOVOLO_VIEWS = (("cam_head", "肩上相机"), ("cam_front", "前方相机"), ("cam_right_wrist", "腕部相机"))


def fit(image, box):
    """``image`` (PIL) scaled into ``box`` keeping its aspect, centred on the background."""
    from PIL import Image

    bx0, by0, bx1, by1 = box
    width, height = bx1 - bx0, by1 - by0
    scale = min(width / image.width, height / image.height)
    size = (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale))))
    canvas = Image.new("RGB", (width, height), BG)
    canvas.paste(image.resize(size, Image.LANCZOS), ((width - size[0]) // 2, (height - size[1]) // 2))
    return canvas


def render(folder: Path, out: Path, label: str = "", facts: dict | None = None) -> dict:
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    folder, out = Path(folder), Path(out)
    record = folder / "record"
    facts = {**episode_facts(folder), **(facts or {})}
    groups, rounds, steps = read_groups(record)
    words = planner_words(record)
    views = ROBOVOLO_VIEWS if camera_video(folder, "cam_front") and not camera_video(folder, "cam_left_wrist") else ROBODOJO_VIEWS
    videos = {c: camera_video(folder, c) for c, _ in views}
    if not videos["cam_head"]:
        raise FileNotFoundError(f"no head-camera video under {folder / 'robodojo'} or {folder / 'robovolo'}")
    captures = {c: cv2.VideoCapture(p) for c, p in videos.items() if p}
    frames = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT) for cap in captures.values()))
    fonts: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

    def font(size, bold=False):
        key = (size, bold)
        if key not in fonts:
            fonts[key] = ImageFont.truetype(FONT_BOLD if bold else FONT, size)
        return fonts[key]

    group_at = {}
    for group in groups:
        for s in range(group["start"], group["end"]):
            group_at[s] = group
    round_steps = sorted(rounds)
    total = max(frames, steps, 1)
    done = sum(1 for g in groups if g["state"] == "done")
    cut = sum(1 for g in groups if g["state"] == "interrupted")
    refused = sum(1 for g in groups if g["state"] == "refused")
    if facts["success"] is None:
        outcome, outcome_colour = "没有官方结果", DIM
    else:
        outcome = ("成功" if facts["success"] else "失败") + (f"  得分 {facts['score']:g}" if facts["score"] is not None else "")
        outcome_colour = GREEN if facts["success"] else RED

    base = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(base)
    where = "".join(f"   seed {facts['seed']}" if facts["seed"] is not None else "") + (
        f" · layout {facts['layout']}" if facts["layout"] is not None else "")
    draw.text((16, 4), f"{facts['task']}{where}", font=font(24, True), fill=TEXT)
    draw.text((16, 38), label[:90], font=font(15), fill=DIM)
    draw.text((W - 330, 14), f"最终：{outcome}", font=font(24, True), fill=outcome_colour)
    x0, y0, x1, y1 = TIMELINE
    draw.rectangle((x0, y0, x1, y1), fill=(40, 40, 44))
    scale = (x1 - x0) / total
    for group in groups:
        a, b = x0 + group["start"] * scale, x0 + group["end"] * scale
        if group["state"] == "refused":
            draw.rectangle((a - 1, y0 - 5, a + 1, y1 + 5), fill=RED)
        else:
            colour = RED if group["state"] == "interrupted" else (TEAL if group["source"] == "代码" else GREEN)
            draw.rectangle((a, y0, max(a + 1, b - 1), y1), fill=colour)
    for s in round_steps:
        draw.line((x0 + s * scale, y0 - 6, x0 + s * scale, y0), fill=(230, 230, 230))
    draw.text((16, FOOT[1] + 6), f"指令：{facts['instruction']}"[:92], font=font(18), fill=DIM)
    draw.text((W - 560, FOOT[1] + 8), f"{done} 组走完，{cut} 组中断，{refused} 次被拒；绿=提交 青=代码执行 红=中断/被拒",
              font=font(15), fill=DIM)

    out.parent.mkdir(parents=True, exist_ok=True)
    writer = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", str(out)],
        stdin=subprocess.PIPE)
    panel_key, panel = None, None
    boxes = dict(zip((c for c, _ in views), (HEAD, LEFT_WRIST, RIGHT_WRIST)))
    names = dict(views)
    try:
        for index in range(frames):
            group = group_at.get(index)
            round_no = 0
            for s in round_steps:
                if s <= index:
                    round_no = rounds[s]
            key = (id(group), round_no)
            if key != panel_key:
                panel_key, panel = key, base.copy()
                pen = ImageDraw.Draw(panel)
                px, py = INFO[0] + 12, INFO[1] + 8
                pen.text((px, py), f"第 {round_no} 轮规划", font=font(18), fill=DIM)
                if group is None:
                    pen.text((px, py + 30), "保持不动", font=font(24, True), fill=TEXT)
                else:
                    pen.text((px, py + 28), ("规划器代码里执行" if group["source"] == "代码" else "规划器提交"), font=font(16), fill=DIM)
                    lines = wrap(group["text"], 15)[:3]
                    for i, line in enumerate(lines):
                        pen.text((px, py + 52 + 26 * i), line, font=font(20, True), fill=TEXT)
                    state = {"done": ("走完", GREEN), "interrupted": ("中断：" + group["why"], RED)}[group["state"]]
                    pen.rectangle((px - 2, py + 136, INFO[2] - 10, py + 166), fill=state[1])
                    pen.text((px + 4, py + 138), state[0][:16], font=font(18, True), fill=(255, 255, 255))
                    for i, line in enumerate(group["grip"][:3]):
                        pen.text((px, py + 172 + 20 * i), line[:24], font=font(15), fill=TEXT)
                said = words.get(round_no, "")
                if said:
                    pen.text((12, SAY[1] + 4), ("规划器：" + said)[:150], font=font(15), fill=DIM)
            frame = panel.copy()
            for camera, cap in captures.items():
                ok, pixels = cap.read()
                if not ok:
                    continue
                bx0, by0, bx1, by1 = boxes[camera]
                image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
                if abs(image.width * (by1 - by0) - image.height * (bx1 - bx0)) <= image.height:  # same aspect (RoboDojo)
                    frame.paste(image.resize((bx1 - bx0, by1 - by0), Image.LANCZOS), (bx0, by0))
                else:  # another aspect (RoboVoLo's 16:9): kept, centred in the box
                    frame.paste(fit(image, boxes[camera]), (bx0, by0))
            pen = ImageDraw.Draw(frame)
            for camera, (bx0, by0, _, _) in boxes.items():
                pen.text((bx0 + 8, by0 + 4), names[camera], font=font(16), fill=(255, 255, 255))
            pen.text((INFO[2] - 128, INFO[1] + 8), f"第 {min(index + 1, steps)} / {steps} 步", font=font(15), fill=DIM)
            cursor = x0 + index * scale
            pen.line((cursor, y0 - 8, cursor, y1 + 8), fill=(255, 255, 255), width=2)
            writer.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
        if frames:
            # The last picture stays for a moment under the official result.
            pen = ImageDraw.Draw(frame)
            pen.rectangle((HEAD[0], HEAD[1] + 300, HEAD[2], HEAD[1] + 420), fill=outcome_colour if facts["success"] is not None else GREY)
            pen.text((HEAD[0] + 250, HEAD[1] + 328), f"最终：{outcome}", font=font(44, True), fill=(255, 255, 255))
            still = np.asarray(frame, dtype=np.uint8).tobytes()
            for _ in range(int(1.5 * FPS)):
                writer.stdin.write(still)
    finally:
        writer.stdin.close()
        writer.wait()
        for cap in captures.values():
            cap.release()
    return {"out": str(out), "frames": frames, "steps": steps, "groups": len(groups), **facts}


def _render_job(job):
    folder, out, label, facts = job
    try:
        return render(Path(folder), Path(out), label, facts)
    except Exception as exc:  # noqa: BLE001 - one broken episode must not stop the batch
        return {"out": out, "error": f"{type(exc).__name__}: {exc}"}


def render_label(root: Path, label: str, dest: Path, workers: int = 8, title: str = "") -> list[dict]:
    """Every evaluated episode of ``label`` under ``root`` as ``dest/<task>_s<seed>_l<layout>_<result>.mp4``."""
    rows = [json.loads(line) for line in (Path(root) / "results.jsonl").read_text().splitlines() if line.strip()]
    jobs = []
    for row in rows:
        if row.get("label") != label or not row.get("evaluated") or row.get("no_verdict"):
            continue
        tag = "OK" if row.get("success") else f"{row.get('score') or 0:.2f}"
        name = f"{row['task']}_s{row['seed']}_l{row['layout']}_{tag}.mp4"
        facts = {"task": row["task"], "seed": row["seed"], "layout": row["layout"], "success": bool(row.get("success")),
                 "score": row.get("score")}
        jobs.append((str(Path(root) / "runs" / label / row["folder"]), str(Path(dest) / name), title or label, facts))
    Path(dest).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        done = list(pool.map(_render_job, jobs))
    (Path(dest) / "index.json").write_text(json.dumps(done, indent=1, ensure_ascii=False, default=str) + "\n")
    return done


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("episode", nargs="?")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--root")
    parser.add_argument("--label", default="")
    parser.add_argument("--dest")
    parser.add_argument("--title", default="")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.root:
        if not (args.label and args.dest):
            parser.error("--root needs --label and --dest")
        done = render_label(Path(args.root), args.label, Path(args.dest), args.workers, args.title)
        failed = [d for d in done if "error" in d]
        print(f"{len(done) - len(failed)} videos in {args.dest}" + (f"; {len(failed)} failed: {failed[:3]}" if failed else ""))
        return 1 if failed else 0
    if not (args.episode and args.out):
        parser.error("give an episode folder and an output file, or --root with --label and --dest")
    print(json.dumps(render(Path(args.episode), Path(args.out), args.title or args.label), ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
