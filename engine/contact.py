"""Contact sheet of a finished video: one tile per scene, taken at the middle of that scene (from the render's own timeline),
never at fixed time steps. So tile n always shows scene n, however long each scene is.

  python -m engine.contact video.mp4 runs/run-011/run.json [sheet.jpg]"""
import io, json, subprocess, sys


def timeline(starts, durs):
    """The render's scene times as [{"scene", "start", "end"}] (seconds)."""
    return [{"scene": i, "start": round(s, 3), "end": round(s + d, 3)} for i, (s, d) in enumerate(zip(starts, durs))]


def midpoints(tl): return [round((s["start"] + s["end"]) / 2, 3) for s in tl]


def frame_at(video, t, width=216):
    from PIL import Image
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1", "-vf", f"scale={width}:-2", "-f", "image2pipe", "-c:v", "mjpeg", "-"],
                         capture_output=True).stdout
    return Image.open(io.BytesIO(raw)).convert("RGB") if raw else None


def sheet(video, tl, out, cols=5, width=216, label=True):
    """Writes the sheet to `out`; returns the times sampled. Each tile is labelled with its scene number and time."""
    from PIL import Image, ImageDraw
    times = midpoints(tl); tiles = [frame_at(video, t, width) for t in times]
    h = max((im.height for im in tiles if im), default=width * 16 // 9); cols = min(cols, max(1, len(tiles))); rows = -(-len(tiles) // cols)
    im = Image.new("RGB", (cols * width, rows * h), (16, 16, 16)); d = ImageDraw.Draw(im)
    for k, (tile, t) in enumerate(zip(tiles, times)):
        x, y = (k % cols) * width, (k // cols) * h
        if tile: im.paste(tile, (x, y))
        if label: d.rectangle([x, y + h - 16, x + width, y + h], fill=(0, 0, 0)); d.text((x + 4, y + h - 14), f"scene {tl[k]['scene'] + 1}  {t:.2f} s", fill=(255, 255, 255))
    im.save(out, quality=88); return times


def main(argv):
    video, record = argv[0], json.load(open(argv[1])); out = argv[2] if len(argv) > 2 else video.rsplit(".", 1)[0] + "-sheet.jpg"
    versions = ((record.get("stages") or {}).get("render") or {}).get("output", {}).get("versions") or []
    tl = next((v["timeline"] for v in reversed(versions) if v.get("timeline")), None)
    if not tl: raise SystemExit("This run has no scene timeline (it was rendered before contact sheets were added).")
    print(out, sheet(video, tl, out))


if __name__ == "__main__":
    main(sys.argv[1:])
