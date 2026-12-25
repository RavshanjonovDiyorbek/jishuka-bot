"""Smart sticker & GIF mood taxonomy, emoji mapping, and synonym resolution."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile

logger = logging.getLogger("jishuka-sticker-ai")

STICKER_TAGS: tuple[str, ...] = (
    "love",
    "blush",
    "laugh",
    "angry",
    "sad",
    "shock",
    "tease",
    "hi",
    "cool",
    "hug",
    "tired",
    "jealous",
)

STICKER_TAG_LABELS: dict[str, str] = {
    "love": "❤️ Sevgi/Mehr",
    "blush": "😊 Uyatchan",
    "laugh": "😂 Kulgi",
    "angry": "😤 Araz/Jahl",
    "sad": "😢 Xafa",
    "shock": "😱 Hayron",
    "tease": "😏 Sho'x/Hazil",
    "hi": "👋 Salom/Xayr",
    "cool": "🔥 Zo'r/Maqtov",
    "hug": "🤗 Quchoqlash",
    "tired": "😴 Charchagan",
    "jealous": "😒 Rashk",
}

STICKER_TAG_SYNONYMS: dict[str, str] = {
    "happy": "laugh",
    "smile": "laugh",
    "funny": "laugh",
    "lol": "laugh",
    "mad": "angry",
    "annoyed": "angry",
    "pout": "angry",
    "cry": "sad",
    "upset": "sad",
    "shy": "blush",
    "cute": "blush",
    "flirt": "love",
    "kiss": "love",
    "heart": "love",
    "warm": "love",
    "bye": "hi",
    "hello": "hi",
    "wave": "hi",
    "sleep": "tired",
    "sleepy": "tired",
    "bored": "tired",
    "wow": "shock",
    "surprised": "shock",
    "omg": "shock",
    "fire": "cool",
    "nice": "cool",
    "wink": "tease",
    "playful": "tease",
    "smirk": "tease",
    "cuddle": "hug",
    "envy": "jealous",
    "suspicious": "jealous",
}

EMOJI_TO_STICKER_TAG: dict[str, str] = {
    # love
    "❤️": "love", "❤": "love", "💕": "love", "💖": "love", "💗": "love", "💓": "love",
    "💞": "love", "💘": "love", "💝": "love", "😍": "love", "🥰": "love", "😘": "love",
    "😗": "love", "😙": "love", "😚": "love", "💋": "love", "♥️": "love", "🫶": "love",
    # blush
    "😊": "blush", "☺️": "blush", "☺": "blush", "😳": "blush", "🙈": "blush",
    "🥺": "blush", "🤭": "blush", "🫣": "blush", "🌸": "blush",
    # laugh
    "😂": "laugh", "🤣": "laugh", "😁": "laugh", "😆": "laugh", "😄": "laugh",
    "😃": "laugh", "😀": "laugh", "😹": "laugh", "💀": "laugh", "🤪": "laugh",
    # angry
    "😤": "angry", "😡": "angry", "🤬": "angry", "😠": "angry", "💢": "angry",
    "🙄": "angry", "😑": "angry",
    # sad
    "😢": "sad", "😭": "sad", "😞": "sad", "😔": "sad", "😟": "sad",
    "☹️": "sad", "🙁": "sad", "💔": "sad", "😿": "sad", "😥": "sad", "😓": "sad",
    # shock
    "😱": "shock", "🤯": "shock", "😲": "shock", "😮": "shock", "😯": "shock",
    "😨": "shock", "😰": "shock", "😧": "shock", "❗": "shock", "❓": "shock", "🤔": "shock",
    # tease
    "😏": "tease", "😉": "tease", "😜": "tease", "😝": "tease", "😛": "tease",
    "😈": "tease", "🙃": "tease", "😎": "cool", "😼": "tease", "💅": "tease",
    # hi
    "👋": "hi", "🫡": "hi", "✌️": "hi", "✌": "hi", "🙏": "hi", "🤝": "hi",
    # cool
    "🔥": "cool", "💯": "cool", "👍": "cool", "👏": "cool", "🎉": "cool",
    "🥳": "cool", "🤩": "cool", "✨": "cool", "⭐": "cool", "💪": "cool", "👌": "cool",
    # hug
    "🤗": "hug", "🫂": "hug", "🤍": "hug", "🥹": "hug",
    # tired
    "😴": "tired", "🥱": "tired", "😪": "tired", "😩": "tired", "😫": "tired",
    "🥴": "tired", "😵": "tired", "☕": "tired",
    # jealous
    "🤨": "jealous", "🧐": "jealous", "👀": "jealous", "😒": "jealous",
}


def normalize_sticker_tag(tag: str) -> str | None:
    """Normalize a raw tag or synonym into one of the canonical STICKER_TAGS."""
    clean = (tag or "").strip().lower().strip("[]#.,! ")
    if not clean:
        return None
    if clean in STICKER_TAGS:
        return clean
    if clean in STICKER_TAG_SYNONYMS:
        return STICKER_TAG_SYNONYMS[clean]
    for candidate in STICKER_TAGS:
        if candidate in clean:
            return candidate
    return None


def resolve_saved_sticker_tag(requested_tag: str, available_tags: set[str]) -> str | None:
    """Resolve an AI-requested sticker tag to an actually saved tag via exact match or synonym."""
    if not requested_tag or not available_tags:
        return None
    clean = requested_tag.strip().lower()
    if clean in available_tags:
        return clean
    canonical = normalize_sticker_tag(clean)
    if canonical and canonical in available_tags:
        return canonical
    # Try reverse synonyms: if model asked for canonical tag, match any saved synonym
    if canonical:
        for syn, target in STICKER_TAG_SYNONYMS.items():
            if target == canonical and syn in available_tags:
                return syn
    return None


def classify_sticker_emoji(emoji: str) -> str | None:
    """Map a Telegram sticker emoji string to a canonical mood tag if recognized."""
    if not emoji:
        return None
    stripped = emoji.strip()
    if stripped in EMOJI_TO_STICKER_TAG:
        return EMOJI_TO_STICKER_TAG[stripped]
    for ch in stripped:
        if ch in EMOJI_TO_STICKER_TAG:
            return EMOJI_TO_STICKER_TAG[ch]
    return None


def _resolve_ffmpeg_bin() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


_GRID_LINE_RE = re.compile(r"^\s*[-*•]?\s*(\d{1,3})\s*[:=\-.)]\s*([a-zA-Z_]+)(?:\s*\|\s*(.+?))?\s*$")


def parse_grid_classification_rich(raw_text: str, count: int) -> dict[int, tuple[str, str]]:
    """Parse Vision grid lines ('1:laugh|mushuk kulyapti', '2:angry') into {1..count: (tag, desc)}."""
    result: dict[int, tuple[str, str]] = {}
    if not raw_text or count <= 0:
        return result
    for line in raw_text.splitlines():
        m = _GRID_LINE_RE.match(line.strip())
        if not m:
            continue
        idx = int(m.group(1))
        if not (1 <= idx <= count):
            continue
        norm = normalize_sticker_tag(m.group(2))
        if norm:
            desc = (m.group(3) or "").strip(" .,;:|[]")[:120]
            result[idx] = (norm, desc)
    return result


def parse_grid_classification(raw_text: str, count: int) -> dict[int, str]:
    """Parse Vision grid classification lines ('1:laugh', '2:angry|izoh') into {1..count: tag}."""
    rich = parse_grid_classification_rich(raw_text, count)
    return {idx: tag for idx, (tag, _) in rich.items()}


def build_sticker_grid_jpeg(tiles: list[bytes], cols: int = 4, cell_size: int = 256) -> bytes | None:
    """Compose up to 12 sticker/thumbnail/video blobs into a clean row-major JPEG contact sheet via ffmpeg."""
    if not tiles:
        return None
    ffmpeg_bin = _resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        logger.warning("ffmpeg binary not found; cannot build sticker grid")
        return None

    safe_cols = max(1, min(int(cols), len(tiles), 4))
    rows = (len(tiles) + safe_cols - 1) // safe_cols
    total_cells = rows * safe_cols
    inner_bg = cell_size - 16
    fit_size = cell_size - 24

    try:
        with tempfile.TemporaryDirectory(prefix="jishuka_grid_") as tmp:
            tile_paths: list[str] = []
            blank_path = os.path.join(tmp, "blank.jpg")
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=c=0x222222:s={cell_size}x{cell_size}",
                    "-frames:v",
                    "1",
                    "-q:v",
                    "5",
                    blank_path,
                ],
                capture_output=True,
                timeout=10,
                check=False,
            )

            for i, raw in enumerate(tiles):
                in_path = os.path.join(tmp, f"in_{i:02d}.bin")
                out_path = os.path.join(tmp, f"tile_{i:02d}.jpg")
                with open(in_path, "wb") as f:
                    f.write(raw)
                proc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-i",
                        in_path,
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=c=0xF4F4F4:s={inner_bg}x{inner_bg}",
                        "-filter_complex",
                        (
                            f"[0:v]scale={fit_size}:{fit_size}:force_original_aspect_ratio=decrease,"
                            f"format=rgba[fg];[1:v][fg]overlay=(W-w)/2:(H-h)/2,"
                            f"pad={cell_size}:{cell_size}:8:8:0xCCCCCC,format=yuvj420p"
                        ),
                        "-frames:v",
                        "1",
                        "-q:v",
                        "4",
                        out_path,
                    ],
                    capture_output=True,
                    timeout=12,
                    check=False,
                )
                if proc.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                    tile_paths.append(out_path)
                elif os.path.exists(blank_path):
                    tile_paths.append(blank_path)
                else:
                    return None

            while len(tile_paths) < total_cells:
                if not os.path.exists(blank_path):
                    return None
                tile_paths.append(blank_path)

            if len(tile_paths) == 1:
                with open(tile_paths[0], "rb") as f:
                    return f.read()

            grid_path = os.path.join(tmp, "grid.jpg")
            cmd: list[str] = [ffmpeg_bin, "-y"]
            for p in tile_paths:
                cmd.extend(["-i", p])
            inputs_ref = "".join(f"[{i}:v]" for i in range(total_cells))
            layout = "|".join(
                f"{(i % safe_cols) * cell_size}_{(i // safe_cols) * cell_size}"
                for i in range(total_cells)
            )
            cmd.extend(
                [
                    "-filter_complex",
                    f"{inputs_ref}xstack=inputs={total_cells}:layout={layout},format=yuvj420p",
                    "-frames:v",
                    "1",
                    "-q:v",
                    "4",
                    grid_path,
                ]
            )
            res = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
            if res.returncode == 0 and os.path.exists(grid_path):
                with open(grid_path, "rb") as f:
                    data = f.read()
                if data.startswith(b"\xff\xd8"):
                    return data
            logger.warning(
                "ffmpeg sticker grid failed (rc=%s): %s",
                res.returncode,
                res.stderr.decode("utf-8", errors="ignore")[:250],
            )
    except Exception as err:
        logger.warning("build_sticker_grid_jpeg error: %s", err)
    return None
