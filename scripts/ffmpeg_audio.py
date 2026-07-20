import json
import shutil
import subprocess
from pathlib import Path


SUPPORTED_INPUT_SUFFIXES = {".m4a", ".mp3"}


def require_ffmpeg_tools() -> tuple[str, str]:
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg를 PATH에서 찾을 수 없습니다.")
    if ffprobe_path is None:
        raise RuntimeError("ffprobe를 PATH에서 찾을 수 없습니다.")
    return ffmpeg_path, ffprobe_path


def validate_audio_input(input_path: Path) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {input_path}")
    if input_path.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_INPUT_SUFFIXES))
        raise ValueError(f"지원하지 않는 입력 형식입니다: {input_path.suffix} ({supported})")


def probe_duration_seconds(input_path: Path, ffprobe_path: str) -> float:
    completed = subprocess.run(
        [
            ffprobe_path,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(input_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    duration = float(payload["format"]["duration"])
    if duration <= 0:
        raise ValueError(f"유효한 음원 길이를 확인할 수 없습니다: {input_path}")
    return duration


def write_standard_mp3_segment(
    input_path: Path,
    output_path: Path,
    start_seconds: float,
    duration_seconds: float,
    ffmpeg_path: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_seconds:.6f}",
            "-i",
            str(input_path),
            "-t",
            f"{duration_seconds:.6f}",
            "-vn",
            "-map_metadata",
            "-1",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(output_path),
        ],
        check=True,
    )

