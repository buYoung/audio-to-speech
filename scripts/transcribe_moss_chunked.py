#!/usr/bin/env python3
import argparse
import math
import time
from pathlib import Path
from typing import Any

from ffmpeg_audio import (
    probe_duration_seconds,
    require_ffmpeg_tools,
    validate_audio_input,
    write_standard_mp3_segment,
)
from moss_common import (
    default_output_paths,
    load_model_with_conv_axis_fix,
    segment_to_transcript_text,
    to_plain_value,
    write_json,
    write_transcription,
)
from model_config import DEFAULT_CONFIG_PATH, load_model_reference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MOSS 모델로 음원을 자동 분할해 순차 전사합니다."
    )
    parser.add_argument("input", type=Path, help="입력 오디오 파일")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="모델 설정 JSON"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="결과 폴더"
    )
    parser.add_argument(
        "--chunk-minutes", type=float, default=10.0, help="기본 조각 길이(분)"
    )
    parser.add_argument(
        "--overlap-seconds", type=float, default=5.0, help="경계 중첩 길이(초)"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=8192, help="조각당 최대 출력 토큰 수"
    )
    parser.add_argument("--prompt", help="모델에 전달할 선택적 전사 지시문")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.chunk_minutes <= 0:
        raise ValueError("--chunk-minutes는 0보다 커야 합니다.")
    if args.overlap_seconds < 0:
        raise ValueError("--overlap-seconds는 0 이상이어야 합니다.")
    if args.overlap_seconds >= args.chunk_minutes * 60:
        raise ValueError("--overlap-seconds는 조각 길이보다 짧아야 합니다.")
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens는 0보다 커야 합니다.")


def shift_owned_segments(
    segments: list[dict[str, Any]],
    context_start_seconds: float,
    ownership_start_seconds: float,
    ownership_end_seconds: float,
    is_last_chunk: bool,
) -> list[dict[str, Any]]:
    owned_segments = []
    for segment in segments:
        shifted = dict(segment)
        shifted["start"] = float(segment.get("start", 0.0)) + context_start_seconds
        shifted["end"] = float(segment.get("end", 0.0)) + context_start_seconds
        midpoint = (shifted["start"] + shifted["end"]) / 2
        is_owned = midpoint >= ownership_start_seconds and (
            midpoint < ownership_end_seconds
            or (is_last_chunk and midpoint <= ownership_end_seconds)
        )
        if is_owned:
            owned_segments.append(shifted)
    return owned_segments


def main() -> None:
    args = parse_args()
    validate_args(args)
    input_path = args.input.expanduser().resolve()
    validate_audio_input(input_path)
    model_reference = load_model_reference(args.config)

    ffmpeg_path, ffprobe_path = require_ffmpeg_tools()
    json_path, text_path = default_output_paths(input_path, args.output_dir)
    partial_path = json_path.with_name(json_path.stem + ".partial.json")
    chunks_dir = args.output_dir / f"{input_path.stem}.chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    print(f"음원 길이 확인: {input_path}")
    audio_duration = probe_duration_seconds(input_path, ffprobe_path)
    chunk_seconds = args.chunk_minutes * 60
    chunk_count = math.ceil(audio_duration / chunk_seconds)

    print(f"모델 로딩: {model_reference.value}")
    model = load_model_with_conv_axis_fix(model_reference)
    merged_segments: list[dict[str, Any]] = []
    completed_chunks: list[dict[str, Any]] = []
    total_inference_seconds = 0.0

    for chunk_index in range(chunk_count):
        ownership_start = chunk_index * chunk_seconds
        ownership_end = min(audio_duration, ownership_start + chunk_seconds)
        context_start = max(0.0, ownership_start - args.overlap_seconds)
        context_end = min(audio_duration, ownership_end + args.overlap_seconds)
        context_duration = context_end - context_start
        chunk_path = chunks_dir / f"chunk_{chunk_index + 1:04d}.mp3"

        print(
            f"MP3 생성 {chunk_index + 1}/{chunk_count}: "
            f"{context_start:.1f}~{context_end:.1f}초 -> {chunk_path}"
        )
        write_standard_mp3_segment(
            input_path,
            chunk_path,
            context_start,
            context_duration,
            ffmpeg_path,
        )
        print(f"전사 {chunk_index + 1}/{chunk_count}: {chunk_path.name}")
        started_at = time.monotonic()
        result = model.generate(
            str(chunk_path), max_tokens=args.max_tokens, prompt=args.prompt
        )
        inference_seconds = time.monotonic() - started_at
        total_inference_seconds += inference_seconds
        plain_result = to_plain_value(result)
        if not isinstance(plain_result, dict):
            plain_result = {"text": str(plain_result), "segments": []}

        local_segments = plain_result.get("segments") or []
        owned_segments = shift_owned_segments(
            local_segments,
            context_start,
            ownership_start,
            ownership_end,
            chunk_index == chunk_count - 1,
        )
        merged_segments.extend(owned_segments)
        completed_chunks.append(
            {
                "index": chunk_index,
                "path": str(chunk_path.resolve()),
                "format": "mp3",
                "sample_rate": 16000,
                "channels": 1,
                "bit_rate": 64000,
                "context_start": context_start,
                "context_end": context_end,
                "ownership_start": ownership_start,
                "ownership_end": ownership_end,
                "inference_seconds": inference_seconds,
                "raw_text": plain_result.get("text", ""),
                "owned_segment_count": len(owned_segments),
            }
        )
        write_json(
            partial_path,
            {
                "source": str(input_path),
                "model": model_reference.value,
                "model_source": model_reference.source,
                "audio_duration": audio_duration,
                "completed_chunk_count": len(completed_chunks),
                "chunk_count": chunk_count,
                "chunks": completed_chunks,
                "segments": merged_segments,
            },
        )
        print(
            f"조각 완료: {inference_seconds:.1f}초, "
            f"채택 구간 {len(owned_segments)}개"
        )

    merged_segments.sort(key=lambda segment: (segment["start"], segment["end"]))
    transcript_text = "".join(
        segment_to_transcript_text(segment) for segment in merged_segments
    )
    payload = {
        "text": transcript_text,
        "language": None,
        "segments": merged_segments,
        "source": str(input_path),
        "model": model_reference.value,
        "model_source": model_reference.source,
        "audio_duration": audio_duration,
        "inference_seconds": total_inference_seconds,
        "chunk_minutes": args.chunk_minutes,
        "overlap_seconds": args.overlap_seconds,
        "chunks_dir": str(chunks_dir.resolve()),
        "chunks": completed_chunks,
    }
    write_transcription(json_path, text_path, payload)
    partial_path.unlink(missing_ok=True)
    print(f"완료: {text_path}")
    print(f"구간 수: {len(merged_segments)}")
    print(f"총 처리 시간: {total_inference_seconds:.1f}초")


if __name__ == "__main__":
    main()
