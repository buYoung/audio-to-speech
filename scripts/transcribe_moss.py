#!/usr/bin/env python3
import argparse
import time
from pathlib import Path

from ffmpeg_audio import validate_audio_input
from moss_common import (
    default_output_paths,
    load_model_with_conv_axis_fix,
    to_plain_value,
    write_transcription,
)
from model_config import DEFAULT_CONFIG_PATH, load_model_reference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MOSS 모델로 전체 음원을 한 번에 전사합니다."
    )
    parser.add_argument("input", type=Path, help="입력 오디오 파일")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="모델 설정 JSON"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="결과 폴더"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=32768, help="최대 출력 토큰 수"
    )
    parser.add_argument("--prompt", help="모델에 전달할 선택적 전사 지시문")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    validate_audio_input(input_path)
    model_reference = load_model_reference(args.config)

    json_path, text_path = default_output_paths(input_path, args.output_dir)
    print(f"모델 로딩: {model_reference.value}")
    model = load_model_with_conv_axis_fix(model_reference)

    started_at = time.monotonic()
    result = model.generate(
        str(input_path), max_tokens=args.max_tokens, prompt=args.prompt
    )
    inference_seconds = time.monotonic() - started_at
    payload = to_plain_value(result)
    if not isinstance(payload, dict):
        payload = {"text": str(payload)}
    payload["source"] = str(input_path)
    payload["model"] = model_reference.value
    payload["model_source"] = model_reference.source
    payload["inference_seconds"] = inference_seconds

    write_transcription(json_path, text_path, payload)
    print(f"완료: {text_path}")
    print(f"구간 수: {len(payload.get('segments') or [])}")
    print(f"처리 시간: {inference_seconds:.1f}초")


if __name__ == "__main__":
    main()
