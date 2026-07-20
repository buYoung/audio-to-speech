import dataclasses
import json
from pathlib import Path
from typing import Any

from model_config import ModelReference


def load_model_with_conv_axis_fix(model_reference: ModelReference):
    import mlx.core as mx
    from mlx_audio.stt.utils import load_model

    if model_reference.source == "huggingface":
        print(f"Hugging Face 모델 확인: {model_reference.value}")
        print("로컬 캐시에 없으면 mlx-audio가 Hugging Face에서 다운로드합니다.")
    model = load_model(model_reference.value)
    encoder = model.model.whisper_encoder
    fixed_names = []

    for name in ("conv1", "conv2"):
        convolution = getattr(encoder, name)
        weight = convolution.weight
        if len(weight.shape) == 3 and weight.shape[2] == 3 and weight.shape[1] != 3:
            convolution.weight = weight.transpose(0, 2, 1)
            fixed_names.append(name)

    mx.eval(encoder.conv1.weight, encoder.conv2.weight)
    if fixed_names:
        print(f"메모리상 가중치 축 보정: {', '.join(fixed_names)}")
    return model


def to_plain_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            field.name: to_plain_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {key: to_plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_value(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def default_output_paths(input_path: Path, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    return (
        output_dir / f"{stem}.transcription.json",
        output_dir / f"{stem}.transcription.txt",
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary_path.replace(path)


def write_transcription(
    json_path: Path, text_path: Path, payload: dict[str, Any]
) -> None:
    write_json(json_path, payload)
    text_path.write_text(
        str(payload.get("text", "")).strip() + "\n", encoding="utf-8"
    )


def format_timestamp(seconds: float) -> str:
    return f"{seconds:.2f}"


def segment_to_transcript_text(segment: dict[str, Any]) -> str:
    start = format_timestamp(float(segment.get("start", 0.0)))
    end = format_timestamp(float(segment.get("end", 0.0)))
    text = str(segment.get("text", "")).strip()
    return f"[{start}]{text}[{end}]"
