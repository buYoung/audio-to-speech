import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


@dataclass(frozen=True)
class ModelReference:
    source: str
    value: str


def _require_non_empty_string(model_config: dict[str, Any], key: str) -> str:
    value = model_config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"config.json의 model.{key}에 문자열 값이 필요합니다.")
    return value.strip()


def load_model_reference(config_path: Path) -> ModelReference:
    resolved_config_path = config_path.expanduser().resolve()
    if not resolved_config_path.is_file():
        raise FileNotFoundError(f"모델 설정 파일을 찾을 수 없습니다: {resolved_config_path}")

    payload = json.loads(resolved_config_path.read_text(encoding="utf-8"))
    model_config = payload.get("model")
    if not isinstance(model_config, dict):
        raise ValueError("config.json에 model 객체가 필요합니다.")

    source = _require_non_empty_string(model_config, "source").lower()
    if source == "huggingface":
        repository_id = _require_non_empty_string(model_config, "id")
        if repository_id.count("/") != 1:
            raise ValueError(
                "model.id는 '소유자/저장소' 형식의 Hugging Face 저장소 ID여야 합니다."
            )
        return ModelReference(source=source, value=repository_id)

    if source == "local":
        configured_path = Path(_require_non_empty_string(model_config, "path")).expanduser()
        if not configured_path.is_absolute():
            configured_path = resolved_config_path.parent / configured_path
        model_path = configured_path.resolve()
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"로컬 모델 폴더를 찾을 수 없습니다: {model_path}\n"
                "로컬 모델이 없다면 config.json을 다음처럼 지정하세요:\n"
                '{"model":{"source":"huggingface",'
                '"id":"majentik/MOSS-Transcribe-Diarize-MLX-8bit"}}'
            )
        return ModelReference(source=source, value=str(model_path))

    raise ValueError("model.source는 'local' 또는 'huggingface'여야 합니다.")

