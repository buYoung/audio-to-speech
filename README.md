# MLX Audio 음성 전사 도구

`mlx-audio`와 MOSS-Transcribe-Diarize 모델을 직접 사용해 M4A/MP3 음성을 전사합니다. oMLX 앱, oMLX 서버, API 키는 필요하지 않습니다.

> **macOS 전용**: 이 도구는 Apple의 MLX 프레임워크에 의존하므로 Apple Silicon Mac(macOS)에서만 동작합니다. Windows와 Linux는 지원하지 않습니다.

긴 음원은 FFmpeg로 10분 단위 MP3 파일을 만든 뒤 순차 전사하고, 각 결과를 원본 타임스탬프 기준의 TXT/JSON 하나로 병합합니다.

## 요구 사항

- macOS (Apple Silicon) 전용 — Windows/Linux 미지원
- `uv` 설치
- `ffmpeg`, `ffprobe` 설치 및 `PATH` 등록
- 인터넷 연결: Hugging Face 모델이 로컬 캐시에 없을 때만 필요

## 설치

이 프로젝트의 Python 버전과 모든 의존성은 `uv`로만 관리합니다. `pip`, `python -m venv`, `requirements.txt`는 사용하지 않습니다.

저장소 루트에서 잠금 파일 기준으로 환경을 설치합니다.

```bash
cd /Users/buyonglee/Documents/work/private/audio-to-speech

uv python install 3.11
uv sync --frozen
```

Python 버전은 `.python-version`과 `pyproject.toml`에서 `3.11`로 고정됩니다. 의존성 버전은 `uv.lock`에 고정되며, `scripts/run.sh`도 `uv run --frozen`으로 실행해 잠금 파일과 다른 해석을 막습니다. MLX는 Apple Silicon 환경이 필요합니다.

## 모델 설정

모델은 저장소 루트의 `config.json`에서 지정합니다. 기본 설정은 Hugging Face 모델을 사용합니다.

```json
{
  "model": {
    "source": "huggingface",
    "id": "majentik/MOSS-Transcribe-Diarize-MLX-8bit"
  }
}
```

Hugging Face 캐시에 모델이 없으면 실행 시 다운로드 안내를 출력하고 `mlx-audio`가 자동으로 다운로드합니다. 공개 모델은 별도 토큰이 필요하지 않습니다. 비공개 모델이나 다운로드 제한에 걸린 경우 `HF_TOKEN` 환경 변수를 설정합니다.

이미 내려받은 로컬 모델을 사용하려면 다음처럼 설정합니다. 상대 경로는 `config.json`이 있는 폴더를 기준으로 해석합니다.

```json
{
  "model": {
    "source": "local",
    "path": "./models/MOSS-Transcribe-Diarize-MLX-8bit"
  }
}
```

로컬 경로가 없으면 실행을 중단하고 Hugging Face 방식으로 변경하는 설정 예시를 보여줍니다.

다른 설정 파일을 사용하려면 `--config`를 전달합니다.

```bash
./scripts/run.sh scripts/transcribe_moss_chunked.py \
  "/path/to/audio.m4a" \
  --config "/path/to/config.json"
```

## 권장: 10분 자동 분할 MP3 전사

```bash
./scripts/run.sh scripts/transcribe_moss_chunked.py \
  "/path/to/audio.m4a" \
  --output-dir ./outputs
```

현재 저장된 파일 실행 예시:

```bash
./scripts/run.sh scripts/transcribe_moss_chunked.py \
  "/Users/buyonglee/Documents/work/private/audio-to-speech/m4a/20260720_145523.m4a" \
  --output-dir ./outputs
```

입력은 `.m4a`와 `.mp3`를 지원합니다. 기본 처리 흐름은 다음과 같습니다.

- ffprobe로 원본 음원 길이 확인
- FFmpeg로 10분 소유 구간마다 앞뒤 5초가 겹치는 MP3 생성
- 모든 조각을 16kHz, 모노, 64kbps MP3로 저장
- MLX 모델은 한 번만 로딩하고 조각을 순차 전사
- 구간의 중간점이 속한 10분 영역을 기준으로 경계 중복 제거
- 조각의 로컬 타임스탬프를 원본 음원의 절대 타임스탬프로 변환
- 조각이 끝날 때마다 `*.partial.json` 체크포인트 갱신
- 모든 조각을 하나의 TXT와 JSON으로 병합

조각 길이와 중첩 길이는 변경할 수 있습니다.

```bash
./scripts/run.sh scripts/transcribe_moss_chunked.py \
  "/path/to/audio.mp3" \
  --chunk-minutes 8 \
  --overlap-seconds 5 \
  --max-tokens 8192 \
  --output-dir ./outputs
```

생성 파일:

```text
outputs/<입력파일명>.chunks/chunk_0001.mp3
outputs/<입력파일명>.chunks/chunk_0002.mp3
outputs/<입력파일명>.transcription.txt
outputs/<입력파일명>.transcription.json
```

성공하면 분할 MP3는 보존되고 중간 체크포인트만 삭제됩니다. 같은 출력 폴더로 다시 실행하면 해당 입력 이름의 분할 MP3를 덮어씁니다. 실행이 중단되면 `*.partial.json`에서 완료된 조각과 원문 응답을 확인할 수 있습니다. 체크포인트를 이용한 자동 재개는 아직 지원하지 않습니다.

## 전체 음원 단일 전사

```bash
./scripts/run.sh scripts/transcribe_moss.py \
  "/path/to/audio.mp3" \
  --max-tokens 32768 \
  --output-dir ./outputs
```

긴 음원은 입력 문맥이 커지면서 처리 속도가 비선형적으로 느려지고 모델 문맥 한도에 가까워질 수 있습니다. 약 20분 이상의 음원에는 자동 분할 스크립트를 권장합니다.

## FFmpeg 변환 규격

자동 분할 스크립트는 입력이 M4A이든 MP3이든 각 조각을 다음 규격의 MP3로 다시 인코딩합니다.

```text
codec: libmp3lame
sample rate: 16000Hz
channels: mono
bit rate: 64kbps
metadata: removed
```

## 제한 사항

- 자동 전사 결과이므로 고유명사와 전문 용어는 검수가 필요합니다.
- 분할 전사에서는 각 조각이 독립적으로 화자를 추론하므로 `[S01]`, `[S02]`가 음원 전체에서 동일 인물을 보장하지 않습니다.
- 여러 조각을 동시에 실행하면 같은 Metal GPU에서 메모리와 연산이 경합할 수 있으므로 순차 실행합니다.
- `JSON`의 `inference_seconds`는 처리 시간이고 `audio_duration`은 원본 음원 길이입니다.
- 현재 MOSS 8비트 모델에서 필요한 경우 Whisper 합성곱 가중치 축을 로딩 후 메모리에서만 보정합니다. 모델 파일은 변경하지 않습니다.
