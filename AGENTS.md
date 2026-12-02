# AGENTS.md — GUI VLM Benchmark Pipeline

## 1. 목표 및 작업 범위

모바일 앱 사용법 안내용 VLM 후보를 PC에서 동일한 데이터로 평가하고, 실제 모바일 최적화 연구에 사용할 모델 1~2개를 선별한다. 입력은 디지털 스크린샷과 사용자 지시이며, 출력은 UI 위치 또는 다음 행동이다. 기존 `gui_vlm_validation_guide_revised.pdf`(2026-12-02)를 기반으로 하되, 아래 구현 지침과 실제 환경 점검 결과를 우선한다.

- 이번 작업: 환경 점검, 모델/데이터셋 다운로드, 데이터 정규화, vLLM 서버 관리, 병렬 추론, 자동 평가, 결과 저장/재개 및 보고서.
- 제외: 모바일 앱 개발, 실제 터치 실행, 모델 학습, 커널 수정, 양자화 직접 구현, 웹 대시보드, MLflow, Kubernetes.
- PC 처리량은 평가 시간을 단축하기 위한 지표일 뿐이다. 모바일 latency/energy 또는 실제 앱 과업 성공률로 해석하지 않는다.
- 정확도는 원본 BF16으로 먼저 검증한다. 모바일 양자화본은 추후 동일 샘플에서 재검증한다.

## 2. 현재 환경과 변경 금지 사항

서버와 벤치마크 CLI는 프로젝트의 .venv-vllm 환경을 함께 사용한다. .venv-benchmark는 폐기된 경로이므로 탐색, 생성, 확인 질문에서 제외한다. 설치된 정확한 버전과 실제 이미지 추론 성공 여부는 작업 시작 시 확인한다.

| 항목 | 설정 |
|---|---|
| OS | Ubuntu 24.04.5 LTS / WSL2 |
| 프로젝트 루트 | `~/gui-vlm-workspace` |
| vLLM 실행 파일 | `~/gui-vlm-workspace/.venv-vllm/bin/vllm` |
| Benchmark Python | `~/gui-vlm-workspace/.venv-vllm/bin/python` |
| Python | 신규 환경 3.12 |
| GPU | 단일 GPU, VRAM 32GB, CUDA_VISIBLE_DEVICES=0 |
| HF_HOME | `~/.cache/huggingface` (기존 캐시 공유) |
| 이전 환경 | `~/vllm-workspace` — 수정 금지 |
| 서버 | localhost, OpenAI-compatible API |

기존 환경에서 관측된 드라이버는 617.42, PyTorch는 2.13.0+cu130이었다. 이는 신규 환경의 버전이 아니다. 신규 환경의 CUDA/PyTorch/vLLM/Transformers 버전을 추측하지 말고 기록한다. 이전 디스크 여유 737GB와 캐시 99GB는 참고값이며 재측정한다. GPU 제품명은 보고서에 기록하지 않는다.

**금지:** 사용자 승인 없이 기존 가상환경 재설치/업그레이드, CUDA/드라이버 변경, HF 캐시 삭제, 기존 프로세스 종료, 외부 공개 서버 바인딩, `trust_remote_code` 활성화, 인증 토큰 출력 또는 Git 커밋. vLLM 가상환경에 benchmark 의존성을 설치하지 않는다. 기존 Git 변경과 파일을 보존한다.

### Phase 0 — 환경 확인

```bash
cd ~/gui-vlm-workspace
.venv-vllm/bin/vllm --version
uv pip check --python .venv-vllm/bin/python
.venv-vllm/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
nvidia-smi --query-gpu=index,memory.total,memory.used,memory.free,driver_version --format=csv
df -h .
.venv-vllm/bin/vllm serve --help
```

실제 BF16 CUDA 연산, 설치 패키지 버전, GPU 여유 메모리, 포트 사용 여부, 기존 프로젝트 파일을 확인한다. `requirements/`의 기존 freeze 파일을 보존하고 현재 상태를 별도 기록한다. 환경 점검 실패 시 원인을 기록하고 해당 단계에서 중단한다. 임의 설치로 해결하지 않는다.

## 3. 모델 Registry

평가 후보는 제작자 표기 기준 최대 3B급으로 제한한다. 0.8B 기준 모델은 유지한다.

`configs/models.yaml`에 모델 ID, alias, priority, revision, dtype, adapter, runtime options, mobile compatibility를 정의한다. revision은 최초 다운로드 시 실제 commit SHA로 해석해 manifest에 기록하고 이후 실험에 재사용한다. 공식 모델 카드 및 현재 vLLM 지원 여부를 확인한 뒤 실행한다.

| 우선 | alias | Hugging Face ID | PC 정밀도 | 모바일 권장 / 호환성 |
|---:|---|---|---|---|
| 1 | qwen08 | Qwen/Qwen3.5-0.8B | BF16 | MLX 4-bit, iOS 우선 후보 |
| 2 | owl2 | mPLUG/GUI-Owl-1.5-2B-Instruct | BF16 | MLX 4-bit, iOS 조건부 |
| 3 | qwen2 | Qwen/Qwen3.5-2B | BF16 | MLX 4-bit, iOS 우선 후보 |
| 4 | qwen3vl2 | Qwen/Qwen3-VL-2B-Instruct | BF16 | MLX 4-bit, iOS 우선 후보 |
| 5 | mai2 | Tongyi-MAI/MAI-UI-2B | BF16 | MLX 6-bit 우선, iOS 조건부 |
| 6 | showui2 | showlab/ShowUI-2B | BF16 | MLX 6-bit 우선, 특화 처리 및 런타임 확인 |
| 7 | actor2 | microsoft/GUI-Actor-2B-Qwen2-VL | BF16 평가 예정 | grounding 비교군. 전용 action head 및 모바일 런타임 미검증 |
| 8 | mobibf2 / mobi2 | YYDH21/mobi0402_2B_halfimage_rl / fengerhu1/MobiMind-1.5-2B-W8A8-0717 | vLLM BF16 / MobiInfer W8A8 | ClawMate 배포 원본과 모바일용 변환본. PC 이미지 추론 검증, 실기기 미측정 |

- MVP는 상위 3개. 4번은 GUI 특화 학습 효과 비교에 필요하므로 다음 후보로 추가한다. 5~7번은 별도 opt-in으로 구현한다. 모든 모델 다운로드를 기본값으로 하지 않는다.
- Qwen3.5와 GUI-Owl은 백본이 다르므로 그 차이를 GUI 학습 효과만으로 해석하지 않는다.
- 모바일 호환성은 공개 변환본 존재, 런타임 아키텍처 지원, 실제 기기 이미지 추론 성공으로 분리한다. iOS 실기기 성공은 이번 작업에서 확인하지 않는다. Android GGUF는 mmproj 및 이미지 입력 호환 확인 필요. ShowUI의 원본 특화 token selection 등 보존 여부를 확인한다.
- PC AWQ 4-bit(예: `QuantTrio/Qwen3.5-2B-AWQ`)는 선택적 후속 비교로만 등록하며, repo와 vLLM 호환성 확인 이후 사용한다. AWQ, MLX, GGUF의 결과를 동일한 양자화 정확도로 간주하지 않는다.
- 모델 다운로드는 `huggingface_hub.snapshot_download` 등 공식 API 사용. 기존 캐시 활용, revision 고정, 예상/실제 파일 크기 기록. 접근 제한/파일 부재는 명확히 보고한다. 자동으로 다른 모델로 교체하지 않는다.

## 4. 데이터셋 Registry 및 정규화

| 우선 | 데이터셋 | 초기 규모 및 목적 |
|---:|---|---|
| 1 | `HongxinLi/ScreenSpot_v2` | Android/iOS만 100개, Grounding |
| 2 | `UI-MOPD/AndroidControl-Star` | 100~200 단계, Next-action |
| 3 | 직접 수집 한국어 앱 | 사용자 제공 시 150~200 단계 목표 |
| 4 | `KORMo-VL/Ko-Screenspot` | 한국어 웹 보조 평가, 접근 조건 확인 |
| 추가 | `inclusionAI/VenusBench-GD` | 모바일 단일 대상 grounding. 공식 주석과 평가 규칙을 확인하고 ScreenSpot-v2와 별도 집계 |

공개 데이터셋의 실제 split, columns, 플랫폼 값, bbox 형식/단위, 라이선스 및 revision을 먼저 확인한다. PDF 예제의 `test`, `data_source`, `android`, `ios`, `bbox` 및 AndroidControl 파일 구조는 검증할 가정이지 하드코딩 계약이 아니다. 필수 필드가 없거나 좌표 형식을 확인할 수 없다면 실패 처리한다. 좌표의 숫자 크기만으로 단위를 추측하지 않는다.

ScreenSpot은 모바일 필터 후 seed=42로 100개를 선택한다. Smoke Test에는 같은 manifest의 첫 5개를 사용한다. 전체 평가와 pilot은 분리한다. 비교하는 모든 모델에서 동일한 sample ID와 원본 이미지 및 목표를 사용한다. 원본 파일 해시, 이미지 크기, 데이터셋 commit, 선택된 ID 목록을 저장한다. 원본 해상도를 기본으로 하며 런타임/processor의 resize 설정은 기록한다.

공통 JSONL 레코드(예시):

```json
{"sample_id":"ss-mobile-001","dataset":"screenspot-v2","revision":"<sha>","platform":"android","image":"data/processed/screenspot/images/001.png","width":1080,"height":2400,"language":"en","task_type":"grounding","instruction":"Tap the Wi-Fi button","bbox_xyxy_norm":[0.1,0.2,0.4,0.3]}
```

Navigation에는 task_id, step_id, goal, reference_action, target_point 또는 bbox(제공되는 경우), 필요한 이전 행동 정보를 추가한다. 정답 행동/좌표/단계별 정답 지시는 목표 기반 평가 프롬프트에 포함하지 않는다. 단계별 지시 기반 평가는 별도 track으로 저장한다. 정답 영역이 없는 경우 임의 bbox를 생성하지 않는다. 공식 평가 규칙을 확인한다.

한국어 앱 데이터는 테스트 계정 기반의 로컬 이미지와 사용자 라벨만 사용하며 개인정보를 제외한다. 영어 이미지의 지시만 한국어로 번역한 경우 한국어 OCR 검증으로 간주하지 않는다. 한국어 명령, 한국어 화면 OCR, 다음 행동 판단을 구분한다. 데이터를 확보하지 못하면 `not_available`로 표시한다.

## 5. 프로젝트 구조 및 CLI 계약

기존 파일이 있다면 먼저 읽고 재사용한다. 아래는 권장 구조이며 불필요한 프레임워크를 도입하지 않는다.

```text
configs/{models,datasets,runtime,experiments}.yaml
benchmark/
  cli.py
  model_manager.py
  dataset_manager.py
  server_manager.py
  runner.py
  results.py
  report.py
  adapters/{base,qwen,gui_owl,mai_ui,showui}.py
  evaluators/{grounding,navigation}.py
scripts/
data/{raw,processed}/
results/<run_id>/
logs/
requirements/
tests/
README.md
AGENTS.md
```

Python CLI + YAML로 구현한다. `argparse` 또는 기존 의존성을 활용한다. 다음 인터페이스를 구현하고 README에 실제 명령을 기록한다(아래 명령은 목표 계약).

```bash
PY=.venv-vllm/bin/python
$PY -m benchmark.cli doctor
$PY -m benchmark.cli download-models --models qwen08,qwen2,owl2
$PY -m benchmark.cli prepare-dataset --dataset screenspot-v2 --platform mobile --limit 100 --seed 42
$PY -m benchmark.cli run --models qwen08 --dataset screenspot-mobile --limit 5 --concurrency 1
$PY -m benchmark.cli run --models qwen08,qwen2,owl2 --dataset screenspot-mobile --parallel-models 3 --concurrency 4
$PY -m benchmark.cli run --resume <run_id>
$PY -m benchmark.cli report --run-id <run_id>
```

다운로드/전처리/추론을 독립 명령으로 제공하고 dry-run으로 계획을 확인할 수 있게 한다. 경로는 프로젝트 기준 또는 환경 변수로 설정하고 사용자명 하드코딩을 피한다. `.env`는 명시적으로 로드하거나 환경 변수로 전달한다. `.env.example`, `.gitignore`를 제공한다. 기존 `.env`는 덮어쓰지 않는다.

## 6. 단일 GPU 서버 관리 및 병렬 검증

vLLM은 반드시 `.venv-vllm/bin/vllm` 절대 경로로 subprocess 실행한다. 서버는 127.0.0.1에만 바인딩하고 모델별 별도 포트를 사용한다. 모델 준비 완료 후 다음 서버를 실행한다. 프로세스별 로그, PID/프로세스 그룹, 시작 명령, 실제 VRAM을 기록한다. `/health`, `/v1/models`와 실제 이미지 요청까지 성공해야 ready로 처리한다. 시작 timeout을 설정하고, 실패 및 종료 시 자신이 시작한 프로세스 그룹만 정리한다. 외부 서버는 명시적 attach 모드에서만 사용하고 종료하지 않는다.

초기 멀티 모델 설정(예산 추정치, 보장 아님):

| 모델 | 포트 | gpu-memory-utilization |
|---|---:|---:|
| qwen08 | 8001 | 0.25 |
| qwen2 | 8002 | 0.30 |
| owl2 | 8003 | 0.32 |

합계 0.87. 가용 VRAM과 기존 GPU 프로세스를 점검한다. 설정 예산은 하드 메모리 상한이 아니며 CUDA/encoder/workspace 오버헤드가 존재한다. 시작 전후 가용량 확인. 초기 context 8192(새 환경의 smoke 설정), `max-num-seqs=4`, 이미지 1장, 비디오 0장, BF16, tensor parallel size=1. 메모리가 부족하면 이미지 토큰과 출력 예산을 확인한 후 4096을 시험하거나 동시 요청 수/서버 수를 줄인다. context 초과 샘플을 조용히 truncate하지 않는다.

```bash
CUDA_VISIBLE_DEVICES=0 .venv-vllm/bin/vllm serve Qwen/Qwen3.5-0.8B \
  --host 127.0.0.1 --port 8001 --served-model-name qwen08 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.25 --max-model-len 8192 \
  --max-num-seqs 4 --limit-mm-per-prompt '{"image":1,"video":0}' \
  --enforce-eager
```

실제 CLI 지원 옵션과 모델별 추가 설정은 설치 버전에서 검증한다. OOM/KV cache 부족 시 3→2→1 서버로 fallback하고 실패와 변경 사항을 기록한다. 자동 재시도는 제한하며 무한 재시도 금지. 성공 샘플은 재실행하지 않고 미완료 샘플만 이어서 처리한다. fallback으로 실행 조건이 달라지면 manifest에 기록한다.

### 동일 모델 처리량 비교

기본은 단일 서버 Continuous Batching, client concurrency 1/4/8, 서버 max-num-seqs는 대응 가능하게 설정한다. 다른 서버 종료 후 GPU 예산 0.85부터 검토한다. 같은 모델 두 인스턴스 비교는 선택적: 서로 다른 포트, 각각 0.40 초기 예산, 같은 총 요청 수/총 client concurrency, 동일 샘플 및 생성 조건을 사용한다. 두 인스턴스에 샘플을 분할해 중복 평가하지 않는다. 단일 GPU tensor parallelism이나 모델 복제가 자동으로 처리량을 높인다고 가정하지 않는다. 워밍업 제외, 완료 요청/s와 성공 요청/s, 전체 소요시간, 오류율을 기록하고 반복 측정은 선택 옵션으로 둔다. 서버 구성별 accuracy 변화도 확인한다.

## 7. 추론 및 정확도 평가

OpenAI-compatible API에 이미지 data URL과 텍스트를 전달한다. MIME과 실제 이미지 형식 일치 확인. AsyncOpenAI 또는 bounded worker pool로 모델별 concurrency 제한을 구현한다(기본 4, 전체 12 이내). 요청 timeout, 제한적 재시도(backoff), 서버 오류와 모델 출력 오류 분리. 동일 이미지 반복 인코딩을 줄이되 메모리 무제한 적재 금지.

- 모델별 adapter가 공식 prompt/chat template, generation parameters, 좌표/action parser를 담당한다. 공통 프롬프트 smoke track과 모델별 공식 프롬프트 evaluation track을 분리한다. 같은 사용자 목표를 유지한다.
- 기본 temperature=0, max_tokens=128부터 시작하되 모델에 필요한 출력 길이 및 non-thinking 옵션을 공식 문서에서 확인하고 명시한다. 길이 제한에 걸린 출력은 별도 상태로 기록한다. 실제 요청 파라미터를 저장한다.
- 좌표 출력 스케일(픽셀, 0~1, 0~1000 등)은 모델별 공식 계약 및 smoke 검증을 기준으로 정규화한다. 이미지 크기/resize 좌표 변환을 검증한다. 좌표 순서 및 원점을 명시한다. 숫자 범위에 따른 자동 추측/클램핑 금지. 정답을 이용해 parser를 선택하지 않는다.
- Grounding: 정규화된 예측 좌표가 정답 xyxy bbox 내부(경계 포함)이면 성공. 비정상 좌표, NaN/Inf, 파싱 불가, 화면 밖은 실패. 여러 좌표 출력은 모델 계약에 따라 판정하고 모호한 출력은 실패로 처리한다.
- Navigation: action type과 대상 좌표/요소를 데이터셋의 평가 규칙에 따라 판정. TAP/SCROLL/BACK/INPUT 등 행동별 비교 규칙 분리. 정답 target bbox가 없다면 공식 거리 기준 등을 확인해 기록하고 임의 기준을 적용하지 않는다. 정적 next-action accuracy를 end-to-end task success rate로 표현하지 않는다.
- 평가 분모: planned, completed, server_error, timeout, invalid_output, correct를 분리. 전체 계획 기준 correct/planned와 유효 응답 기준 correct/valid를 모두 표시. 미완료 run은 명시하고 완결 결과와 혼합하지 않는다. 모델 간 비교는 공통 sample set을 사용한다.
- 데이터셋에 없는 한국어 OCR/설명 정확도는 별도 라벨 평가가 필요하며 자동으로 판정했다고 주장하지 않는다.

## 8. 결과 저장 및 재현성

`results/<run_id>/`에 `manifest.json`, `predictions.jsonl`, `metrics.csv`, `report.md`, 필요 시 오류 샘플 파일을 저장한다. 원본 모델 응답, 정규화 결과, 정답, 판정 이유, 오류 유형, 요청별 elapsed time, usage, sample_id, model alias/revision, attempt를 남긴다. 인증정보는 제거한다.

manifest에는 모델/데이터셋 SHA, sample IDs/hash, seed, dtype/quantization, adapter 버전, prompt 및 generation config, 실제 image processing 설정, vLLM/PyTorch/Transformers/CUDA/Python 버전, server 옵션, GPU VRAM, 동시성, 실행 모드, git commit(가능 시), 시작/종료 시간 등을 저장한다. GPU 제품명 제외.

JSONL은 단일 writer 또는 안전한 동기화로 incremental 저장하고 중단 복구가 가능해야 한다. resume은 동일 manifest/config hash인 경우만 허용한다. model+sample+track 조합으로 중복 방지하고 재시도 이력을 보존한다. 서로 다른 실험은 새 run_id 사용. report는 모델별 grounding/next-action 정확도, 분모, 실패 유형, 플랫폼/언어별 분해, PC 처리량, 모바일 호환성 제한을 포함한다. 표본 100개는 초기 선별용이며 작은 정확도 차이를 확정적인 우열로 해석하지 않는다.

## 9. 구현 순서 및 완료 기준

| Phase | 작업 | 완료 조건 |
|---|---|---|
| 0 | doctor | 공용 .venv-vllm 버전/의존성 확인, BF16 CUDA 연산 성공 |
| 1 | registry/download | 모델 1개 캐시 다운로드/재사용, 데이터 schema 확인 및 모바일 100개 manifest 생성 |
| 2 | 서버/adapter | qwen08 시작, 실제 이미지 요청 5개, 정상 종료, raw 결과 저장 |
| 3 | evaluator | point-in-box 및 오류 단위 테스트 통과, 5개 smoke 결과 수동 대조 |
| 4 | 다중 모델 | 상위 3개 개별 smoke 통과 후 병렬 실행, 실패 시 fallback, 동일 샘플 결과 비교 |
| 5 | 100개 평가 | 상위 3개 동일 샘플 평가(총 300 model-sample 조합), CSV/Markdown 출력, 오류 분리 |
| 6 | 확장 | AndroidControl-Star schema 검증 및 next-action pilot, 한국어 데이터 adapter 준비 |
| 7 | 처리량 실험 | 단일 서버 concurrency 1/4/8 비교 및 선택적 replica 비교 |

Phase 0~5를 MVP로 우선 구현하고 실제 실행한다. 6~7은 MVP 결과를 확보한 뒤 진행하며, 접근 제한이나 모델 호환성 문제는 blocker로 보고한다. 전체 다운로드 또는 평가를 할 수 없는 경우 완료했다고 주장하지 않는다. 사용자 승인 없이 환경을 수정해야 하는 상황은 중단하고 필요한 변경과 이유를 보고한다.

필수 테스트: bbox 경계/좌표 단위/잘못된 출력, NaN/Inf, 플랫폼 필터 및 deterministic sampling, 모델별 prompt/parse fixture, API timeout/error, resume 중복 방지, config mismatch, 포트 충돌, 서버 시작 실패 및 소유 프로세스만 종료, report 분모. mock 테스트와 실제 GPU integration 테스트를 구분한다. 테스트에서 외부 API 또는 대량 다운로드가 기본으로 실행되지 않도록 한다.

## 10. Codex 작업 방식

1. 기존 프로젝트 구조, Git 상태, AGENTS.md와 PDF(제공된 경우), 설치 환경을 확인하고 짧은 실행 계획을 제시한다.
2. 작은 단계별로 구현하고 테스트한다. 기존 정상 파일과 패키지는 보존한다.
3. `README.md`에 실제 실행 가능한 명령과 환경 경로, 설정 방법, 실패 대응, 모델 추가 절차를 작성한다.
4. 5개 smoke → 모델별 smoke → 100개 공통 평가 순서로 수행한다. 초기 5개 결과의 원본 출력과 좌표 변환이 맞는지 확인한 후 대량 실행한다.
5. 최종 보고에는 변경 파일, 실행 명령, 테스트 결과, 실측 정확도/오류율, 실제 모델 revision, 미완료 작업 및 제약을 포함한다. 측정하지 않은 수치를 만들어내지 않는다.

## 참고 자료

- 기존 가이드: `gui_vlm_validation_guide_revised.pdf` (6페이지).
- vLLM: https://docs.vllm.ai/en/latest/ (설치 버전과 일치하는 문서 우선).
- Hugging Face Hub: https://huggingface.co/docs/huggingface_hub/
- 모델/데이터셋 공식 카드: https://huggingface.co/ + 위 Registry ID (dataset은 `/datasets/` 경로).
- MLX Swift LM: https://github.com/ml-explore/mlx-swift-lm
- llama.cpp: https://github.com/ggml-org/llama.cpp
