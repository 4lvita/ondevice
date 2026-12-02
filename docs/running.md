# 벤치마크 실행

프로젝트 루트의 기존 `.venv-vllm`을 사용한다. 검증 환경은 WSL2, Python 3.12.12, PyTorch 2.14.0+cu130, vLLM 0.34.0, Transformers 5.22.2다. [패키지 스냅샷](../requirements/vllm-phase0-20261202.txt) · [환경 설정 예시](../.env.example)

## 기본 모델과 데이터

```bash
mkdir -p results
PY=.venv-vllm/bin/python
$PY -m benchmark.cli doctor
$PY -m benchmark.cli download-models --models qwen08,owl2,qwen2
$PY -m benchmark.cli prepare-dataset --dataset screenspot-v2 --platform mobile --limit 100 --seed 42
$PY -m benchmark.cli prepare-dataset --dataset venusbench-gd --limit 100 --seed 42
$PY -m benchmark.cli prepare-dataset --dataset androidcontrol-star --limit 100 --seed 42

for dataset in screenspot-mobile venusbench-gd androidcontrol-star; do
  $PY -m benchmark.cli run --dataset "$dataset" --models qwen08,owl2,qwen2 --parallel-models 3 --limit 5
  $PY -m benchmark.cli run --dataset "$dataset" --models qwen08,owl2,qwen2 --parallel-models 3 --limit 100
done
$PY -m unittest discover -s tests -v
```

모델·데이터 다운로드와 평가 계획은 `--dry-run`으로 확인한다. `run`이 출력한 ID를 사용해 `$PY -m benchmark.cli run --resume "$RUN_ID"`로 재개하고 `$PY -m benchmark.cli report --run-id "$RUN_ID"`로 집계를 갱신한다. 개별 실행 결과는 `results/<run_id>/`, 표본 manifest는 `data/processed/`에 생성된다. 원본 화면은 Hugging Face 캐시도 이용한다.

서버는 localhost에만 바인딩한다. 단독 실행은 [scripts/](../scripts/)의 `모델명_정밀도.sh`를 사용한다. 자동 평가가 같은 포트를 사용할 때는 수동으로 시작한 서버를 먼저 종료한다. 메모리 부족 시 병렬 모델 수를 줄이며, 실패 원인과 실제 실행 조건은 run manifest와 서버 로그에 남는다. Venus 고해상도 원본 평가는 문맥 길이 12,288을 사용했다.

## MobiMind

```bash
mkdir -p results
PY=.venv-vllm/bin/python
$PY -m scripts.prepare_mobi_bf16
$PY scripts/prepare_mobi_runtime.py runtime
(cd .runtimes/mobimind && ./ClawMate.AppImage --appimage-extract)
$PY scripts/prepare_mobi_runtime.py model
$PY -m scripts.verify_mobi_images
for model in mobibf2 mobi2; do
  for dataset in screenspot-mobile venusbench-gd androidcontrol-star; do
    $PY -m benchmark.cli run --models "$model" --dataset "$dataset" --concurrency 1 --limit 5
    $PY -m benchmark.cli run --models "$model" --dataset "$dataset" --concurrency 1 --limit 100
  done
done
```

BF16은 vLLM GPU, W8A8은 ClawMate v0.2.0의 MobiInfer Linux CPU 실행 파일을 사용한다. W8A8 런타임과 모델은 프로젝트 내부 `.runtimes/mobimind/`에 내려받는다. 두 조건은 같은 ¼ 크기 JPEG, 제작자의 no-reason 프롬프트, 최대 128토큰을 사용했다. [제작자 프롬프트 및 런타임](https://github.com/IPADS-SAI/ClawMate) · [모델 목록](../configs/models.yaml)

## 모델 추가

[레지스트리](../configs/models.yaml)에 모델과 실행 조건을 등록하고, CLI 허용 목록·실행 스크립트·공식 프롬프트·좌표 또는 행동 파서를 함께 연결한다. 실제 이미지 5개에서 좌표 변환과 원문을 확인한 뒤 고정 표본 평가를 진행한다. 보고서의 ‘등록’ 및 ‘조사’ 모델은 아직 성능 미측정이다.
