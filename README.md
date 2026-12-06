# GUI VLM Benchmark Pipeline

모바일 앱 화면과 사용자 지시를 보고 **어디를 누를지, 다음에 무엇을 할지** 예측하는 소형 VLM을 평가한다. 같은 표본을 사용해 모바일 최적화 연구에 올릴 1~2개 후보를 고르는 것이 목표다.

## 결과

WSL PC에서 모델 4개를 5개 조건으로 실행했다. 각 조건은 ScreenSpot-v2, VenusBench-GD, AndroidControl-Star에서 동일한 100개씩, 총 1,500개 응답을 생성했다. 아래 수치는 과제별 100개 중 출력 형식과 답이 모두 맞은 건수다.

| 모바일 검증 후보 | ScreenSpot 위치 | Venus 위치 | Android 다음 행동·인자 |
|---|---:|---:|---:|
| Qwen3.5-2B | 83 | **67** | **32** |
| GUI-Owl-1.5-2B-Instruct | **97** | 57 | 12 |

지정한 요소를 찾는 데는 GUI-Owl, 복잡한 화면과 목표 기반 다음 행동에는 Qwen3.5-2B를 우선 검증한다. 전체 응답 중 엄격 정답은 649건, 형식만 복원해 추가로 확인한 정답은 93건이었다. 한국어 사용성 및 휴대폰에서의 정확도·지연시간은 후속 검증 대상이다.

## 읽을 자료

- [종합 보고서 PDF](reports/2026-12-03-full-bf16/gui-vlm-benchmark-full-bf16.pdf) · [온라인 열람용 보고서](reports/2026-12-03-full-bf16/report.md) — 데이터셋별 실제 화면과 라벨, 모델 계보도, 전체 성능 그래프, 실패 원인.
- [조건별 성능 CSV](reports/2026-12-03-full-bf16/performance.csv) · [샘플별 판정 CSV](reports/2026-12-03-full-bf16/sample-verdicts.csv) — 엄격 채점과 형식 복원 결과.
- [실행 안내](docs/running.md) · [검증 설계 원문 PDF](gui_vlm_validation_guide_revised.pdf) · [프로젝트 지침](AGENTS.md).

## 구조

| 경로 | 역할 |
|---|---|
| `benchmark/` · `configs/` | CLI, 데이터 정규화, 로컬 추론 서버, 채점기와 모델·데이터셋 설정 |
| `scripts/` · `requirements/` | 모델·정밀도별 실행 스크립트와 검증 환경의 패키지 목록 |
| `tests/` | 채점·응답 파싱·재개·서버 관리 테스트 |
| `reports/` · `docs/` | 배포용 보고서, 그림, 집계와 실행 안내 |

기존 환경에서 시작하려면 프로젝트 루트에서 `.venv-vllm/bin/python -m benchmark.cli doctor`를 실행한다. 데이터·가중치·로그·개별 실행 결과는 로컬에서 관리한다.
