# GUI VLM Benchmark Pipeline

모바일 앱 화면과 사용자 지시를 보고 **어디를 누를지, 다음에 무엇을 할지** 예측하는 소형 VLM을 평가한다. 같은 표본을 사용해 모바일 최적화 연구에 올릴 1~2개 후보를 고르는 것이 목표다.

## 결과

WSL PC에서 모델 4개를 모두 BF16으로 실행해 공개 데이터셋의 모바일 평가 항목 5,170개를 전수 평가했다. 각 모델에 같은 항목을 입력해 총 20,680건의 응답을 얻었다. 표는 지정한 형식으로 정답을 낸 비율이며, AndroidControl-Star에서는 현재 화면과 목표만 보고 다음 행동과 필요한 인자까지 맞혀야 한다.

| 모델 | ScreenSpot-v2 위치 (449건) | VenusBench-GD 위치 (461건) | AndroidControl-Star 다음 행동 (4,260건) |
|---|---:|---:|---:|
| Qwen3.5-0.8B | 80.4% | 57.9% | 0.2% |
| Qwen3.5-2B | 80.2% | **67.0%** | **26.1%** |
| GUI-Owl-1.5-2B-Instruct | **90.2%** | 59.4% | 10.4% |
| MobiMind-1.5-2B | 43.9% | 4.1% | 24.6% |

모바일 후속 검증에는 ScreenSpot-v2에서 가장 정확했던 GUI-Owl과 VenusBench-GD 및 AndroidControl-Star에서 앞선 Qwen3.5-2B를 선정했다. 전체 응답 중 엄격 정답은 **4,802건**이었다. 응답에 이미 들어 있던 좌표나 행동의 형식만 복원해 확인한 정답 **1,420건**은 별도로 집계했다. 한국어 앱에서의 과업 성공률과 휴대폰에서의 추론 지연시간은 후속 측정 대상이다.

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
