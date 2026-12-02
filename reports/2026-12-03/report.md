# 모바일 앱 사용법 안내용 GUI VLM 평가

2026년 12월 3일 · WSL PC 실측 · 모델 4개 · 실행 조건 5개 · 데이터셋 3개

## 어떤 모델을 모바일 검증에 올릴까?

**Qwen3.5-2B와 GUI-Owl-1.5-2B-Instruct를 선정했다.** Qwen은 Venus 위치 찾기와 Android 다음 행동에서 각각 67/100, 32/100으로 앞섰다. GUI-Owl은 특정 요소를 지목하는 ScreenSpot에서 97/100을 맞혔다.

![모델 5개 조건의 과제별 성능. 막대의 첫 구간은 엄격 정답, 둘째 구간은 형식만 복원해 확인한 정답이다.](figures/accuracy.png)

| 응답 1,500건의 판정 | 건수 | 해석 |
|---|---:|---|
| 엄격 정답 / 유효한 형식의 오답 | **649 / 400** | 출력 계약을 바로 충족한 1,049건 |
| 형식 복원 후 정답 / 복원 후 오답 | **93 / 157** | 이미 출력한 단일 좌표·행동 인자를 읽어 다시 채점한 250건 |
| 좌표 없이 대상 이름을 정확히 안내 | **6** | 위치 정답에서 분리한 개별 확인 사례 |
| 기타 형식 오류 / 출력 길이 제한 | 192 / 3 | 모호한 복수 행동, 좌표 누락, 조기 종료 등 |
| 최종 서버 오류 / 시간 초과 | 0 / 0 | 과제별 공통 표본 100개를 모두 완료 |

각 응답은 위 표에서 한 번만 집계했다. 형식 복원은 사후 진단이다. 서로 다른 과제의 건수를 합한 값은 사용자 안내 성공률로 해석할 수 없다. [조건별 지표](performance.csv) · [1,500건 판정 내역](sample-verdicts.csv)

## 데이터셋별 실제 화면과 라벨

**빨간 테두리**는 배포 주석의 정답 상자다. AndroidControl의 **청록색 점**은 기록된 클릭 위치다. 위쪽은 원본 화면 전체의 축소본, 아래쪽은 같은 화면의 정답 주변 확대다.

![Siri 설정의 잠금 상태 허용 스위치, 위챗페이 동의 문구, Android 달력의 10월 5일에 정답 라벨을 표시한 실제 평가 예시](figures/examples.png)

| 데이터셋과 표본 | 예시 지시 또는 목표 | 라벨과 채점 |
|---|---|---|
| **ScreenSpot-v2** · 1,272행 중 모바일 후보 449개. Android 44개와 iOS 56개 평가 | ss-391 · 잠금 상태에서 Siri를 허용하는 옵션 끄기 | iOS 토글 상자 **[913, 717, 1077, 822]** 안에 예측점이 있으면 정답. [배포본](https://huggingface.co/datasets/HongxinLi/ScreenSpot_v2) · [원본 이미지·주석](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) |
| **VenusBench-GD** · 모바일 단일 대상 후보 461개에서 100개. 영어 지시, 중국어 화면 72개·영어 화면 28개 | venus-element-36 · ‘동의하고 계속’이라는 텍스트 찾기 | 본문 상자 **[48, 1712, 1015, 1818]**. 아래 버튼에도 같은 문구가 있어 사람에게는 복수의 답이 타당하다. [데이터 카드](https://huggingface.co/datasets/inclusionAI/VenusBench-GD) · [채점 코드](https://github.com/inclusionAI/UI-Venus/blob/VenusBench-GD/eval.py) |
| **AndroidControl-Star** · 781개 궤적, 4,260단계에서 100개. 클릭 58·스크롤 14·앱 열기 9·대기 7·입력 7·뒤로 5 | acs-13218-6 · 10월 5일 오후 5시 회의 알림 설정 | 다음 행동 **click (538, 1235)**, 상자 **[487, 1183, 590, 1288]**. 클릭은 상자 내부, 입력·스크롤 등은 행동과 인자가 일치해야 정답. [공식 데이터 명세](https://huggingface.co/datasets/UI-MOPD/AndroidControl-Star) |

상자는 좌상단 원점의 원본 픽셀 xyxy다. seed 42로 고정한 100개씩에서 고유 이미지 수는 각각 84·92·100장이다. 본평가의 Android 입력은 화면과 전체 목표뿐이다. 제작자는 현재 단계 지시도 제공한다. [예시의 원문 지시·해상도·revision·라벨](example-labels.json)

## 모델 계보와 비교 후보

![Qwen3.5, Qwen2-VL, Qwen3-VL, Qwen2.5-VL 네 계열을 선정·실측·등록·조사 상태로 분류한 모델 계보도](figures/lineage.png)

| 다음 비교에서 알고 싶은 점 | 후보와 근거 |
|---|---|
| 같은 백본에서 GUI 특화 학습이 주는 이점 | **Qwen3-VL-2B-Instruct**와 GUI-Owl을 비교한다. 현재의 Qwen3.5와 GUI-Owl은 백본과 프롬프트가 모두 다르다. [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [GUI-Owl](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct) |
| 위치를 직접 예측하는 방식의 효과 | **GUI-Actor-2B**는 별도 attention head로 위치를 고르는 우선 추가 후보. ShowUI는 시각 토큰 선택, MAI-UI는 모바일 행동 비교용이다. 세 모델은 미측정이다. [GUI-Actor](https://huggingface.co/microsoft/GUI-Actor-2B-Qwen2-VL) · [ShowUI](https://huggingface.co/showlab/ShowUI-2B) · [MAI-UI](https://huggingface.co/Tongyi-MAI/MAI-UI-2B) |
| 휴대폰용 가중치와 런타임의 영향 | **MobiMind-1.5-2B**는 Qwen3-VL 아키텍처다. 제작자 카탈로그의 BF16 원본은 vLLM GPU, W8A8 배포본은 MobiInfer Linux CPU로 검증했다. 폰에서는 Android·HarmonyOS 경로가 공개돼 있다. [카탈로그](https://github.com/IPADS-SAI/ClawMate/blob/v0.2.0/configs/models.json) · [모바일 릴리스](https://github.com/IPADS-SAI/MobiAgent) |

후보 상한은 제작자 표기 3B급이다. 0.8B는 경량 기준선으로 유지했다. 조사 후보의 성능은 추정하지 않았다. [UI-TARS-2B](https://huggingface.co/ByteDance-Seed/UI-TARS-2B-SFT) · [GUI-Actor-3B](https://huggingface.co/microsoft/GUI-Actor-3B-Qwen2.5-VL) · [UI-Venus-1.5-2B](https://huggingface.co/inclusionAI/UI-Venus-1.5-2B)

## 모델별 성능과 형식 오류

각 행은 동일 과제의 **100건**이다. ‘유효’는 원래 형식으로 읽을 수 있었던 수다. 예를 들어 ScreenSpot의 MobiMind BF16은 전체 100건 중 51건, 유효 응답 58건 중 51건 정답이다. ‘형식 정답’과 ‘이름 안내’는 엄격 정답과 중복되지 않는다.

| 과제 | 모델 | 유효 | 엄격 정답 | 형식 정답 | 이름 안내 | 행동 유형 정답 |
|---|---|---:|---:|---:|---:|---:|
| ScreenSpot | Qwen3.5-0.8B | 100 | 91 | 0 | 0 | — |
| ScreenSpot | Qwen3.5-2B | 96 | 83 | 2 | 0 | — |
| ScreenSpot | GUI-Owl 2B | 100 | 97 | 0 | 0 | — |
| ScreenSpot | MobiMind BF16 | 58 | 51 | 27 | 0 | — |
| ScreenSpot | MobiMind W8A8 | 64 | 55 | 14 | 0 | — |
| Venus | Qwen3.5-0.8B | 92 | 59 | 3 | 0 | — |
| Venus | Qwen3.5-2B | 99 | 67 | 0 | 0 | — |
| Venus | GUI-Owl 2B | 98 | 57 | 0 | 0 | — |
| Venus | MobiMind BF16 | 52 | 5 | 4 | 0 | — |
| Venus | MobiMind W8A8 | 41 | 6 | 2 | 0 | — |
| AndroidControl | Qwen3.5-0.8B | 1 | 0 | 7 | 4 | 0 |
| AndroidControl | Qwen3.5-2B | 84 | 32 | 2 | 2 | 69 |
| AndroidControl | GUI-Owl 2B | 38 | 12 | 20 | 0 | 50 |
| AndroidControl | MobiMind BF16 | 73 | 18 | 3 | 0 | 41 |
| AndroidControl | MobiMind W8A8 | 53 | 16 | 9 | 0 | 36 |

**형식 차이로 순위가 얼마나 달라지는가?** Android의 Qwen3.5-2B와 GUI-Owl은 엄격 채점에서 **32 대 12**, 형식 복원 정답까지 포함하면 **34 대 32**다. GUI-Owl의 추가 20개 중 15개는 좌표 필드명 차이였다. MobiMind BF16은 Venus의 유효 좌표 52개 중 5개만 맞혀, 위치 선택 오류 자체도 컸다.

복원 시 유일한 점 배열, 동의어 좌표 키, 불필요한 닫는 괄호, 한 가지 방향을 명시한 스크롤을 읽었다. 좌표값·단위·정답 기준은 고정했다. 이름 안내는 좌표 없이 적힌 UI 대상과 원본 화면·주석을 개별 대조했다. 두 보조 지표는 이 방법으로 확인한 최소치다. [판정 코드](audit.py) · [조건별 전체 분모와 오류 수](performance.csv)

모델 revision 앞 12자는 Qwen 0.8B `2fc06364715b`, Qwen 2B `15852e8c1636`, GUI-Owl `528ceaec795b`, MobiMind BF16 `02bd01430049`, W8A8 `f02848b6b779`이다. Qwen과 GUI-Owl에는 원본 크기의 화면, MobiMind에는 제작자 설정에 따라 가로·세로를 각각 ¼로 줄인 JPEG를 보냈다. 모델·프롬프트·런타임과 전처리가 함께 점수에 반영된다. [실행 조건](../../docs/running.md) · [데이터 revision](../../configs/datasets.yaml)

## 실패 원인과 프로젝트 가능성

![Qwen 0.8B Android 20개 대조 실험. 목표만 주고 JSON을 제약하면 4개, 단계 지시와 JSON 제약을 함께 제공하면 12개 정답이다.](figures/pilot.png)

| 관찰한 실패 | 확인한 증거 |
|---|---|
| 답은 맞지만 자동으로 읽히지 않음 | Qwen 0.8B가 acs-8702-0에서 ‘scroll: direction (down)’으로 정답 방향을 출력했다. Android 100건에서 형식 복원으로 7개 정답이 추가됐지만, 복원해도 틀린 응답이 71개였다. |
| 좌표를 내기 전 생성 종료 | MobiMind W8A8은 Venus **49/100**에서 두 토큰 `{"`만 낸 뒤 종료했다. 동일한 49건에서 Qwen3.5-2B는 34개 정답. 원인을 양자화나 런타임 하나로 특정할 수 없다. |
| 해상도와 라벨의 영향 | 같은 Venus 20개에서 MobiMind BF16은 ¼ 크기 입력으로 **1개**, 원본 크기로 **4개** 정답. 앞의 동의 화면에서는 좌표를 낸 네 조건 모두 하단 버튼을 골랐으나 라벨은 본문이었다. Android acs-15107-1은 단계 지시가 검색창인데 주석 상자는 광고 배너였다. |

**진행할 범위.** 한국어 앱 화면에서 이미 지정한 요소를 찾아 한 단계씩 설명하는 시제품은 검증할 가치가 있다. 특정 모델의 위치 정확도만으로 설명을 사람이 따라 할 수 있는지는 알 수 없다. 한글 OCR·한국어 지시 이해·안내 문장 이해도를 따로 측정해야 한다.

**남은 판단.** 목표 기반 다음 행동의 최고 엄격 점수는 32/100이다. 여러 단계를 스스로 계획하는 안내는 별도 과제로 두고, 우선 두 선정 모델의 모바일 변환본을 같은 표본에서 다시 비교한다. 실제 폰의 지연·메모리·발열·에너지와 다단계 성공률은 아직 미측정이다.

**검증 이력.** 5개 공통 좌표 프롬프트에서는 상위 세 모델 모두 계약을 충족한 응답이 0개였고, 모델별 프롬프트에서는 Qwen 0.8B 4개·GUI-Owl 5개·Qwen 2B 5개가 정답이었다. Venus의 초기 8,192 토큰 설정에서 모델당 11건이 거절되어 동일 100개를 12,288로 다시 평가했다. 단위 테스트 16개가 통과했다. 단일 GPU ScreenSpot 300건의 워밍업 제외 처리량은 5.71건/초였다. 진단·워밍업은 본평가 분모에서 제외했다. [실행 안내](../../docs/running.md)
