# 프로젝트 소개

### 프로젝트 아키텍쳐

<br>
<br>

### 프로젝트 취지

<br>
<br>

### 주요 개발 내용 및 결과



<br>
<br>

---

# 기타

### 프로젝트 환경 세팅

- GPU 서버 세팅 스크립트: `bash /scripts/setup-gpu-server.sh`실행 
  - 의존성 자동 설치
  - 패키지 관리 도구(`uv`) 자동 설치
  - Git 사용자 정보 등록 및 GitHub 원격 저장소 등록
  - 파이썬 자동 설치(지정한 버전으로)
  - `config.yaml`, `.env` 파일 자동 생성

- 유틸리티 세팅 스크립트: `bash /scripts/setup-utils.sh`실행 (허깅페이스 자동 로그인)



<br>

### Streamlit 대시보드 사용법
한국어 문장을 입력하면 학습되어있는 가중치가 동작하여 실시간 번역을 수행한 뒤 결과를 보여주는 시각화 대시보드를 만들었습니다. 

사용법은 학습된 가중치를 저장해두고 명령어 `uv run streamlit run app.py` 입력하면 됩니다.

<br>

### 프로젝트 디렉터리 구조
```text
RNN_Translator/
├── 📂 .github/ISSUE_TEMPLATE/ # GitHub 이슈 작성 양식
├── 📂 config/
├── 📂 scripts/ # 실행 환경 구성 및 서버 관리 (GPU서버 세팅 스크립트, MLflow 서버 실행 스크립트, HF 로그인 등 유틸리티 자동화 스크립트)
├── 📂 src/
│   ├── 📂 common/
│   │   └── utils.py # 설정 로드·연산 장치 선택·시드 고정

│   ├── 📂 data_pipeline/
│   │   ├── excluded_ids.txt          # 제외할 문장 ID 목록
│   │   ├── pipeline.py               # 데이터 정제·중복 제거·태깅·분할
│   │   ├── hf_upload.py              # [1회성] Hugging Face Hub에 데이터셋 업로드용 스크립트
│   │   └── loader.py                 # 범용적 데이터로더 (데이터셋 로드, 번역 방향에 따른 원문-정답 선택, 평가 문장 샘플링)

│   ├── 📂 evaluation/                # 평가 (번역 품질 & 추론 효율)
│   │   ├── metrics.py                # 번역 품질 평가 - BLEU·chrF·COMET 계산 및 유형별 평가
│   │   ├── efficiency.py             # 추론 효율 평가 - 모델 크기·지연시간·GPU 메모리 측정
│   │   └── get_metric_score_api.py   # 문장별 번역 점수 조회 API

│   ├── 📂 model/                     # 모델별 학습 및 추론
│   │   ├── 📂 seq2seq/
│   │   │   ├── model.py\
│   │   │   ├── dataloader.py         # seq2seq용 데이터 처리 (한국어, 영어 토큰화 / 패딩 처리 / 디코더 입력과 정답을 한 토큰씩 어긋나게 배치하는 처리 등)
│   │   │   ├── decoding.py           # 디코딩 전략 구현(Greedy, Beam, Sampling)
│   │   │   ├── train.py              # 모델 학습 및 가중치 저장
│   │   │   └── inference.py          # 번역 생성 및 평가
│   │   ├── 📂 encoder-decoder/
│   │   │   ├── finetune.py
│   │   │   ├── ct2_split_vocab.py    # [1회성] CT2용 한-영 vocab 분리용 스크립트
│   │   │   └── inference.py          # Hugging Face·CTranslate2 추론 및 평가
│   │   └── 📂 llm/
│   │       ├── prompt.py             # 번역 프롬프트 구성
│   │       ├── sft_data.py           # 프롬프트-문제-정답 형태로 데이터를 가공 (llm용 데이터 로더)
│   │       ├── train.py
│   │       ├── merge_lora.py         # LoRA 어댑터와 기본 모델 병합
│   │       ├── inference.py          # 번역 생성 및 평가
│   │       └── postprocess.py        # 번역문에서 추론 과정·머리말 제거

│   └── 📂 serving/                    # 모델 배포 및 상담 번역 서비스
│       ├── 📂 backend/                # 번역 API 및 실시간 채팅 처리
│       │   ├── api.py                # 단문 번역 요청 검증 및 모델 서버 호출
│       │   ├── chat_backend.py       # WebSocket 연결 및 대화 이력 관리
│       │   └── translator_backend.py # 대화 맥락 구성 및 vLLM 호출
│       ├── 📂 frontend/              # 고객-상담원 번역 테스트 화면
│       ├── 📂 model_register/        # [1회성] 모델을 MLflow 레지스트리에 등록(register)하는 스크립트 모음
```


<br>

### 데이터셋 출처

- [AI Hub 일상생활 및 구어체 한-영 번역 병렬 말뭉치 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?pageIndex=2&currMenu=115&topMenu=100&srchOptnCnd=OPTNCND001&searchKeyword=%EC%9D%BC%EC%83%81%EC%83%9D%ED%99%9C&srchDetailCnd=DETAILCND001&srchOrder=ORDER001&srchPagePer=20&aihubDataSe=data&dataSetSn=71265) (LICENSE: Open ([AI Hub 데이터셋 이용 정책](https://www.aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105)))
- [WMT 2024 Chat Dataset](https://github.com/WMT-Chat-task/chat-task-2024-data) (LICENSE: CC BY-NC 4.0)
- [HuggingFace Helsinki-NLP/opus-100 'en-ko' 데이터셋](https://huggingface.co/datasets/Helsinki-NLP/opus-100) (LICENSE: None)


