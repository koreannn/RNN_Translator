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


<br>

### 데이터셋 출처

- [AI Hub 일상생활 및 구어체 한-영 번역 병렬 말뭉치 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?pageIndex=2&currMenu=115&topMenu=100&srchOptnCnd=OPTNCND001&searchKeyword=%EC%9D%BC%EC%83%81%EC%83%9D%ED%99%9C&srchDetailCnd=DETAILCND001&srchOrder=ORDER001&srchPagePer=20&aihubDataSe=data&dataSetSn=71265) (LICENSE: Open ([AI Hub 데이터셋 이용 정책](https://www.aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105)))
- [WMT 2024 Chat Dataset](https://github.com/WMT-Chat-task/chat-task-2024-data) (LICENSE: CC BY-NC 4.0)
- [HuggingFace Helsinki-NLP/opus-100 'en-ko' 데이터셋](https://huggingface.co/datasets/Helsinki-NLP/opus-100) (LICENSE: None)


