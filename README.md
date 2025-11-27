## localLLM Toolkit

`localLLM`은 Ollama 환경에서 Qwen 2.5 계열 모델을 손쉽게 비교하고, 단계적 추론(cascade) 또는 심층 추론(deep reasoning) 파이프라인을 실험할 수 있도록 구성된 프로젝트입니다. CLI와 Tkinter GUI가 모두 제공되며, 사용자는 1.5B 플래너와 7B 실행기를 통해 다양한 추론 전략을 실험할 수 있습니다.

### 주요 구성 요소

- **`inference.py`**  
  - Ollama 호출 로직을 모두 모아둔 핵심 모듈입니다.  
  - 세 가지 모드 지원:  
    1. `cascade`: 1.5B 플래너가 프롬프트를 설계하고 7B 모델이 답변합니다.  
    2. `parallel`: 여러 모델을 동시에 호출하여 같은 질문에 대한 응답을 비교합니다.  
    3. `deep`: 플래너가 스스로 만족할 때까지 Self-Q/A 루프를 반복하며 프롬프트를 개선합니다.  
  - 모델별 컨텍스트/생성 토큰을 옵션으로 지정할 수 있고, GUI에서도 이 값을 제어할 수 있습니다.

- **`ollama_gui.py`**  
  - Tkinter 기반 GUI. 한 번의 질문으로 “플래너+실행기” 경로와 “직접 7B” 경로의 결과를 동시에 확인할 수 있습니다.  
  - “일반 추론” 버튼은 지정한 Self-Review 횟수만큼 1.5B 플래너를 돌리고 결과를 7B에 전달합니다.  
  - “깊은 추론” 버튼은 `deep` 모드를 활용해 모델이 ‘만족’할 때까지 반복하게 합니다.  
  - 각 경로별 생성 속도(Planner/Executor/Direct)와 컨텍스트 길이를 GUI에서 바로 확인하고 조정할 수 있습니다.

- **`LLM.py`**  
  - 별도의 llama-cpp GGUF 모델(amoral-gemma3)을 터미널에서 대화형으로 사용할 수 있는 샘플 스크립트입니다.  
  - `pip install llama-cpp-python` 후 로컬 GGUF 경로만 맞추면 동작합니다.

### 실행 방법

사전 준비:
1. `ollama serve` 실행 및 필요한 모델(`qwen2.5:1.5b`, `qwen2.5:7b` 등)을 `ollama pull`로 다운로드합니다.
2. Python 가상환경에서 필요한 패키지(`ollama`, `tkinter`는 표준 라이브러리)를 설치합니다.

CLI 사용 예:
```bash
python inference.py --mode cascade            # 기본 모드
python inference.py --mode parallel           # 여러 모델 비교
python inference.py --mode deep --deep-max-iters 6
```

GUI 실행:
```bash
python ollama_gui.py
```

질문을 입력하고 버튼을 누르면, 왼쪽 패널에 cascade/deep 결과(플래너 단계 포함), 오른쪽 패널에 direct 7B 결과가 표시됩니다. 컨텍스트 스핀박스는 1024단위로 4096~16384 사이에서 조절할 수 있습니다.
