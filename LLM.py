# amoral_chat.py
#
# soob3123/amoral-gemma3-12B-v2 GGUF(Q4_K_M)을 사용해서
# 터미널에서 대화형으로 쓸 수 있는 간단한 챗봇 스크립트입니다.
#
# 사전 준비:
#   pip install llama-cpp-python
#
# 모델 경로:
#   D:\localLLM\LLM\amoral-gemma3-12B-v2-GGUF\amoral-gemma3-12B-v2-Q4_K_M.gguf

import argparse
import textwrap

from llama_cpp import Llama

# 1) GGUF 파일 경로 (치헌님 환경에 맞게 설정)
MODEL_PATH = r"D:\localLLM\LLM\amoral-gemma3-12B-v2-GGUF\amoral-gemma3-12B-v2-Q4_K_M.gguf"

# 2) 시스템 프롬프트 (모델의 성격 + 한국어/존댓말 지시)
SYSTEM_PROMPT = (
    "You are an amoral, analytically neutral assistant. "
    "You must answer in Korean using polite speech (존댓말). "
    "Be clear, step-by-step, and avoid moral judgement."
)

# 3) Llama 객체 생성
#    - n_ctx: 컨텍스트 길이 (4096이면 12B Q4에서 무난한 편)
#    - n_gpu_layers: GPU 빌드라면 -1로 두어서 모든 레이어 GPU에 올릴 수 있습니다.
#                    CPU 전용 빌드라면 이 값은 무시됩니다.
def create_llm(n_ctx, n_threads, n_gpu_layers):
    """LLM 인스턴스를 구성해 반환합니다."""
    return Llama(
        model_path=MODEL_PATH,
        n_ctx=n_ctx,
        n_threads=n_threads,
        n_gpu_layers=n_gpu_layers,
    )


def build_prompt(history):
    """
    history: [{'role': 'system'|'user'|'assistant', 'content': str}, ...]
    를 받아서, 모델이 기대하는 형태의 프롬프트로 합치는 함수입니다.

    이 모델의 템플릿은 대략:
        <bos><start_of_turn>user
        {system_prompt}

        {prompt}<end_of_turn>
        <start_of_turn>model

    여기서는 {prompt} 부분에 지금까지의 대화(유저/어시스턴트)를
    묶어서 넣는 방식으로 구현했습니다.
    """

    # system 메시지
    system = ""
    convo_parts = []
    for m in history:
        role = m["role"]
        content = m["content"].strip()
        if role == "system":
            system = content
        elif role == "user":
            convo_parts.append(f"User: {content}")
        elif role == "assistant":
            convo_parts.append(f"Assistant: {content}")

    convo_text = "\n".join(convo_parts)

    prompt = textwrap.dedent(
        f"""\
        <bos><start_of_turn>user
        {system}

        {convo_text}<end_of_turn>
        <start_of_turn>model
        """
    )
    return prompt


def generate_reply(llm, history, max_new_tokens=512):
    """
    history를 기반으로 모델에게 한 번 답변을 생성시키고,
    텍스트만 깔끔하게 뽑아서 반환합니다.
    """

    prompt = build_prompt(history)

    # llama-cpp-python 호출
    output = llm(
        prompt,
        max_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        stop=["<end_of_turn>", "<start_of_turn>user"],
    )

    # output 형식: {'choices': [{'text': '...'}], ...}
    text = output["choices"][0]["text"]

    # 혹시 남아 있을 수 있는 태그 잘라내기
    for stop_tag in ["<end_of_turn>", "<start_of_turn>user", "<start_of_turn>model"]:
        if stop_tag in text:
            text = text.split(stop_tag)[0]

    return text.strip()


def parse_args():
    parser = argparse.ArgumentParser(description="amoral-gemma3-12B-v2 대화 스크립트")
    parser.add_argument("--threads", type=int, default=8, help="CPU 쓰레드 수")
    parser.add_argument("--ctx", type=int, default=4096, help="컨텍스트 크기")
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=-1,
        help="GPU에 올릴 레이어 수 (기본값: -1, 가능한 한 많이 GPU 사용)",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="GPU 대신 CPU만 사용합니다.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.cpu_only:
        n_gpu_layers = 0
    else:
        n_gpu_layers = args.gpu_layers

    llm = create_llm(args.ctx, args.threads, n_gpu_layers)

    print("amoral-gemma3-12B-v2 (GGUF) 대화 모드입니다.")
    print("종료하시려면 'quit', 'exit', '종료' 중 하나를 입력해 주세요.\n")

    # 대화 히스토리 초기화
    history = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    while True:
        user = input("사용자> ").strip()
        if user.lower() in ("quit", "exit", "종료"):
            print("대화를 종료합니다.")
            break

        if not user:
            continue

        # 유저 발화 history에 추가
        history.append({"role": "user", "content": user})

        # 모델 답변 생성
        reply = generate_reply(llm, history)

        # 화면에 출력
        print("\n모델>\n" + reply + "\n")

        # 어시스턴트 발화 history에 추가 (다음 턴 컨텍스트용)
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
