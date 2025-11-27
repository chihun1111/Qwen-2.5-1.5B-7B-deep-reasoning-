"""
Inference utilities for qwen2.5 models via Ollama.

기능:
    1) cascade 모드: 1.5B 플래너가 self-review 후 7B 실행기에 전달
    2) parallel 모드: 여러 모델을 동시에 호출하여 비교
    3) 외부 모듈에서 사용할 수 있는 추론 함수 제공
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List, Optional

import ollama

DEFAULT_MODELS = ["qwen2.5:1.5b", "qwen2.5:7b"]
EXIT_COMMANDS = {"quit", "exit", "종료"}
KEEP_ALIVE_DEFAULT = "5m"

PLANNER_SYSTEM_PROMPT = (
    "You are a planning assistant. Carefully analyze Korean user questions, "
    "identify their intent, list key requirements, and turn them into a concise "
    "English prompt for a senior model. Respond using the format:\n"
    "Intent: ...\nKey Points:\n- ...\n- ...\nFinal Prompt: ..."
)
EXECUTOR_SYSTEM_PROMPT = (
    "You are a polite and knowledgeable Korean assistant. Given the user's "
    "original request plus a structured plan, craft the final answer in Korean, "
    "obeying every constraint from the plan."
)
DIRECT_SYSTEM_PROMPT = (
    "You are a polite Korean assistant. Answer faithfully and concisely while "
    "keeping the original tone. Respond in Korean."
)
REFINE_PROMPT_TEMPLATE = (
    "Self-review round {round_num}/{total_rounds}.\n"
    "Current plan:\n{plan}\n\n"
    "Tasks:\n"
    "1. Rewrite the reasoning as ordered steps (Step 1, Step 2, ...).\n"
    "2. If anything feels vague or missing, create clarifying 'Self-Q' questions and "
    "answer them as 'Self-A' with your best guess.\n"
    "3. Integrate all insights into an improved plan.\n"
    "4. Finish with 'Final Prompt:' followed by the best possible English prompt.\n"
    "Keep the response self-contained."
)
DEEP_REVIEW_PROMPT = (
    "Deep reasoning iteration {iteration}/{max_iterations}.\n"
    "Original Question:\n{question}\n\n"
    "Latest Plan or Thoughts:\n{plan}\n\n"
    "Respond STRICTLY in JSON with keys: status, plan, final_prompt, reflection.\n"
    "- status: 'continue' or 'satisfied'\n"
    "- plan: improved reasoning including any Self-Q/Self-A steps if needed\n"
    "- final_prompt: if status='satisfied', provide the best English prompt for the executor; "
    "otherwise return an empty string\n"
    "- reflection: short note on why you chose the status\n"
    "If status='continue', include at least one Self-Q/Self-A pair in plan."
)
DEFAULT_PLANNER_REFINE_STEPS = 2
DEFAULT_DEEP_MAX_ITERS = 5
PLANNER_CTX_TOKENS = 6144
PLANNER_PREDICT_TOKENS = 768
EXECUTOR_CTX_TOKENS = 8192
EXECUTOR_PREDICT_TOKENS = 1024


def default_options_for_model(model: str) -> Dict[str, int]:
    """Heuristic defaults to stretch context according to model family."""
    lower = model.lower()
    if "7b" in lower:
        return {"num_ctx": EXECUTOR_CTX_TOKENS, "num_predict": EXECUTOR_PREDICT_TOKENS}
    if "1.5b" in lower:
        return {"num_ctx": PLANNER_CTX_TOKENS, "num_predict": PLANNER_PREDICT_TOKENS}
    if "3b" in lower or "4b" in lower:
        return {"num_ctx": 7168, "num_predict": 896}
    return {"num_ctx": PLANNER_CTX_TOKENS, "num_predict": PLANNER_PREDICT_TOKENS}


def merge_options(
    model: str,
    overrides: Optional[Dict[str, int]] = None,
    context_tokens: Optional[int] = None,
    predict_tokens: Optional[int] = None,
) -> Dict[str, int]:
    opts = default_options_for_model(model).copy()
    if context_tokens is not None:
        opts["num_ctx"] = context_tokens
    if predict_tokens is not None:
        opts["num_predict"] = predict_tokens
    if overrides:
        opts.update(overrides)
    return opts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="qwen2.5 계열 Ollama 모델을 cascade 또는 parallel 모드로 실행하는 CLI"
    )
    parser.add_argument(
        "--mode",
        choices=["cascade", "parallel", "deep"],
        default="cascade",
        help="cascade=1.5B 플래너 -> 7B 실행기, parallel=여러 모델 비교, deep=만족할 때까지 심화 추론",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="비교해서 실행할 Ollama 모델 태그 목록",
    )
    parser.add_argument(
        "--system-prompt",
        default=(
            "You are a helpful Korean assistant. "
            "Answer succinctly unless more detail is requested. "
            "한국어로 대답하세요."
        ),
        help="parallel 모드에서 모든 모델에 공통으로 적용할 시스템 프롬프트",
    )
    parser.add_argument(
        "--planner-model",
        default="qwen2.5:1.5b",
        help="cascade 모드에서 추론/요약을 담당할 모델",
    )
    parser.add_argument(
        "--executor-model",
        default="qwen2.5:7b",
        help="cascade 모드에서 답변을 담당할 모델",
    )
    parser.add_argument(
        "--planner-system",
        default=PLANNER_SYSTEM_PROMPT,
        help="cascade 모드 플래너 시스템 프롬프트",
    )
    parser.add_argument(
        "--executor-system",
        default=EXECUTOR_SYSTEM_PROMPT,
        help="cascade 모드 실행기 시스템 프롬프트",
    )
    parser.add_argument(
        "--planner-refine-steps",
        type=int,
        default=DEFAULT_PLANNER_REFINE_STEPS,
        help="1.5B 플래너가 self-review 루프를 수행하는 횟수",
    )
    parser.add_argument(
        "--deep-max-iters",
        type=int,
        default=DEFAULT_DEEP_MAX_ITERS,
        help="deep 모드에서 심층 추론 반복 횟수 상한",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="스트리밍 대신 전체 응답을 한 번에 받습니다.",
    )
    parser.add_argument(
        "--keep-alive",
        default=KEEP_ALIVE_DEFAULT,
        help="Ollama keep_alive 설정 값 (기본: 5m)",
    )
    return parser.parse_args()


def call_ollama(
    model: str,
    messages: List[Dict[str, str]],
    keep_alive: str = KEEP_ALIVE_DEFAULT,
    options: Optional[Dict[str, int]] = None,
    context_tokens: Optional[int] = None,
    predict_tokens: Optional[int] = None,
) -> str:
    resolved = merge_options(
        model,
        overrides=options,
        context_tokens=context_tokens,
        predict_tokens=predict_tokens,
    )
    response = ollama.chat(
        model=model,
        messages=messages,
        stream=False,
        keep_alive=keep_alive,
        options=resolved,
    )
    return response["message"]["content"].strip()


def build_histories(models: List[str], system_prompt: str) -> Dict[str, List[dict]]:
    base_message = {"role": "system", "content": system_prompt.strip()}
    return {model: [base_message.copy()] for model in models}


def build_history(system_prompt: str) -> List[dict]:
    return [{"role": "system", "content": system_prompt.strip()}]


def generate_reply(
    model: str,
    history: List[dict],
    stream: bool,
    keep_alive: str,
    label: Optional[str] = None,
    options: Optional[Dict[str, int]] = None,
    context_tokens: Optional[int] = None,
    predict_tokens: Optional[int] = None,
) -> str:
    """단일 모델에 대해 한 번 답변을 생성."""
    resolved = merge_options(
        model,
        overrides=options,
        context_tokens=context_tokens,
        predict_tokens=predict_tokens,
    )
    if stream:
        prefix = f"\n[{label or model}] "
        collected = []
        print(prefix, end="", flush=True)
        for chunk in ollama.chat(
            model=model,
            messages=history,
            stream=True,
            keep_alive=keep_alive,
            options=resolved,
        ):
            content = chunk["message"]["content"]
            if content:
                print(content, end="", flush=True)
                collected.append(content)
        print()
        return "".join(collected).strip()

    response = ollama.chat(
        model=model,
        messages=history,
        stream=False,
        keep_alive=keep_alive,
        options=resolved,
    )
    content = response["message"]["content"].strip()
    header = f"\n[{label or model}]\n"
    print(header + content)
    return content


def run_parallel_loop(args: argparse.Namespace) -> None:
    histories = build_histories(args.models, args.system_prompt)
    stream = not args.no_stream
    keep_alive = args.keep_alive

    print("Ollama 다중 모델 테스트 CLI 입니다.")
    print(f"모델: {', '.join(args.models)}")
    print("종료하려면 'quit', 'exit', '종료' 중 하나를 입력하세요.\n")

    while True:
        user = input("사용자> ").strip()
        if not user:
            continue
        if user.lower() in EXIT_COMMANDS:
            print("대화를 종료합니다.")
            break

        for model, history in histories.items():
            history.append({"role": "user", "content": user})
            reply = generate_reply(
                model, history, stream=stream, keep_alive=keep_alive
            )
            history.append({"role": "assistant", "content": reply})


def run_cascade_loop(args: argparse.Namespace) -> None:
    stream = not args.no_stream
    keep_alive = args.keep_alive
    planner_history = build_history(args.planner_system)
    executor_history = build_history(args.executor_system)
    planner_model = args.planner_model
    executor_model = args.executor_model

    print("Cascade 모드: 1.5B(플래너)가 요약하고 7B(실행기)가 답변합니다.")
    print(f"플래너: {planner_model} / 실행기: {executor_model}")
    print("종료하려면 'quit', 'exit', '종료' 중 하나를 입력하세요.\n")

    while True:
        user = input("사용자> ").strip()
        if not user:
            continue
        if user.lower() in EXIT_COMMANDS:
            print("대화를 종료합니다.")
            break

        plan = run_planner_with_reflection(
            question=user,
            planner_model=planner_model,
            planner_history=planner_history,
            keep_alive=keep_alive,
            stream=stream,
            refine_steps=max(args.planner_refine_steps, 0),
            emit_logs=True,
        )

        executor_prompt = (
            "다음은 새로운 사용자 질문과 플래너의 분석입니다.\n\n"
            f"[사용자 질문]\n{user}\n\n"
            f"[플래너 분석]\n{plan}\n\n"
            "분석을 참고해 정확하고 공손한 한국어 답변을 작성하세요."
        )
        executor_history.append({"role": "user", "content": executor_prompt})
        answer = generate_reply(
            executor_model,
            executor_history,
            stream=stream,
            keep_alive=keep_alive,
            label=f"EXECUTOR {executor_model}",
        )
        executor_history.append({"role": "assistant", "content": answer})


def run_deep_loop(args: argparse.Namespace) -> None:
    keep_alive = args.keep_alive
    planner_history = build_history(args.planner_system)
    executor_model = args.executor_model
    planner_model = args.planner_model
    stream = not args.no_stream

    print("Deep reasoning 모드: 플래너가 만족할 때까지 스스로 질문하며 프롬프트를 개선합니다.")
    print(f"플래너: {planner_model} / 실행기: {executor_model}")
    print("종료하려면 'quit', 'exit', '종료' 중 하나를 입력하세요.\n")

    while True:
        user = input("사용자> ").strip()
        if not user:
            continue
        if user.lower() in EXIT_COMMANDS:
            print("대화를 종료합니다.")
            break

        plan, final_prompt = run_deep_planner(
            question=user,
            planner_model=planner_model,
            planner_history=planner_history,
            keep_alive=keep_alive,
            stream=stream,
            max_iterations=max(1, args.deep_max_iters),
            emit_logs=True,
        )

        plan_for_executor = plan
        if final_prompt:
            plan_for_executor = f"{plan}\n\n[최종 프롬프트]\n{final_prompt}"

        answer = run_executor_with_plan(
            question=user,
            plan=plan_for_executor,
            executor_model=executor_model,
            keep_alive=keep_alive,
        )
        print(f"\n[EXECUTOR {executor_model}]\n{answer}\n")


def run_planner_with_reflection(
    question: str,
    planner_model: str,
    planner_history: Optional[List[dict]] = None,
    keep_alive: str = KEEP_ALIVE_DEFAULT,
    stream: bool = False,
    refine_steps: int = DEFAULT_PLANNER_REFINE_STEPS,
    emit_logs: bool = True,
    context_tokens: Optional[int] = None,
    predict_tokens: Optional[int] = None,
) -> str:
    """
    1.5B 모델이 self-critique 루프를 수행하여 고품질 프롬프트를 만든다.
    외부 모듈에서 호출할 수 있도록 history 생성을 선택적으로 받는다.
    """
    history = planner_history or build_history(PLANNER_SYSTEM_PROMPT)
    history.append({"role": "user", "content": question})
    if emit_logs:
        plan = generate_reply(
            planner_model,
            history,
            stream=stream,
            keep_alive=keep_alive,
            label=f"PLANNER {planner_model}",
            context_tokens=context_tokens,
            predict_tokens=predict_tokens,
        )
    else:
        plan = call_ollama(
            planner_model,
            history,
            keep_alive,
            context_tokens=context_tokens,
            predict_tokens=predict_tokens,
        )
    history.append({"role": "assistant", "content": plan})

    for idx in range(refine_steps):
        refine_prompt = REFINE_PROMPT_TEMPLATE.format(
            round_num=idx + 1,
            total_rounds=refine_steps,
            plan=plan,
        )
        history.append({"role": "user", "content": refine_prompt})
        if emit_logs:
            plan = generate_reply(
                planner_model,
                history,
                stream=stream,
                keep_alive=keep_alive,
                label=f"PLANNER-REFINE {planner_model}",
                context_tokens=context_tokens,
                predict_tokens=predict_tokens,
            )
        else:
            plan = call_ollama(
                planner_model,
                history,
                keep_alive,
                context_tokens=context_tokens,
                predict_tokens=predict_tokens,
            )
        history.append({"role": "assistant", "content": plan})

    return plan


def run_executor_with_plan(
    question: str,
    plan: str,
    executor_model: str,
    keep_alive: str = KEEP_ALIVE_DEFAULT,
    system_prompt: str = EXECUTOR_SYSTEM_PROMPT,
    context_tokens: Optional[int] = None,
    predict_tokens: Optional[int] = None,
) -> str:
    history = build_history(system_prompt)
    prompt = (
        "다음은 새로운 사용자 질문과 플래너의 상세 분석입니다.\n\n"
        f"[사용자 질문]\n{question}\n\n"
        f"[플래너 분석]\n{plan}\n\n"
        "분석을 토대로 친절하고 정확한 한국어 답변을 작성하세요."
    )
    history.append({"role": "user", "content": prompt})
    return call_ollama(
        executor_model,
        history,
        keep_alive,
        context_tokens=context_tokens,
        predict_tokens=predict_tokens,
    )


def run_direct_executor(
    question: str,
    executor_model: str,
    keep_alive: str = KEEP_ALIVE_DEFAULT,
    system_prompt: str = DIRECT_SYSTEM_PROMPT,
    context_tokens: Optional[int] = None,
    predict_tokens: Optional[int] = None,
) -> str:
    history = build_history(system_prompt)
    history.append({"role": "user", "content": question})
    return call_ollama(
        executor_model,
        history,
        keep_alive,
        context_tokens=context_tokens,
        predict_tokens=predict_tokens,
    )


def parse_json_block(text: str) -> Optional[dict]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end != -1:
            stripped = stripped[start : end + 1]
    if "{" in stripped and "}" in stripped:
        start = stripped.find("{")
        end = stripped.rfind("}")
        candidate = stripped[start : end + 1]
    else:
        candidate = stripped
    try:
        return json.loads(candidate)
    except Exception:
        return None


def run_deep_planner(
    question: str,
    planner_model: str,
    planner_history: Optional[List[dict]] = None,
    keep_alive: str = KEEP_ALIVE_DEFAULT,
    stream: bool = False,
    max_iterations: int = DEFAULT_DEEP_MAX_ITERS,
    emit_logs: bool = True,
    context_tokens: Optional[int] = None,
    predict_tokens: Optional[int] = None,
) -> tuple[str, str]:
    """
    심화 추론 루프를 돌려 플래너가 만족할 때까지 스스로 추론/질문을 반복.
    Returns (plan_text, final_prompt_text).
    """
    history = planner_history or build_history(PLANNER_SYSTEM_PROMPT)
    history.append({"role": "user", "content": question})
    if emit_logs:
        plan = generate_reply(
            planner_model,
            history,
            stream=stream,
            keep_alive=keep_alive,
            label=f"PLANNER {planner_model}",
            context_tokens=context_tokens,
            predict_tokens=predict_tokens,
        )
    else:
        plan = call_ollama(
            planner_model,
            history,
            keep_alive,
            context_tokens=context_tokens,
            predict_tokens=predict_tokens,
        )
    history.append({"role": "assistant", "content": plan})

    final_prompt = ""
    for iteration in range(1, max_iterations + 1):
        deep_prompt = DEEP_REVIEW_PROMPT.format(
            iteration=iteration,
            max_iterations=max_iterations,
            question=question,
            plan=plan,
        )
        history.append({"role": "user", "content": deep_prompt})
        if emit_logs:
            response = generate_reply(
                planner_model,
                history,
                stream=stream,
                keep_alive=keep_alive,
                label=f"PLANNER-DEEP {planner_model} (#{iteration})",
                context_tokens=context_tokens,
                predict_tokens=predict_tokens,
            )
        else:
            response = call_ollama(
                planner_model,
                history,
                keep_alive,
                context_tokens=context_tokens,
                predict_tokens=predict_tokens,
            )
        history.append({"role": "assistant", "content": response})

        data = parse_json_block(response) or {}
        status = str(data.get("status", "")).lower()
        plan = data.get("plan") or response
        final_prompt = data.get("final_prompt") or final_prompt

        if status.startswith("satisf"):
            break

    if not final_prompt:
        final_prompt = plan
    return plan, final_prompt


def run_deep_reasoning(
    question: str,
    planner_model: str = "qwen2.5:1.5b",
    executor_model: str = "qwen2.5:7b",
    keep_alive: str = KEEP_ALIVE_DEFAULT,
    max_iterations: int = DEFAULT_DEEP_MAX_ITERS,
    planner_ctx: Optional[int] = None,
    planner_predict: Optional[int] = None,
    executor_ctx: Optional[int] = None,
    executor_predict: Optional[int] = None,
) -> tuple[str, str, str, Dict[str, float]]:
    """
    Utility for external callers (e.g., GUI) that need deep reasoning output.
    Returns (plan, final_prompt, executor_answer).
    """
    start = time.perf_counter()
    plan, final_prompt = run_deep_planner(
        question=question,
        planner_model=planner_model,
        keep_alive=keep_alive,
        max_iterations=max_iterations,
        emit_logs=False,
        context_tokens=planner_ctx,
        predict_tokens=planner_predict,
    )
    planner_time = time.perf_counter() - start

    plan_for_executor = f"{plan}\n\n[최종 프롬프트]\n{final_prompt}"
    start = time.perf_counter()
    answer = run_executor_with_plan(
        question=question,
        plan=plan_for_executor,
        executor_model=executor_model,
        keep_alive=keep_alive,
        context_tokens=executor_ctx,
        predict_tokens=executor_predict,
    )
    executor_time = time.perf_counter() - start
    metrics = {"planner": planner_time, "executor": executor_time}
    return plan, final_prompt, answer, metrics


def main() -> None:
    args = parse_args()
    if args.mode == "parallel":
        run_parallel_loop(args)
    elif args.mode == "deep":
        run_deep_loop(args)
    else:
        run_cascade_loop(args)


if __name__ == "__main__":
    main()
