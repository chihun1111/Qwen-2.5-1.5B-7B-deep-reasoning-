"""
Tkinter GUI that compares two response paths:

1. Cascade: qwen2.5:1.5b planner with self-review -> qwen2.5:7b executor.
2. Direct: User prompt is sent straight to the 7B model.

사전 준비:
    pip install ollama
    ollama serve (별도 터미널에서 실행 중이어야 함)
    필요한 모델을 모두 ollama pull 해 두세요.
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
from inference import (
    DEFAULT_PLANNER_REFINE_STEPS,
    EXECUTOR_CTX_TOKENS,
    KEEP_ALIVE_DEFAULT,
    PLANNER_CTX_TOKENS,
    run_deep_reasoning,
    run_direct_executor,
    run_executor_with_plan,
    run_planner_with_reflection,
)

PLANNER_MODEL_DEFAULT = "qwen2.5:1.5b"
EXECUTOR_MODEL_DEFAULT = "qwen2.5:7b"


class OllamaTkApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Qwen2.5 Planner vs Direct 7B")
        self.root.geometry("1200x700")

        self.planner_var = tk.StringVar(value=PLANNER_MODEL_DEFAULT)
        self.executor_var = tk.StringVar(value=EXECUTOR_MODEL_DEFAULT)
        self.keep_alive_var = tk.StringVar(value=KEEP_ALIVE_DEFAULT)
        self.refine_var = tk.IntVar(value=DEFAULT_PLANNER_REFINE_STEPS)
        self.planner_ctx_var = tk.IntVar(value=PLANNER_CTX_TOKENS)
        self.executor_ctx_var = tk.IntVar(value=EXECUTOR_CTX_TOKENS)

        self._build_controls()
        self._build_output_panels()

    def _build_controls(self) -> None:
        ctrl = ttk.LabelFrame(self.root, text="설정")
        ctrl.pack(fill="x", padx=10, pady=5)

        ttk.Label(ctrl, text="플래너 모델:").grid(row=0, column=0, padx=5, pady=4, sticky="e")
        ttk.Entry(ctrl, textvariable=self.planner_var, width=20).grid(
            row=0, column=1, padx=5, pady=4
        )

        ttk.Label(ctrl, text="실행기 모델:").grid(row=0, column=2, padx=5, pady=4, sticky="e")
        ttk.Entry(ctrl, textvariable=self.executor_var, width=20).grid(
            row=0, column=3, padx=5, pady=4
        )

        ttk.Label(ctrl, text="Refine 횟수:").grid(row=0, column=4, padx=5, pady=4, sticky="e")
        ttk.Spinbox(
            ctrl,
            from_=0,
            to=5,
            textvariable=self.refine_var,
            width=5,
        ).grid(row=0, column=5, padx=5, pady=4)

        ttk.Label(ctrl, text="keep_alive:").grid(row=0, column=6, padx=5, pady=4, sticky="e")
        ttk.Entry(ctrl, textvariable=self.keep_alive_var, width=8).grid(
            row=0, column=7, padx=5, pady=4
        )

        ttk.Label(ctrl, text="플래너 ctx").grid(row=1, column=0, padx=5, pady=4, sticky="e")
        ttk.Spinbox(
            ctrl,
            from_=4096,
            to=16384,
            increment=1024,
            textvariable=self.planner_ctx_var,
            width=8,
        ).grid(row=1, column=1, padx=5, pady=4)

        ttk.Label(ctrl, text="실행기 ctx").grid(row=1, column=2, padx=5, pady=4, sticky="e")
        ttk.Spinbox(
            ctrl,
            from_=4096,
            to=16384,
            increment=1024,
            textvariable=self.executor_ctx_var,
            width=8,
        ).grid(row=1, column=3, padx=5, pady=4)

        question_frame = ttk.LabelFrame(self.root, text="질문")
        question_frame.pack(fill="x", padx=10, pady=5)

        self.question_text = scrolledtext.ScrolledText(question_frame, height=5, wrap=tk.WORD)
        self.question_text.pack(fill="x", padx=5, pady=5)

        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(fill="x", padx=10, pady=5)

        self.status_var = tk.StringVar(value="준비 완료")

        self.submit_btn = ttk.Button(btn_frame, text="일반 추론", command=self.on_submit)
        self.submit_btn.pack(side="left")

        self.deep_btn = ttk.Button(btn_frame, text="깊은 추론", command=self.on_deep_submit)
        self.deep_btn.pack(side="left", padx=5)

        ttk.Button(btn_frame, text="초기화", command=self.clear_outputs).pack(side="left", padx=5)
        ttk.Label(btn_frame, textvariable=self.status_var).pack(side="right")

    def _build_output_panels(self) -> None:
        panel = ttk.Frame(self.root)
        panel.pack(fill="both", expand=True, padx=10, pady=5)

        cascade_frame = ttk.LabelFrame(panel, text="Cascade (플래너 + 7B)")
        cascade_frame.pack(side="left", fill="both", expand=True, padx=(0, 5))
        self.cascade_text = scrolledtext.ScrolledText(
            cascade_frame, wrap=tk.WORD, state="disabled"
        )
        self.cascade_text.pack(fill="both", expand=True, padx=5, pady=5)

        direct_frame = ttk.LabelFrame(panel, text="Direct 7B")
        direct_frame.pack(side="left", fill="both", expand=True, padx=(5, 0))
        self.direct_text = scrolledtext.ScrolledText(
            direct_frame, wrap=tk.WORD, state="disabled"
        )
        self.direct_text.pack(fill="both", expand=True, padx=5, pady=5)

    def on_submit(self) -> None:
        question = self.question_text.get("1.0", tk.END).strip()
        if not question:
            messagebox.showwarning("경고", "질문을 입력해 주세요.")
            return
        self._set_buttons_enabled(False)
        self.status_var.set("생성 중...")
        thread = threading.Thread(target=self._generate_answers, args=(question,), daemon=True)
        thread.start()

    def on_deep_submit(self) -> None:
        question = self.question_text.get("1.0", tk.END).strip()
        if not question:
            messagebox.showwarning("경고", "질문을 입력해 주세요.")
            return
        self._set_buttons_enabled(False)
        self.status_var.set("깊은 추론 중...")
        thread = threading.Thread(target=self._generate_deep_answers, args=(question,), daemon=True)
        thread.start()

    def _generate_answers(self, question: str) -> None:
        planner_model = self.planner_var.get().strip()
        executor_model = self.executor_var.get().strip()
        refine_steps = max(self.refine_var.get(), 0)
        keep_alive = self.keep_alive_var.get().strip() or KEEP_ALIVE_DEFAULT
        planner_ctx = max(self.planner_ctx_var.get(), 1024)
        executor_ctx = max(self.executor_ctx_var.get(), 1024)

        try:
            start = time.perf_counter()
            plan = run_planner_with_reflection(
                question=question,
                planner_model=planner_model,
                refine_steps=refine_steps,
                keep_alive=keep_alive,
                emit_logs=False,
                context_tokens=planner_ctx,
            )
            planner_time = time.perf_counter() - start

            start = time.perf_counter()
            cascade_answer = run_executor_with_plan(
                question=question,
                plan=plan,
                executor_model=executor_model,
                keep_alive=keep_alive,
                context_tokens=executor_ctx,
            )
            executor_time = time.perf_counter() - start

            start = time.perf_counter()
            direct_answer = run_direct_executor(
                question=question,
                executor_model=executor_model,
                keep_alive=keep_alive,
                context_tokens=executor_ctx,
            )
            direct_time = time.perf_counter() - start
        except Exception as exc:
            self.root.after(
                0,
                lambda: self._handle_error(exc),
            )
            return

        cascade_output = (
            f"[Plan]\n{plan}\n\n[Answer]\n{cascade_answer}\n\n"
            f"[Timing]\n- Planner: {planner_time:.2f}s\n- Executor: {executor_time:.2f}s"
        )
        direct_output = f"{direct_answer}\n\n[Timing]\n- Direct: {direct_time:.2f}s"

        self.root.after(
            0,
            lambda: self._update_outputs(cascade_output, direct_output),
        )

    def _generate_deep_answers(self, question: str) -> None:
        executor_model = self.executor_var.get().strip()
        planner_model = self.planner_var.get().strip()
        keep_alive = self.keep_alive_var.get().strip() or KEEP_ALIVE_DEFAULT
        refine_steps = max(self.refine_var.get(), 0)
        planner_ctx = max(self.planner_ctx_var.get(), 1024)
        executor_ctx = max(self.executor_ctx_var.get(), 1024)

        try:
            plan, final_prompt, cascade_answer, metrics = run_deep_reasoning(
                question=question,
                planner_model=planner_model,
                executor_model=executor_model,
                keep_alive=keep_alive,
                max_iterations=max(refine_steps, 1),
                planner_ctx=planner_ctx,
                executor_ctx=executor_ctx,
            )
            start = time.perf_counter()
            direct_answer = run_direct_executor(
                question=question,
                executor_model=executor_model,
                keep_alive=keep_alive,
                context_tokens=executor_ctx,
            )
            direct_time = time.perf_counter() - start
        except Exception as exc:
            self.root.after(
                0,
                lambda: self._handle_error(exc),
            )
            return

        cascade_output = (
            f"[Plan]\n{plan}\n\n[Final Prompt]\n{final_prompt}\n\n"
            f"[Answer]\n{cascade_answer}\n\n"
            f"[Timing]\n- Planner: {metrics.get('planner', 0.0):.2f}s\n"
            f"- Executor: {metrics.get('executor', 0.0):.2f}s"
        )
        direct_output = f"{direct_answer}\n\n[Timing]\n- Direct: {direct_time:.2f}s"

        self.root.after(
            0,
            lambda: self._update_outputs(cascade_output, direct_output),
        )

    def _handle_error(self, exc: Exception) -> None:
        messagebox.showerror("오류", f"생성 중 오류가 발생했습니다:\n{exc}")
        self._set_buttons_enabled(True)
        self.status_var.set("오류가 발생했습니다.")

    def _update_outputs(self, cascade_text: str, direct_text: str) -> None:
        self._set_text(self.cascade_text, cascade_text)
        self._set_text(self.direct_text, direct_text)
        self._set_buttons_enabled(True)
        self.status_var.set("완료")

    @staticmethod
    def _set_text(widget: scrolledtext.ScrolledText, value: str) -> None:
        widget.config(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, value.strip() + "\n")
        widget.config(state="disabled")

    def clear_outputs(self) -> None:
        self.question_text.delete("1.0", tk.END)
        self._set_text(self.cascade_text, "")
        self._set_text(self.direct_text, "")
        self.status_var.set("초기화 완료")
        self._set_buttons_enabled(True)

    def _set_buttons_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.submit_btn.config(state=state)
        self.deep_btn.config(state=state)


def main() -> None:
    root = tk.Tk()
    OllamaTkApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
