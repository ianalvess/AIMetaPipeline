# agents/base_agent.py
# --------------------
# Autonomous local AI agent using Ollama.
#
# Architecture:
#   - Zero cost: runs 100% locally via Ollama on your RTX 4060 8GB
#   - Zero internet: all inference happens on localhost:11434
#   - Autonomous: self-evaluates output against a user-defined goal
#   - Iterative: refines response until goal is met or max_iterations reached
#
# Autonomous loop (ReAct pattern):
#   data → generate → self_evaluate → score >= min_score? → done
#                          ↓ no
#                      refine prompt → generate again → ...
#
# Why DeepSeek-R1:8b?
#   - Fits in 8GB VRAM with Q4 quantisation (~5.5GB)
#   - Has structured reasoning (thinks before answering)
#   - Strong scientific text generation
#   - Open weights — truly free forever
#
# GPU optimisation for RTX 4060 8GB:
#   - gpu_layers=35 offloads all transformer layers to VRAM
#   - max_tokens=2048 keeps responses concise (saves VRAM for KV cache)
#   - temperature=0.1 reduces sampling randomness (faster, less speculation)

from __future__ import annotations

import json
import time
import urllib.request
import urllib.error
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from pipeline.logger import get_logger
from pipeline.settings import AgentsConfig


class BaseAgent(ABC):
    """
    Abstract base class for autonomous local AI agents.

    Uses Ollama HTTP API (no external dependencies beyond ollama itself).
    Implements a self-evaluation loop: generate → evaluate → refine.

    Subclasses MUST implement:
      - _build_system_prompt() : scientific persona and output format
      - _build_user_message()  : formats bioinformatic data for the model
      - _build_goal_criteria() : returns the goal string for self-evaluation
    """

    def __init__(self, config: AgentsConfig, log_dir: str = "logs") -> None:
        self.config = config
        self.logger = get_logger(self.__class__.__name__, log_dir)
        self._audit_log: list[dict] = []

        # Validate Ollama is reachable at startup
        self._check_ollama_connection()

    # ==========================================================================
    # PUBLIC INTERFACE
    # ==========================================================================

    def analyze(self, data: Any, context: Optional[str] = None) -> str:
        """
        Main entry point — runs the autonomous analysis loop.

        The loop:
          1. Generate initial response
          2. Self-evaluate against the goal criteria
          3. If score >= min_score: done
          4. If score < min_score and iterations remain: refine and retry
          5. Return best response found

        Parameters
        ----------
        data    : bioinformatic data to interpret (dict, str, etc.)
        context : optional sample metadata (sample_id, conditions, etc.)

        Returns
        -------
        str : the best scientific interpretation produced
        """
        agent_name = self.__class__.__name__
        max_iter = self.config.autonomy.max_iterations
        min_score = self.config.autonomy.min_score

        self.logger.info(f"[{agent_name}] Starting autonomous analysis...")
        self.logger.info(
            f"[{agent_name}] Config: max_iterations={max_iter} | "
            f"min_score={min_score} | model={self.config.model}"
        )

        system_prompt = self._build_system_prompt()
        goal = self._build_goal_criteria()
        best_response = ""
        best_score = 0.0

        for iteration in range(1, max_iter + 1):
            self.logger.info(f"[{agent_name}] Iteration {iteration}/{max_iter}...")

            # ------------------------------------------------------------------
            # GENERATE — produce a scientific interpretation
            # ------------------------------------------------------------------
            if iteration == 1:
                # First iteration: use the original data
                user_message = self._build_user_message(data, context)
            else:
                # Subsequent iterations: add refinement guidance
                user_message = self._build_refinement_message(
                    data, context, best_response, best_score, goal
                )

            response = self._call_ollama(system_prompt, user_message)

            # ------------------------------------------------------------------
            # SELF-EVALUATE — score the response against the goal
            # ------------------------------------------------------------------
            score, feedback = self._self_evaluate(response, goal, data)

            self.logger.info(
                f"[{agent_name}] Score: {score:.2f}/{min_score:.2f} — "
                f"{'PASS' if score >= min_score else 'NEEDS REFINEMENT'}"
            )
            self.logger.debug(f"[{agent_name}] Feedback: {feedback}")

            # Log this iteration to the audit trail
            self._log_interaction(
                iteration=iteration,
                user_message=user_message,
                response=response,
                score=score,
                feedback=feedback,
            )

            # Track the best response across iterations
            if score > best_score:
                best_score = score
                best_response = response

            # ------------------------------------------------------------------
            # STOP CONDITION — goal achieved
            # ------------------------------------------------------------------
            if score >= min_score and self.config.autonomy.stop_on_pass:
                self.logger.info(
                    f"[{agent_name}] Goal achieved at iteration {iteration}. "
                    f"Final score: {score:.2f}"
                )
                break

        self.logger.info(
            f"[{agent_name}] Analysis complete. "
            f"Best score: {best_score:.2f} across {iteration} iteration(s)."
        )

        return best_response

    def get_audit_log(self) -> list[dict]:
        """Returns the full interaction history for scientific auditability."""
        return self._audit_log

    def save_audit_log(self, output_path: Path) -> None:
        """Writes the audit log to JSON on disk."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self._audit_log, f, indent=2, ensure_ascii=False)
        self.logger.info(
            f"Audit log saved: {output_path} "
            f"({len(self._audit_log)} iteration(s))"
        )

    # ==========================================================================
    # ABSTRACT METHODS — must be implemented by subclasses
    # ==========================================================================

    @abstractmethod
    def _build_system_prompt(self) -> str:
        """
        Defines the agent's scientific persona and output format.
        Fixed across all samples — only the user message changes.
        """
        ...

    @abstractmethod
    def _build_user_message(self, data: Any, context: Optional[str]) -> str:
        """
        Formats the bioinformatic data as a structured message.
        Called on the first iteration with the raw data.
        """
        ...

    @abstractmethod
    def _build_goal_criteria(self) -> str:
        """
        Returns the goal string from config.
        Used both for self-evaluation and for refinement prompts.
        Subclasses return their specific agent config goal.
        """
        ...

    # ==========================================================================
    # OLLAMA COMMUNICATION
    # ==========================================================================

    def _check_ollama_connection(self) -> None:
        """
        Verifies Ollama is running and the configured model is available.

        Called once at construction time — fails early with a clear message
        rather than failing mid-pipeline after hours of bioinformatic processing.

        Raises
        ------
        ConnectionError : if Ollama is not running
        ValueError      : if the configured model is not pulled
        """
        host = self.config.ollama_host

        # Check if Ollama server is running
        try:
            req = urllib.request.Request(f"{host}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
        except urllib.error.URLError:
            raise ConnectionError(
                f"Ollama is not running at {host}.\n"
                f"Start it with: ollama serve\n"
                f"Then pull the model: ollama pull {self.config.model}"
            )

        # Check if the configured model is available
        available_models = [m["name"] for m in data.get("models", [])]
        model = self.config.model

        # Check for exact match or prefix match (e.g. "deepseek-r1:8b" matches "deepseek-r1:8b-q4_K_M")
        model_found = any(
            m == model or m.startswith(model.split(":")[0])
            for m in available_models
        )

        if not model_found:
            raise ValueError(
                f"Model '{model}' not found in Ollama.\n"
                f"Pull it with: ollama pull {model}\n"
                f"Available models: {available_models}"
            )

        self.logger.debug(
            f"Ollama connection verified — "
            f"host: {host} | model: {model}"
        )

    def _call_ollama(self, system: str, user_message: str) -> str:
        """
        Sends a prompt to Ollama and returns the response text.

        Uses the Ollama /api/chat endpoint with streaming disabled.
        All parameters are optimised for the RTX 4060 8GB:
          - num_gpu: offloads all layers to VRAM
          - num_predict: limits output tokens (saves KV cache memory)
          - temperature: low value reduces randomness and speculation

        Parameters
        ----------
        system       : system prompt (agent persona)
        user_message : user message (data + instructions)

        Returns
        -------
        str : the model's response text

        Raises
        ------
        RuntimeError : if Ollama returns an error response
        """
        payload = {
            "model": self.config.model,
            "stream": False,                    # wait for complete response
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user_message},
            ],
            "options": {
                "temperature":  self.config.temperature,
                "num_predict":  self.config.max_tokens,
                "num_gpu":      self.config.gpu_layers,
                "num_ctx":      self.config.context_window,
                # GPU optimisations for RTX 4060 8GB:
                "num_thread":   8,    # CPU threads for non-GPU work
                "repeat_penalty": 1.1,  # reduce repetition — saves tokens
                "top_k": 20,            # restrict sampling pool — more focused
                "top_p": 0.9,           # nucleus sampling threshold
            },
        }

        self.logger.debug(
            f"Ollama request: model={self.config.model} | "
            f"system={len(system)}c | user={len(user_message)}c"
        )

        start_time = time.time()

        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url=f"{self.config.ollama_host}/api/chat",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            # Large timeout — local models can take 30-120s for complex prompts
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read().decode())

        except urllib.error.URLError as e:
            raise RuntimeError(f"Ollama request failed: {e}")

        elapsed = time.time() - start_time
        response_text = result["message"]["content"]

        self.logger.debug(
            f"Ollama response: {len(response_text)} chars in {elapsed:.1f}s"
        )

        return response_text

    # ==========================================================================
    # AUTONOMOUS SELF-EVALUATION
    # ==========================================================================

    def _self_evaluate(
        self, response: str, goal: str, original_data: Any
    ) -> tuple[float, str]:
        """
        Uses the local model to evaluate its own response against the goal.

        This is the core of the autonomous loop. The model acts as its own
        critic — reading the goal criteria and scoring its response.

        Why use the same model for evaluation?
          - No additional cost or external dependency
          - The model understands its own output format
          - Scientific criteria are objective enough for self-evaluation
          - DeepSeek-R1 has strong reasoning for structured evaluation

        Scoring:
          The evaluator produces a score from 0.0 to 1.0 by checking
          how many goal criteria are satisfied. Each criterion counts
          equally. A score of 1.0 means all criteria were met.

        Parameters
        ----------
        response      : the response to evaluate
        goal          : the goal criteria string from config
        original_data : the original data (for context in evaluation)

        Returns
        -------
        tuple (score, feedback):
          score    : float 0.0-1.0 — fraction of criteria met
          feedback : str — what was good and what needs improvement
        """
        eval_system = (
            "You are a strict scientific peer reviewer. "
            "Your job is to evaluate whether a scientific interpretation "
            "meets specific criteria. Be objective and concise. "
            "Always respond in valid JSON."
        )

        eval_prompt = f"""Evaluate this scientific interpretation against the goal criteria.

GOAL CRITERIA:
{goal}

INTERPRETATION TO EVALUATE:
{response}

Respond ONLY with valid JSON in this exact format:
{{
  "criteria_met": [list of criteria that ARE satisfied],
  "criteria_missing": [list of criteria that are NOT satisfied],
  "score": <float between 0.0 and 1.0>,
  "feedback": "<one sentence: what to improve in the next iteration>"
}}"""

        try:
            eval_response = self._call_ollama(eval_system, eval_prompt)

            # Extract JSON from response
            # DeepSeek-R1 sometimes wraps JSON in <think> tags — strip them
            clean = self._extract_json(eval_response)
            parsed = json.loads(clean)

            score = float(parsed.get("score", 0.0))
            # Clamp score to valid range
            score = max(0.0, min(1.0, score))
            feedback = parsed.get("feedback", "No feedback provided.")

            return score, feedback

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            # If evaluation fails, return a conservative score
            # so the loop continues rather than falsely passing
            self.logger.warning(
                f"Self-evaluation parsing failed: {e}. "
                f"Using conservative score 0.5."
            )
            return 0.5, "Evaluation parsing failed — conservative score assigned."

    def _extract_json(self, text: str) -> str:
        """
        Extracts JSON from model output that may contain extra text.

        DeepSeek-R1 uses <think>...</think> tags for internal reasoning.
        We strip these and find the JSON block in the remaining text.

        Parameters
        ----------
        text : raw model output

        Returns
        -------
        str : clean JSON string ready for json.loads()
        """
        import re

        # Remove <think>...</think> blocks (DeepSeek-R1 reasoning traces)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

        # Find the first complete JSON object in the text
        start = text.find("{")
        end = text.rfind("}") + 1

        if start == -1 or end == 0:
            raise ValueError(f"No JSON object found in response: {text[:200]}")

        return text[start:end].strip()

    def _build_refinement_message(
        self,
        data: Any,
        context: Optional[str],
        previous_response: str,
        previous_score: float,
        goal: str,
    ) -> str:
        """
        Builds a refined prompt for subsequent iterations.

        Instead of repeating the same prompt, we give the model:
          1. The original data (same as before)
          2. Its previous attempt (so it can see what it wrote)
          3. The score it received (so it knows how well it did)
          4. The goal criteria (so it knows what to improve)
          5. Explicit instruction to improve on specific weaknesses

        This targeted refinement is more efficient than simply
        repeating the original prompt — it saves GPU cycles by
        guiding the model toward the missing criteria directly.

        Parameters
        ----------
        data              : original bioinformatic data
        context           : sample metadata
        previous_response : the response from the last iteration
        previous_score    : the score the previous response received
        goal              : the goal criteria

        Returns
        -------
        str : refined user message for the next iteration
        """
        original_message = self._build_user_message(data, context)

        return f"""{original_message}

---
REFINEMENT REQUEST (iteration score: {previous_score:.2f}/1.0)

Your previous response:
{previous_response}

This response did not fully meet the goal criteria:
{goal}

Please write an IMPROVED interpretation that specifically addresses
the missing criteria. Be concise — focus on what was lacking.
Do not repeat what was already correct. Build on it."""

    # ==========================================================================
    # AUDIT LOGGING
    # ==========================================================================

    def _log_interaction(
        self,
        iteration: int,
        user_message: str,
        response: str,
        score: float,
        feedback: str,
    ) -> None:
        """
        Records each iteration for scientific auditability.

        The audit log documents the full autonomous process:
          - What was sent at each iteration
          - What the model responded
          - How the model scored its own response
          - What feedback guided the next iteration
        """
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": self.config.model,
            "iteration": iteration,
            "temperature": self.config.temperature,
            "user_message": user_message,
            "response": response,
            "self_evaluation": {
                "score": score,
                "feedback": feedback,
                "goal_achieved": score >= self.config.autonomy.min_score,
            },
        }
        self._audit_log.append(entry)