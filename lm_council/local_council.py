"""
LocalLanguageModelCouncil - A council that uses local LLMs via vLLM's OpenAI-compatible API.
"""

import json
import os
import random
from typing import Any

import instructor
import pandas as pd
import tqdm.asyncio
from aiolimiter import AsyncLimiter
from openai import AsyncOpenAI

from lm_council.analysis.pairwise.affinity import get_affinity_df
from lm_council.analysis.pairwise.agreement import get_judge_agreement_map
from lm_council.analysis.pairwise.bradley_terry import bradley_terry_analysis
from lm_council.analysis.pairwise.explicit_win_rate import get_explicit_win_rates
from lm_council.analysis.pairwise.pairwise_utils import get_reference_llm
from lm_council.analysis.pairwise.separability import (
    analyze_rankings_separability_polarization,
)
from lm_council.analysis.rubric.affinity import get_affinity_matrices
from lm_council.analysis.rubric.agreement import get_judge_agreement
from lm_council.analysis.visualization import (
    plot_arena_hard_elo_stats,
    plot_direct_assessment_charts,
    plot_heatmap,
)
from lm_council.judging import PRESET_EVAL_CONFIGS
from lm_council.judging.config import EvaluationConfig
from lm_council.judging.prompt_builder import (
    LIKERT_PREBUILT_MAP,
    check_prompt_template_contains_all_placeholders,
)
from lm_council.structured_outputs import (
    PAIRWISE_COMPARISON_LABEL_MAP,
    create_dynamic_schema,
    get_pairwise_comparison_schema,
)


def process_pairwise_choice(raw_pairwise_choice: str) -> str:
    return raw_pairwise_choice.replace("[", "").replace("]", "")


class ModelConfig:
    """Configuration for a single local model endpoint."""

    def __init__(
        self,
        name: str,
        host: str = "192.168.1.15",
        port: int = 8000,
        api_key: str = "dummy",
        base_url: str | None = None,
    ):
        self.name = name
        self.host = host
        self.port = port
        self.api_key = api_key
        # Allow explicit base_url override
        self._base_url = base_url

    @property
    def base_url(self) -> str:
        if self._base_url:
            return self._base_url
        return f"http://{self.host}:{self.port}/v1"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "host": self.host,
            "port": self.port,
            "base_url": self.base_url,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(
            name=data["name"],
            host=data.get("host", "192.168.1.15"),
            port=data.get("port", 8000),
            api_key=data.get("api_key", "dummy"),
            base_url=data.get("base_url"),
        )


class LocalLanguageModelCouncil:
    """
    A Language Model Council that uses local LLMs via vLLM's OpenAI-compatible API.

    This class provides the same functionality as LanguageModelCouncil but connects
    to local vLLM servers instead of OpenRouter.

    Example:
        council = LocalLanguageModelCouncil(
            models_config={
                "llama-3.1-8b": {"host": "192.168.1.15", "port": 8000},
                "qwen-2.5-7b": {"host": "192.168.1.15", "port": 8001},
            }
        )
    """

    def __init__(
        self,
        models_config: dict[str, dict[str, Any]],
        judge_models: list[str] | None = None,
        eval_config: EvaluationConfig | None = PRESET_EVAL_CONFIGS["default_rubric"],
        default_host: str | None = None,
        rate_limit_calls: int = 100,
        rate_limit_interval: int = 10,
    ):
        """
        Initialize the LocalLanguageModelCouncil.

        Args:
            models_config: Dictionary mapping model names to their configuration.
                Each config can have: host, port, api_key, or base_url.
                Example:
                    {
                        "llama-3.1-8b": {"host": "192.168.1.15", "port": 8000},
                        "qwen-2.5-7b": {"base_url": "http://192.168.1.15:8001/v1"},
                    }
            judge_models: Optional list of model names to use as judges.
                If None, all models are used as judges.
            eval_config: Evaluation configuration (direct_assessment or pairwise_comparison).
            default_host: Default host IP for models that don't specify one.
                Can also be set via VLLM_HOST environment variable.
            rate_limit_calls: Maximum number of API calls per interval.
            rate_limit_interval: Rate limit interval in seconds.
        """
        # Get default host from env or parameter
        self.default_host = default_host or os.getenv("VLLM_HOST", "192.168.1.15")

        # Parse model configurations
        self.model_configs: dict[str, ModelConfig] = {}
        for model_name, config in models_config.items():
            if isinstance(config, str):
                # Config is just a base_url string
                self.model_configs[model_name] = ModelConfig(
                    name=model_name, base_url=config
                )
            elif isinstance(config, dict):
                # Config is a dictionary
                config["name"] = model_name
                if "host" not in config and "base_url" not in config:
                    config["host"] = self.default_host
                self.model_configs[model_name] = ModelConfig.from_dict(config)
            else:
                raise ValueError(
                    f"Invalid config for model {model_name}: {config}. "
                    "Expected string (base_url) or dict."
                )

        self.models = list(self.model_configs.keys())
        self.eval_config = eval_config

        self.judge_models = judge_models
        if judge_models is None:
            self.judge_models = self.models

        # Create clients for each model
        self._clients: dict[str, AsyncOpenAI] = {}
        self._structured_clients: dict[str, Any] = {}

        for model_name, config in self.model_configs.items():
            client = AsyncOpenAI(
                base_url=config.base_url,
                api_key=config.api_key,
            )
            self._clients[model_name] = client

            structured_client = AsyncOpenAI(
                base_url=config.base_url,
                api_key=config.api_key,
            )
            self._structured_clients[model_name] = instructor.from_openai(
                structured_client, mode=instructor.Mode.JSON
            )

        # Rate limiter (configurable for local servers)
        self._limiter = AsyncLimiter(rate_limit_calls, rate_limit_interval)

        # Handle fixed reference models in pairwise comparison
        if (
            self.eval_config.type == "pairwise_comparison"
            and getattr(self.eval_config.config, "algorithm_type", None)
            == "fixed_reference_models"
        ):
            reference_models = set(
                self.eval_config.config.algorithm_config.reference_models
            )
            missing = list(reference_models - set(self.models))

            if missing:
                print(
                    f"Warning: The following reference models are specified but not configured: {missing}"
                )

        # Storage for prompts, completions, and judgments
        self.user_prompts = []
        self.completions = []
        self.judgments = []

        # RAG context (will be set by RAG integration)
        self._rag_context: str | None = None

    def set_rag_context(self, context: str | None):
        """Set RAG context to be injected into prompts."""
        self._rag_context = context

    def _build_prompt_with_context(self, user_prompt: str) -> str:
        """Build a prompt with optional RAG context."""
        if self._rag_context:
            return f"""Here is some relevant context information:

{self._rag_context}

---

User question: {user_prompt}"""
        return user_prompt

    async def _with_rate_limit(self, coro):
        """Run a coroutine under the rate limiter."""
        async with self._limiter:
            return await coro

    async def get_text_completion(
        self,
        user_prompt: str,
        model: str,
        temperature: float | None = None,
    ):
        """Get a text completion from a specific model."""
        client = self._clients.get(model)
        if not client:
            raise ValueError(f"Model {model} not configured")

        # Build prompt with RAG context if available
        full_prompt = self._build_prompt_with_context(user_prompt)

        completion = await self._with_rate_limit(
            client.chat.completions.create(
                model=model,  # vLLM uses this but may ignore if single model
                messages=[
                    {"role": "user", "content": full_prompt},
                ],
                temperature=temperature,
            )
        )

        return {
            "user_prompt": user_prompt,
            "model": model,
            "completion_text": completion.choices[0].message.content,
            "completion_tokens": completion.usage.completion_tokens if completion.usage else 0,
            "prompt_tokens": completion.usage.prompt_tokens if completion.usage else 0,
            "total_tokens": completion.usage.total_tokens if completion.usage else 0,
        }

    async def get_text_completions(
        self,
        user_prompt: str,
        temperature: float | None = None,
    ):
        """Get text completions from all models."""
        return [
            self.get_text_completion(user_prompt, model, temperature)
            for model in self.models
        ]

    async def collect_completions(
        self, user_prompt: str, temperature: float | None = None
    ) -> pd.DataFrame:
        """Collect completions from all models for a prompt."""
        tasks = await self.get_text_completions(user_prompt, temperature=temperature)

        print(f"Generated {len(tasks)} completion tasks for user prompt: {user_prompt[:50]}...")

        completions = []
        for future in tqdm.asyncio.tqdm.as_completed(tasks, total=len(tasks)):
            completions.append(await future)

        return pd.DataFrame(completions)

    async def get_judge_rubric_structured_output(
        self,
        user_prompt: str,
        judge_prompt: str,
        judge_model: str,
        model_being_judged: str,
        schema_class: type,
    ) -> dict:
        """Get structured output for rubric-based judging."""
        structured_client = self._structured_clients.get(judge_model)
        if not structured_client:
            raise ValueError(f"Judge model {judge_model} not configured")

        structured_output, completion = await self._with_rate_limit(
            structured_client.chat.completions.create_with_completion(
                model=judge_model,
                messages=[
                    {"role": "user", "content": judge_prompt},
                ],
                temperature=self.eval_config.temperature,
                response_model=schema_class,
            )
        )

        return {
            "user_prompt": user_prompt,
            "judge_model": judge_model,
            "model_being_judged": model_being_judged,
            "structured_output": structured_output,
            "temperature": self.eval_config.temperature,
            "completion_tokens": completion.usage.completion_tokens if completion.usage else 0,
            "prompt_tokens": completion.usage.prompt_tokens if completion.usage else 0,
            "total_tokens": completion.usage.total_tokens if completion.usage else 0,
        }

    async def get_judge_rubric_tasks(
        self,
        completions_df: pd.DataFrame,
        temperature: float | None = None,
    ) -> list:
        """Generate judging tasks for rubric-based evaluation."""
        judging_tasks = []
        for judge_model in self.judge_models:
            for _, row in completions_df.iterrows():
                model_being_judged = row["model"]

                if (
                    self.eval_config.exclude_self_grading
                    and judge_model == model_being_judged
                ):
                    continue

                user_prompt = row["user_prompt"]

                criteria_verbalized = []
                for criteria in self.eval_config.config.rubric:
                    criteria_verbalized.append(f"{criteria.name}: {criteria.statement}")

                likert_scale_verbalized = LIKERT_PREBUILT_MAP[
                    self.eval_config.config.prebuilt_likert_scale
                ]

                judge_prompt = self.eval_config.config.prompt_template.format(
                    criteria_verbalized=criteria_verbalized,
                    likert_scale_verbalized=likert_scale_verbalized,
                    user_prompt=user_prompt,
                    response=row["completion_text"],
                )

                schema_class = create_dynamic_schema(self.eval_config)

                judging_tasks.append(
                    self.get_judge_rubric_structured_output(
                        user_prompt=user_prompt,
                        judge_prompt=judge_prompt,
                        judge_model=judge_model,
                        model_being_judged=model_being_judged,
                        schema_class=schema_class,
                    )
                )
        return judging_tasks

    async def get_judge_rubric_ratings(
        self,
        completions_df: pd.DataFrame,
        temperature: float | None = None,
    ) -> pd.DataFrame:
        """Get rubric-based ratings from all judges."""
        judging_tasks = await self.get_judge_rubric_tasks(
            completions_df, temperature=temperature
        )

        print(f"Generated {len(judging_tasks)} judging tasks.")

        judgments = []
        for future in tqdm.asyncio.tqdm.as_completed(
            judging_tasks, total=len(judging_tasks)
        ):
            result = await future

            structured_output = result.pop("structured_output")
            result.update(structured_output.model_dump())
            judgments.append(result)

        for judgment in judgments:
            criteria_scores = [
                judgment[f"{criteria.name}"]
                for criteria in self.eval_config.config.rubric
            ]
            judgment["Overall"] = sum(criteria_scores) / len(criteria_scores)
        return pd.DataFrame(judgments)

    async def get_judge_pairwise_structured_output(
        self,
        user_prompt: str,
        completions_map: dict[str, str],
        llm1: str,
        llm2: str,
        judge_model: str,
        temperature: float | None = None,
    ):
        """Get structured output for pairwise comparison."""
        structured_client = self._structured_clients.get(judge_model)
        if not structured_client:
            raise ValueError(f"Judge model {judge_model} not configured")

        prompt_template = self.eval_config.config.prompt_template
        prompt_template_fields = {
            "user_prompt": user_prompt,
            "response_1": completions_map[llm1],
            "response_2": completions_map[llm2],
            "pairwise_comparison_labels": PAIRWISE_COMPARISON_LABEL_MAP[
                self.eval_config.config.granularity
            ],
        }

        schema_class = get_pairwise_comparison_schema(
            self.eval_config.config.granularity,
            self.eval_config.cot_enabled,
        )

        check_prompt_template_contains_all_placeholders(
            prompt_template, prompt_template_fields
        )

        judge_prompt = prompt_template.format(**prompt_template_fields)

        structured_output, completion = await self._with_rate_limit(
            structured_client.chat.completions.create_with_completion(
                model=judge_model,
                messages=[
                    {"role": "user", "content": judge_prompt},
                ],
                temperature=temperature,
                response_model=schema_class,
            )
        )

        return {
            "user_prompt": user_prompt,
            "judge_model": judge_model,
            "first_completion_by": llm1,
            "second_completion_by": llm2,
            "structured_output": structured_output,
            "temperature": temperature,
            "completion_tokens": completion.usage.completion_tokens if completion.usage else 0,
            "prompt_tokens": completion.usage.prompt_tokens if completion.usage else 0,
            "total_tokens": completion.usage.total_tokens if completion.usage else 0,
        }

    async def get_judge_pairwise_rating_tasks_for_single_prompt(
        self,
        user_prompt: str,
        completions_df: pd.DataFrame,
        temperature: float | None = None,
    ) -> list:
        """Generate pairwise comparison tasks for a single prompt."""
        completions_map = {
            row["model"]: row["completion_text"] for _, row in completions_df.iterrows()
        }

        pairwise_comparison_config = self.eval_config.config

        completion_pairs = [
            (llm1, llm2)
            for i, llm1 in enumerate(completions_map.keys())
            for llm2 in list(completions_map.keys())[i + 1 :]
        ]

        if pairwise_comparison_config.skip_equal_pairs:
            completion_pairs = [
                (llm1, llm2)
                for llm1, llm2 in completion_pairs
                if completions_map[llm1] != completions_map[llm2]
            ]

        if pairwise_comparison_config.algorithm_type == "all_pairs":
            pass
        elif pairwise_comparison_config.algorithm_type == "random_pairs":
            completion_pairs = random.sample(
                completion_pairs,
                pairwise_comparison_config.n_random_pairs,
            )
        elif pairwise_comparison_config.algorithm_type == "fixed_reference_models":
            completion_pairs = [
                pair
                for pair in completion_pairs
                if pair[0]
                in pairwise_comparison_config.algorithm_config.reference_models
            ]

        if pairwise_comparison_config.position_flipping:
            completion_pairs = [
                (llm2, llm1) for llm1, llm2 in completion_pairs
            ] + completion_pairs

        completion_pairs = [
            (llm1, llm2)
            for llm1, llm2 in completion_pairs
            for _ in range(self.eval_config.reps)
        ]

        if len(completion_pairs) == 0:
            raise ValueError(
                "No pairs of completions to judge. Check your pairwise_comparison_config."
            )

        tasks = []
        for llm1, llm2 in completion_pairs:
            for judge_model in self.judge_models:
                if self.eval_config.exclude_self_grading and (
                    llm1 == judge_model or llm2 == judge_model
                ):
                    continue

                tasks.append(
                    self.get_judge_pairwise_structured_output(
                        user_prompt=user_prompt,
                        completions_map=completions_map,
                        llm1=llm1,
                        llm2=llm2,
                        judge_model=judge_model,
                        temperature=temperature,
                    )
                )

        return tasks

    async def get_judge_pairwise_rating_tasks(
        self,
        completions_df: pd.DataFrame,
        temperature: float | None = None,
    ) -> list:
        """Generate all pairwise comparison tasks."""
        user_prompts = completions_df["user_prompt"].unique()

        tasks = []
        for user_prompt in user_prompts:
            tasks.extend(
                await self.get_judge_pairwise_rating_tasks_for_single_prompt(
                    user_prompt=user_prompt,
                    completions_df=completions_df[
                        completions_df["user_prompt"] == user_prompt
                    ],
                    temperature=temperature,
                )
            )
        return tasks

    async def get_judge_pairwise_ratings(
        self,
        completions_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Get pairwise comparison ratings from all judges."""
        temperature = self.eval_config.temperature
        judging_tasks = await self.get_judge_pairwise_rating_tasks(
            completions_df,
        )

        print(f"Generated {len(judging_tasks)} judging tasks.")

        judgments = []
        for future in tqdm.asyncio.tqdm.as_completed(
            judging_tasks, total=len(judging_tasks)
        ):
            result = await future

            structured_output = result.pop("structured_output")
            result.update(structured_output.model_dump())

            result["pairwise_choice"] = process_pairwise_choice(
                result["pairwise_choice"]
            )
            judgments.append(result)

        return judgments

    async def judge(
        self,
        completions_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Judge completions using the configured evaluation method."""
        if self.eval_config.type == "direct_assessment":
            judgments = await self.get_judge_rubric_ratings(completions_df)
        elif self.eval_config.type == "pairwise_comparison":
            judgments = await self.get_judge_pairwise_ratings(completions_df)
        else:
            raise ValueError(
                f"Invalid evaluation config type: {self.eval_config.type}"
            )
        return pd.DataFrame(judgments)

    def get_judging_df(self) -> pd.DataFrame:
        """Returns the judgments made by the council."""
        return pd.DataFrame(self.judgments)

    def get_completions_df(self) -> pd.DataFrame:
        """Returns the completions made by the council."""
        return pd.DataFrame(self.completions)

    async def execute(self, prompts: str | list[str]):
        """Execute the council on one or more prompts."""
        if isinstance(prompts, str):
            prompts = [prompts]

        # Completions phase
        completion_tasks = [
            task
            for p in prompts
            for task in await self.get_text_completions(p, self.eval_config.temperature)
        ]

        print(f"Generated {len(completion_tasks)} completion tasks.")

        completions_raw = [
            await fut
            for fut in tqdm.asyncio.tqdm.as_completed(
                completion_tasks, total=len(completion_tasks)
            )
        ]
        completions_df = pd.DataFrame(completions_raw)
        self.completions.extend(completions_raw)
        self.user_prompts.extend(prompts)

        # Judging phase
        judging_df = await self.judge(completions_df=completions_df)
        self.judgments.extend(judging_df.to_dict("records"))
        return completions_df, judging_df

    async def chat(self, message: str) -> dict[str, str]:
        """
        Simple chat interface - get responses from all models without judging.
        Useful for interactive conversations in the Gradio UI.

        Returns:
            Dictionary mapping model names to their responses.
        """
        tasks = await self.get_text_completions(message, temperature=0.7)

        responses = {}
        for future in tqdm.asyncio.tqdm.as_completed(tasks, total=len(tasks)):
            result = await future
            responses[result["model"]] = result["completion_text"]

        return responses

    def leaderboard(self, outfile: str | None = None) -> pd.DataFrame:
        """Generate and display the leaderboard."""
        if self.eval_config.type == "pairwise_comparison":
            judging_df = self.get_judging_df()
            reference_llm = get_reference_llm(
                judging_df,
                self.eval_config,
            )

            rankings_results = analyze_rankings_separability_polarization(
                judging_df,
                reference_llm_respondent=reference_llm,
                bootstrap_rounds=10,
                include_individual_judges=True,
                include_council_majority=True,
                include_council_mean_pooling=True,
                include_council_no_aggregation=True,
                example_id_column="user_prompt",
            )

            show = outfile is None
            plot_arena_hard_elo_stats(
                rankings_results["council/no-aggregation"]["elo_scores"],
                "",
                outfile=outfile,
                show=show,
            )
            return rankings_results
        elif self.eval_config.type == "direct_assessment":
            return plot_direct_assessment_charts(
                self.get_judging_df(), self.eval_config, outfile=outfile
            )
        else:
            raise ValueError(
                f"Unimplemented leaderboard for evaluation config type: {self.eval_config.type}"
            )

    def win_rate_heatmap(self) -> pd.DataFrame:
        """Generate win rate heatmap (pairwise comparison only)."""
        if self.eval_config.type != "pairwise_comparison":
            raise ValueError(
                "Win rate heatmap can only be generated for pairwise comparison evaluations."
            )
        return bradley_terry_analysis(self.get_judging_df())

    def explicit_win_rate_heatmap(self):
        """Generate explicit win rate heatmap (pairwise comparison only)."""
        if self.eval_config.type != "pairwise_comparison":
            raise ValueError(
                "Explicit win rate heatmap can only be generated for pairwise comparison evaluations."
            )

        judging_df = self.get_judging_df()
        win_rate_map = get_explicit_win_rates(judging_df)
        num_models = len(self.models)
        figsize = (max(5, num_models), max(4, num_models))

        plot_heatmap(
            win_rate_map,
            ylabel="Respondent",
            xlabel="vs. Respondent",
            vmin=0,
            vmax=1,
            cmap="coolwarm",
            outfile=None,
            figsize=figsize,
            font_size=8,
        )

        return win_rate_map

    def judge_agreement(self, show_plots=True):
        """Analyze judge agreement."""
        if self.eval_config.type == "direct_assessment":
            judging_df = self.get_judging_df()

            agreement_matrices, mean_agreement_df = get_judge_agreement(
                judging_df, self.eval_config
            )

            if show_plots:
                for crit_col, matrix in agreement_matrices.items():
                    plot_heatmap(
                        matrix,
                        ylabel="Judge Model",
                        xlabel="Judge Model",
                        title=f"Judge Agreement Matrix: {crit_col}",
                        vmin=0,
                        vmax=1,
                        cmap="coolwarm_r",
                        outfile=None,
                        figsize=(8, 6),
                        font_size=8,
                    )

            return agreement_matrices, mean_agreement_df

        elif self.eval_config.type == "pairwise_comparison":
            judge_agreement_map, mean_agreement_df = get_judge_agreement_map(
                self.get_judging_df(), example_id_column="user_prompt"
            )
            if show_plots:
                for judge_model, agreement_matrix in judge_agreement_map.items():
                    plot_heatmap(
                        agreement_matrix,
                        ylabel="Judge Model",
                        xlabel="Judge Model",
                        title=f"Pairwise Judge Agreement: {judge_model}",
                        vmin=0,
                        vmax=1,
                        cmap="coolwarm",
                        outfile=None,
                        figsize=(8, 6),
                        font_size=8,
                    )
            return judge_agreement_map, mean_agreement_df

    def affinity(self, show_plots=True):
        """Analyze judge affinity."""
        if self.eval_config.type == "direct_assessment":
            affinity_matrices = get_affinity_matrices(
                self.get_judging_df(), self.eval_config
            )
            judge_models = self.judge_models
            models_being_judged = self.models

            if show_plots:
                for crit, matrix in affinity_matrices.items():
                    plot_heatmap(
                        matrix,
                        ylabel="Model Being Judged",
                        xlabel="Judge Model",
                        title=f"Affinity Heatmap: {crit}",
                        vmin=0,
                        vmax=1,
                        cmap="coolwarm",
                        outfile=None,
                        figsize=(
                            max(8, len(judge_models) + 2),
                            max(6, len(models_being_judged)),
                        ),
                        font_size=8,
                    )

            return affinity_matrices
        elif self.eval_config.type == "pairwise_comparison":
            judging_df = self.get_judging_df()
            reference_llm = get_reference_llm(
                judging_df,
                self.eval_config,
            )
            affinity_results = get_affinity_df(
                judging_df,
                reference_llm_respondent=reference_llm,
                example_id_column="user_prompt",
            )
            if show_plots:
                if "judge_preferences" in affinity_results:
                    plot_heatmap(
                        affinity_results["judge_preferences"],
                        ylabel="Judge Model",
                        xlabel="Model Being Judged",
                        title="Judge Preferences",
                        vmin=0,
                        vmax=1,
                        cmap="coolwarm",
                        outfile=None,
                        figsize=(
                            max(8, len(self.judge_models) + 2),
                            max(6, len(self.models)),
                        ),
                        font_size=8,
                    )
                if "judge_preferences_council_normalized" in affinity_results:
                    plot_heatmap(
                        affinity_results["judge_preferences_council_normalized"],
                        ylabel="Judge Model",
                        xlabel="Model Being Judged",
                        title="Judge Preferences (Council Normalized)",
                        vmin=-1,
                        vmax=1,
                        cmap="coolwarm",
                        outfile=None,
                        figsize=(
                            max(8, len(self.judge_models) + 2),
                            max(6, len(self.models)),
                        ),
                        font_size=8,
                    )
            return affinity_results

    def save(self, outdir):
        """Save council state to a directory."""
        os.makedirs(outdir, exist_ok=True)

        # Save model configs
        models_config_serializable = {
            name: config.to_dict() for name, config in self.model_configs.items()
        }
        with open(os.path.join(outdir, "models_config.json"), "w") as f:
            json.dump(models_config_serializable, f, indent=2)

        with open(os.path.join(outdir, "models.json"), "w") as f:
            json.dump(self.models, f)
        with open(os.path.join(outdir, "user_prompts.json"), "w") as f:
            json.dump(self.user_prompts, f)

        pd.DataFrame(self.completions).to_json(
            os.path.join(outdir, "completions.jsonl"), orient="records", lines=True
        )
        pd.DataFrame(self.judgments).to_json(
            os.path.join(outdir, "judge_ratings.jsonl"), orient="records", lines=True
        )
        self.eval_config.save_config(os.path.join(outdir, "eval_config.json"))

    @staticmethod
    def load(indir: str) -> "LocalLanguageModelCouncil":
        """Load a LocalLanguageModelCouncil from a directory."""
        if not os.path.isabs(indir):
            indir = os.path.abspath(os.path.join(os.getcwd(), indir))

        # Load model configs
        with open(os.path.join(indir, "models_config.json"), "r") as f:
            models_config = json.load(f)

        with open(os.path.join(indir, "user_prompts.json"), "r") as f:
            user_prompts = json.load(f)

        completions = pd.read_json(
            os.path.join(indir, "completions.jsonl"), orient="records", lines=True
        ).to_dict(orient="records")

        judgments = pd.read_json(
            os.path.join(indir, "judge_ratings.jsonl"), orient="records", lines=True
        ).to_dict(orient="records")

        eval_config = EvaluationConfig.load_config(
            os.path.join(indir, "eval_config.json")
        )

        council = LocalLanguageModelCouncil(
            models_config=models_config, eval_config=eval_config
        )
        council.user_prompts = user_prompts
        council.completions = completions
        council.judgments = judgments

        return council

    def get_model_endpoints(self) -> dict[str, str]:
        """Get a mapping of model names to their endpoints (for UI display)."""
        return {name: config.base_url for name, config in self.model_configs.items()}

