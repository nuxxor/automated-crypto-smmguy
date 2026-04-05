"""
Reply Generator - Generate reply suggestions using fine-tuned Qwen 32B.

Uses the same model as tweet generation but with reply-specific prompts.
"""

import logging
from pathlib import Path
from typing import Optional

from src.config import PROJECT_ROOT

from .models import ReplyCandidate, QAResult
from .prompts import (
    REPLY_SYSTEM_PROMPT,
    build_reply_prompt,
    build_regenerate_prompt,
    build_alternative_prompt,
    get_category_guidance,
    get_persona_prompt,
)
from .qa import ReplyQA

logger = logging.getLogger(__name__)


class ReplyGenerator:
    """Generate reply suggestions using fine-tuned model."""

    # Default model path
    DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "models" / "smm-qwen32b-lora" / "final")

    # ChatML template
    PROMPT_TEMPLATE = """<|im_start|>system
{system_prompt}<|im_end|>
<|im_start|>user
{user_prompt}<|im_end|>
<|im_start|>assistant
"""

    def __init__(
        self,
        model_path: str | Path | None = None,
        use_local_model: bool = True,
        max_regeneration_attempts: int = 3,
        qa_checker: Optional[ReplyQA] = None,
        max_seq_length: int = 512,
    ):
        """
        Initialize the reply generator.

        Args:
            model_path: Path to fine-tuned model (LoRA adapter)
            use_local_model: Whether to use local model or API
            max_regeneration_attempts: Max retries if QA fails
            qa_checker: Optional QA checker instance
        """
        self.model_path = str(Path(model_path)) if model_path else self.DEFAULT_MODEL_PATH
        self.use_local_model = use_local_model
        self.max_regeneration_attempts = max_regeneration_attempts
        self.qa_checker = qa_checker or ReplyQA()
        # Replies are short; 512 matches training-time assumptions and reduces 32B load pressure.
        self.max_seq_length = max_seq_length

        # Model will be lazy-loaded
        self._model = None
        self._tokenizer = None
        self._model_loaded = False

    async def generate(
        self,
        candidate: ReplyCandidate,
        persona: Optional[str] = None,
        additional_context: Optional[str] = None,
        run_qa: bool = True,
        auto_regenerate: bool = True,
    ) -> tuple[str, QAResult, list[str]]:
        """
        Generate a reply suggestion for a tweet.

        Args:
            candidate: The tweet to reply to
            persona: Optional persona to adopt
            additional_context: Optional extra context
            run_qa: Whether to run QA checks
            auto_regenerate: Auto-regenerate if QA fails

        Returns:
            Tuple of (reply_text, qa_result, alternatives)
        """
        # Ensure model is loaded
        if not self._model_loaded:
            await self._load_model()

        # Build system prompt with category guidance
        system_prompt = REPLY_SYSTEM_PROMPT
        category_guidance = get_category_guidance(candidate.category)
        if category_guidance:
            system_prompt += f"\n\n{category_guidance}"

        # Build user prompt
        user_prompt = build_reply_prompt(
            candidate=candidate,
            persona=get_persona_prompt(persona) if persona else None,
            additional_context=additional_context,
        )

        # Generate initial reply
        reply_text = await self._run_inference(system_prompt, user_prompt)
        reply_text = self._clean_output(reply_text)

        # Run QA if requested
        qa_result = QAResult(passed=True)
        if run_qa:
            qa_result = self.qa_checker.check(reply_text, candidate)

        # Auto-regenerate if QA fails and enabled
        attempts = 1
        while (
            auto_regenerate
            and not qa_result.passed
            and attempts < self.max_regeneration_attempts
        ):
            logger.info(
                f"Reply failed QA (attempt {attempts}), regenerating. "
                f"Issues: {qa_result.detected_issues}"
            )

            # Build regeneration prompt
            user_prompt = build_regenerate_prompt(
                candidate=candidate,
                previous_reply=reply_text,
                issues=qa_result.detected_issues,
            )

            reply_text = await self._run_inference(system_prompt, user_prompt)
            reply_text = self._clean_output(reply_text)

            qa_result = self.qa_checker.check(reply_text, candidate)
            attempts += 1

        if not qa_result.passed:
            logger.warning(
                f"Reply still fails QA after {attempts} attempts: {qa_result.detected_issues}"
            )

        # Generate alternatives
        alternatives = []
        if qa_result.passed:
            alternatives = await self._generate_alternatives(
                candidate=candidate,
                existing_reply=reply_text,
                system_prompt=system_prompt,
            )

        return reply_text, qa_result, alternatives

    async def _generate_alternatives(
        self,
        candidate: ReplyCandidate,
        existing_reply: str,
        system_prompt: str,
        styles: list[str] = None,
    ) -> list[str]:
        """Generate alternative reply options."""
        styles = styles or ["different_angle", "shorter"]
        alternatives = []

        for style in styles:
            try:
                user_prompt = build_alternative_prompt(
                    candidate=candidate,
                    existing_reply=existing_reply,
                    style=style,
                )
                alt_reply = await self._run_inference(system_prompt, user_prompt)
                alt_reply = self._clean_output(alt_reply)

                # Quick QA check
                qa = self.qa_checker.check(alt_reply, candidate)
                if qa.passed and alt_reply != existing_reply:
                    alternatives.append(alt_reply)
            except Exception as e:
                logger.warning(f"Failed to generate {style} alternative: {e}")

        return alternatives

    async def _load_model(self):
        """Load the fine-tuned model."""
        if self.use_local_model:
            try:
                from unsloth import FastLanguageModel

                logger.info(f"Loading model from {self.model_path}")
                local_model_path = Path(self.model_path)
                self._model, self._tokenizer = FastLanguageModel.from_pretrained(
                    model_name=self.model_path,
                    max_seq_length=self.max_seq_length,
                    dtype=None,
                    load_in_4bit=True,
                    local_files_only=local_model_path.exists(),
                )
                FastLanguageModel.for_inference(self._model)
                self._model_loaded = True
                logger.info("Reply generator model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                raise
        else:
            # Placeholder for API-based generation
            logger.info("Using API-based generation (not implemented)")
            self._model_loaded = True

    async def _run_inference(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
    ) -> str:
        """Run inference on the model."""
        if not self.use_local_model or self._model is None:
            # Fallback for testing without model
            logger.warning("Model not available, returning placeholder")
            return "[Model not loaded - placeholder reply]"

        # Build full prompt
        full_prompt = self.PROMPT_TEMPLATE.format(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        inputs = self._tokenizer(full_prompt, return_tensors="pt").to(self._model.device)

        outputs = self._model.generate(
            **inputs,
            max_new_tokens=80,  # Replies are short
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            pad_token_id=self._tokenizer.eos_token_id,
        )

        generated = self._tokenizer.decode(outputs[0], skip_special_tokens=False)

        # Extract assistant response
        if "<|im_start|>assistant" in generated:
            response = generated.split("<|im_start|>assistant")[-1]
            response = response.split("<|im_end|>")[0].strip()
        else:
            response = generated[len(full_prompt):].strip()

        return response

    def _clean_output(self, text: str) -> str:
        """Clean up model output."""
        # Remove any remaining special tokens
        text = text.replace("<|im_start|>", "").replace("<|im_end|>", "")

        # Remove quotes if the model wrapped the reply
        text = text.strip()
        if text.startswith('"') and text.endswith('"'):
            text = text[1:-1]
        if text.startswith("'") and text.endswith("'"):
            text = text[1:-1]

        # Trim to 280 chars
        if len(text) > 280:
            # Try to cut at word boundary
            text = text[:280]
            last_space = text.rfind(" ")
            if last_space > 200:
                text = text[:last_space]

        return text.strip()

    async def batch_generate(
        self,
        candidates: list[ReplyCandidate],
        persona: Optional[str] = None,
    ) -> list[tuple[ReplyCandidate, str, QAResult]]:
        """
        Generate replies for multiple candidates.

        Args:
            candidates: List of tweet candidates
            persona: Optional persona to use for all

        Returns:
            List of (candidate, reply_text, qa_result) tuples
        """
        results = []

        for candidate in candidates:
            try:
                reply_text, qa_result, _ = await self.generate(
                    candidate=candidate,
                    persona=persona,
                    run_qa=True,
                    auto_regenerate=True,
                )
                results.append((candidate, reply_text, qa_result))
            except Exception as e:
                logger.error(f"Failed to generate reply for {candidate.tweet_id}: {e}")
                # Return failed QA result
                results.append((
                    candidate,
                    "",
                    QAResult(passed=False, detected_issues=[str(e)]),
                ))

        return results

    async def generate_simple(
        self,
        tweet_text: str,
        author_username: str,
        author_bio: str = "",
        context: dict = None,
    ) -> Optional[str]:
        """
        Simple generation from raw text (for batch poller use).

        This is a simplified version that doesn't require a ReplyCandidate object.
        Returns only the reply text, or None if generation fails.

        Args:
            tweet_text: The tweet content to reply to
            author_username: Tweet author's username
            author_bio: Author's bio (optional)
            context: Additional context dict (tier, followers, engagement)

        Returns:
            Reply text or None if failed
        """
        # Ensure model is loaded
        if not self._model_loaded:
            await self._load_model()

        context = context or {}

        # Build a simple prompt without category classification
        system_prompt = REPLY_SYSTEM_PROMPT

        # Build user prompt directly
        user_prompt = f"""Tweet to reply to:
@{author_username}: "{tweet_text}"
"""
        if author_bio:
            user_prompt += f"\nAuthor bio: {author_bio}"

        # Add context info if available
        if context.get("tier"):
            tier_name = {1: "mega influencer", 2: "major influencer", 3: "influencer"}.get(context["tier"], "user")
            user_prompt += f"\nNote: This is a {tier_name} ({context.get('followers', 0):,} followers)"

        if context.get("engagement"):
            eng = context["engagement"]
            user_prompt += f"\nEngagement: {eng.get('likes', 0)} likes, {eng.get('retweets', 0)} RTs"

        user_prompt += "\n\nWrite a concise, authentic reply (max 280 chars):"

        try:
            reply_text = await self._run_inference(system_prompt, user_prompt)
            reply_text = self._clean_output(reply_text)

            # Basic QA check
            qa_result = self.qa_checker.check(reply_text)

            if qa_result.passed:
                return reply_text
            elif qa_result.fixed_text:
                return qa_result.fixed_text
            else:
                logger.warning(f"Reply failed QA: {qa_result.detected_issues}")
                return reply_text  # Return anyway, let caller decide

        except Exception as e:
            logger.error(f"Failed to generate simple reply: {e}")
            return None
