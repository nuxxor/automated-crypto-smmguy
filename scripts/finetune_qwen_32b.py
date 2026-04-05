#!/usr/bin/env python3
"""
Fine-tune Qwen2.5-32B-Instruct for crypto tweet generation using Unsloth.

Why Qwen2.5-32B:
- Fits in 32GB VRAM with 4-bit quantization (~20GB)
- Much stronger than 8B models
- Excellent instruction following
- Good multilingual support

Usage:
    python scripts/finetune_qwen_32b.py [--download-only]
"""

import os
import json
import torch
import argparse
from pathlib import Path
from datetime import datetime

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "finetune"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "smm-qwen32b-lora"
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model config
MODEL_NAME = "unsloth/Qwen2.5-32B-Instruct-bnb-4bit"

# Training config
MAX_SEQ_LENGTH = 512  # Short tweets
EPOCHS = 1
BATCH_SIZE = 1  # Reduced for stability
GRADIENT_ACCUMULATION = 16  # Effective batch = 16
LEARNING_RATE = 5e-5
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


def format_qwen_chatml(example: dict) -> str:
    """
    Format ShareGPT example to Qwen ChatML format.

    Qwen uses ChatML:
    <|im_start|>system
    {system}<|im_end|>
    <|im_start|>user
    {user}<|im_end|>
    <|im_start|>assistant
    {assistant}<|im_end|>
    """
    conversations = example.get("conversations", [])

    system_msg = ""
    user_msg = ""
    assistant_msg = ""

    for conv in conversations:
        role = conv.get("from", "")
        value = conv.get("value", "")

        if role == "system":
            system_msg = value
        elif role == "human":
            user_msg = value
        elif role == "gpt":
            assistant_msg = value

    # Build ChatML format
    parts = []

    if system_msg:
        parts.append(f"<|im_start|>system\n{system_msg}<|im_end|>")

    if user_msg:
        parts.append(f"<|im_start|>user\n{user_msg}<|im_end|>")

    parts.append(f"<|im_start|>assistant\n{assistant_msg}<|im_end|>")

    return "\n".join(parts)


def load_sharegpt_data(data_dir: Path):
    """Load ShareGPT format data and convert to ChatML."""
    train_path = data_dir / "train_sharegpt.json"
    val_path = data_dir / "val_sharegpt.json"

    with open(train_path) as f:
        train_raw = json.load(f)

    with open(val_path) as f:
        val_raw = json.load(f)

    # Convert to ChatML format
    train_texts = [format_qwen_chatml(ex) for ex in train_raw]
    val_texts = [format_qwen_chatml(ex) for ex in val_raw]

    print(f"Loaded {len(train_texts)} train, {len(val_texts)} val examples")

    # Show sample
    print("\n--- Sample formatted example ---")
    print(train_texts[0][:500])
    print("...")

    return train_texts, val_texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true", help="Only download model, don't train")
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="Base model or adapter path to continue fine-tuning from",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing train_sharegpt.json and val_sharegpt.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for LoRA checkpoints and the final adapter",
    )
    parser.add_argument("--epochs", type=float, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE, help="Training learning rate")
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=MAX_SEQ_LENGTH,
        help="Maximum sequence length during training",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Qwen2.5-32B Fine-tuning with Unsloth")
    print("=" * 60)
    print(f"Model:   {args.model_name}")
    print(f"Dataset: {data_dir}")
    print(f"Output:  {output_dir}")

    if not (data_dir / "train_sharegpt.json").exists():
        raise FileNotFoundError(f"Missing dataset file: {data_dir / 'train_sharegpt.json'}")
    if not (data_dir / "val_sharegpt.json").exists():
        raise FileNotFoundError(f"Missing dataset file: {data_dir / 'val_sharegpt.json'}")

    # Check GPU
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")

    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {gpu_mem:.1f} GB")

    # Import unsloth
    print("\n[1/5] Loading Unsloth...")
    from unsloth import FastLanguageModel
    from unsloth import is_bfloat16_supported

    # Load model
    print(f"\n[2/5] Loading {args.model_name}...")
    print("First run will download ~20GB model files...")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,  # Auto-detect
        load_in_4bit=True,
        device_map="auto",
    )

    vram_used = torch.cuda.memory_allocated() / 1024**3
    print(f"Model loaded! VRAM used: {vram_used:.1f} GB")

    # Tokenizer validation
    print(f"Tokenizer: pad={tokenizer.pad_token}, eos={tokenizer.eos_token}")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("  -> Set pad_token to eos_token")

    # Download only mode
    if args.download_only:
        print("\n" + "=" * 60)
        print("MODEL DOWNLOADED SUCCESSFULLY!")
        print("=" * 60)
        print(f"VRAM used: {vram_used:.1f} GB")

        # Quick inference test
        print("\nTesting inference...")
        FastLanguageModel.for_inference(model)

        test_prompt = """<|im_start|>system
You are a social media manager for a crypto project.<|im_end|>
<|im_start|>user
Write a tweet about DeFi yields.<|im_end|>
<|im_start|>assistant
"""
        inputs = tokenizer(test_prompt, return_tensors="pt").to("cuda")
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        response = tokenizer.decode(outputs[0], skip_special_tokens=False)
        # Extract assistant response
        if "<|im_start|>assistant" in response:
            response = response.split("<|im_start|>assistant")[-1]
            if "<|im_end|>" in response:
                response = response.split("<|im_end|>")[0]
        print(f"Test output: {response.strip()}")
        return

    # Add LoRA adapters
    print("\n[3/5] Adding LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=False,  # Keep r/alpha as specified, no auto-scaling
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Load data
    print("\n[4/5] Loading dataset...")
    train_texts, val_texts = load_sharegpt_data(data_dir)

    from datasets import Dataset
    train_dataset = Dataset.from_dict({"text": train_texts})
    val_dataset = Dataset.from_dict({"text": val_texts})

    # Training
    print("\n[5/5] Starting training...")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {BATCH_SIZE} x {GRADIENT_ACCUMULATION} = {BATCH_SIZE * GRADIENT_ACCUMULATION}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  LoRA rank: {LORA_R}")

    from trl import SFTTrainer
    from transformers import TrainingArguments, EarlyStoppingCallback

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        optim="adamw_8bit",
        seed=42,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=1.0,
    )

    # Early stopping callback
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=3,
        early_stopping_threshold=0.01,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        args=training_args,
        callbacks=[early_stopping],
    )

    # Train
    start_time = datetime.now()
    print(f"\nTraining started at {start_time.strftime('%H:%M:%S')}")
    print("-" * 60)

    trainer.train()

    end_time = datetime.now()
    duration = end_time - start_time
    print("-" * 60)
    print(f"Training completed in {duration}")

    # Save
    print("\nSaving LoRA adapters...")
    model.save_pretrained(output_dir / "final")
    tokenizer.save_pretrained(output_dir / "final")

    print(f"\n{'=' * 60}")
    print("TRAINING COMPLETE!")
    print(f"{'=' * 60}")
    print(f"LoRA adapters saved to: {output_dir / 'final'}")

    # Test generation
    print("\n[BONUS] Testing fine-tuned model...")
    FastLanguageModel.for_inference(model)

    test_prompt = """<|im_start|>system
You are a social media manager for a blockchain protocol. Write engaging, informative tweets.<|im_end|>
<|im_start|>user
Write an engaging tweet about DeFi liquidity mining rewards.<|im_end|>
<|im_start|>assistant
"""

    inputs = tokenizer(test_prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    # Extract assistant response
    if "<|im_start|>assistant" in response:
        response = response.split("<|im_start|>assistant")[-1]
        if "<|im_end|>" in response:
            response = response.split("<|im_end|>")[0]
    print(f"\nGenerated tweet:\n{response.strip()}")


if __name__ == "__main__":
    main()
