"""
Training script for German Sentiment Analysis with QLoRA.
Uses Unsloth for 2x faster training and PEFT for parameter-efficient fine-tuning.

Usage:
    python src/train.py --config configs/training_config.yaml

    # Or with overrides:
    python src/train.py --config configs/training_config.yaml --epochs 5 --lr 1e-4
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional

import torch
from transformers import (
    TrainingArguments,
    EarlyStoppingCallback,
    DataCollatorForSeq2Seq,
)
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Try importing unsloth for fast training
try:
    from unsloth import FastLanguageModel, is_bfloat16_supported
    UNSLOTH_AVAILABLE = True
except ImportError:
    UNSLOTH_AVAILABLE = False
    logging.warning("Unsloth not installed. Falling back to standard transformers. "
                   "Install with: pip install unsloth")

from src.utils import (
    load_config,
    setup_logging,
    set_seed,
    get_device,
    print_model_stats,
    ensure_dir,
    save_config,
)
from src.dataset_loader import load_and_prepare_dataset

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune a German LLM for sentiment analysis"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    return parser.parse_args()


def load_model_and_tokenizer(config: Dict[str, Any]):
    """
    Load base model and tokenizer with 4-bit quantization.

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (model, tokenizer)
    """
    model_config = config["model"]
    base_model = model_config["base_model"]
    max_seq_length = model_config["max_seq_length"]

    logger.info(f"Loading base model: {base_model}")
    logger.info(f"Max sequence length: {max_seq_length}")

    if UNSLOTH_AVAILABLE:
        # Use Unsloth for 2x faster training
        logger.info("Using Unsloth for accelerated training")

        dtype = model_config.get("dtype", None)
        if dtype is None:
            dtype = torch.bfloat16 if is_bfloat16_supported() else torch.float16
            logger.info(f"Auto-selected dtype: {dtype}")

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model,
            max_seq_length=max_seq_length,
            dtype=dtype,
            load_in_4bit=model_config.get("load_in_4bit", True),
            token=os.environ.get("HF_TOKEN", None),
        )
    else:
        # Fallback to standard transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        logger.info("Using standard transformers (Unsloth not available)")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )

        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            token=os.environ.get("HF_TOKEN", None),
        )
        tokenizer = AutoTokenizer.from_pretrained(
            base_model,
            trust_remote_code=True,
            token=os.environ.get("HF_TOKEN", None),
        )

    # Configure tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Set chat template if not present (for instruction models)
    if not hasattr(tokenizer, "chat_template") or tokenizer.chat_template is None:
        logger.info("Setting default chat template")
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}"
            "{{ '### User:\n' + message['content'] + '\n\n' }}"
            "{% elif message['role'] == 'assistant' %}"
            "{{ '### Assistant:\n' + message['content'] + '\n\n' }}"
            "{% endif %}"
            "{% endfor %}"
            "{{ '### Assistant:\n' }}"
        )

    logger.info(f"Tokenizer vocab size: {len(tokenizer)}")

    return model, tokenizer


def setup_lora(model, config: Dict[str, Any]):
    """
    Apply LoRA/PEFT to the model.

    Args:
        model: Base model
        config: Configuration dictionary

    Returns:
        PEFT model
    """
    lora_config = config["lora"]

    logger.info("Applying LoRA configuration:")
    logger.info(f"  Rank (r): {lora_config['r']}")
    logger.info(f"  Alpha: {lora_config['alpha']}")
    logger.info(f"  Dropout: {lora_config['dropout']}")
    logger.info(f"  Target modules: {lora_config['target_modules']}")

    if UNSLOTH_AVAILABLE:
        # Unsloth has its own LoRA method
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_config["r"],
            target_modules=lora_config["target_modules"],
            lora_alpha=lora_config["alpha"],
            lora_dropout=lora_config["dropout"],
            bias=lora_config.get("bias", "none"),
            use_gradient_checkpointing=lora_config.get("use_gradient_checkpointing", True),
            random_state=lora_config.get("random_state", 42),
            use_rslora=lora_config.get("use_rslora", False),
        )
    else:
        # Standard PEFT LoRA
        peft_config = LoraConfig(
            r=lora_config["r"],
            lora_alpha=lora_config["alpha"],
            lora_dropout=lora_config["dropout"],
            bias=lora_config.get("bias", "none"),
            task_type="CAUSAL_LM",
            target_modules=lora_config["target_modules"],
        )

        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, peft_config)

    print_model_stats(model, logger)

    return model


def setup_training_arguments(config: Dict[str, Any], output_dir: str) -> TrainingArguments:
    """
    Configure training arguments.

    Args:
        config: Configuration dictionary
        output_dir: Output directory for checkpoints

    Returns:
        TrainingArguments instance
    """
    training_config = config["training"]

    # Determine bf16/fp16 based on GPU capability
    bf16 = training_config.get("bf16", True)
    if bf16 and not torch.cuda.is_bf16_supported():
        logger.warning("bf16 not supported on this GPU, falling back to fp16")
        bf16 = False
        fp16 = True
    else:
        fp16 = training_config.get("fp16", False)

    args = TrainingArguments(
        output_dir=output_dir,

        # Epochs / Steps
        num_train_epochs=training_config["num_train_epochs"],
        max_steps=training_config.get("max_steps", -1),

        # Batch size
        per_device_train_batch_size=training_config["per_device_train_batch_size"],
        per_device_eval_batch_size=training_config["per_device_eval_batch_size"],
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],

        # Learning rate
        learning_rate=training_config["learning_rate"],
        warmup_steps=training_config.get("warmup_steps", 0),
        warmup_ratio=training_config.get("warmup_ratio", 0.0),
        lr_scheduler_type=training_config.get("lr_scheduler_type", "cosine"),

        # Optimization
        optim=training_config.get("optim", "adamw_torch"),
        weight_decay=training_config.get("weight_decay", 0.0),
        max_grad_norm=training_config.get("max_grad_norm", 1.0),

        # Logging
        logging_dir=config["experiment"].get("logging_dir", "logs"),
        logging_steps=training_config["logging_steps"],
        report_to=config["experiment"].get("report_to", "none"),
        run_name=config["experiment"]["name"],

        # Evaluation
        evaluation_strategy=training_config.get("evaluation_strategy", "steps"),
        eval_steps=training_config.get("eval_steps", 200),
        load_best_model_at_end=training_config.get("load_best_model_at_end", True),
        metric_for_best_model=training_config.get("metric_for_best_model", "eval_loss"),
        greater_is_better=training_config.get("greater_is_better", False),

        # Saving
        save_strategy=training_config.get("evaluation_strategy", "steps"),
        save_steps=training_config.get("save_steps", 500),
        save_total_limit=training_config.get("save_total_limit", 3),

        # Precision
        fp16=fp16,
        bf16=bf16,

        # Performance
        dataloader_num_workers=training_config.get("dataloader_num_workers", 0),
        dataloader_pin_memory=training_config.get("dataloader_pin_memory", False),
        group_by_length=training_config.get("group_by_length", False),

        # Other
        seed=config["dataset"].get("seed", 42),
        remove_unused_columns=False,
    )

    return args


def train(config: Dict[str, Any], args: argparse.Namespace) -> None:
    """
    Main training function.

    Args:
        config: Loaded configuration
        args: Command line arguments
    """
    # Apply CLI overrides
    if args.epochs is not None:
        config["training"]["num_train_epochs"] = args.epochs
        logger.info(f"Overriding epochs: {args.epochs}")

    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr
        logger.info(f"Overriding learning rate: {args.lr}")

    output_dir = args.output_dir or config["experiment"]["output_dir"]
    ensure_dir(output_dir)

    # Save config to output dir for reproducibility
    save_config(config, os.path.join(output_dir, "training_config.yaml"))

    # Set seed for reproducibility
    seed = config["dataset"].get("seed", 42)
    set_seed(seed)
    logger.info(f"Random seed set to: {seed}")

    # Load dataset
    logger.info("Loading and preparing dataset...")
    dataset = load_and_prepare_dataset(config)

    for split_name, split_data in dataset.items():
        logger.info(f"  {split_name}: {len(split_data)} examples")

    # Load model and tokenizer
    logger.info("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(config)

    # Apply LoRA
    logger.info("Setting up LoRA...")
    model = setup_lora(model, config)

    # Setup training arguments
    logger.info("Configuring training...")
    training_args = setup_training_arguments(config, output_dir)

    # Data collator
    # For Unsloth, we don't need a special collator
    # For standard training, we might need one
    data_collator = None
    if not UNSLOTH_AVAILABLE:
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True,
            return_tensors="pt",
        )

    # Initialize trainer
    logger.info("Initializing SFTTrainer...")

    trainer_kwargs = {
        "model": model,
        "tokenizer": tokenizer,
        "train_dataset": dataset["train"],
        "eval_dataset": dataset.get("validation", None),
        "dataset_text_field": "text",
        "max_seq_length": config["model"]["max_seq_length"],
        "args": training_args,
        "data_collator": data_collator,
    }

    # Add NEFTune if configured
    neftune_alpha = config["training"].get("neftune_noise_alpha", None)
    if neftune_alpha is not None:
        trainer_kwargs["neftune_noise_alpha"] = neftune_alpha
        logger.info(f"Using NEFTune with alpha={neftune_alpha}")

    trainer = SFTTrainer(**trainer_kwargs)

    # Early stopping
    callbacks = []
    if config["training"].get("early_stopping_patience", None):
        callbacks.append(EarlyStoppingCallback(
            early_stopping_patience=config["training"]["early_stopping_patience"]
        ))

    if callbacks:
        trainer.callbacks.extend(callbacks)

    # Resume from checkpoint if specified
    resume_from_checkpoint = args.resume

    # Start training
    logger.info("=" * 60)
    logger.info("Starting training...")
    logger.info("=" * 60)

    try:
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)

        # Save final model
        logger.info("Saving final model...")
        trainer.save_model(os.path.join(output_dir, "final"))
        tokenizer.save_pretrained(os.path.join(output_dir, "final"))

        # Save training state
        trainer.save_state()

        logger.info(f"Training complete! Model saved to: {output_dir}/final")

        # Final evaluation on test set if available
        if "test" in dataset:
            logger.info("Running final evaluation on test set...")
            test_results = trainer.evaluate(dataset["test"])
            logger.info(f"Test results: {test_results}")

    except KeyboardInterrupt:
        logger.info("Training interrupted by user. Saving checkpoint...")
        trainer.save_model(os.path.join(output_dir, "interrupted"))
        tokenizer.save_pretrained(os.path.join(output_dir, "interrupted"))
        raise
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise


def main():
    """Main entry point."""
    args = parse_args()

    # Load configuration
    config = load_config(args.config)

    # Setup logging
    log_dir = config["experiment"].get("logging_dir", "logs")
    exp_name = config["experiment"]["name"]
    logger = setup_logging(log_dir, exp_name)

    logger.info("=" * 60)
    logger.info(f"Starting experiment: {exp_name}")
    logger.info(f"Config: {args.config}")
    logger.info(f"Device: {get_device()}")
    logger.info(f"Unsloth available: {UNSLOTH_AVAILABLE}")
    logger.info("=" * 60)

    # Run training
    try:
        train(config, args)
    except Exception as e:
        logger.error(f"Experiment failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
