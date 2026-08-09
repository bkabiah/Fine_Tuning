"""
Utility functions for the German LLM Fine-Tuning project.
Handles configuration loading, logging setup, and helper functions.
"""

import os
import yaml
import logging
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any, Optional


def load_config(config_path: str = "configs/training_config.yaml") -> Dict[str, Any]:
    """
    Load YAML configuration file.

    Args:
        config_path: Path to the YAML config file

    Returns:
        Dictionary containing configuration
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def setup_logging(
    log_dir: str = "logs",
    experiment_name: str = "german-llm-finetune",
    level: int = logging.INFO
) -> logging.Logger:
    """
    Setup logging with file and console handlers.

    Args:
        log_dir: Directory for log files
        experiment_name: Name used in log filename
        level: Logging level

    Returns:
        Configured logger instance
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(experiment_name)
    logger.setLevel(level)

    # Clear existing handlers to avoid duplicates
    logger.handlers = []

    # Formatter
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    log_file = Path(log_dir) / f"{experiment_name}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def format_number(num: float, precision: int = 2) -> str:
    """Format large numbers with K/M/B suffixes."""
    if num >= 1e9:
        return f"{num/1e9:.{precision}f}B"
    elif num >= 1e6:
        return f"{num/1e6:.{precision}f}M"
    elif num >= 1e3:
        return f"{num/1e3:.{precision}f}K"
    else:
        return f"{num:.{precision}f}"


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_parameters(model: torch.nn.Module) -> int:
    """
    Count the total number of parameters in a model.

    Args:
        model: PyTorch model

    Returns:
        Total number of parameters
    """
    return sum(p.numel() for p in model.parameters())


def print_model_stats(model: torch.nn.Module, logger: Optional[logging.Logger] = None) -> None:
    """
    Print model parameter statistics.

    Args:
        model: PyTorch model
        logger: Optional logger instance
    """
    total = count_total_parameters(model)
    trainable = count_trainable_parameters(model)
    percentage = 100 * trainable / total if total > 0 else 0

    msg = (
        f"📊 Model Parameters:
"
        f"   Total:      {format_number(total)}
"
        f"   Trainable:  {format_number(trainable)} ({percentage:.2f}%)
"
        f"   Frozen:     {format_number(total - trainable)} ({100-percentage:.2f}%)"
    )

    if logger:
        logger.info(msg)
    else:
        print(msg)


def ensure_dir(path: str) -> Path:
    """Create directory if it doesn't exist."""
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def get_instruction_template(template_name: str = "alpaca") -> Dict[str, str]:
    """
    Get predefined instruction templates.

    Args:
        template_name: Name of the template

    Returns:
        Dictionary with system_prompt, instruction_prefix, etc.
    """
    templates = {
        "alpaca": {
            "system": (
                "Du bist ein hilfreicher KI-Assistent. "
                "Analysiere die Stimmung von deutschen Texten präzise."
            ),
            "prompt": (
                "Analysiere die Stimmung des folgenden deutschen Textes. "
                "Antworte ausschließlich mit einem der drei Wörter: 'positiv', 'negativ' oder 'neutral'.\n\n"
                "### Text:\n{input}\n\n### Stimmung:\n"
            ),
        },
        "alpaca_short": {
            "system": "Analysiere die Stimmung des Textes.",
            "prompt": (
                "Text: {input}\n"
                "Stimmung: "
            ),
        },
        "chatml": {
            "system": "Du bist ein Sentiment-Analyse-Experte für deutsche Texte.",
            "prompt": (
                "<|im_start|>system\n"
                "Du bist ein Sentiment-Analyse-Experte. "
                "Antworte nur mit 'positiv', 'negativ' oder 'neutral'.<|im_end|>\n"
                "<|im_start|>user\n{input}<|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
        }
    }

    return templates.get(template_name, templates["alpaca"])


def save_config(config: Dict[str, Any], output_path: str) -> None:
    """Save configuration to YAML file."""
    ensure_dir(os.path.dirname(output_path))
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


if __name__ == "__main__":
    # Quick test
    config = load_config()
    print(f"Loaded config: {config['experiment']['name']}")

    logger = setup_logging()
    logger.info("Logging setup successful!")

    template = get_instruction_template("alpaca")
    print(f"Template prompt: {template['prompt'][:100]}...")
