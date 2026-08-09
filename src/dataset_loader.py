"""
Dataset loading and preprocessing for German Sentiment Analysis.
Loads multilingual sentiment data and formats it for instruction fine-tuning.
"""

import logging
from typing import Dict, Any, Optional, Tuple
from datasets import load_dataset, Dataset, DatasetDict
from src.utils import get_instruction_template

logger = logging.getLogger(__name__)


class GermanSentimentDatasetLoader:
    """
    Loader for German sentiment datasets with instruction formatting.

    Supports datasets from HuggingFace in Alpaca instruction format.
    Default dataset: cardiffnlp/tweet_sentiment_multilingual (German subset)
    """

    # Mapping from numeric labels to text
    LABEL_MAP = {
        0: "negativ",
        1: "neutral", 
        2: "positiv",
        "negative": "negativ",
        "neutral": "neutral",
        "positive": "positiv",
        "negativ": "negativ",
        "positiv": "positiv",
    }

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize dataset loader.

        Args:
            config: Configuration dictionary with dataset settings
        """
        self.config = config["dataset"]
        self.template = get_instruction_template(
            self.config.get("instruction_template", "alpaca")
        )
        self.seed = self.config.get("seed", 42)

    def load_raw_dataset(self) -> DatasetDict:
        """
        Load raw dataset from HuggingFace.

        Returns:
            DatasetDict with train/validation/test splits
        """
        dataset_name = self.config["name"]
        subset = self.config.get("subset")

        logger.info(f"Loading dataset: {dataset_name} (subset: {subset})")

        try:
            # Try loading with subset first
            if subset:
                dataset = load_dataset(dataset_name, subset)
            else:
                dataset = load_dataset(dataset_name)

        except Exception as e:
            logger.warning(f"Failed to load with subset, trying without: {e}")
            dataset = load_dataset(dataset_name)

        logger.info(f"Dataset loaded. Splits: {list(dataset.keys())}")

        # If dataset only has 'train', we need to split it
        if "train" in dataset and "test" not in dataset and "validation" not in dataset:
            logger.info("Splitting single 'train' split into train/val/test...")
            dataset = self._split_dataset(dataset["train"])

        return dataset

    def _split_dataset(self, dataset: Dataset) -> DatasetDict:
        """
        Split a single dataset into train/validation/test.

        Args:
            dataset: Single Dataset to split

        Returns:
            DatasetDict with train/validation/test
        """
        ratios = self.config.get("split_ratios", {
            "train": 0.8,
            "validation": 0.1,
            "test": 0.1
        })

        # First split: train vs (val + test)
        temp_split = dataset.train_test_split(
            test_size=ratios["validation"] + ratios["test"],
            seed=self.seed
        )

        # Second split: val vs test from the remaining
        val_test_ratio = ratios["test"] / (ratios["validation"] + ratios["test"])
        test_split = temp_split["test"].train_test_split(
            test_size=val_test_ratio,
            seed=self.seed
        )

        return DatasetDict({
            "train": temp_split["train"],
            "validation": test_split["train"],
            "test": test_split["test"]
        })

    def _normalize_label(self, label: Any) -> str:
        """
        Normalize label to German text format.

        Args:
            label: Raw label from dataset

        Returns:
            Normalized German label string
        """
        if isinstance(label, int):
            return self.LABEL_MAP.get(label, str(label))
        return self.LABEL_MAP.get(str(label).lower().strip(), str(label))

    def _format_example(self, example: Dict[str, Any]) -> Dict[str, str]:
        """
        Format a single example into instruction-following format.

        Args:
            example: Raw example from dataset

        Returns:
            Formatted example with 'text' (prompt) and 'label' fields
        """
        text_column = self.config.get("text_column", "text")
        label_column = self.config.get("label_column", "label")

        input_text = str(example.get(text_column, "")).strip()
        raw_label = example.get(label_column, "")
        output_text = self._normalize_label(raw_label)

        # Build the full prompt using template
        prompt = self.template["prompt"].format(input=input_text)

        # For causal LM training, we concatenate prompt + output
        full_text = f"{prompt}{output_text}"

        return {
            "text": full_text,
            "prompt": prompt,
            "completion": output_text,
            "input": input_text,
            "label": output_text,
        }

    def prepare_dataset(self) -> DatasetDict:
        """
        Load and prepare dataset for training.

        Returns:
            DatasetDict with formatted train/validation/test splits
        """
        dataset = self.load_raw_dataset()

        # Format each split
        formatted = DatasetDict()
        for split_name, split_data in dataset.items():
            logger.info(f"Formatting {split_name} split ({len(split_data)} examples)...")

            formatted_split = split_data.map(
                self._format_example,
                remove_columns=split_data.column_names,
                desc=f"Formatting {split_name}"
            )

            formatted[split_name] = formatted_split

            # Log a sample
            if len(formatted_split) > 0:
                sample = formatted_split[0]
                logger.info(f"Sample from {split_name}:")
                logger.info(f"  Prompt: {sample['prompt'][:100]}...")
                logger.info(f"  Label: {sample['label']}")

        logger.info("Dataset preparation complete!")
        return formatted

    def get_label_distribution(self, dataset: DatasetDict) -> Dict[str, Dict[str, int]]:
        """
        Get label distribution for each split.

        Args:
            dataset: Formatted DatasetDict

        Returns:
            Dictionary with label counts per split
        """
        distributions = {}
        for split_name, split_data in dataset.items():
            labels = {}
            for example in split_data:
                label = example["label"]
                labels[label] = labels.get(label, 0) + 1
            distributions[split_name] = labels
        return distributions


def load_and_prepare_dataset(config: Dict[str, Any]) -> DatasetDict:
    """
    Convenience function to load and prepare dataset.

    Args:
        config: Full configuration dictionary

    Returns:
        Formatted DatasetDict ready for training
    """
    loader = GermanSentimentDatasetLoader(config)
    return loader.prepare_dataset()


if __name__ == "__main__":
    # Test the dataset loader
    from src.utils import load_config, setup_logging

    logging.basicConfig(level=logging.INFO)
    config = load_config("configs/training_config.yaml")

    loader = GermanSentimentDatasetLoader(config)
    dataset = loader.prepare_dataset()

    print("\nDataset splits:")
    for split_name, split_data in dataset.items():
        print(f"  {split_name}: {len(split_data)} examples")

    print("\nLabel distribution:")
    dist = loader.get_label_distribution(dataset)
    for split, labels in dist.items():
        print(f"  {split}: {labels}")

    print("\nSample example:")
    print(dataset["train"][0]["text"][:200] + "...")
