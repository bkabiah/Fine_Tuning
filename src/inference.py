"""
Inference script for German Sentiment Analysis.
Supports CLI inference, batch processing, and Gradio web UI.

Usage:
    # Single text inference
    python src/inference.py --model_path outputs/german-sentiment-mistral-7b/final \
                            --text "Das Essen war fantastisch!"

    # Interactive Gradio UI
    python src/inference.py --model_path outputs/german-sentiment-mistral-7b/final --ui

    # Batch inference on test set
    python src/inference.py --model_path outputs/german-sentiment-mistral-7b/final \
                            --batch --dataset cardiffnlp/tweet_sentiment_multilingual \
                            --output results.json
"""

import os
import sys
import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from datasets import load_dataset

# Try unsloth for inference speedup
try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
except ImportError:
    UNSLOTH_AVAILABLE = False

from src.utils import load_config, setup_logging, get_device, get_instruction_template

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run inference with fine-tuned German sentiment model"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to fine-tuned model directory"
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Base model name (if different from adapter config)"
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Single text to analyze"
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch Gradio web interface"
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create public Gradio link"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run batch inference on dataset"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="cardiffnlp/tweet_sentiment_multilingual",
        help="Dataset for batch inference"
    )
    parser.add_argument(
        "--dataset_subset",
        type=str,
        default="german",
        help="Dataset subset/language"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="inference_results.json",
        help="Output file for batch results"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=64,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to config file"
    )
    return parser.parse_args()


class SentimentPredictor:
    """
    Wrapper class for sentiment inference with fine-tuned models.
    """

    VALID_LABELS = ["positiv", "negativ", "neutral"]

    def __init__(
        self,
        model_path: str,
        base_model: Optional[str] = None,
        config_path: str = "configs/training_config.yaml",
        device: Optional[str] = None,
    ):
        """
        Initialize the predictor.

        Args:
            model_path: Path to fine-tuned model or adapter
            base_model: Base model name (auto-detected if None)
            config_path: Path to training config
            device: Device to use (auto-detected if None)
        """
        self.device = device or str(get_device())
        self.config = load_config(config_path)
        self.template = get_instruction_template(
            self.config["dataset"].get("instruction_template", "alpaca")
        )

        logger.info(f"Loading model from: {model_path}")
        logger.info(f"Device: {self.device}")

        # Load model and tokenizer
        self.model, self.tokenizer = self._load_model(model_path, base_model)
        self.model.eval()

        # Generation config
        self.gen_config = self.config.get("inference", {})

        logger.info("Model loaded successfully!")

    def _load_model(self, model_path: str, base_model: Optional[str]):
        """Load model and tokenizer."""

        # Check if it's a PEFT adapter
        adapter_config_path = Path(model_path) / "adapter_config.json"
        is_peft = adapter_config_path.exists()

        if is_peft and not base_model:
            # Read base model from adapter config
            import json
            with open(adapter_config_path, "r") as f:
                adapter_config = json.load(f)
            base_model = adapter_config.get("base_model_name_or_path")
            logger.info(f"Detected PEFT adapter. Base model: {base_model}")

        if not base_model:
            base_model = self.config["model"]["base_model"]
            logger.info(f"Using base model from config: {base_model}")

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_path if not is_peft else base_model,
            trust_remote_code=True,
            padding_side="left",
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Load model
        if UNSLOTH_AVAILABLE and "unsloth" in base_model:
            # Use Unsloth for fast inference
            model, _ = FastLanguageModel.from_pretrained(
                model_name=base_model if not is_peft else model_path,
                max_seq_length=self.config["model"]["max_seq_length"],
                dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                load_in_4bit=True,
            )
            if is_peft:
                model = PeftModel.from_pretrained(model, model_path)
            FastLanguageModel.for_inference(model)
        else:
            # Standard loading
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
                torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )

            if is_peft:
                logger.info("Loading PEFT adapter...")
                model = PeftModel.from_pretrained(model, model_path)
                model = model.merge_and_unload()  # Merge for faster inference

        return model, tokenizer

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a single text.

        Args:
            text: German text to analyze

        Returns:
            Dictionary with prediction results
        """
        # Format prompt
        prompt = self.template["prompt"].format(input=text)

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config["model"]["max_seq_length"],
        ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.gen_config.get("max_new_tokens", 64),
                temperature=self.gen_config.get("temperature", 0.1),
                top_p=self.gen_config.get("top_p", 0.9),
                top_k=self.gen_config.get("top_k", 50),
                do_sample=self.gen_config.get("do_sample", False),
                repetition_penalty=self.gen_config.get("repetition_penalty", 1.1),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract prediction (text after the prompt)
        prediction = generated_text[len(prompt):].strip().lower()

        # Clean up prediction
        prediction = self._clean_prediction(prediction)

        return {
            "text": text,
            "prompt": prompt,
            "prediction": prediction,
            "raw_output": generated_text,
            "confidence": None,  # Could add logprob extraction here
        }

    def _clean_prediction(self, prediction: str) -> str:
        """Clean and validate prediction."""
        # Take only first word
        prediction = prediction.split()[0] if prediction.split() else "unknown"

        # Remove punctuation
        prediction = prediction.strip(".,;:!?\n\t")

        # Map common variations
        mapping = {
            "positive": "positiv",
            "negative": "negativ",
            "neutral": "neutral",
            "positiv": "positiv",
            "negativ": "negativ",
            "neutral": "neutral",
        }

        prediction = mapping.get(prediction, prediction)

        # Validate
        if prediction not in self.VALID_LABELS:
            logger.warning(f"Invalid prediction '{prediction}', defaulting to neutral")
            prediction = "neutral"

        return prediction

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Predict sentiment for multiple texts.

        Args:
            texts: List of German texts

        Returns:
            List of prediction dictionaries
        """
        results = []
        for text in texts:
            result = self.predict(text)
            results.append(result)
        return results


def run_cli_inference(predictor: SentimentPredictor, text: str) -> None:
    """Run single text inference and print results."""
    result = predictor.predict(text)

    print("\n" + "=" * 60)
    print("📝 Eingabetext:")
    print(f"   {result['text']}")
    print("\n🔮 Vorhersage:")
    print(f"   Stimmung: {result['prediction'].upper()}")
    print("\n📤 Rohe Ausgabe:")
    print(f"   {result['raw_output'][:200]}...")
    print("=" * 60)


def run_gradio_ui(predictor: SentimentPredictor, share: bool = False) -> None:
    """Launch Gradio web interface."""
    try:
        import gradio as gr
    except ImportError:
        logger.error("Gradio not installed. Install with: pip install gradio")
        sys.exit(1)

    def analyze_sentiment(text: str) -> str:
        if not text or not text.strip():
            return "Bitte gib einen Text ein."
        result = predictor.predict(text)

        # Emoji mapping
        emojis = {
            "positiv": "😊 Positiv",
            "negativ": "😠 Negativ",
            "neutral": "😐 Neutral",
        }

        return f"**Ergebnis:** {emojis.get(result['prediction'], result['prediction'])}\n\n**Rohausgabe:** `{result['raw_output'][:100]}`"

    # Example texts
    examples = [
        ["Ich liebe dieses neue Produkt! Es funktioniert wunderbar."],
        ["Das war die schlechteste Erfahrung meines Lebens. Nie wieder!"],
        ["Der Zug fährt heute pünktlich um 14:30 Uhr ab."],
        ["Der Kundenservice war freundlich, aber die Lieferung dauerte ewig."],
        ["Absolut enttäuscht von der Qualität. Das Geld war verschwendet."],
    ]

    demo = gr.Interface(
        fn=analyze_sentiment,
        inputs=gr.Textbox(
            label="Deutscher Text",
            placeholder="Gib hier deinen deutschen Text ein...",
            lines=3,
        ),
        outputs=gr.Markdown(label="Sentiment-Analyse"),
        title="🇩🇪 German Sentiment Analysis",
        description="**Fine-tuned Mistral-7B für deutsche Stimmungsanalyse**\n\n"
                   "Dieses Modell wurde mit QLoRA auf deutsche Sentiment-Daten fine-tuned.",
        examples=examples,
        theme="soft",
    )

    logger.info("Starting Gradio server...")
    demo.launch(share=share)


def run_batch_inference(
    predictor: SentimentPredictor,
    dataset_name: str,
    subset: str,
    output_path: str,
    max_samples: Optional[int] = None,
) -> None:
    """Run batch inference on a dataset."""
    logger.info(f"Loading dataset: {dataset_name} ({subset})")

    try:
        dataset = load_dataset(dataset_name, subset, split="test")
    except Exception:
        dataset = load_dataset(dataset_name, split="test")

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    logger.info(f"Running inference on {len(dataset)} samples...")

    results = []
    correct = 0

    for i, example in enumerate(dataset):
        text = example.get("text", example.get("tweet", ""))
        true_label = example.get("label", "")

        result = predictor.predict(text)

        # Map true label if needed
        if isinstance(true_label, int):
            label_map = {0: "negativ", 1: "neutral", 2: "positiv"}
            true_label = label_map.get(true_label, str(true_label))

        is_correct = result["prediction"] == true_label.lower()
        if is_correct:
            correct += 1

        results.append({
            "text": text,
            "true_label": true_label,
            "predicted": result["prediction"],
            "correct": is_correct,
        })

        if (i + 1) % 100 == 0:
            acc = correct / (i + 1)
            logger.info(f"Processed {i+1}/{len(dataset)} | Accuracy: {acc:.3f}")

    accuracy = correct / len(results) if results else 0
    logger.info(f"Final accuracy: {accuracy:.3f}")

    # Save results
    output = {
        "dataset": dataset_name,
        "subset": subset,
        "total_samples": len(results),
        "accuracy": accuracy,
        "results": results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    logger.info(f"Results saved to: {output_path}")


def main():
    """Main entry point."""
    args = parse_args()

    # Setup logging
    logger = setup_logging("logs", "inference")

    logger.info("=" * 60)
    logger.info("German Sentiment Inference")
    logger.info("=" * 60)

    # Initialize predictor
    predictor = SentimentPredictor(
        model_path=args.model_path,
        base_model=args.base_model,
        config_path=args.config,
    )

    # Run inference mode
    if args.ui:
        run_gradio_ui(predictor, share=args.share)
    elif args.batch:
        run_batch_inference(
            predictor,
            args.dataset,
            args.dataset_subset,
            args.output,
        )
    elif args.text:
        run_cli_inference(predictor, args.text)
    else:
        # Interactive mode
        print("\n🤖 German Sentiment Analysis - Interaktiver Modus")
        print("Tippe 'exit' zum Beenden\n")

        while True:
            try:
                text = input("Text > ")
                if text.lower() in ["exit", "quit", "q"]:
                    break
                run_cli_inference(predictor, text)
            except KeyboardInterrupt:
                print("\nAuf Wiedersehen!")
                break


if __name__ == "__main__":
    main()
