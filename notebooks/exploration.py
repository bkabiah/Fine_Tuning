"""
Explorative Datenanalyse (EDA) für German Sentiment Dataset.
Kann als Jupyter Notebook (%run exploration.py) oder direkt ausgeführt werden.

Um in Jupyter zu nutzen:
    %run notebooks/exploration.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
from collections import Counter
from datasets import load_dataset

print("=" * 60)
print("📊 Explorative Datenanalyse: German Sentiment")
print("=" * 60)

# Load dataset
print("\n📥 Lade Datensatz...")
dataset = load_dataset("cardiffnlp/tweet_sentiment_multilingual", "german")

print(f"\n📋 Verfügbare Splits: {list(dataset.keys())}")
for split_name, split_data in dataset.items():
    print(f"   {split_name}: {len(split_data)} Beispiele")

# Label distribution
print("\n📈 Label-Verteilung:")
for split_name, split_data in dataset.items():
    labels = [example["label"] for example in split_data]
    label_counts = Counter(labels)
    print(f"\n   {split_name}:")
    for label, count in sorted(label_counts.items()):
        pct = 100 * count / len(labels)
        print(f"      {label}: {count} ({pct:.1f}%)")

# Text length analysis
print("\n📝 Textlängen-Analyse:")
for split_name, split_data in dataset.items():
    lengths = [len(example["text"].split()) for example in split_data]
    print(f"\n   {split_name}:")
    print(f"      Durchschnitt: {sum(lengths)/len(lengths):.1f} Wörter")
    print(f"      Median: {sorted(lengths)[len(lengths)//2]} Wörter")
    print(f"      Max: {max(lengths)} Wörter")
    print(f"      Min: {min(lengths)} Wörter")

# Sample texts
print("\n🔍 Beispiel-Texte:")
label_names = {0: "negativ", 1: "neutral", 2: "positiv"}
for i in range(min(5, len(dataset["train"]))):
    ex = dataset["train"][i]
    label = label_names.get(ex["label"], ex["label"])
    print(f"\n   [{label}] {ex['text'][:100]}...")

# Visualization (if running in Jupyter)
try:
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Label distribution
    train_labels = [label_names.get(l, l) for l in dataset["train"]["label"]]
    label_counts = Counter(train_labels)
    axes[0].bar(label_counts.keys(), label_counts.values(), color=["#e74c3c", "#95a5a6", "#2ecc71"])
    axes[0].set_title("Label-Verteilung (Train)")
    axes[0].set_ylabel("Anzahl")

    # Text length distribution
    lengths = [len(t.split()) for t in dataset["train"]["text"]]
    axes[1].hist(lengths, bins=50, color="#3498db", alpha=0.7)
    axes[1].set_title("Textlängen-Verteilung (Wörter)")
    axes[1].set_xlabel("Wörter pro Text")
    axes[1].set_ylabel("Häufigkeit")

    plt.tight_layout()
    plt.savefig("data/eda_overview.png", dpi=150, bbox_inches="tight")
    print("\n📊 Plot gespeichert: data/eda_overview.png")
    plt.show()

except ImportError:
    print("\n⚠️  matplotlib/seaborn nicht installiert. Plot wird übersprungen.")
    print("    Installieren: pip install matplotlib seaborn")

print("\n✅ EDA abgeschlossen!")
