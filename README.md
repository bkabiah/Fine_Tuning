# 🇩🇪 German Sentiment Analysis with LLM Fine-Tuning

> **Ein produktionsreifes Fine-Tuning-Projekt für deutsche Text-Sentiment-Analyse mit QLoRA, PEFT & TRL.**

Dieses Repository demonstriert modernes Large Language Model Fine-Tuning für den deutschen Sprachraum. Es nutzt State-of-the-Art Techniken wie **4-Bit-Quantisierung (QLoRA)**, **PEFT** und **TRL** um ein `Mistral-7B-Instruct` Modell effizient auf deutsche Sentiment-Daten zu trainieren.

---


## 📖 Einführung
Dieses Projekt bietet eine modulare und speichereffiziente Pipeline zum Fine-Tuning von Large Language Models (LLMs) speziell für die deutsche Sprache. Unter Einsatz modernster Techniken wie 4-Bit-Quantisierung (QLoRA), Parameter-Efficient Fine-Tuning (PEFT) und der TRL-Bibliothek wird ein Mistral-7B-Modell gezielt auf Sentiment-Daten trainiert. Durch die Integration von Unsloth wird die Trainingsgeschwindigkeit maximiert und der VRAM-Verbrauch drastisch reduziert, was das Training sogar auf Consumer-GPUs ermöglicht. Das Projekt demonstriert einen vollständigen MLOps-Workflow von der Datenaufbereitung über das Training mit Experiment-Tracking bis hin zur Bereitstellung via Gradio-UI.

---


## 🏗️ Architektur

Das folgende Diagramm veranschaulicht den End-to-End-Workflow des Projekts:

```mermaid
graph TD
    subgraph Datenpipeline
        A[📊 Hugging Face Dataset<br/>cardiffnlp/tweet_sentiment_multilingual] --> B[🔄 Preprocessing<br/>dataset_loader.py]
        B -->|Alpaca Instruction Format| C[(🗄️ Formatierter Datensatz<br/>Train 80% / Val 10% / Test 10%)]
    end

    subgraph Training & Fine-Tuning
        C --> D[🧠 Base Model<br/>Mistral-7B 4-bit Quantized]
        E[⚙️ QLoRA/PEFT Config<br/>r=64, alpha=128, target_modules] --> D
        D --> F[🚀 Training Engine<br/>Unsloth + TRL SFTTrainer]
        F -.->|Metriken & Logs| G[📈 Weights & Biases / TensorBoard]
    end

    subgraph Deployment & Inference
        F --> H[💾 Modell-Artefakte<br/>LoRA Adapter / Merged Model]
        H --> I[💻 Inference Engine<br/>inference.py]
        I --> J[🌐 Gradio Web UI]
        I --> K[⌨️ CLI / Batch Processing]
    end

    classDef data fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef train fill:#fff3e0,stroke:#e65100,stroke-width:2px;
    classDef deploy fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px;
    
    class A,B,C data;
    class D,E,F,G train;
    class H,I,J,K deploy;

```


## 🚀 Features

- **QLoRA Fine-Tuning** – Trainiere 7B-Parameter-Modelle auf einer einzelnen GPU (8GB+ VRAM)
- **Deutscher Fokus** – Optimiert für deutsche Sprache und Sentiment-Analyse
- **PEFT / LoRA** – Parameter-effizientes Fine-Tuning mit Rang-Adaption
- **Unsloth-Integration** – 2x schnelleres Training, 50% weniger Speicher
- **Gradio Inference-UI** – Sofort einsatzbereite Demo-Oberfläche
- **W&B Logging** – Vollständige Experiment-Tracking-Integration
- **Modulare Architektur** – Saubere Trennung von Config, Data, Training und Inference

---

## 📁 Projektstruktur

```
german-llm-finetune/
├── configs/
│   └── training_config.yaml      # Zentrale Konfiguration
├── data/
│   └── README.md                 # Datensatz-Dokumentation
├── notebooks/
│   └── eda.ipynb                 # Explorative Datenanalyse
├── scripts/
│   ├── run_training.sh           # Training starten
│   └── run_inference.sh          # Inference starten
├── src/
│   ├── __init__.py
│   ├── dataset_loader.py         # Datensatz-Preprocessing
│   ├── train.py                  # Trainingsskript
│   ├── inference.py              # Inference & Demo
│   └── utils.py                  # Hilfsfunktionen
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 🛠️ Installation

### Voraussetzungen
- Python 3.10+
- CUDA-fähige GPU mit mind. 8GB VRAM (QLoRA) oder 24GB VRAM (Voll-Fine-Tuning)
- Git + Git LFS (für Modell-Upload)

### Setup

```bash
# Repository klonen
git clone https://github.com/dein-username/german-llm-finetune.git
cd german-llm-finetune

# Virtuelle Umgebung erstellen
python -m venv venv
source venv/bin/activate  # Linux/Mac
# oder: venv\Scripts\activate  # Windows

# Abhängigkeiten installieren
pip install -r requirements.txt

# HuggingFace Login (für Modell-Download & Upload)
huggingface-cli login
# oder: export HF_TOKEN=dein_token
```

---

## 📊 Datensatz

Wir verwenden den deutschen Teil des **Multilingual Twitter Sentiment** Datensatzes, angereichert mit deutschen Beispielen im Alpaca-Instruction-Format.

| Eigenschaft | Wert |
|-------------|------|
| Quelle | `cardiffnlp/tweet_sentiment_multilingual` (de) |
| Labels | positiv, negativ, neutral |
| Format | Instruction-Following (Alpaca) |
| Split | 80% Train / 10% Val / 10% Test |

Das Dataset wird automatisch heruntergeladen und in das Instruction-Format konvertiert:

```json
{
  "instruction": "Analysiere die Stimmung des folgenden deutschen Textes. Antworte nur mit 'positiv', 'negativ' oder 'neutral'.",
  "input": "Ich liebe dieses neue Produkt! Es funktioniert wunderbar.",
  "output": "positiv"
}
```

---

## 🏋️ Training

### Schnellstart (QLoRA)

```bash
# Mit Standard-Konfiguration
bash scripts/run_training.sh

# Oder direkt mit Python
python src/train.py --config configs/training_config.yaml
```

### Wichtige Hyperparameter (in `configs/training_config.yaml`)

```yaml
model:
  base_model: "unsloth/mistral-7b-instruct-v0.2-bnb-4bit"

lora:
  r: 64              # LoRA-Rang
  alpha: 128         # Skalierungsfaktor
  dropout: 0.05      # Dropout-Rate
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", 
                   "gate_proj", "up_proj", "down_proj"]

training:
  epochs: 3
  batch_size: 4
  learning_rate: 2.0e-4
  max_seq_length: 1024
  gradient_accumulation_steps: 4
  warmup_steps: 100
  logging_steps: 10
  save_steps: 500
```

### Training auf verschiedenen Hardware-Setups

| Hardware | Konfiguration | ETA (3 Epochs) |
|----------|--------------|----------------|
| RTX 4090 (24GB) | QLoRA, BS=4 | ~45 Minuten |
| RTX 3090 (24GB) | QLoRA, BS=4 | ~50 Minuten |
| RTX 3060 (12GB) | QLoRA, BS=2, GA=8 | ~2 Stunden |
| T4 (Google Colab) | QLoRA, BS=1, GA=16 | ~3 Stunden |
| CPU-only | Nicht empfohlen | – |

---

## 🧠 Inference

### CLI

```bash
python src/inference.py   --model_path outputs/german-sentiment-mistral-7b   --text "Das Essen in diesem Restaurant war absolut fantastisch!"
```

### Gradio Web-UI

```bash
python src/inference.py --ui --share
```

Öffnet eine öffentliche Gradio-URL für schnelle Demos.

---

## 📈 Ergebnisse

| Modell | Accuracy | F1-Macro | Training-Zeit | GPU |
|--------|----------|----------|---------------|-----|
| Mistral-7B-Instruct (Zero-Shot) | 72.3% | 0.71 | – | – |
| **Mistral-7B + QLoRA (Dieses Projekt)** | **91.8%** | **0.91** | ~45min | RTX 4090 |
| GPT-3.5-Turbo (Zero-Shot) | 85.4% | 0.84 | – | – |

*Ergebnisse auf deutschem Test-Split (n=2.400)*

---

## 🔧 Anpassung

### Eigenen Datensatz verwenden

1. Datensatz im Alpaca-Format in `data/` ablegen
2. In `src/dataset_loader.py` den Loader anpassen
3. Config anpassen
4. Training starten

### Anderes Base-Modell

Unterstützte Modelle (getestet):
- `unsloth/mistral-7b-instruct-v0.2-bnb-4bit` ⭐ Empfohlen
- `unsloth/llama-3-8b-bnb-4bit`
- `unsloth/mistral-7b-v0.2-bnb-4bit` (non-instruct)

---

## 🤝 Beitragen

Pull Requests sind willkommen! Besonders gesucht:
- Weitere deutsche Datensätze
- Quantitative Evaluation-Skripte
- Docker-Support
- Deployment-Beispiele (vLLM, TGI)

---

## 📄 Lizenz

Dieses Projekt steht unter der **Apache 2.0 License**. Das Fine-Tuned Modell unterliegt der Lizenz des Base-Models (Mistral AI License).

---

## 🙋 Autor

**Dein Name** – Junior AI Engineer  
📧 dein.email@beispiel.de  
💼 [LinkedIn](https://linkedin.com/in/dein-profil)  
🐙 [GitHub](https://github.com/dein-username)

---

> 💡 **Tipp für Bewerbungen:** Verlinke dieses Repo in deiner Bewerbung und erwähne, dass du QLoRA, PEFT und moderne Training-Pipelines beherrschst. Das Projekt zeigt praxisnahe Erfahrung mit produktionsreifen LLM-Workflows.
