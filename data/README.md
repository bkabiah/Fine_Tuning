# Datensatz-Verzeichnis

Dieses Verzeichnis enthält die Datensätze für das Fine-Tuning.

## Automatischer Download

Die Datensätze werden automatisch von HuggingFace heruntergeladen:

- **Primärer Datensatz:** `cardiffnlp/tweet_sentiment_multilingual` (German subset)
- **Alternative:** `oliverguhr/german-sentiment`

## Manuelle Datensätze

Falls du eigene Daten verwenden möchtest:

1. Lege CSV/JSON/JSONL-Dateien in `data/raw/` ab
2. Passe `src/dataset_loader.py` an
3. Aktualisiere `configs/training_config.yaml`

## Erwartetes Format

### Alpaca Instruction Format (empfohlen)

```json
{
  "instruction": "Analysiere die Stimmung...",
  "input": "Der Text hier...",
  "output": "positiv"
}
```

### Einfaches Format

```json
{
  "text": "Der deutsche Text...",
  "label": "positiv"
}
```

## Label-Mapping

| Numerisch | Text (Deutsch) | Text (Englisch) |
|-----------|----------------|-----------------|
| 0 | negativ | negative |
| 1 | neutral | neutral |
| 2 | positiv | positive |

## Datenschutz

- Enthält keine personenbezogenen Daten
- Öffentlich verfügbare Twitter-Daten
- Für Forschungszwecke freigegeben
