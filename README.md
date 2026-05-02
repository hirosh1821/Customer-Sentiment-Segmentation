# Customer Sentiment Segmentation

NLP pipeline for segmenting e-commerce reviews into customer action groups:
Advocates, Passives, and Detractors.

## What this project does

- Cleans review text.
- Converts ratings into CRM-friendly sentiment segments.
- Trains a TF-IDF + linear classifier baseline.
- Reports accuracy, macro F1, and per-class metrics.
- Saves trained model artifacts for later inference.

## Dataset

Expected CSV columns:

```text
review_text,rating
```

Place the dataset at:

```text
data/reviews.csv
```

## Quick start

```bash
pip install -r requirements.txt
python src/train_sentiment_segments.py --input data/reviews.csv --output reports/metrics.json
python src/predict_segment.py --text "Excellent quality and fast delivery"
```

## Segment logic

- `Advocate`: rating >= 4
- `Passive`: rating == 3
- `Detractor`: rating <= 2

## Resume-ready summary

Built an NLP classification pipeline for large-scale customer review segmentation, mapping review text into CRM-ready action groups for retention, issue resolution, and promotion targeting.
