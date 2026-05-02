import argparse
from pathlib import Path

import joblib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/sentiment_segmenter.joblib"))
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    model = joblib.load(args.model)
    segment = model.predict([args.text])[0]
    print(segment)


if __name__ == "__main__":
    main()
