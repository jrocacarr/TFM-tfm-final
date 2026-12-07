"""Train weekly MLP, GRU, LSTM and Transformer models."""
import argparse
import json

from epipred.deep_training import run_deep_experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--loro",
        action="store_true",
        help="Executa també els folds geogràfics LORO.",
    )
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=[
            "epidemiological",
            "epidemiological_contextual",
        ],
        default=None,
        help="Conjunts de predictors que s'han d'entrenar.",
    )
    args = parser.parse_args()

    result = run_deep_experiments(
        run_loro=args.loro,
        feature_sets=args.feature_sets,
    )

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        default=str,
    ))


if __name__ == "__main__":
    main()