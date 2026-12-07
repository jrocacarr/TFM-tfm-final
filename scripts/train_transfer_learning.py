"""Run weekly COVID-to-influenza transfer-learning experiments."""
import argparse
import json

from epipred.transfer_training import run_transfer_experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    result = run_transfer_experiments()

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        default=str,
    ))


if __name__ == "__main__":
    main()