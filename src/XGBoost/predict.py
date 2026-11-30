"""Predict the standalone XGBoost predictor."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.classical import main as run


def main():
    return run('XGBoost', 'predict')


if __name__ == "__main__":
    main()
