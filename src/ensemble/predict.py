"""Predict the XGBoost + MLP + HLP ensemble."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ensemble.cli import main as run


def main():
    return run('predict')


if __name__ == "__main__":
    main()
