from pathlib import Path
from main import run


if __name__ == "__main__":
    run(Path(__file__).with_name("generation_config.json"))
