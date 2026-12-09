"""Run the planar example after installing this repository with pip install -e ."""
from pathlib import Path

from collective_dynamics.mixed_rotor import main


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1])
