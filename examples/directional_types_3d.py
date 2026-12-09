"""Visualize saved 3D fits or reproduce the simulated population-count study."""
import argparse
from pathlib import Path

from collective_dynamics.three_dimensional import CASES, COUNTS, evaluate_case, prepare


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true",
                        help="Simulate, separate, and fit. Default: render reference results.")
    parser.add_argument("--populations", type=int, nargs="+", choices=COUNTS, default=None,
                        help="Type counts to simulate (default: 3).")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=None,
                        help="Force families to simulate (default: shared_shape).")
    parser.add_argument("--full", action="store_true", help="Simulate all 8 published cases.")
    parser.add_argument("--gif", action="store_true",
                        help="Also render the seven-type interaction and density animation.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results" / "3d",
                        help="Directory of saved metrics and held-out path to visualize.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "3d",
                        help="Destination for generated files and requested simulations.")
    args = parser.parse_args()
    if (args.full or args.populations or args.cases) and not args.simulate:
        parser.error("--full, --populations and --cases select simulations; add --simulate")
    if args.full and (args.populations or args.cases):
        parser.error("Choose --full or explicit counts/families")
    data_dir = args.input_dir
    destination = args.output_dir.resolve()
    if destination.is_relative_to((ROOT / "results").resolve()):
        parser.error("Choose an output directory outside the published results/")
    if args.simulate:
        counts = COUNTS if args.full else args.populations or (3,)
        cases = CASES if args.full else args.cases or ("shared_shape",)
        if args.gif and (7 not in counts or "vector_mix" not in cases):
            parser.error("A new GIF uses the seven-type vector_mix simulation")
        data_dir = destination
        for count in counts:
            for family in cases:
                folder = prepare(family, count, destination)
                evaluate_case(family, count, folder)
        show_comparison = set(counts) == set(COUNTS) and set(cases) == set(CASES)
    else:
        show_comparison = True
    if show_comparison:
        from collective_dynamics.plots_3d import summarize

        summarize(data_dir, destination)
    if args.gif:
        from collective_dynamics.movie_3d import build_movie

        build_movie(data_dir, destination / "seven_type_recovery_3d.gif")
    print(f"Outputs: {destination}")


if __name__ == "__main__":
    main()
