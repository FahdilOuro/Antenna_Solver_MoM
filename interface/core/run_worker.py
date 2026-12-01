"""The process in which the window runs the solver.

    python -m interface.core.run_worker <run folder>

The run folder was created by interface.core.simulation.prepare_run. This
process executes it (execute_run): the solver's messages go to stdout, which
the window shows in its console, and the outcome goes to the run's run.json.
Exit code 0 if the run completed, 1 if it failed, 2 if the arguments are wrong.
"""

import sys
from pathlib import Path


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    from interface.core.simulation import execute_run

    try:
        run = execute_run(Path(args[0]))
    except Exception as error:  # already recorded in run.json and solver.log
        print(f"Run failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"Run {run.id} completed in {run.duration_s:.1f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
