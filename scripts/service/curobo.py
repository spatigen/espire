import sys
from pathlib import Path


def _configure_sys_path() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parents[1]
    repo_root_str = str(repo_root)

    filtered: list[str] = []
    for entry in sys.path:
        resolved = Path(entry or ".").resolve()
        if resolved == script_dir or resolved == repo_root:
            continue
        filtered.append(entry)

    sys.path[:] = [repo_root_str, *filtered]


def run(argv: list[str] | None = None) -> None:
    _configure_sys_path()

    from service.motion.planner import main

    args = sys.argv[1:] if argv is None else argv
    port = 23458
    if args:
        port = int(args[0])
    main(port=port)


if __name__ == "__main__":
    run()
