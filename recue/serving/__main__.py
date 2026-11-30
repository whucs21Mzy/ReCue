"""Launch the SGLang server with ReCue registered."""

import os
import sys


def main():
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    from . import registration  # noqa: F401

    load_plugins()
    server_args = prepare_server_args(sys.argv[1:])
    algorithm = server_args.speculative_algorithm
    if getattr(algorithm, "name", algorithm) != "RECUE":
        raise ValueError("Set --speculative-algorithm RECUE")
    from sglang.launch_server import run_server

    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
