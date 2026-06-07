"""Submit this experiment as a Lightning AI Batch Job.

Run from a machine where `lightning-sdk` is installed and authenticated:

    python lightning_ai/submit_l4_job.py --mode main --studio <studio-name> --teamspace <owner/teamspace>

The job runs inside the selected Studio environment on an L4 machine.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit RFML experiment to Lightning AI Batch Jobs")
    parser.add_argument("--mode", choices=["main", "ablations"], default="main")
    parser.add_argument("--studio", required=True, help="Lightning Studio name or id")
    parser.add_argument("--teamspace", default=None, help="Optional owner/teamspace")
    parser.add_argument("--name", default=None, help="Optional job name")
    parser.add_argument("--sources", default=None, help="Optional SOURCES override")
    args = parser.parse_args()

    try:
        from lightning_sdk import Job, Machine, Studio
    except ImportError as exc:
        raise SystemExit("Install Lightning SDK first: pip install lightning-sdk -U") from exc

    studio_kwargs = {"name": args.studio}
    if args.teamspace:
        studio_kwargs["teamspace"] = args.teamspace
    studio = Studio(**studio_kwargs)
    studio.start()

    script = "lightning_ai/run_l4_10pct.sh" if args.mode == "main" else "lightning_ai/run_l4_ablations.sh"
    env_prefix = f"SOURCES='{args.sources}' " if args.sources else ""
    command = f"{env_prefix}bash {script}"
    job_name = args.name or f"rfml-{args.mode}-l4"
    job = Job.run(command=command, name=job_name, machine=Machine.L4, studio=studio)
    print(job.link)


if __name__ == "__main__":
    main()

