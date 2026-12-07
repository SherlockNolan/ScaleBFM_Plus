#!/usr/bin/env python3
"""Pack a prepared BONES SEED Q1 split as a ScaleTrack motion library."""

from __future__ import annotations

import argparse
from pathlib import Path

from scale_bfm_plus.motion_data import pack_q1_motions
from scale_bfm_plus.q1_spec import Q1_TRACKED_BODY_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Prepared BONES SEED Q1 input split.")
    parser.add_argument("--destination", required=True, type=Path, help="New ScaleTrack packed library directory.")
    parser.add_argument("--model", required=True, type=Path, help="Exact Q1 MJCF file used to retarget the split.")
    parser.add_argument("--chunk-frames", type=int, default=16384)
    parser.add_argument("--max-motions", type=int, help="Deterministic random clip subset for a smaller library.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--verify-source", action="store_true", help="Verify each input NPY against the source manifest."
    )
    args = parser.parse_args()
    index = pack_q1_motions(
        args.source,
        args.destination,
        args.model,
        tuple(Q1_TRACKED_BODY_NAMES),
        chunk_frames=args.chunk_frames,
        max_motions=args.max_motions,
        seed=args.seed,
        verify_source=args.verify_source,
    )
    print(f"Packed {len(index['motion_names']):,} clips / {index['frame_count']:,} frames into {args.destination}")


if __name__ == "__main__":
    main()
