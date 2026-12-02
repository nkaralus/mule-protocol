"""Voxel glue / LOD frames through the bus gates.

A local model (the worker, 10.3.1.0/24, SLOT_3_EXECUTE) commands a voxel or LOD operation with one one-line block:

  GI_1  echo + syntax    MuleValidator on the raw text; frame_id, time_slot, subnet, op, target, ref are pinned and must be echoed
  GI_2  subnet           the frame must come from the worker's own subnet and address
  GI_3  voxel semantics  cross-slot rules (flow work cap, satisfiable cohesion floor) that no grammar can state

A refusal is a `Nak` (gate + reason), exactly like the patch_slice path, so the same retry-with-reason loop applies.

  python bridge/voxel_gate.py grammar lod_tier_swap 0x0042     print the GBNF for one op
  python bridge/voxel_gate.py verify lod_tier_swap 0x0042 '<frame>'
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bus  # noqa: E402
from mule.constrain import to_gbnf  # noqa: E402
from mule.voxel_dialect import SAMPLE, VOXEL_OPS, semantic_check  # noqa: E402

WORKER = bus.NODES["worker"]
SLOT = "SLOT_3_EXECUTE"


def voxel_spec(op: str, frame_id: str) -> Dict[str, Any]:
    """The worker's header block for one voxel op: header pinned, the op's own slots appended."""
    if op not in VOXEL_OPS:
        raise ValueError(f"unknown voxel op {op!r}")
    return bus.node_spec(WORKER, SLOT, op, frame_id, extra=VOXEL_OPS[op])


def voxel_grammar(op: str, frame_id: str) -> str:
    return to_gbnf(voxel_spec(op, frame_id))


def voxel_block(op: str, frame_id: str, **args: Any) -> Dict[str, Any]:
    """A well-formed frame (what a correct worker emits); `args` default to the op's sample."""
    return bus.frame(WORKER, SLOT, op, frame_id, **{**SAMPLE[op], **args})


def verify(raw: str, op: str, frame_id: str) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Run GI_1..GI_3. Returns (block, gates) or raises bus.Nak."""
    block = bus.gi1_echo(raw, voxel_spec(op, frame_id))
    bus.gi2_node(block, WORKER)
    errs = semantic_check(block)
    if errs:
        raise bus.Nak("GI_3", "; ".join(errs))
    return block, {"GI_1": "echo ok", "GI_2": "subnet ok", "GI_3": "voxel semantics ok"}


def main(argv: list) -> int:
    if len(argv) >= 4 and argv[1] == "grammar":
        sys.stdout.write(voxel_grammar(argv[2], argv[3]))
        return 0
    if len(argv) >= 5 and argv[1] == "verify":
        try:
            block, gates = verify(argv[4], argv[2], argv[3])
        except bus.Nak as e:
            print(f"REJECTED: {e}")
            return 1
        print("OK:", json.dumps({"op": block["op"], "gates": gates}, separators=(",", ":")))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
