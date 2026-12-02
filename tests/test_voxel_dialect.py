"""Voxel glue / LOD dialect: typed ops, per-op and union GBNF, MuleValidator drift rejection, GI_1..GI_3 on the bus."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bridge"))

import bus  # noqa: E402
import voxel_gate as vg  # noqa: E402

from mule import voxel_dialect as vd  # noqa: E402

FID = "0x0042"


def raw(op, **over):
    b = {"frame_id": FID, "time_slot": "SLOT_3_EXECUTE", "subnet": "10.3.1.0/24", "op": op, "target": "%Worker", "ref": "10.3.1.1",
         "exclude": bus.std_exclusions(), **vd.SAMPLE[op]}
    b.update(over)
    return json.dumps(b, separators=(",", ":"))


def core_raw(op, **over):
    """A frame the way validate_frame sees it: core spec values, not the bus pins."""
    b = {"frame_id": FID, "time_slot": "SLOT_3_EXECUTE", "subnet": "10.3.1.0/24", "op": op, "target": "%Worker", "ref": "10.3.1.1",
         "exclude": bus.std_exclusions(), **vd.SAMPLE[op]}
    b.update(over)
    return json.dumps(b, separators=(",", ":"))


@pytest.mark.parametrize("op", sorted(vd.VOXEL_OPS))
def test_every_op_validates_its_sample(op):
    ok, block, errs, got = vd.validate_frame(core_raw(op))
    assert ok and got == op and block["op"] == op, errs


@pytest.mark.parametrize("op", sorted(vd.VOXEL_OPS))
def test_drift_is_rejected(op):
    slot = next(iter(vd.SAMPLE[op]))
    arg = list(vd.SAMPLE[op])[-1]
    cases = [core_raw(op, **{slot: "nope"}), core_raw(op, extra_key=1), core_raw(op, **{arg: 1.5}), core_raw(op, **{arg: 10**6}), core_raw(op, **{arg: "7"})]
    for bad in cases:
        assert not vd.validate_frame(bad)[0], bad
    d = json.loads(core_raw(op))
    del d[arg]
    assert not vd.validate_frame(json.dumps(d, separators=(",", ":")))[0]
    assert not vd.validate_frame("```" + core_raw(op) + "```")[0]
    assert not vd.validate_frame("sure! " + core_raw(op))[0]


def test_op_cannot_be_swapped_between_dialects():
    ok, _, errs = vd.validator("lod_tier_swap").validate_raw(core_raw("voxel_surface_flow"))
    assert not ok
    assert not vd.validate_frame(core_raw("lod_tier_swap").replace("lod_tier_swap", "world_shell_compile"))[0]


def test_semantic_rules_the_grammar_cannot_state():
    assert not vd.validate_frame(core_raw("voxel_surface_flow", steps=256, budget=512))[0]       # 131072 moves
    assert vd.validate_frame(core_raw("voxel_surface_flow", steps=32, budget=512))[0]            # 16384: exactly the cap
    ok, _, errs, _ = vd.validate_frame(core_raw("voxel_glue_bond", bond="corner", min_cohesion=50))
    assert not ok and "no cell could pass" in errs[0]
    assert vd.validate_frame(core_raw("voxel_glue_bond", bond="corner", min_cohesion=14))[0]
    assert vd.validate_frame(core_raw("voxel_glue_bond", bond="all", min_cohesion=100))[0]


def _rules(g):
    defined = re.findall(r"^([a-z][a-z0-9-]*) ::=", g, re.M)
    body = re.sub(r'"(?:[^"\\]|\\.)*"|\[(?:[^\]\\]|\\.)*\]', " ", g)
    used = set(re.findall(r"(?<![A-Za-z0-9-])([a-z][a-z0-9-]*)(?![A-Za-z0-9-])", re.sub(r"^[a-z][a-z0-9-]* ::=", "", body, flags=re.M)))
    return defined, used


@pytest.mark.parametrize("op", sorted(vd.VOXEL_OPS))
def test_per_op_grammar_pins_the_op_and_is_closed(op):
    g = vd.gbnf(op)
    assert f'"{op}"' in g and g.startswith("root ::=")
    defined, used = _rules(g)
    assert len(defined) == len(set(defined)) and used <= set(defined), used - set(defined)
    for other in vd.VOXEL_OPS:
        if other != op:
            assert f'"{other}"' not in g
    ints = [k for k, r in vd.VOXEL_OPS[op].items() if r["type"] == "integer"]
    assert ints and all(k.replace("_", "-") in defined for k in ints)


def test_union_grammar_is_closed_and_has_one_root_per_op():
    g = vd.gbnf_union()
    defined, used = _rules(g)
    assert len(defined) == len(set(defined)), "rule names collide across ops"
    assert used <= set(defined), used - set(defined)
    root = next(l for l in g.splitlines() if l.startswith("root ::="))
    assert all(op.replace("_", "-") + "-root" in root for op in vd.VOXEL_OPS)


def test_json_schema_is_closed():
    for op in vd.VOXEL_OPS:
        sch = vd.json_schema(op)
        assert sch["additionalProperties"] is False and sch["properties"]["op"]["enum"] == [op]
        assert set(vd.VOXEL_OPS[op]) <= set(sch["required"])


# ---- the bus ---------------------------------------------------------------------------------------------------------
def test_bus_knows_the_voxel_ops():
    assert set(vd.VOXEL_OPS) <= set(bus.OPS)


@pytest.mark.parametrize("op", sorted(vd.VOXEL_OPS))
def test_gi1_gi2_gi3_pass_a_correct_frame(op):
    block, gates = vg.verify(raw(op), op, FID)
    assert block["op"] == op and gates == {"GI_1": "echo ok", "GI_2": "subnet ok", "GI_3": "voxel semantics ok"}
    assert json.loads(json.dumps(vg.voxel_block(op, FID))) == json.loads(raw(op))


def test_gi1_refuses_a_header_that_is_not_echoed():
    for field, bad in (("frame_id", "0x9999"), ("subnet", "10.2.1.0/24"), ("ref", "10.2.1.1"), ("target", "%Eyes"), ("time_slot", "SLOT_1_TASK")):
        with pytest.raises(bus.Nak) as e:
            vg.verify(raw("lod_tier_swap", **{field: bad}), "lod_tier_swap", FID)
        assert e.value.gate == "GI_1" and e.value.retry
    with pytest.raises(bus.Nak) as e:
        vg.verify(raw("lod_tier_swap"), "voxel_glue_bond", FID)                # right frame, wrong op for this slot
    assert e.value.gate == "GI_1"


def test_gi2_refuses_another_nodes_subnet_and_gi3_refuses_bad_semantics():
    block = json.loads(raw("lod_tier_swap"))
    block["subnet"], block["ref"] = "10.2.1.0/24", "10.2.1.1"
    with pytest.raises(bus.Nak) as e:
        bus.gi2_node(block, vg.WORKER)
    assert e.value.gate == "GI_2"
    with pytest.raises(bus.Nak) as e:
        vg.verify(raw("voxel_surface_flow", steps=256, budget=512), "voxel_surface_flow", FID)
    assert e.value.gate == "GI_3" and "16384" in e.value.reason


def test_cli_verify_and_grammar(capsys):
    assert vg.main(["x", "verify", "lod_tier_swap", FID, raw("lod_tier_swap")]) == 0
    assert capsys.readouterr().out.startswith("OK:")
    assert vg.main(["x", "verify", "lod_tier_swap", FID, raw("lod_tier_swap", distance=9999)]) == 1
    assert vg.main(["x", "grammar", "lod_tier_swap", FID]) == 0
    assert "root ::=" in capsys.readouterr().out
