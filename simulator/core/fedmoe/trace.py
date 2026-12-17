from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Hashable, Iterable

from .common import require, sha256_file, sha256_json

HIDDEN_BYTES_PER_TOKEN = 8192
FULL_LAYERS = tuple(range(32))


@dataclass(frozen=True)
class Stage:
    phase: str
    logical_group_index: int
    layer_id: int
    expert_ids: tuple[int, int]
    gate_weights: tuple[float, float]
    token_count: int
    hidden_state_bytes: int
    context_start_tokens: int

    @property
    def identity_keys(self) -> tuple[str, str]:
        return (f"L{self.layer_id}E{self.expert_ids[0]}", f"L{self.layer_id}E{self.expert_ids[1]}")


@dataclass(frozen=True)
class TraceTemplate:
    template_id: int
    trace_id: str
    workload_class: str
    prompt_tokens: int
    decode_tokens: int
    stages: tuple[Stage, ...]

    @property
    def logical_groups(self) -> int:
        return len({s.logical_group_index for s in self.stages})


def _first(mapping: dict[str, Any], names: Iterable[str], required: bool = True, default: Any = None) -> Any:
    found = [name for name in names if name in mapping]
    if len(found) > 1:
        values = [mapping[name] for name in found]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"Conflicting aliases {found}: {values}")
    if found:
        return mapping[found[0]]
    if required:
        raise KeyError(f"Missing required field; accepted aliases: {list(names)}")
    return default


def _strict_int(value: Any, name: str, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _parse_experts(raw: dict[str, Any]) -> tuple[int, int]:
    value = _first(raw, ("expert_ids", "top2_experts", "experts", "selected_experts"), required=False)
    if value is None:
        if "expert_a" in raw and "expert_b" in raw:
            value = [raw["expert_a"], raw["expert_b"]]
        elif "expert_id_0" in raw and "expert_id_1" in raw:
            value = [raw["expert_id_0"], raw["expert_id_1"]]
    if isinstance(value, dict):
        for key in ("ids", "expert_ids", "top2"):
            if key in value:
                value = value[key]
                break
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Expected exact top-2 expert list, got {value!r}")
    result = tuple(_strict_int(x, "expert_id", 0) for x in value)
    if result[0] == result[1]:
        raise ValueError(f"Duplicate exact experts are invalid: {result}")
    if any(x >= 8 for x in result):
        raise ValueError(f"Expert id outside [0,7]: {result}")
    return result


def _parse_weights(raw: dict[str, Any]) -> tuple[float, float]:
    value = _first(raw, ("gate_weights", "router_weights", "weights", "top2_weights"), required=False)
    if value is None:
        return (0.5, 0.5)
    if isinstance(value, dict):
        for key in ("values", "weights", "top2"):
            if key in value:
                value = value[key]
                break
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Expected two router weights, got {value!r}")
    values = (float(value[0]), float(value[1]))
    if any(not math.isfinite(x) for x in values):
        raise ValueError(f"Router weights must be finite: {values}")
    if any(x < 0 for x in values) or sum(values) <= 0:
        raise ValueError(f"Invalid router weights: {values}")
    total = sum(values)
    if not math.isfinite(total):
        raise ValueError(f"Router weight sum must be finite: {values}")
    return (values[0] / total, values[1] / total)


def _base_stage_values(raw: dict[str, Any]) -> tuple[str, int, tuple[int, int], tuple[float, float], int, int]:
    phase = str(_first(raw, ("phase", "stage_phase"))).lower()
    if phase not in {"prefill", "decode"}:
        raise ValueError(f"Invalid phase {phase!r}")
    layer = _strict_int(_first(raw, ("layer_id", "layer", "moe_layer")), "layer_id", 0)
    if layer >= 32:
        raise ValueError(f"Layer outside [0,31]: {layer}")
    token_count = _strict_int(
        _first(raw, ("token_count", "tokens", "represented_tokens", "microbatch_tokens"), required=False, default=1),
        "token_count",
        1,
    )
    hidden = _strict_int(
        _first(raw, ("hidden_state_bytes", "payload_bytes", "activation_bytes"), required=False, default=token_count * HIDDEN_BYTES_PER_TOKEN),
        "hidden_state_bytes",
        1,
    )
    if hidden != token_count * HIDDEN_BYTES_PER_TOKEN:
        raise ValueError(
            f"hidden_state_bytes={hidden} is inconsistent with token_count={token_count} "
            f"and {HIDDEN_BYTES_PER_TOKEN} bytes/token"
        )
    return phase, layer, _parse_experts(raw), _parse_weights(raw), token_count, hidden


def _parse_direct_stages(stage_rows: list[dict[str, Any]]) -> tuple[Stage, ...]:
    grouped: dict[int, dict[int, dict[str, Any]]] = {}
    order: list[int] = []
    for index, raw in enumerate(stage_rows):
        phase, layer, experts, weights, token_count, hidden = _base_stage_values(raw)
        group = _first(
            raw,
            ("logical_group_index", "group_index", "token_or_group_index"),
            required=False,
        )
        if group is None:
            raise ValueError(f"stages[{index}] is missing logical_group_index for direct full-layer schema")
        group = _strict_int(group, f"stages[{index}].logical_group_index", 0)
        if group not in grouped:
            grouped[group] = {}
            order.append(group)
        if layer in grouped[group]:
            raise ValueError(f"Duplicate layer {layer} in logical group {group}")
        context = _strict_int(
            _first(raw, ("context_start_tokens", "context_tokens", "prefix_tokens"), required=False, default=0),
            f"stages[{index}].context_start_tokens",
            0,
        )
        grouped[group][layer] = {
            "phase": phase,
            "experts": experts,
            "weights": weights,
            "token_count": token_count,
            "hidden": hidden,
            "context": context,
        }
    if order != list(range(len(order))):
        raise ValueError(f"logical groups are not contiguous from zero: {order[:20]}")
    stages: list[Stage] = []
    saw_decode = False
    for group in order:
        layers = grouped[group]
        if tuple(sorted(layers)) != FULL_LAYERS:
            raise ValueError(f"logical group {group} must contain exactly layers 0..31; found {sorted(layers)}")
        phases = {item["phase"] for item in layers.values()}
        token_counts = {item["token_count"] for item in layers.values()}
        hidden_sizes = {item["hidden"] for item in layers.values()}
        contexts = {item["context"] for item in layers.values()}
        if len(phases) != 1 or len(token_counts) != 1 or len(hidden_sizes) != 1 or len(contexts) != 1:
            raise ValueError(f"logical group {group} has inconsistent phase/token/hidden/context values")
        phase = next(iter(phases))
        if phase == "decode":
            saw_decode = True
            if next(iter(token_counts)) != 1:
                raise ValueError(f"decode logical group {group} must use token_count=1")
        elif saw_decode:
            raise ValueError("Prefill logical group appears after decode groups")
        for layer in FULL_LAYERS:
            item = layers[layer]
            stages.append(
                Stage(
                    phase=phase,
                    logical_group_index=group,
                    layer_id=layer,
                    expert_ids=item["experts"],
                    gate_weights=item["weights"],
                    token_count=item["token_count"],
                    hidden_state_bytes=item["hidden"],
                    context_start_tokens=item["context"],
                )
            )
    return tuple(stages)


def _production_group_key(raw: dict[str, Any], index: int) -> tuple[Hashable, str]:
    phase = str(raw.get("phase", "")).lower()
    if phase == "prefill":
        if "microbatch_index" not in raw or "pair_group_index" not in raw:
            raise KeyError(
                f"stages[{index}] production prefill record requires both microbatch_index and pair_group_index"
            )
        microbatch = _strict_int(raw["microbatch_index"], f"stages[{index}].microbatch_index", 0)
        pair_group = _strict_int(raw["pair_group_index"], f"stages[{index}].pair_group_index", 0)
        if "dominant_pair_approximation" in raw and not isinstance(raw["dominant_pair_approximation"], bool):
            raise TypeError(f"stages[{index}].dominant_pair_approximation must be boolean")
        return ("prefill", microbatch, pair_group), f"prefill:m{microbatch}:g{pair_group}"
    if phase == "decode":
        if "token_index" not in raw:
            raise KeyError(f"stages[{index}] production decode record requires token_index")
        token_index = _strict_int(raw["token_index"], f"stages[{index}].token_index", 0)
        return ("decode", token_index), f"decode:t{token_index}"
    raise ValueError(f"stages[{index}].phase must be prefill or decode")


def _parse_production_stages(record: dict[str, Any], stage_rows: list[dict[str, Any]]) -> tuple[Stage, ...]:
    grouped: dict[Hashable, dict[int, dict[str, Any]]] = {}
    labels: dict[Hashable, str] = {}
    order: list[Hashable] = []
    for index, raw in enumerate(stage_rows):
        phase, layer, experts, weights, token_count, hidden = _base_stage_values(raw)
        key, label = _production_group_key(raw, index)
        if key not in grouped:
            grouped[key] = {}
            labels[key] = label
            order.append(key)
        if layer in grouped[key]:
            raise ValueError(f"Duplicate layer {layer} in logical group {label}")
        grouped[key][layer] = {
            "phase": phase,
            "experts": experts,
            "weights": weights,
            "token_count": token_count,
            "hidden": hidden,
        }

    saw_decode = False
    decode_indices: list[int] = []
    for key in order:
        if key[0] == "decode":
            saw_decode = True
            decode_indices.append(int(key[1]))
        elif saw_decode:
            raise ValueError("Prefill logical group appears after decode groups")
    if decode_indices != list(range(len(decode_indices))):
        raise ValueError(f"Decode token_index values must be contiguous from zero; found {decode_indices[:20]}")

    generated = record.get("generated_token_ids")
    if generated is not None:
        if not isinstance(generated, list):
            raise TypeError("generated_token_ids must be a list")
        for generated_index, token_id in enumerate(generated):
            _strict_int(token_id, f"generated_token_ids[{generated_index}]", 0)
        if len(generated) != len(decode_indices):
            raise ValueError(
                f"Decode logical groups ({len(decode_indices)}) do not match generated_token_ids ({len(generated)})"
            )
    decode_declared = _strict_int(record.get("decode_tokens", len(decode_indices)), "decode_tokens", 0)
    if decode_declared != len(decode_indices):
        raise ValueError(f"decode_tokens={decode_declared} does not match decode groups={len(decode_indices)}")

    prompt_tokens = _strict_int(record.get("prompt_tokens", 0), "prompt_tokens", 0)
    prefill_cursor = 0
    stages: list[Stage] = []
    for logical_index, key in enumerate(order):
        layers = grouped[key]
        if tuple(sorted(layers)) != FULL_LAYERS:
            raise ValueError(
                f"Logical group {labels[key]} must contain exactly layers 0..31; found {sorted(layers)}"
            )
        phases = {item["phase"] for item in layers.values()}
        token_counts = {item["token_count"] for item in layers.values()}
        hidden_sizes = {item["hidden"] for item in layers.values()}
        if len(phases) != 1 or len(token_counts) != 1 or len(hidden_sizes) != 1:
            raise ValueError(f"Logical group {labels[key]} has inconsistent phase/token/hidden values")
        phase = next(iter(phases))
        token_count = next(iter(token_counts))
        hidden = next(iter(hidden_sizes))
        if phase == "decode":
            if token_count != 1:
                raise ValueError(f"Decode group {labels[key]} must use token_count=1")
            context = prompt_tokens + int(key[1])
        else:
            context = prefill_cursor
            prefill_cursor += token_count
        for layer in FULL_LAYERS:
            item = layers[layer]
            stages.append(
                Stage(
                    phase=phase,
                    logical_group_index=logical_index,
                    layer_id=layer,
                    expert_ids=item["experts"],
                    gate_weights=item["weights"],
                    token_count=token_count,
                    hidden_state_bytes=hidden,
                    context_start_tokens=context,
                )
            )
    return tuple(stages)


def _parse_record(raw: dict[str, Any], template_id: int, strict_full_layer: bool) -> TraceTemplate:
    stage_rows = _first(raw, ("stages", "stage_records", "moe_stages"))
    if not isinstance(stage_rows, list) or not stage_rows:
        raise ValueError("stages must be a nonempty list")
    rows: list[dict[str, Any]] = []
    for index, value in enumerate(stage_rows):
        if not isinstance(value, dict):
            raise TypeError(f"stages[{index}] must be an object")
        rows.append(dict(value))

    direct = all(
        any(name in row for name in ("logical_group_index", "group_index", "token_or_group_index"))
        for row in rows
    )
    stages = _parse_direct_stages(rows) if direct else _parse_production_stages(raw, rows)
    if strict_full_layer:
        logical_groups = len({stage.logical_group_index for stage in stages})
        if len(stages) != logical_groups * 32:
            raise ValueError(
                f"Full-layer stage accounting mismatch: stages={len(stages)}, logical_groups={logical_groups}"
            )
    grouped = {}
    for stage in stages:
        grouped.setdefault(stage.logical_group_index, stage)
    prompt_tokens = _strict_int(raw.get("prompt_tokens", 0), "prompt_tokens", 0)
    decode_declared = _strict_int(raw.get("decode_tokens", 0), "decode_tokens", 0)
    prefill_tokens = sum(stage.token_count for stage in grouped.values() if stage.phase == "prefill")
    decode_groups = sum(stage.phase == "decode" for stage in grouped.values())
    if prompt_tokens < prefill_tokens:
        raise ValueError(
            f"prompt_tokens={prompt_tokens} is smaller than represented prefill token accounting={prefill_tokens}"
        )
    if decode_declared != decode_groups:
        raise ValueError(f"decode_tokens={decode_declared} does not match decode logical groups={decode_groups}")
    return TraceTemplate(
        template_id=template_id,
        trace_id=str(raw.get("trace_id", template_id)),
        workload_class=str(raw.get("workload_class", "unknown")),
        prompt_tokens=prompt_tokens,
        decode_tokens=_strict_int(raw.get("decode_tokens", decode_groups), "decode_tokens", 0),
        stages=stages,
    )


def load_trace_file(path: str | pathlib.Path, strict_full_layer: bool = True) -> tuple[list[TraceTemplate], dict[str, Any]]:
    path = pathlib.Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    templates: list[TraceTemplate] = []
    errors: list[dict[str, Any]] = []
    records_scanned = 0
    schema_counts = {"direct_full_layer": 0, "production_phase_specific": 0}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            records_scanned += 1
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise TypeError("record is not a JSON object")
                stage_rows = _first(raw, ("stages", "stage_records", "moe_stages"))
                if not isinstance(stage_rows, list) or not stage_rows:
                    raise ValueError("stages must be a nonempty list")
                direct = all(
                    isinstance(row, dict)
                    and any(name in row for name in ("logical_group_index", "group_index", "token_or_group_index"))
                    for row in stage_rows
                )
                template = _parse_record(raw, len(templates), strict_full_layer)
                templates.append(template)
                schema_counts["direct_full_layer" if direct else "production_phase_specific"] += 1
            except Exception as exc:
                errors.append({"line": line_no, "error": f"{type(exc).__name__}: {exc}"})
    profile = audit_templates(templates)
    profile.update(
        {
            "trace_file": str(path),
            "trace_sha256": sha256_file(path),
            "records_scanned": records_scanned,
            "records_rejected": len(errors),
            "parse_errors_sample": errors[:20],
            "strict_parse_mode": bool(strict_full_layer),
            "adapter_sources": schema_counts,
        }
    )
    profile["template_digest"] = sha256_json(
        [
            {
                "trace_id": t.trace_id,
                "prompt_tokens": t.prompt_tokens,
                "decode_tokens": t.decode_tokens,
                "stages": [s.__dict__ for s in t.stages],
            }
            for t in templates
        ]
    )
    return templates, profile


def audit_templates(templates: list[TraceTemplate]) -> dict[str, Any]:
    logical_groups = sum(t.logical_groups for t in templates)
    stages = sum(len(t.stages) for t in templates)
    phases = {"prefill": 0, "decode": 0}
    for template in templates:
        seen: set[tuple[str, int]] = set()
        for stage in template.stages:
            key = (stage.phase, stage.logical_group_index)
            if key not in seen:
                phases[stage.phase] += 1
                seen.add(key)
    expert_ids = [expert for template in templates for stage in template.stages for expert in stage.expert_ids]
    layer_ids = [stage.layer_id for template in templates for stage in template.stages]
    return {
        "templates": len(templates),
        "logical_groups_total": logical_groups,
        "prefill_groups_total": phases["prefill"],
        "decode_groups_total": phases["decode"],
        "full_layer_stage_entries_total": stages,
        "source_stage_entries_total": stages,
        "full_layer_count": 32,
        "replayed_layers": list(FULL_LAYERS),
        "top_k": 2,
        "expert_id_min": min(expert_ids) if expert_ids else None,
        "expert_id_max": max(expert_ids) if expert_ids else None,
        "layer_id_min": min(layer_ids) if layer_ids else None,
        "layer_id_max": max(layer_ids) if layer_ids else None,
        "full_layer_stage_accounting_exact": stages == logical_groups * 32,
        "source_stage_accounting_exact": stages == logical_groups * 32,
        "workload_class_counts": {
            name: sum(t.workload_class == name for t in templates)
            for name in sorted({t.workload_class for t in templates})
        },
    }


def assert_authoritative_profile(profile: dict[str, Any]) -> None:
    expected = {
        "templates": 72,
        "logical_groups_total": 5325,
        "prefill_groups_total": 333,
        "decode_groups_total": 4992,
        "full_layer_stage_entries_total": 170400,
        "source_stage_entries_total": 170400,
        "records_rejected": 0,
    }
    for key, value in expected.items():
        require(profile.get(key) == value, f"Authoritative trace mismatch: {key}={profile.get(key)!r}, expected {value!r}")
    require(profile.get("records_scanned") == 72, "Authoritative trace must contain exactly 72 nonempty records")
    require(profile.get("adapter_sources", {}).get("production_phase_specific") == 72, "Authoritative trace must use the production phase-specific schema")
    require(profile.get("full_layer_stage_accounting_exact") is True, "Full-layer accounting is not exact")
    require(profile.get("strict_parse_mode") is True, "Trace was not parsed in strict full-layer mode")


def validate_trace_compatibility(cfg, templates: list[TraceTemplate], profile: dict[str, Any]) -> dict[str, Any]:
    """Reject model/trace mismatches before they can become scientific request failures."""
    layers = cfg.raw["model"]["layers"]
    experts = cfg.raw["model"]["experts_per_layer"]
    top_k = cfg.raw["model"]["top_k"]
    require(profile.get("records_rejected") == 0, "Trace contains rejected records")
    require(profile.get("full_layer_count") == layers, f"Trace/config layer mismatch: trace={profile.get('full_layer_count')} config={layers}")
    require(profile.get("top_k") == top_k, f"Trace/config top-k mismatch: trace={profile.get('top_k')} config={top_k}")
    require(profile.get("layer_id_min") == 0 and profile.get("layer_id_max") == layers - 1, "Trace layer identities do not cover the configured model exactly")
    maximum_expert = profile.get("expert_id_max")
    minimum_expert = profile.get("expert_id_min")
    require(minimum_expert is not None and maximum_expert is not None, "Trace contains no expert identities")
    require(0 <= minimum_expert <= maximum_expert < experts, f"Trace expert identity outside configured range [0,{experts - 1}]")
    for template in templates:
        require(len(template.stages) == template.logical_groups * layers, f"Trace template {template.trace_id} has incomplete layer accounting")
    return {
        "compatible": True,
        "layers": layers,
        "experts_per_layer": experts,
        "top_k": top_k,
        "template_count": len(templates),
        "template_digest": profile.get("template_digest"),
    }
