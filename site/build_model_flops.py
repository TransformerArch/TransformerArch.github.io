"""Rebuild the atlas compute dataset and reported-compute comparison.

python3 _scripts/build_model_flops.py
python3 _scripts/build_model_flops.py --check
"""
import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

from flops_estimate import flops_estimate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "assets/data/open_weight_models_on_261016"


def run_entry(entry, phases=None, model=None):
    return flops_estimate(entry["model"] if model is None else model,
                          phases=entry["phases"] if phases is None else phases)


def phase_rows(result, per_token=False):
    return [{"name": p["name"], "tokens": p["tokens"],
             "sequenceHistogram": p["sequence_histogram"],
             "flops": p["total"] / (p["tokens"] if per_token else 1)}
            for p in result["phases"]]


def unit_breakdown(result, per_token):
    divisor = result["tokens"] if per_token else 1
    return {kind: value / divisor for kind, value in result["by_module"].items()}


def audit_cases(entry):
    """Separate what-if runs. No case is implicitly added to the chart."""
    rows = []
    for case in entry.get("audit_cases", []):
        result = run_entry(entry, case["phases"], case.get("model"))
        rows.append({"name": case["name"], "note": case["note"],
                     "tokens": result["tokens"], "flops": result["total"],
                     "forward": result["forward"], "backward": result["backward"],
                     "byModule": result["by_module"], "phases": phase_rows(result)})
    return rows


def sensitivity_grid(entry):
    """Vary one phase's context and auxiliary depth, keeping all other work fixed."""
    spec = entry["sensitivity"]
    rows = []
    for length in spec["sequence_lengths"]:
        values = []
        for count in spec["auxiliary_counts"]:
            phases = deepcopy(entry["phases"])
            phase = phases[spec["phase_index"]]
            phase["sequence_length"] = length
            phase["layers"] = deepcopy(phase.get("layers", entry["model"]["layers"]))
            phase["layers"][spec["auxiliary_layer_index"]]["repeat"] = count
            values.append(run_entry(entry, phases)["total"])
        rows.append({"sequenceLength": length, "flops": values})
    base = rows[0]["flops"][0]
    sequence = rows[-1]["flops"][0] - base
    auxiliary = rows[0]["flops"][-1] - base
    interaction = rows[-1]["flops"][-1] - base - sequence - auxiliary
    return {"phaseTokens": entry["phases"][spec["phase_index"]]["tokens"],
            "auxiliaryLabel": spec["auxiliary_label"], "auxiliaryCounts": spec["auxiliary_counts"],
            "rows": rows, "baseline": base,
            "effects": {"sequence": sequence, "auxiliary": auxiliary, "interaction": interaction},
            "note": spec["note"]}


def hardware_flops(budget):
    """A separate hardware accounting estimate, never an operator/token ledger.

    GPU-hours with an assumed MFU interval give conditional model-FLOPs bounds.
    GPU-count/day budgets retain the separate productive-uptime scenarios.
    BF16 peak is a dense reference, not a claim about the training precision.
    """
    if "gpu_hours" in budget:
        for key in ("gpu_hours", "dense_bf16_flops_per_gpu"):
            value = budget[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("Invalid hardware budget: " + key)
        bounds = budget.get("mfu_range")
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                    not math.isfinite(v) or not 0 < v <= 1 for v in bounds) or
                bounds[0] > bounds[1]):
            raise ValueError("MFU range must be ordered fractions in (0, 1]")
        # MFU is averaged over the reported GPU-hours; do not count downtime twice.
        peak_budget = budget["gpu_hours"] * 3600 * budget["dense_bf16_flops_per_gpu"]
        return tuple(peak_budget * mfu for mfu in bounds)
    for key in ("gpus", "days", "dense_bf16_flops_per_gpu", "mfu", "goodput"):
        value = budget[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid hardware budget: " + key)
    if budget["mfu"] > 1 or budget["goodput"] > 1:
        raise ValueError("Utilization fractions must be at most one")
    upper = budget["gpus"] * budget["days"] * 86400 * budget["dense_bf16_flops_per_gpu"] * budget["mfu"]
    return upper * budget["goodput"], upper


def size_label(value):
    return "{:g}{}".format(value / 1000 if value >= 1000 else value, "T" if value >= 1000 else "B")


def point_label(entry):
    p = entry["parameters"]
    size = size_label(p["totalB"])
    if p.get("activeB") is not None and p["activeB"] < p["totalB"]:
        size = size_label(p["activeB"]) + "/" + size
    return entry["family_label"] + " " + entry.get("parameter_label", size) + (" · rumor" if entry.get("basis") == "rumor" else "")


def metric_only_rows(models, ledger_ids, disclosures):
    """Include independently sourced counts without constructing a FLOPs workload."""
    unregistered = disclosures.keys() - ({m["id"] for m in models} - ledger_ids)
    if unregistered:
        raise ValueError(f"Unknown or duplicate metric-only models: {sorted(unregistered)}")
    rows = []
    for model in models:
        key = model["id"]
        if key in ledger_ids:
            continue
        info = disclosures.get(key, {})
        params = info.get("parameters", model.get("parameters"))
        tokens = info.get("tokens")
        total = params.get("totalB") if params else None
        if total is None and tokens is None:
            continue
        if any(not math.isfinite(v) or v <= 0 for v in (total, tokens) if v is not None):
            raise ValueError(f"Invalid axis value for {key}")
        sources = info.get("sources") or [model["sources"][0]["url"]]
        rows.append(dict(id=key, label=model["label"], date=model["date"],
                         labs=[info.get("lab", model["lab"])], basis="metric-only",
                         series=info.get("series", "unknown"), parameters=params, tokens=tokens,
                         scope=info.get("scope", (params or {}).get("note", "")), sources=sources))
    return rows


def build_dataset(configs):
    # Read just the literal data object, without executing the timeline script.
    timeline, _ = json.JSONDecoder().raw_decode((DATA / "model_evolution_data.js").read_text().split("const data = ", 1)[1])
    models = timeline["models"]
    points, per_token = [], []
    ids = set()
    for entry in configs["models"]:
        if entry["id"] in ids:
            raise ValueError("Duplicate model config: " + entry["id"])
        ids.add(entry["id"])
        # Availability of weights is metadata, never an eligibility criterion.
        result = run_entry(entry) if "model" in entry else None
        upper = run_entry(entry, entry.get("upper_phases"), entry.get("upper_model")) if "upper_phases" in entry or "upper_model" in entry else None
        if upper and upper["total"] < result["total"]:
            raise ValueError("Reversed scenario bounds")
        reported = entry.get("reported_flops")
        basis = entry.get("basis", "estimate")
        hardware = hardware_flops(entry["hardware_budget"]) if basis == "hardware" else None
        normalized = entry.get("per_token_only", False)
        point = {
            "id": entry["id"], "label": point_label(entry), "date": entry["date"],
            "labs": entry.get("labs", []),
            "inputPath": "compute_inputs/" + entry["id"] + ".json",
            "parameters": entry["parameters"], "basis": basis,
            "openWeights": entry.get("open_weights"), "flops": hardware[0] if hardware else reported or result["total"],
            "upperFlops": hardware[1] if hardware else upper["total"] if upper and not reported else None,
            "hardwareBudget": entry.get("hardware_budget"),
            "tokens": result["tokens"] if result else entry["tokens"],
            "byModule": unit_breakdown(result, normalized) if result else {},
            "upperByModule": unit_breakdown(upper, normalized) if upper else None,
            "scope": entry["scope"], "estimateKind": entry.get("estimate_kind", "estimate"),
            "sources": entry.get("sources") or entry["model"]["sources"],
            "notes": result["notes"] if result else [],
            "scenarioNote": entry.get("scenario_note", ""),
            "operatorFlopsPerToken": result["flops_per_token"] if result else None,
            "comparison": dict(entry.get("comparison", {}), estimate=result["total"],
                               upperEstimate=upper["total"] if upper else None) if reported and result else entry.get("comparison"),
            "phases": phase_rows(result, normalized) if result else entry.get("phases", []),
            "upperPhases": phase_rows(upper, normalized) if upper else None,
        }
        if entry.get("audit_cases"):
            point["auditCases"] = audit_cases(entry)
        if entry.get("reported_compute") and result:
            point["paperComparison"] = {"reported": entry["reported_compute"],
                                        "differencePercent": 100*(result["total"]/entry["reported_compute"]-1),
                                        "upperDifferencePercent": 100*(upper["total"]/entry["reported_compute"]-1) if upper else None}
        for source, target in (("phase_accounting", "phaseAccounting"), ("chart_derivation", "chartDerivation"), ("prior_rumor", "priorRumor"), ("tokens_rumor", "tokensRumor")):
            if source in entry:
                point[target] = entry[source]
        if "sensitivity" in entry:
            point["sensitivity"] = sensitivity_grid(entry)
        if "coverage_band" in entry:
            point["coverageBand"] = [dict(item, flops=value) for item, value in
                                     zip(entry["coverage_band"], [result["total"], upper["total"]])]
            point["knownTrainingTokens"] = entry.get("known_training_tokens")
        if entry.get("per_token_only"):
            point["flopsPerToken"] = result["flops_per_token"]
            point["upperFlopsPerToken"] = upper["flops_per_token"] if upper else None
            if entry.get("batch_tokens"):
                point["tokensPerStep"] = entry["batch_tokens"]
                point["flopsPerStep"] = result["flops_per_token"] * entry["batch_tokens"]
            point["flops"] = point["tokens"] = point["upperFlops"] = None
            per_token.append(point)
        else:
            points.append(point)
    return {"schemaVersion": 2, "method": "Explicit module operations; forward + backward; FMA = 2; causal attention coefficient 6. Paper-reported, hardware-derived, public-chart-derived and rumor values retain separate labels and source scope.",
            "exclusions": "Embedding / LM head, normalization, bias, activations, softmax, optimizer, communication, recomputation and post-training.",
            "labs": configs.get("labs", {}),
            "catalogSize": len(models),
            "metricOnly": metric_only_rows(models, ids, configs.get("axis_disclosures", {})),
            "points": sorted(points, key=lambda p: p["date"]), "perToken": sorted(per_token, key=lambda p: p["date"]), "omitted": configs["omitted"]}


def reported_comparisons(configs):
    """Published totals are independent targets, never inputs to the estimator.

    We report scope differences instead of calibrating a multiplier to fit.
    """
    rows = []
    gpt3 = next(e for e in configs["models"] if e["id"] == "gpt3")
    low, high = run_entry(gpt3), run_entry(gpt3, model=gpt3["upper_model"])
    projections = sum(v["total"] for k, v in low["components"].items()
                      if not k.endswith((".qk", ".av")))
    rows.append({"model": "GPT-3 175B", "reported": 3.14e23,
                 "estimate": low["total"], "upperEstimate": high["total"],
                 "projectionOnly": projections,
                 "differencePercent": 100*(low["total"]/3.14e23-1),
                 "upperDifferencePercent": 100*(high["total"]/3.14e23-1),
                 "source": "https://arxiv.org/pdf/2005.14165#page=46",
                 "status": "scope_difference",
                 "explanation": "Appendix D explicitly omits attention score/value matmuls. Our 96-layer Q/K/V/O and FFN ledger excludes embedding/head. 48 local layers have no disclosed window; their pair counts range from a zero-cost limiting lower bound to full causal attention. Neither endpoint is an asserted GPT-3 local window."})
    for name, d, heads, layers, tokens, reported in (
            ("PaLM 8B", 4096, 16, 32, 780e9, 4.29e22),
            ("PaLM 62B", 8192, 32, 64, 795e9, 3.08e23),
            ("PaLM 540B", 18432, 48, 118, 780e9, 2.56e24)):
        model = {"name": name, "layers": [{"repeat": layers, "modules": [
            {"kind": "attention", "hidden_size": d, "num_heads": heads,
             "head_dim": 256, "num_kv_heads": 1},
            {"kind": "mlp", "hidden_size": d, "intermediate_size": 4*d, "gated": True}]}]}
        estimate = flops_estimate(model, tokens=tokens, sequence_length=2048)
        # Diagnostic ONLY: restore full-square attention and one tied vocab
        # matrix's projection cost to compare to Appendix B's broader budget.
        causal_core = sum(v["total"] for k,v in estimate["components"].items()
                          if k.endswith(".qk") or k.endswith(".av"))
        head = 6 * tokens * d * 256000
        aligned = estimate["total"] + causal_core + head
        rows.append({"model": name, "reported": reported, "estimate": estimate["total"],
                     "differencePercent": 100*(estimate["total"]/reported-1),
                     "publisherScopeDiagnostic": aligned,
                     "diagnosticDifferencePercent": 100*(aligned/reported-1),
                     "source": "https://arxiv.org/pdf/2204.02311#page=66",
                     "basis": "Table 1 / Table 22: reported total model training FLOPs, excluding rematerialization.",
                     "status": "scope_difference",
                     "explanation": "Our budget excludes the LM head and halves full-square causal attention. Diagnostic restores those two terms only; printed parameter/vocabulary counts and reported FLOPs are rounded. This does not change flops_estimate()."})
    llama = next(e for e in configs["models"] if e["id"] == "llama3")
    low, high = run_entry(llama)["total"], run_entry(llama, llama["upper_phases"])["total"]
    rows.append({"model": "Llama 3 405B", "reported": 3.8e25, "estimate": low,
                 "upperEstimate": high, "differencePercent": 100*(low/3.8e25-1),
                 "upperDifferencePercent": 100*(high/3.8e25-1),
                 "source": "https://arxiv.org/abs/2407.21783", "status": "not_exactly_reconciled",
                 "basis": "Abstract: 3.8e25 FLOPs / 15.6T tokens. Table 3 dimensions; §3.4 context stages.",
                 "explanation": "Full-sequence 8K–128K extension scenarios. Block-diagonal document masks, six-stage token allocation and the publication's exact operation ledger are unavailable; this is a scale check, not an exact match."})
    # GLaM reports forward FLOPs/token, not total training FLOPs. Keep that unit.
    d, f = 8192, 32768
    attention = {"kind": "attention", "hidden_size": d, "num_heads": 128, "head_dim": 128}
    model = {"name": "GLaM 64B/64E", "layers": [
        {"repeat": 32, "modules": [attention, {"kind": "mlp", "hidden_size": d, "intermediate_size": f, "gated": True}]},
        {"repeat": 32, "modules": [attention, {"kind": "moe", "hidden_size": d, "expert_size": f,
                                             "num_experts": 64, "top_k": 2, "gated": False}]}]}
    result = flops_estimate(model, tokens=1024, sequence_length=1024)
    estimate = result["forward"] / 1024
    rows.append({"model": "GLaM 64B/64E", "reported": 180e9, "estimate": estimate,
                 "differencePercent": 100*(estimate/180e9-1), "unit": "forward FLOPs / token",
                 "source": "https://arxiv.org/abs/2112.06905", "status": "not_exactly_reconciled",
                 "basis": "Table 1: 180 GFLOPs/token. Table 4 dimensions; §4: gated dense FFNs and ungated routed FFNs; §5.2: 1,024 tokens.",
                 "explanation": "The Table 4 / §4 reconstruction does not exactly reproduce the rounded 180G inference figure. Expert capacity/drop behavior and the reported operation scope are not fully specified. Do not label this a passing validation or infer a measured training total from it."})
    return {"scope": "Independent published-compute comparisons. A discrepancy is recorded, not fitted away.", "comparisons": rows}


def outputs():
    configs = json.loads((DATA / "model_flops_configs.json").read_text())
    dataset = build_dataset(configs)
    comparisons = reported_comparisons(configs)
    sources = {"files": [
        {"name": name, "language": "python", "code": (ROOT / "_scripts" / name).read_text()}
        for name in ("flops_estimate.py", "build_model_flops.py")
    ]}
    inspector = dict(sources, inputs={entry["id"]: entry for entry in configs["models"]})
    generated = {
        DATA / "compute_sources.json": json.dumps(sources, indent=2, ensure_ascii=False) + "\n",
        # Classic scripts also load inside the blog's opaque-origin sandbox iframe.
        DATA / "model_compute_inspector_data.js": "/* Generated by _scripts/build_model_flops.py. */\n"
            + "(function(root){const data=" + json.dumps(inspector, ensure_ascii=False, separators=(",", ":"))
            + ";if(typeof module==='object'&&module.exports)module.exports=data;else root.ModelComputeInspectorData=data;})(typeof window!=='undefined'?window:globalThis);\n",
        DATA / "model_flops_data.json": json.dumps(dataset, indent=2, allow_nan=False)+"\n",
        DATA / "model_flops_data.js": "/* Generated by _scripts/build_model_flops.py; edit model_flops_configs.json. */\n"
            + "(function(root){const data=" + json.dumps(dataset, ensure_ascii=False, separators=(",", ":"))
            + ";if(typeof module==='object'&&module.exports)module.exports=data;else root.ModelFlopsData=data;})(typeof window!=='undefined'?window:globalThis);\n",
        DATA / "model_flops_validation.json": json.dumps(comparisons, indent=2, allow_nan=False)+"\n",
    }
    for entry in configs["models"]:
        generated[DATA / "compute_inputs" / (entry["id"] + ".json")] = json.dumps(entry, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stale = []
    for path, payload in outputs().items():
        if args.check:
            if not path.exists() or path.read_text() != payload:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload)
    if stale:
        parser.exit(1, "Stale generated compute data: " + ", ".join(stale) + "\n")
    print("Compute datasets are current." if args.check else "Built compute datasets and reported-compute comparisons.")


if __name__ == "__main__":
    main()
