#!/usr/bin/env python3
"""Extract Mixtral 8x7B Top-2 routing traces using a CUDA model allocation.

The script loads the selected checkpoint with the requested quantization
settings and records routing decisions. Trace replay uses the resulting
records without loading the model.

Prefill tokens are divided into microbatches of up to 32 tokens by default.
The dominant observed Top-2 pair at each layer represents the microbatch's
expert service. The replay schema requires one retained pair per layer and
microbatch. Decode routing is recorded for each token and layer.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Dict, List, Tuple, Iterable

def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="mistralai/Mixtral-8x7B-Instruct-v0.1")
    ap.add_argument("--output", default="data/mixtral_traces.jsonl")
    ap.add_argument("--dataset", default="tatsu-lab/alpaca")
    ap.add_argument("--dataset-split", default="train")
    ap.add_argument("--local-prompts-jsonl", default=None,
                    help="Optional JSONL with a prompt or text field; bypasses datasets download.")
    ap.add_argument("--prompts-per-class", type=int, default=8)
    ap.add_argument("--decode-budgets", default="16,64,128")
    ap.add_argument("--prefill-microbatch", type=int, default=32)
    ap.add_argument("--prefill-pair-groups", type=int, default=1,
                    help="Retained top-2 pairs per layer/microbatch. Only 1 is supported by the replay schema.")
    ap.add_argument("--max-context", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--load-in-8bit", action="store_true",
                    help="Use 8-bit instead of default 4-bit; requires sufficient GPU memory.")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args(argv)
    if args.prompts_per_class <= 0:
        ap.error("--prompts-per-class must be positive")
    if args.prefill_microbatch <= 0:
        ap.error("--prefill-microbatch must be positive")
    if args.prefill_pair_groups != 1:
        ap.error("--prefill-pair-groups must be 1 for the replay schema")
    if args.max_context < 257:
        ap.error("--max-context must be at least 257 to construct the long prompt class")
    try:
        budgets = [int(value) for value in args.decode_budgets.split(",")]
    except ValueError:
        ap.error("--decode-budgets must be a comma-separated list of nonnegative integers")
    if any(value < 0 for value in budgets) or len(set(budgets)) != len(budgets):
        ap.error("--decode-budgets must contain distinct nonnegative integers")
    return args


def load_prompt_pool(args) -> List[str]:
    if args.local_prompts_jsonl:
        prompts = []
        with open(args.local_prompts_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                text = obj.get("prompt") or obj.get("text") or obj.get("instruction")
                if text:
                    prompts.append(str(text))
        if not prompts:
            raise ValueError("No prompt/text/instruction fields found in local JSONL")
        return prompts

    from datasets import load_dataset
    ds = load_dataset(args.dataset, split=args.dataset_split)
    prompts = []
    for item in ds:
        if "instruction" in item:
            text = str(item.get("instruction", "")).strip()
            inp = str(item.get("input", "")).strip()
            if inp:
                text += "\n\nInput:\n" + inp
        else:
            text = str(item.get("prompt") or item.get("text") or "").strip()
        if text:
            prompts.append(text)
    return prompts


def build_controlled_prompts(tokenizer, pool: List[str], per_class: int, max_context: int, seed: int):
    rng = random.Random(seed)
    ranges = {"short": (16, 64), "medium": (65, 256), "long": (257, min(1024, max_context))}
    outputs: Dict[str, List[str]] = {k: [] for k in ranges}
    shuffled = list(pool)
    rng.shuffle(shuffled)

    def token_len(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    # First use naturally matching prompts.
    for text in shuffled:
        n = token_len(text)
        for cls, (lo, hi) in ranges.items():
            if lo <= n <= hi and len(outputs[cls]) < per_class:
                outputs[cls].append(text)
                break
        if all(len(v) >= per_class for v in outputs.values()):
            break

    # Construct missing medium/long prompts by concatenating real public
    # instructions. This is the "hybrid" workload: real text with controlled
    # length classes.
    for cls, (lo, hi) in ranges.items():
        attempts = 0
        while len(outputs[cls]) < per_class and attempts < 10_000:
            attempts += 1
            parts, length = [], 0
            while length < lo:
                parts.append(rng.choice(pool))
                candidate = "\n\n---\n\n".join(parts)
                ids = tokenizer(candidate, add_special_tokens=False)["input_ids"]
                length = len(ids)
                if length > hi:
                    ids = ids[:hi]
                    candidate = tokenizer.decode(ids, skip_special_tokens=True)
                    length = len(ids)
                    break
            if lo <= length <= hi:
                outputs[cls].append(candidate)
        if len(outputs[cls]) < per_class:
            raise RuntimeError(f"Could not construct enough {cls} prompts")
    return outputs


def get_router_logits(outputs):
    router = getattr(outputs, "router_logits", None)
    if router is None:
        router = getattr(outputs, "aux_loss", None)  # never expected; clearer error below
        raise RuntimeError(
            "Model output did not expose router_logits. Ensure a recent Transformers version "
            "and call the Mixtral model with output_router_logits=True."
        )
    return router


def layer_top2(router_logits, num_experts: int = 8):
    import torch

    result = []
    for logits in router_logits:
        # Transformers versions may return [tokens, experts] or [batch,tokens,experts].
        if logits.dim() == 3:
            logits = logits.reshape(-1, logits.shape[-1])
        probs = torch.softmax(logits.float(), dim=-1)
        weights, ids = torch.topk(probs, k=2, dim=-1)
        result.append((ids.cpu(), weights.cpu()))
    return result


def prefill_stages(layer_routes, prompt_tokens: int, microbatch: int, hidden_size: int, bytes_per: int,
                    max_pair_groups: int = 1):
    if microbatch <= 0:
        raise ValueError("Prefill microbatch size must be positive")
    if max_pair_groups != 1:
        raise ValueError("The replay schema supports one dominant pair per layer/microbatch")
    stages = []
    for layer_id, (ids, weights) in enumerate(layer_routes):
        ids = ids[:prompt_tokens]
        weights = weights[:prompt_tokens]
        for mb_idx, start in enumerate(range(0, prompt_tokens, microbatch)):
            end = min(prompt_tokens, start + microbatch)
            groups = defaultdict(lambda: {"count": 0, "w": [0.0, 0.0]})
            for i in range(start, end):
                pair = (int(ids[i, 0]), int(ids[i, 1]))
                groups[pair]["count"] += 1
                groups[pair]["w"][0] += float(weights[i, 0])
                groups[pair]["w"][1] += float(weights[i, 1])
            ranked = sorted(groups.items(), key=lambda kv: kv[1]["count"], reverse=True)
            retained = ranked[:max(1, max_pair_groups)]
            for group_idx, (pair, data) in enumerate(retained):
                original_count = data["count"]
                # With one retained group, assign the full microbatch workload
                # to the dominant observed pair. With multiple groups, preserve each
                # group's measured token count.
                count = (end - start) if max_pair_groups == 1 else original_count
                stages.append({
                    "phase": "prefill", "layer_id": layer_id,
                    "expert_ids": list(pair),
                    "gate_weights": [data["w"][0] / original_count, data["w"][1] / original_count],
                    "token_count": count,
                    "hidden_state_bytes": count * hidden_size * bytes_per,
                    "microbatch_index": mb_idx,
                    "pair_group_index": group_idx,
                    "dominant_pair_approximation": max_pair_groups == 1,
                })
    # The simulator processes pair groups sequentially. Preserve the
    # execution order by microbatch, then layer, then pair group.
    stages.sort(key=lambda s: (s["microbatch_index"], s["layer_id"], s["pair_group_index"]))
    return stages


def decode_stages(layer_routes_by_token, hidden_size: int, bytes_per: int):
    stages = []
    for token_idx, layer_routes in enumerate(layer_routes_by_token):
        for layer_id, (ids, weights) in enumerate(layer_routes):
            stages.append({
                "phase": "decode", "layer_id": layer_id,
                "expert_ids": [int(ids[0, 0]), int(ids[0, 1])],
                "gate_weights": [float(weights[0, 0]), float(weights[0, 1])],
                "token_count": 1,
                "hidden_state_bytes": hidden_size * bytes_per,
                "token_index": token_idx,
            })
    return stages


def main():
    args = parse_args()
    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Mixtral trace extraction")

    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.load_in_8bit:
        quant = BitsAndBytesConfig(load_in_8bit=True)
    else:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    print(f"Loading {args.model_id} with {'8-bit' if args.load_in_8bit else '4-bit'} quantization")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map="auto",
        quantization_config=quant,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()
    model.config.output_router_logits = True

    pool = load_prompt_pool(args)
    prompts = build_controlled_prompts(tokenizer, pool, args.prompts_per_class, args.max_context, args.seed)
    budgets = sorted(int(x) for x in args.decode_budgets.split(","))
    max_budget = max(budgets)
    hidden_size = int(model.config.hidden_size)
    bytes_per = 2  # BF16 activation representation used by the network model.

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    trace_count = 0
    with output.open("w", encoding="utf-8") as f, torch.inference_mode():
        for cls, class_prompts in prompts.items():
            for prompt_idx, prompt in enumerate(class_prompts):
                enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.max_context)
                input_ids = enc["input_ids"].to(model.device)
                attention_mask = enc["attention_mask"].to(model.device)
                prompt_tokens = int(input_ids.shape[1])
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=True,
                    output_router_logits=True,
                    return_dict=True,
                )
                prefill_routes = layer_top2(get_router_logits(outputs))
                prefill = prefill_stages(
                    prefill_routes, prompt_tokens, args.prefill_microbatch, hidden_size, bytes_per,
                    max_pair_groups=args.prefill_pair_groups,
                )
                past = outputs.past_key_values
                next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
                decode_routes = []
                generated_ids = []
                for token_idx in range(max_budget):
                    step_out = model(
                        input_ids=next_token,
                        past_key_values=past,
                        use_cache=True,
                        output_router_logits=True,
                        return_dict=True,
                    )
                    decode_routes.append(layer_top2(get_router_logits(step_out)))
                    generated_ids.append(int(next_token.item()))
                    past = step_out.past_key_values
                    next_token = torch.argmax(step_out.logits[:, -1, :], dim=-1, keepdim=True)
                    # Keep extracting fixed-budget traces even after EOS by
                    # feeding the model's own next token. This avoids a biased
                    # absence of long-output traces; the generated text is not
                    # used for quality evaluation.

                decode_all = decode_stages(decode_routes, hidden_size, bytes_per)
                for budget in budgets:
                    stages = prefill + [s for s in decode_all if s["token_index"] < budget]
                    obj = {
                        "trace_id": f"mixtral-{cls}-{prompt_idx}-d{budget}",
                        "workload_class": cls,
                        "prompt_tokens": prompt_tokens,
                        "decode_tokens": budget,
                        "quantized_trace_extraction": "8bit" if args.load_in_8bit else "4bit_nf4",
                        "model_id": args.model_id,
                        "generated_token_ids": generated_ids[:budget],
                        "stages": stages,
                    }
                    f.write(json.dumps(obj) + "\n")
                    trace_count += 1
                print(f"[{cls} {prompt_idx + 1}/{len(class_prompts)}] prompt={prompt_tokens} tokens; traces={trace_count}")
    metadata = {
        "model_id": args.model_id,
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "quantization": "8bit" if args.load_in_8bit else "4bit_nf4",
        "prompts_per_class": args.prompts_per_class,
        "decode_budgets": budgets,
        "prefill_microbatch": args.prefill_microbatch,
        "prefill_pair_groups": args.prefill_pair_groups,
        "hidden_size": hidden_size,
        "bytes_per_activation_element": bytes_per,
        "trace_count": trace_count,
        "seed": args.seed,
    }
    metadata_path = output.with_suffix(output.suffix + ".metadata.json")
    with metadata_path.open("w", encoding="utf-8") as mf:
        json.dump(metadata, mf, indent=2)
    print(f"Wrote {trace_count} real Mixtral routing traces to {output}")
    print(f"Wrote extraction metadata to {metadata_path}")


if __name__ == "__main__":
    main()
