# Routing-trace extraction

`extract_mixtral_traces.py` extracts model-selected Top-2 expert routes from Mixtral inference on Alpaca prompts. The simulator replays the [fixed routing bank](../simulator/data/mixtral_traces.jsonl) with the Python standard library and does not load the model. Extraction is an optional, separate CUDA workload for creating a new routing bank.

## Environment and command

Run these commands from the repository root. Use a CUDA allocation with sufficient GPU memory and a separate environment for the optional dependencies:

```bash
python3 -m venv ../orbital_moe_extraction_env
. ../orbital_moe_extraction_env/bin/activate
python -m pip install --upgrade pip
python -m pip install -r trace_extraction/requirements.txt
```

The fixed bank records `cmarkea/Mixtral-8x7B-Instruct-v0.1-4bit` in every template. Pass that model identifier explicitly; the parser's default is `mistralai/Mixtral-8x7B-Instruct-v0.1`.

```bash
python trace_extraction/extract_mixtral_traces.py \
  --model-id cmarkea/Mixtral-8x7B-Instruct-v0.1-4bit \
  --dataset tatsu-lab/alpaca \
  --dataset-split train \
  --prompts-per-class 8 \
  --decode-budgets 16,64,128 \
  --prefill-microbatch 32 \
  --prefill-pair-groups 1 \
  --max-context 1024 \
  --seed 7 \
  --output ../orbital_moe_traces/mixtral_traces.jsonl
```

The command writes a trace file and a metadata sidecar. Check checkpoint, dependency, and GPU compatibility in the extraction environment. The dependency bounds do not establish support for every package combination or hardware platform. Keep the exact command and checkpoint, tokenizer, and dataset version identifiers with a new bank: the sidecar records selected settings and package versions, but does not capture all of this provenance.

## Supported settings

| Setting | Requirement or meaning |
| --- | --- |
| `--model-id` | Use a compatible Mixtral checkpoint with 32 layers, eight experts per layer, Top-2 routing, and hidden size 4,096 for the supplied replay schema. |
| `--prompts-per-class` | Positive integer; the default is eight prompts in each of three classes. |
| `--prefill-microbatch` | Positive integer; the default is 32 tokens. |
| `--prefill-pair-groups` | Must be 1. The replay schema uses one dominant expert pair per layer and microbatch. |
| `--max-context` | At least 257, so the long prompt class can be constructed. The long class is capped at 1,024 tokens. |
| `--decode-budgets` | Comma-separated, distinct nonnegative integers. Zero produces a prefill-only record. |
| `--local-prompts-jsonl` | Optional local JSONL with `prompt`, `text`, or `instruction` fields; bypasses the dataset download. |
| `--load-in-8bit` | Optional alternative to default 4-bit extraction; checkpoint and GPU compatibility must be checked. |

These checks reject unsupported scalar settings before model loading. They do not validate the availability or compatibility of a remote checkpoint or dataset.

## Workload construction and token counts

With the command above, the extractor loads Alpaca training instructions and inputs, shuffles with seed 7, and selects eight prompts in each short, medium, and long token-length class. It concatenates instructions when needed to fill a class. Text is tokenized directly without a chat template.

Prefill uses groups of up to 32 tokens. At each layer, one dominant observed ordered Top-2 expert pair represents the group, with the entire group token count assigned to that pair. This preserves token quantity while approximating routing diversity within a group. Every prefill group traverses all 32 layers before the next group. Decode records the pair separately for each token and layer. Activation payloads assume two bytes per element, giving 8,192 bytes per represented token.

In this format, `decode_tokens` is the number of cached model forward passes after prefill. Prefill produces the first next-token prediction. The extractor feeds that predicted token into the first cached pass, then feeds each subsequent prediction into the next pass. `generated_token_ids` records these input tokens, one per recorded decode pass. A budget of N therefore produces N decode groups, each with 32 layer stages; the prediction from the final pass is not included in that field.

This convention defines the fixed replay workload. It differs from the usual work needed to emit N output tokens, which is prefill followed by N−1 cached passes. Simulator completion covers all prescribed replay stages and is not an end-user emitted-token latency measurement. Fixed budgets continue after EOS, and generated text is not evaluated for quality.

## Fixed replay bank and provenance

The bundled bank contains 72 templates, 333 prefill groups, 4,992 one-token decode groups, and 170,400 represented layer stages. Its SHA-256 is:

```text
ce1909e812873ac3f0de87dae1c0bbf196add945b8fa298696123aa0a4c41513
```

The simulator validates model shape, group ordering, layer coverage, Top-2 identities, and token/payload accounting before execution. The exact bundled bytes define the matched replay input for the experiment plan.

The original extraction metadata sidecar is not included with this bank. Its records establish the model identifier, quantization label, prompt and decode counts, and routing stages; they do not establish the original checkpoint/tokenizer version identifiers, dataset revision, package versions, or GPU environment. Fresh extraction can depend on these settings. The command describes the workload and parameters but does not establish bit-for-bit regeneration of the bundled bank. Treat a newly extracted bank as a separate input and create corresponding configuration, input, and source bindings before using it in an experiment.

## CPU contract check

The helper-to-parser contract can be checked without installing the optional model dependencies:

```bash
python3 -B simulator/tests/test_trace_extraction_contract.py
```

This check covers argument validation and actual helper output passed through the simulator's trace reader. It does not run model inference, download a checkpoint, or establish GPU extraction compatibility.
