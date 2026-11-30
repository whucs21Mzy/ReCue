"""Run ReCue on an image, video, or JSON request manifest."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--video", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--kv-capacity", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not args.manifest and not args.prompt:
        parser.error("--prompt is required with --image or --video")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch

    from .generate import ReCue
    from .media import Inputs

    torch.set_num_threads(2)
    torch.manual_seed(123)
    model = str(args.model.expanduser().resolve(strict=True))
    if args.manifest:
        raw = json.loads(args.manifest.read_text())
        cases = raw["cases"] if isinstance(raw, dict) else raw
        base = args.manifest.resolve().parent
        for case in cases:
            for key in ["image", "video", "prepared_inputs"]:
                if case.get(key):
                    path = Path(case[key]).expanduser()
                    case[key] = str((base / path).resolve() if not path.is_absolute() else path)
    else:
        key = "image" if args.image else "video"
        path = getattr(args, key).expanduser().resolve(strict=True)
        cases = [dict(id="request", prompt=args.prompt, **{key: str(path)})]
    if not cases:
        parser.error("Empty request manifest")
    prepare = Inputs(model)
    generator = ReCue(model, kv_capacity=args.kv_capacity)
    first = prepare(cases[0])
    generator.generate(first, min(16, args.max_new_tokens))
    args.output.mkdir(parents=True)
    rows = []
    with (args.output / "requests.jsonl").open("w") as output:
        for i, case in enumerate(cases):
            result = generator.generate(first if i == 0 else prepare(case), args.max_new_tokens)
            result.update(
                id=case.get("id", str(i)),
                text=generator.tokenizer.decode(result["output_ids"], skip_special_tokens=True),
            )
            rows.append(result)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            print(
                json.dumps(
                    {k: result[k] for k in ["id", "text", "mat", "decode_tok_s"]},
                    ensure_ascii=False,
                ),
                flush=True,
            )
    total_tokens = sum(len(row["output_ids"]) for row in rows)
    summary = dict(
        model=model,
        profile=generator.assets["key"],
        requests=len(rows),
        generated_tokens=total_tokens,
        decode_tok_s=total_tokens / sum(row["decode_seconds"] for row in rows),
        mat=total_tokens / sum(row["rounds"] for row in rows),
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
