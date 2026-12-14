#!/usr/bin/env python3
"""Generate single-turn Japanese SFT data with LLM-jp 4 Instruct."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
from zoneinfo import ZoneInfo


MODEL = "llm-jp/llm-jp-4-8b-instruct"
SYSTEM = "あなたは日本語でやり取りするAIアシスタントです。ユーザーの質問や依頼に丁寧かつ具体的に答えてください。"
ANSWER_SYSTEM = SYSTEM + " 形式や分量の指定がない場合は、要点を絞り、おおむね300字以内で答えてください。"
USER_HEADER = "<|start|>user<|message|>"
ASSISTANT_HEADER = "<|start|>assistant"
FINAL_HEADER = "<|channel|>final<|message|>"
CONTROL = re.compile(r"<\|[^\n]*?\|>|\ufffd")
KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
TRAILING_ROLE = re.compile(r"(?:^|\n)\s*(?:assistant|final|アシスタント)\s*$", re.IGNORECASE)
SENTENCE_END = ("。", "？", "！", "?", "!", ".")


def normalized(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).casefold()


def generate(model, tokenizer, prompts, max_tokens, temperature, stops):
    inputs = tokenizer(prompts, add_special_tokens=False, padding=True,
                       return_tensors="pt").to(model.device)
    sequences = model.generate(
        **inputs, do_sample=True, temperature=temperature, top_p=0.95,
        repetition_penalty=1.05, max_new_tokens=max_tokens,
        eos_token_id=list(stops), pad_token_id=tokenizer.pad_token_id,
    )
    width = inputs.input_ids.shape[1]
    for tokens in sequences[:, width:].tolist():
        for pos, token in enumerate(tokens):
            if token in stops:
                yield tokenizer.decode(tokens[:pos], skip_special_tokens=False), token
                break
        else:
            yield "", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, help="Hub ID or local model snapshot")
    parser.add_argument("--revision", help="Hub revision or commit SHA")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-instruction-tokens", type=int, default=192)
    parser.add_argument("--max-answer-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conversation-date", default=datetime.now(ZoneInfo("Asia/Tokyo")).date().isoformat(),
                        help="date rendered in the model's chat template (YYYY-MM-DD)")
    args = parser.parse_args()
    if args.count < 2 or min(args.batch_size, args.max_instruction_tokens, args.max_answer_tokens) < 1:
        parser.error("count must be at least 2 and batch size and token limits must be positive")
    if args.output.exists():
        parser.error(f"output directory already exists: {args.output}")
    try:
        args.conversation_date = datetime.strptime(args.conversation_date, "%Y-%m-%d").date().isoformat()
    except ValueError:
        parser.error("conversation date must be YYYY-MM-DD")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("a CUDA GPU with BF16 support is required")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def render(instruction, *, answer=False):
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": ANSWER_SYSTEM if answer else SYSTEM},
             {"role": "user", "content": instruction}],
            tokenize=False, add_generation_prompt=answer,
            conversation_start_date=args.conversation_date,
        )

    empty_user = render("")
    if not empty_user.endswith(USER_HEADER + "<|end|>") or not render("", answer=True).endswith(ASSISTANT_HEADER):
        parser.error("model must use the LLM-jp 4 Harmony chat template")
    instruction_prefix = empty_user.removesuffix("<|end|>")
    end, returned, start = (
        tokenizer.convert_tokens_to_ids(marker) for marker in ("<|end|>", "<|return|>", "<|start|>")
    )
    channel = tokenizer.convert_tokens_to_ids("<|channel|>")
    message = tokenizer.convert_tokens_to_ids("<|message|>")
    instruction_stops = (end, returned, start, channel, message)
    if len(set(instruction_stops)) != 5 or None in instruction_stops:
        parser.error("model must provide distinct Harmony control tokens")

    print(f"Loading {args.model} in BF16 on {torch.cuda.get_device_name()}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16,
        attn_implementation="sdpa", use_safetensors=True,
    ).to("cuda").eval()

    rows, seen, rejected = [], set(), Counter()
    attempts = 0
    while len(rows) < args.count and attempts < args.count * 8:
        size = min(args.batch_size, args.count * 8 - attempts)
        attempts += size
        pending = {}
        for raw, stop in generate(model, tokenizer, [instruction_prefix] * size,
                                  args.max_instruction_tokens, 0.9, instruction_stops):
            instruction = TRAILING_ROLE.sub("", raw).strip() if stop in (channel, message) else raw.strip()
            key = normalized(instruction)
            complete = stop == end or (stop in instruction_stops and instruction.endswith(SENTENCE_END))
            if not complete or len(key) < 8 or not KANA.search(instruction) or CONTROL.search(instruction):
                rejected["instruction_format_or_language"] += 1
            elif key in seen or key in pending:
                rejected["duplicate_instruction"] += 1
            else:
                pending[key] = instruction

        if pending:
            # Prime the visible final-answer channel used by the non-thinking model.
            prompts = [render(instruction, answer=True) + FINAL_HEADER for instruction in pending.values()]
            outputs = generate(model, tokenizer, prompts, args.max_answer_tokens, 0.7,
                               (returned, end, start, channel, message))
            for (key, instruction), (raw, stop) in zip(pending.items(), outputs, strict=True):
                answer = raw.strip()
                if stop is None:
                    rejected["answer_token_limit"] += 1
                    continue
                complete = stop == returned or (stop == end and answer.endswith(SENTENCE_END + ("```",)))
                if not complete or not KANA.search(answer) or CONTROL.search(answer):
                    rejected["answer_format_or_language"] += 1
                    continue
                if len(rows) == args.count:
                    rejected["above_target"] += 1
                    continue
                seen.add(key)
                rows.append({
                    "id": hashlib.sha256(key.encode()).hexdigest(),
                    "conversations": [
                        {"role": "user", "content": instruction},
                        {"role": "assistant", "content": answer},
                    ],
                })
        print(f"Accepted {len(rows)}/{args.count} from {attempts} candidates ({dict(rejected)})", flush=True)

    random.Random(args.seed).shuffle(rows)
    valid_size = max(1, round(len(rows) * 0.1)) if len(rows) > 1 else 0
    args.output.mkdir(parents=True)
    for name, split in (("validation", rows[:valid_size]), ("train", rows[valid_size:])):
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in split:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {
        **vars(args), "output": str(args.output), "system_prompt": SYSTEM,
        "answer_system_prompt": ANSWER_SYSTEM,
        "input_temperature": 0.9, "answer_temperature": 0.7,
        "top_p": 0.95, "repetition_penalty": 1.05,
        "candidates": attempts, "accepted": len(rows), "rejected": dict(rejected),
        "train": len(rows) - valid_size, "validation": valid_size,
        "gpu": torch.cuda.get_device_name(), "dtype": "bfloat16",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "resolved_revision": getattr(model.config, "_commit_hash", None) or args.revision,
    }
    (args.output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if len(rows) == args.count else 2


if __name__ == "__main__":
    raise SystemExit(main())
