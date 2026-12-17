import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


def load(path):
    with open(path, encoding="utf-8") as f:
        if Path(path).suffix == ".jsonl":
            for line in f:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError:
                        yield None
        else:
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("JSON input must be an array")
            yield from data


def normalize(row):
    if not isinstance(row, dict):
        raise ValueError("record")
    messages = row.get("messages")
    if messages is None:
        roles = {"human": "user", "gpt": "assistant", "system": "system"}
        messages = [{"role": roles.get(m["from"], m["from"]), "content": m["value"]}
                    for m in row["conversations"]]
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages")
    pending = set()
    seen = set()
    for m in messages:
        role = m["role"]
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("role")
        if pending and role != "tool":
            raise ValueError("unanswered tool calls")
        calls = m.get("tool_calls", [])
        if not isinstance(calls, list) or (calls and role != "assistant"):
            raise ValueError("tool calls")
        if not isinstance(m.get("content"), str) and not (calls and m.get("content") is None):
            raise ValueError("content")
        for call in calls:
            cid = call["id"]
            fn = call["function"]
            if not isinstance(cid, str) or not cid or cid in seen:
                raise ValueError("tool id")
            if call.get("type") != "function" or not isinstance(fn["name"], str) or not fn["name"]:
                raise ValueError("function")
            if not isinstance(json.loads(fn["arguments"]), dict):
                raise ValueError("arguments")
            seen.add(cid)
            pending.add(cid)
        if role == "tool":
            cid = m["tool_call_id"]
            if cid not in pending:
                raise ValueError("orphan tool result")
            pending.remove(cid)
    if pending or not any(m["role"] == "user" for m in messages) or not any(m["role"] == "assistant" for m in messages):
        raise ValueError("incomplete conversation")
    result = {"messages": messages}
    if "tools" in row:
        result["tools"] = row["tools"]
    return result


def prepare(paths, max_chars=0):
    stats = Counter()
    seen = set()
    rows = []
    for path in paths:
        for raw in load(path):
            stats["input"] += 1
            try:
                row = normalize(raw)
                canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            except (ValueError, KeyError, TypeError, AttributeError):
                stats["invalid"] += 1
                continue
            if max_chars and len(canonical) > max_chars:
                stats["too_long"] += 1
                continue
            digest = hashlib.sha256(canonical.encode()).digest()
            if digest in seen:
                stats["duplicate"] += 1
                continue
            seen.add(digest)
            rows.append(row)
            stats["accepted"] += 1
    return rows, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--eval-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-chars", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.eval_ratio < 1 or a.max_chars < 0:
        p.error("invalid ratio or character limit")
    rows, stats = prepare(a.inputs, a.max_chars)
    random.Random(a.seed).shuffle(rows)
    n = int(len(rows) * a.eval_ratio)
    a.output.mkdir(parents=True, exist_ok=False)
    for name, split in (("eval", rows[:n]), ("train", rows[n:])):
        with (a.output / (name + ".jsonl")).open("w", encoding="utf-8") as f:
            for row in split:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats[name] = len(split)
    report = json.dumps(stats, indent=2)
    (a.output / "stats.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
