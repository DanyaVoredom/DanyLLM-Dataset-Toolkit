import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from copy import deepcopy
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


def dedup_key(row):
    """Canonicalize validated call references without changing output data."""
    canonical = deepcopy(row)
    ids = {}
    for message in canonical["messages"]:
        for call in message.get("tool_calls", []):
            original = call["id"]
            ids[original] = f"call_{len(ids)}"
            call["id"] = ids[original]
        if message["role"] == "tool":
            message["tool_call_id"] = ids[message["tool_call_id"]]
    return json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def language_matches(row, language):
    if language == "any":
        return True
    text = " ".join(m.get("content") or "" for m in row["messages"]
                    if m["role"] in {"user", "assistant"})
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    script = "CYRILLIC" if language == "ru" else "LATIN"
    return sum(script in unicodedata.name(c, "") for c in letters) / len(letters) >= 0.5


def shingles(row):
    # Keep tool schemas and calls out of fuzzy matching to avoid merging
    # distinct tool examples with similar prose.
    if "tools" in row or any(m["role"] == "tool" or m.get("tool_calls") for m in row["messages"]):
        return set()
    words = re.findall(r"\w+", " ".join(m["role"] + " " + (m.get("content") or "")
                       for m in row["messages"]).casefold())
    if len(words) < 12:
        return set()
    return set(zip(words, words[1:], words[2:]))


def prepare(paths, max_chars=0, language="any", near_threshold=0):
    stats = Counter()
    seen = set()
    rows = []
    fuzzy = []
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
            digest = hashlib.sha256(dedup_key(row).encode()).digest()
            if digest in seen:
                stats["duplicate"] += 1
                continue
            if not language_matches(row, language):
                stats["language_filtered"] += 1
                continue
            if near_threshold:
                grams = shingles(row)
                if grams and any(len(grams & old) / len(grams | old) >= near_threshold for old in fuzzy):
                    stats["near_duplicate"] += 1
                    continue
                if grams:
                    fuzzy.append(grams)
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
    p.add_argument("--language", choices=["any", "ru", "en"], default="any")
    p.add_argument("--near-threshold", type=float, default=0,
                   help="Optional trigram Jaccard threshold; quadratic runtime")
    p.add_argument("--version", action="version", version="0.2.0-beta")
    a = p.parse_args()
    if not 0 <= a.eval_ratio < 1 or a.max_chars < 0 or not 0 <= a.near_threshold <= 1:
        p.error("invalid ratio or character limit")
    rows, stats = prepare(a.inputs, a.max_chars, a.language, a.near_threshold)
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
