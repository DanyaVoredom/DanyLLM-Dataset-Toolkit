import json
import tempfile
import unittest
from pathlib import Path
from toolkit import normalize, prepare


class ToolkitTests(unittest.TestCase):
    def test_sharegpt(self):
        row = {"conversations": [{"from": "human", "value": "Привет"}, {"from": "gpt", "value": "Привет!"}]}
        self.assertEqual(normalize(row)["messages"][0]["role"], "user")

    def test_dedup(self):
        row = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.jsonl"
            p.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\ninvalid\n")
            rows, stats = prepare([p])
        self.assertEqual(len(rows), 1)
        self.assertEqual(stats["duplicate"], 1)
        self.assertEqual(stats["invalid"], 1)

    def test_orphan(self):
        with self.assertRaises(ValueError):
            normalize({"messages": [{"role": "tool", "content": "ok", "tool_call_id": "x"}]})

    def test_tool_roundtrip(self):
        row = {"messages": [
            {"role": "user", "content": "time"},
            {"role": "assistant", "tool_calls": [{"id": "x", "type": "function", "function": {"name": "clock", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "x", "content": "12"},
            {"role": "assistant", "content": "12"},
        ]}
        self.assertEqual(normalize(row), row)

    def test_language_and_shingles(self):
        from toolkit import language_matches, shingles
        row = {"messages": [{"role":"user","content":"Привет как дела сегодня"}, {"role":"assistant","content":"Сегодня всё хорошо и я могу помочь тебе с вопросом"}]}
        self.assertTrue(language_matches(row, "ru"))
        self.assertFalse(language_matches(row, "en"))
        self.assertTrue(shingles(row))


    def test_tool_id_dedup_preserves_original_and_links(self):
        from copy import deepcopy
        from toolkit import dedup_key
        row = {"messages": [
            {"role": "user", "content": "Calculate"},
            {"role": "assistant", "tool_calls": [
                {"id": "random-a", "type": "function", "function": {"name": "calc", "arguments": "{}"}},
                {"id": "random-b", "type": "function", "function": {"name": "calc", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "random-b", "content": "2"},
            {"role": "tool", "tool_call_id": "random-a", "content": "1"},
            {"role": "assistant", "content": "Done"},
        ]}
        other = deepcopy(row)
        for call in other["messages"][1]["tool_calls"]:
            call["id"] += "-new"
        for msg in other["messages"][2:4]:
            msg["tool_call_id"] += "-new"
        changed = deepcopy(other)
        changed["messages"][2]["tool_call_id"], changed["messages"][3]["tool_call_id"] = (
            changed["messages"][3]["tool_call_id"], changed["messages"][2]["tool_call_id"])
        self.assertNotEqual(dedup_key(row), dedup_key(changed))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.jsonl"
            p.write_text("\n".join(json.dumps(x) for x in (row, other, changed)))
            for threshold in (0, 0.85):
                rows, stats = prepare([p], near_threshold=threshold)
                self.assertEqual(rows, [row, changed])
                self.assertEqual(stats["duplicate"], 1)
