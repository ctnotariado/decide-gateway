import io
import math
import unittest
from contextlib import redirect_stdout
from threading import Barrier
from unittest.mock import patch

from scripts import probe


def response(probabilities, sampled):
    entries = [
        {"token": f"token_id:{token}", "logprob": math.log(p)}
        for token, p in probabilities.items()
    ]
    step = {"token": f"token_id:{sampled}", "top_logprobs": entries}
    return {
        "choices": [{"logprobs": {"content": [step]}, "message": {"content": "7"}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 1},
    }


class ProbeTest(unittest.TestCase):
    def test_outside_token_is_excluded_without_renormalizing(self):
        data = response({7: 0.9, 15: 0.09999999, 23: 1e-8}, 7)
        scores, mass, sampled = probe.extract(data, {"A": 15, "B": 23})
        self.assertAlmostEqual(mass, 0.1)
        self.assertAlmostEqual(scores["B"], math.log(1e-8))
        self.assertIsNone(sampled)

    def test_missing_label_fails(self):
        with self.assertRaisesRegex(ValueError, "token_id:42"):
            probe.extract(response({3: 1}, 3), {"A": 3, "B": 42})

    def test_multi_token_label_fails(self):
        with (
            patch.object(probe, "post", return_value={"tokens": [1, 2]}),
            self.assertRaisesRegex(ValueError, "token único"),
        ):
            probe.tokenize("http://test", "qwen4")

    def test_full_probe(self):
        ids = dict(zip("ABCD", [81, 99, 3, 10]))
        overlap = Barrier(2, timeout=3)
        seen = []

        def fake_post(url, payload):
            self.assertEqual(payload["model"], "qwen4")
            if url.endswith("/tokenize"):
                self.assertFalse(payload["add_special_tokens"])
                return {"tokens": [ids[payload["prompt"]]]}
            self.assertTrue(url.endswith("/v1/chat/completions"))
            self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
            if "logprobs" not in payload:
                overlap.wait()
                return {
                    "choices": [{"message": {"content": "Hola"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            self.assertEqual(payload["max_tokens"], 1)
            self.assertEqual(payload["logprob_token_ids"], list(ids.values()))
            self.assertTrue(payload["return_tokens_as_token_ids"])
            self.assertNotIn("allowed_token_ids", payload)
            text = payload["messages"][0]["content"]
            seen.append(text)
            if len(seen) == 9:
                overlap.wait()
            winner = next(
                (ids[k] for k, case in probe.CASES.items() if case in text), 7
            )
            probs = dict.fromkeys(ids.values(), 0.01)
            probs[winner] = 0.95
            return response(probs, winner)

        with patch.object(probe, "post", fake_post), redirect_stdout(io.StringIO()):
            probe.run("http://test", "qwen4")
        self.assertEqual(len(seen), 9)
        self.assertEqual(seen[5:8], [seen[5]] * 3)
