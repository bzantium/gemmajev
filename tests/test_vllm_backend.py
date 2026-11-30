"""Guard candidate identity and raw-logit semantics at the HTTP boundary."""

import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from gemmajev.vllm_backend import VLLMGameEngine


class VLLMTransportTest(unittest.TestCase):
    def setUp(self):
        self.engine = VLLMGameEngine.__new__(VLLMGameEngine)
        self.engine.url = "http://127.0.0.1:8000/classify"
        self.engine.model = "gemmajev"
        self.engine.headers = {"Content-Type": "application/json"}
        self.encoded = dict(
            tokens=np.array([[[2, 10, 0], [2, 20, 21]], [[2, 30, 0], [2, 30, 0]]]),
            lengths=np.array([[2, 3], [2, 2]]),
            candidate_mask=np.array([[True, True], [True, False]]),
        )

    def test_raw_scores_keep_candidate_identity_and_skip_padding(self):
        data = [
            {"index": 2, "probs": [-3.0]},
            {"index": 0, "probs": [4.0]},
            {"index": 1, "probs": [1.0]},
        ]
        with patch(
            "gemmajev.vllm_backend.urlopen",
            return_value=io.StringIO(json.dumps({"data": data})),
        ) as send:
            scores = self.engine.score(self.encoded)
        request = send.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload["input"], [[2, 10], [2, 20, 21], [2, 30]])
        self.assertIs(payload["use_activation"], False)
        np.testing.assert_array_equal(scores, [[4.0, 1.0], [-3.0, -np.inf]])

    def test_rejects_ambiguous_indices_or_wrong_head(self):
        for data in [
            [{"index": 0, "probs": [1.0]}] * 3,
            [{"index": i, "probs": [0.5, 0.5]} for i in range(3)],
            [{"index": i, "probs": [float("nan")]} for i in range(3)],
        ]:
            with self.subTest(data=data):
                with patch(
                    "gemmajev.vllm_backend.urlopen",
                    return_value=io.StringIO(json.dumps({"data": data})),
                ):
                    with self.assertRaises(ValueError):
                        self.engine.score(self.encoded)

    def test_http_errors_keep_the_server_message(self):
        from urllib.error import HTTPError

        error = HTTPError(
            self.engine.url, 400, "Bad Request", {}, io.BytesIO(b'{"message": "too long"}')
        )
        with patch("gemmajev.vllm_backend.urlopen", side_effect=error):
            with self.assertRaisesRegex(ValueError, "too long"):
                self.engine.score(self.encoded)


class VLLMPredictTest(unittest.TestCase):
    def test_predict_normalizes_each_question_over_its_own_candidates(self):
        engine = VLLMGameEngine.__new__(VLLMGameEngine)
        engine.config = {"max_length": 512}
        engine.tokenizer = object()
        rows = [("choice", ["north", "east", "south", "west"]), ("boolean", ["false", "true"])]

        def fake_row(state, question):
            kind = question["type"]
            keys = dict(rows)[kind]
            return dict(candidates=keys), keys

        def fake_encode(batch, tokenizer, max_length):
            mask = np.array([[True] * 4, [True, True, False, False]])
            return dict(candidate_mask=mask)

        scores = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, -np.inf, -np.inf]])
        request = {
            "states": [
                {
                    "id": "s",
                    "state": {},
                    "questions": {"move": {"type": "choice"}, "open": {"type": "boolean"}},
                }
            ]
        }
        with (
            patch("gemmajev.vllm_backend.decision_row", side_effect=fake_row),
            patch("gemmajev.vllm_backend.encode_compact_games", side_effect=fake_encode),
            patch.object(VLLMGameEngine, "score", return_value=scores),
        ):
            out = engine.predict(request)
        answers = out["states"][0]["answers"]
        move = answers["move"]["probabilities"]
        self.assertAlmostEqual(sum(move.values()), 1.0)
        self.assertGreater(move["north"], move["east"])
        self.assertAlmostEqual(answers["open"]["probabilities"]["true"], 1 / (1 + np.exp(-1.0)))
        self.assertEqual(out["execution"], {"forward_passes": 1, "network_model_calls": 1})


if __name__ == "__main__":
    unittest.main()
