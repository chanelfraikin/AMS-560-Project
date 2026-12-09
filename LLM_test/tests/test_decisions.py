"""Offline tests for the Gemini Decision 1 path.  Run:  python3 -m unittest discover -s tests"""
from __future__ import annotations

import json
import re
import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from cache import ExtractionCache  # noqa: E402
from decision_extractor import MAG_BINS, NOT_STATED, DecisionExtractor, build_questions, to_extraction  # noqa: E402
from extractor import Report  # noqa: E402
from gemini_decision_client import DecisionError, GeminiDecisionClient  # noqa: E402
from groq_client import DailyLimitReached  # noqa: E402
from mock_model import MockDecisions  # noqa: E402
from tracker import EventTracker  # noqa: E402

PLACES, PLACE_ZONE = config.known_places()


def rep(rid, hm, text, src="twitter"):
    return Report(rid, text, src, datetime(2026, 3, 16, int(hm[:2]), int(hm[3:])), f"{src}_{rid}")


def make(workers=4):
    mock = MockDecisions()
    client = GeminiDecisionClient(transport=mock, usage_log=None, sleep=lambda s: None)
    return DecisionExtractor(client, ExtractionCache(None), PLACES, PLACE_ZONE, workers=workers), mock


class QuestionShapeTests(unittest.TestCase):
    def test_questions_respect_api_limits(self):
        q = build_questions(rep("a", "22:00", "x"), PLACES)
        self.assertLessEqual(len(q), 1000)
        for key, spec in q.items():
            self.assertRegex(key, r"^[A-Za-z0-9_-]{1,64}$")
            self.assertIn(spec["type"], ("noul", "choice", "score"))
            if spec["type"] == "choice":
                opts = spec["criteria"]
                self.assertTrue(2 <= len(opts) <= 255, key)
                self.assertIn(NOT_STATED, opts)
                for o in opts:
                    self.assertTrue(1 <= len(o) <= 128 and o == o.strip(), o)

    def test_end_time_options_cross_midnight(self):
        opts = build_questions(rep("a", "23:00", "x"), PLACES)["end_time"]["criteria"]
        self.assertIn("21:00", opts)
        self.assertIn("02:30", opts)

    def test_magnitude_ranges_are_contiguous_and_narrow(self):
        for (_, lo, hi, rep_), (_, lo2, _, _) in zip(MAG_BINS, MAG_BINS[1:]):
            self.assertEqual(hi, lo2)
            self.assertLessEqual(abs(rep_ / ((lo * hi) ** 0.5) - 1), 0.1)


class DecisionExtractorTests(unittest.TestCase):
    def test_msg_is_packed_gives_location_only(self):
        ex, _ = make()
        x = ex.extract([rep("a", "20:00", "OMG, MSG is packed, so many people. Hard to get a cab.")])[0]
        self.assertTrue(x.ok and x.about_event)
        self.assertEqual(set(x.claims), {"location"})
        self.assertEqual(x.claims["location"].value, "Madison Square Garden")
        self.assertAlmostEqual(x.claims["location"].confidence, 0.9 * (1 - 0.5 * 0.05), places=3)
        self.assertIn("location", x.distributions)

    def test_full_report_maps_every_attribute(self):
        ex, _ = make()
        x = ex.extract([rep("b", "19:30", "Organizers say 15,000 ticket holders are expected at Madison Square "
                                          "Garden for tonight's concert, scheduled through 10:30 PM.", "news")])[0]
        self.assertEqual(x.claims["end_time"].value, datetime(2026, 3, 16, 22, 30))
        self.assertLessEqual(abs(x.claims["magnitude"].value / 15000 - 1), 0.15)
        self.assertEqual(x.event_type, "concert")

    def test_hedged_writer_lowers_confidence(self):
        ex, _ = make()
        plain, hedged = ex.extract([rep("p", "20:00", "concert at Madison Square Garden ends 11 pm"),
                                    rep("h", "20:00", "concert at Madison Square Garden ends 11 right?")])
        self.assertLess(hedged.claims["end_time"].confidence, plain.claims["end_time"].confidence)

    def test_one_request_per_tweet_and_cache_reuse(self):
        ex, mock = make()
        reps = [rep(f"r{i}", "20:00", f"concert at Beacon Theatre ends 10:{i:02d} pm") for i in range(6)]
        ex.extract(reps)
        self.assertEqual(mock.calls, 6)
        ex.extract(reps)
        self.assertEqual(mock.calls, 6)
        self.assertEqual(ex.cache.hits, 6)

    def test_safety_refusal_fails_one_tweet_not_the_step(self):
        ex, _ = make()
        out = ex.extract([rep("ok", "20:00", "MSG is packed"), rep("bad", "20:01", "BLOCKME")])
        self.assertTrue(out[0].ok)
        self.assertFalse(out[1].ok)
        self.assertIn("safety", out[1].note)

    def test_output_feeds_the_existing_tracker(self):
        ex, _ = make()
        reps = [rep("a", "19:30", "15,000 expected at Madison Square Garden concert, ends 10:30 PM", "news"),
                rep("b", "20:00", "OMG, MSG is packed, so many people.")]
        tr = EventTracker(PLACE_ZONE)
        now = datetime(2026, 3, 16, 20, 15)
        log = tr.process_step(ex.extract(reps), reps, now)
        self.assertEqual(log[0]["event_id"], log[1]["event_id"])
        self.assertEqual(list(log[1]["added"]), ["location"])

    def test_near_tie_with_not_stated_is_claimed_at_its_probability(self):
        answers = {"end_time": {"type": "choice", "choice": NOT_STATED,
                                "probabilities": {NOT_STATED: 0.48, "22:45": 0.46, "22:30": 0.06}}}
        x = to_extraction(answers, rep("t", "20:00", "leaving msg at 10:45 pm"), PLACES)
        self.assertEqual(x.claims["end_time"].value, datetime(2026, 3, 16, 22, 45))
        self.assertAlmostEqual(x.claims["end_time"].confidence, 0.46)
        weak = to_extraction({"magnitude": {"type": "choice", "choice": NOT_STATED,
                                            "probabilities": {NOT_STATED: 0.8, "13,300 to 17,300 people": 0.2}}},
                             rep("u", "20:00", "packed"), PLACES)
        self.assertNotIn("magnitude", weak.claims)

    def test_end_time_options_say_how_far_from_posting(self):
        opts = build_questions(rep("a", "20:00", "x"), PLACES)["end_time"]["criteria"]
        self.assertEqual(opts["20:45"], "45 min after posting")
        self.assertEqual(opts["18:00"], "2 h before posting")

    def test_unknown_option_is_dropped(self):
        answers = {"location": {"type": "choice", "choice": "Atlantis", "probabilities": {"Atlantis": 1.0}}}
        x = to_extraction(answers, rep("z", "20:00", "x"), PLACES)
        self.assertNotIn("location", x.claims)


class DecisionClientTests(unittest.TestCase):
    def ok(self):
        return 200, {}, json.dumps({"answers": {}, "usage": {"total_tokens": 1000}}).encode()

    def test_429_retries(self):
        replies = [(429, {}, b'{"error": {"code": 429}}'), self.ok()]
        slept = []
        c = GeminiDecisionClient(transport=lambda *a: replies.pop(0), usage_log=None, sleep=slept.append)
        c.decide("x", {"q": {"type": "noul", "instructions": "?"}})
        self.assertEqual(len(slept), 1)

    def test_400_is_not_retried(self):
        c = GeminiDecisionClient(transport=lambda *a: (400, {}, b'{"error": {"code": "safety"}}'), usage_log=None,
                                 sleep=lambda s: None)
        with self.assertRaises(DecisionError) as cm:
            c.decide("x", {"q": {"type": "noul", "instructions": "?"}})
        self.assertEqual(cm.exception.code, "safety")

    def test_daily_request_cap_stops(self):
        c = GeminiDecisionClient(transport=lambda *a: self.ok(), usage_log=None, sleep=lambda s: None,
                                 limits={"rpm": 200, "rpd": 2, "tpm": 50_000})
        c.decide("x", {})
        with self.assertRaises(DailyLimitReached):
            c.decide("x", {})

    def test_token_pacing_waits(self):
        clock, slept = [0.0], []

        def sleep(s):
            slept.append(s); clock[0] += s
        c = GeminiDecisionClient(transport=lambda *a: self.ok(), usage_log=None, sleep=sleep, clock=lambda: clock[0],
                                 limits={"rpm": 200, "rpd": 10_000, "tpm": 1_500})
        for _ in range(3):
            c.decide("x", {})
        self.assertEqual(len(slept), 1)


if __name__ == "__main__":
    unittest.main()
