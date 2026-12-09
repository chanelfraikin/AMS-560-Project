"""Offline tests: no API key or network needed.  Run:  python3 -m unittest discover -s tests"""
from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from cache import ExtractionCache  # noqa: E402
from extractor import BatchExtractor, Claim, Extraction, Report, resolve_end_time, validate  # noqa: E402
from groq_client import DailyLimitReached, GroqClient  # noqa: E402
from mock_model import MockGroq  # noqa: E402
from tracker import EventTracker  # noqa: E402

T = lambda hm: datetime(2026, 3, 16, int(hm[:2]), int(hm[3:]))  # noqa: E731
PLACES, PLACE_ZONE = config.known_places()


def rep(rid, hm, text, src="twitter", sid=None):
    return Report(rid, text, src, T(hm), sid if sid is not None else f"{src}_{rid}")


def ext(rid, etype=None, name=None, **claims):
    cl = {}
    for attr, v in claims.items():
        if attr == "end_time":
            v = T(v)
        cl[attr] = Claim(v, 0.95, "q", True)
    return Extraction(rid, ok=True, about_event=True, event_type=etype, event_name=name, claims=cl)


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.tr = EventTracker(PLACE_ZONE)
        r = rep("r1", "19:30", "15,000 expected at Madison Square Garden concert, ends 10:30 PM", "news")
        self.tr.add(ext("r1", "concert", location="Madison Square Garden", end_time="22:30", magnitude=15000), r, T("19:45"))
        self.ev = self.tr.events[0]

    def test_location_only_tweet_updates_location_and_nothing_else(self):
        now = T("20:15")
        before = {a: self.ev.belief(a, now) for a in ("location", "end_time", "magnitude")}
        r = rep("r2", "20:00", "OMG, MSG is packed, so many people. Hard to get a cab.")
        log = self.tr.add(ext("r2", location="Madison Square Garden"), r, now)
        self.assertEqual(log["event_id"], self.ev.event_id)
        self.assertEqual(list(log["added"]), ["location"])
        after = {a: self.ev.belief(a, now) for a in ("location", "end_time", "magnitude")}
        self.assertGreater(after["location"].confidence, before["location"].confidence)
        self.assertEqual(after["end_time"], before["end_time"])
        self.assertEqual(after["magnitude"], before["magnitude"])

    def test_conflicting_place_for_same_event_becomes_competing_belief(self):
        now = T("20:15")
        r = rep("r2", "20:00", "concert at Javits Center tonight, ends 10:30 PM")
        log = self.tr.add(ext("r2", "concert", location="Javits Center", end_time="22:30"), r, now)
        self.assertEqual(log["event_id"], self.ev.event_id)
        dist = dict(self.ev.belief("location", now).distribution)
        self.assertGreater(dist["Madison Square Garden"], dist["Javits Center"])
        self.assertEqual(len(self.tr.events), 1)

    def test_report_disagreeing_on_place_and_time_starts_a_new_event(self):
        r = rep("r2", "20:00", "concert at Webster Hall, ends 11:45 PM")
        log = self.tr.add(ext("r2", "concert", location="Webster Hall", end_time="23:45"), r, T("20:15"))
        self.assertNotEqual(log["event_id"], self.ev.event_id)
        self.assertEqual(len(self.tr.events), 2)

    def test_copies_count_less_than_independent_reports(self):
        now = T("20:30")
        copies, independent = EventTracker(), EventTracker()
        for i in range(3):
            copies.add(ext(f"c{i}", location="Javits Center"), rep(f"c{i}", "20:00", "RT concert at Javits Center tonight"), now)
        texts = ["concert at Javits Center", "huge line outside Javits Center", "Javits Center is full tonight"]
        for i, t in enumerate(texts):
            independent.add(ext(f"i{i}", location="Javits Center"), rep(f"i{i}", "20:00", t), now)
        self.assertLess(copies.events[0].belief("location", now).confidence,
                        independent.events[0].belief("location", now).confidence)

    def test_old_evidence_fades(self):
        early = self.ev.belief("location", T("19:45")).confidence
        late = self.ev.belief("location", T("22:45")).confidence
        self.assertLess(late, early)

    def test_trusted_source_outweighs_tweets(self):
        now = T("20:30")
        for i in range(2):
            self.tr.add(ext(f"t{i}", location="Madison Square Garden", end_time="23:30"),
                        rep(f"t{i}", "20:00", f"msg thing ends 11:30 tweet {i} different words {i*7}"), now)
        self.tr.add(ext("ok", location="Madison Square Garden", end_time="22:30"),
                    rep("ok", "20:20", "OFFICIAL: confirmed end time 22:30", "trusted"), now)
        self.assertEqual(self.ev.belief("end_time", now).value, T("22:30"))

    def test_spam_and_empty_reports_are_skipped(self):
        spam = Extraction("s", ok=True, about_event=False)
        self.assertTrue(self.tr.add(spam, rep("s", "20:00", "50% off sneakers"), T("20:15"))["rule"].startswith("skipped"))
        self.assertEqual(len(self.ev.report_ids), 1)

    def test_no_identifying_info_with_two_events_is_unassigned(self):
        self.tr.add(ext("b", "comedy show", location="Beacon Theatre"), rep("b", "19:50", "comedy at Beacon"), T("20:00"))
        log = self.tr.add(ext("x", end_time="23:00"), rep("x", "20:05", "ends at 11"), T("20:15"))
        self.assertIsNone(log["event_id"])


class ExtractorTests(unittest.TestCase):
    def make(self, drop=()):
        mock = MockGroq(drop_ids=drop)
        client = GroqClient(model="mock", transport=mock, usage_log=None, sleep=lambda s: None)
        return BatchExtractor(client, ExtractionCache(None), PLACES, PLACE_ZONE), mock

    def reports(self):
        return [rep("a", "20:00", "OMG, MSG is packed, so many people. Hard to get a cab."),
                rep("b", "20:03", "concert at Madison Square Garden ends 10:30 PM, crowd of 15,000"),
                rep("c", "20:05", "Huge sale this weekend only!! link in bio")]

    def test_one_call_per_step_and_cache_reuse(self):
        ex, mock = self.make()
        first = ex.extract(self.reports())
        self.assertEqual(mock.calls, [3])
        ex.extract(self.reports())                     # same reports again (e.g. the next strategy)
        self.assertEqual(mock.calls, [3])              # no new call
        self.assertEqual(ex.cache.hits, 3)
        a = first[0]
        self.assertEqual(set(a.claims), {"location"})  # "packed" gives no magnitude
        self.assertEqual(a.claims["location"].value, "Madison Square Garden")
        self.assertFalse(first[2].about_event)

    def test_answers_missing_from_batch_are_retried_alone(self):
        ex, mock = self.make(drop=("b",))
        out = ex.extract(self.reports())
        self.assertEqual(mock.calls, [3, 1])
        self.assertTrue(all(x.ok for x in out))

    def test_batches_respect_report_cap(self):
        ex, _ = self.make()
        many = [rep(f"r{i}", "20:00", f"tweet number {i} about MSG") for i in range(45)]
        sizes = [len(c) for c in ex.chunks(many)]
        self.assertEqual(sum(sizes), 45)
        self.assertTrue(all(n <= config.MAX_REPORTS_PER_CALL for n in sizes))
        self.assertGreater(len(sizes), 1)

    def test_validation_rejects_unknown_places_and_unquoted_evidence(self):
        r = rep("a", "20:00", "big show at the arena downtown, like 15k people")
        item = {"report_id": "a", "about_event": True, "event_type": "concert", "event_name": None,
                "location": {"value": "Some Arena", "confidence": 0.9, "evidence": "the arena"},
                "end_time": {"value": None, "confidence": 0, "evidence": None},
                "magnitude": {"value": 15000, "confidence": 0.7, "evidence": "fifteen thousand"},
                "crowd_signal": "high"}
        x = validate(item, r, PLACE_ZONE)
        self.assertNotIn("location", x.claims)
        self.assertAlmostEqual(x.claims["magnitude"].confidence, 0.35)

    def test_end_time_lands_on_the_right_day(self):
        self.assertEqual(resolve_end_time("00:30", datetime(2026, 3, 16, 22, 0)), datetime(2026, 3, 17, 0, 30))
        self.assertEqual(resolve_end_time("10:30 PM", datetime(2026, 3, 16, 19, 0)), datetime(2026, 3, 16, 22, 30))
        self.assertEqual(resolve_end_time("10:15", datetime(2026, 3, 16, 20, 0)), datetime(2026, 3, 16, 22, 15))
        self.assertEqual(resolve_end_time("11:30", datetime(2026, 3, 16, 10, 0)), datetime(2026, 3, 16, 11, 30))
        self.assertEqual(resolve_end_time("10:15 am", datetime(2026, 3, 16, 20, 0)), datetime(2026, 3, 17, 10, 15))


class ClientTests(unittest.TestCase):
    def ok(self):
        body = {"choices": [{"message": {"content": "{}"}}], "usage": {"total_tokens": 100}}
        return 200, {}, json.dumps(body).encode()

    def test_429_waits_then_retries(self):
        replies = [(429, {"retry-after": "7"}, b"slow down"), self.ok()]
        slept = []
        c = GroqClient(model="m", transport=lambda *a: replies.pop(0), usage_log=None, sleep=slept.append)
        c.chat([{"role": "user", "content": "hi"}])
        self.assertTrue(slept and slept[0] >= 7)

    def test_daily_cap_stops_instead_of_waiting(self):
        c = GroqClient(model="m", transport=lambda *a: (429, {"x-ratelimit-remaining-requests": "0"}, b"cap"),
                       usage_log=None, sleep=lambda s: None)
        with self.assertRaises(DailyLimitReached):
            c.chat([{"role": "user", "content": "hi"}])

    def test_pacing_waits_when_minute_budget_is_full(self):
        clock = [0.0]
        slept = []

        def sleep(s):
            slept.append(s); clock[0] += s
        c = GroqClient(model="m", transport=lambda *a: self.ok(), usage_log=None, sleep=sleep, clock=lambda: clock[0],
                       limits={"rpm": 2, "rpd": 1000, "tpm": 100_000, "tpd": 1_000_000})
        for _ in range(3):
            c.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(len(slept), 1)


if __name__ == "__main__":
    unittest.main()
