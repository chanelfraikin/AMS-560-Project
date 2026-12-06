"""Check the LLM path of EventAwareRepositioning without a GPU.

FakeLLMServer speaks the OpenAI-compatible API the model-server notebook exposes
(/v1/models, /v1/chat/completions). It answers every structured request the
ingestor sends (screen-and-parse, batches, spam, cross-checks, confidence) in the
requested JSON shape, reading each report with the regex extractor. So this
tests the plumbing (link, client, ingestor LLM mode, beliefs), not model quality.

Run a FleetPy simulation against it by hand:
    python FleetEval/evaluation/scripts/test_event_llm_link.py --serve 8765
    python .../run_greedy_repositioning.py --forecaster XGBoostDemandForecast \
        --repositioning event_aware --llm-url http://127.0.0.1:8765 --scenario-name llm_fake
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "FleetPy"))
from src.fleetctrl.repositioning.EventAwareRepositioning import EventAwareRepositioning

MODULES = EventAwareRepositioning._import_event_modules(
    {"op_event_module_dir": str(REPO / "Event_Ingestor_and_Generator"), "op_event_contracts_dir": str(REPO / "src")},
    {"main": str(ROOT / "FleetPy")})
contracts, ing_mod, gen_mod = MODULES["contracts"], MODULES["event_ingestor"], MODULES["event_stream_generator"]
ZONES = contracts.Zones()
REGEX = ing_mod.MockExtractor(ZONES)
NAME = {**{z: n for z, n in ZONES.names.items()}, **{z: v for v, z in ZONES.venue_zone.items()}}
STAMP = pd.Timestamp("2018-11-12 08:00")


def read(text):
    """What the stand-in model 'extracts' from one report."""
    claim = REGEX(contracts.Report(0, text, "twitter", "twitter_fake", STAMP))
    hhmm = lambda t: None if t is None else pd.Timestamp(t).strftime("%H:%M")
    return {"spam_score": 0.0, "is_injection": False, "event_type": getattr(claim, "event_type", None),
            "location_name": NAME.get(claim.location), "start_time": hhmm(getattr(claim, "start_time", None)),
            "end_time": hhmm(claim.end_time), "magnitude": claim.magnitude}


def answer(system, user):
    if "Reply with only the word READY" in system:
        return "READY"
    if "Write a single short realistic NYC event report" in system:
        fields = json.loads(user.split("Fields:", 1)[1].split("\n")[0])
        return "Heads up: " + ", ".join(f"{k} {v}" for k, v in fields.items() if v is not None) + "."
    schema = json.loads(system.split("matching this schema:", 1)[1].strip()) if "matching this schema:" in system else {}
    props = schema.get("properties", schema)
    ids = [int(i) for i in re.findall(r'"id":\s*(\d+)', user)]
    if "items" in props:
        payload = re.search(r"reports:\s*(\[.*\])", user, re.S)
        texts = {item["id"]: item["text"] for item in json.loads(payload.group(1))} if payload else {}
        keys = props["items"]["items"]["properties"]
        items = []
        for i in ids:
            row = read(texts[i]) if i in texts else {}
            items.append({k: row.get(k, 0.8 if k == "confidence" else 0.0) for k in keys if k != "id"} | {"id": i})
        return json.dumps({"items": items})
    if "confidence" in props:
        return json.dumps({"confidence": 0.8})
    if "contradiction" in props:
        return json.dumps({"contradiction": 0.0})
    match = re.search(r"<report>\s*(.*?)\s*</report>", user, re.S) or re.search(r"Report:\s*(.*)", user, re.S)
    row = read(match.group(1)) if match else {}
    return json.dumps({k: row.get(k) for k in props} if props else row)


class Handler(BaseHTTPRequestHandler):
    calls = []

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"data": [{"id": "fake-llm"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "messages" in body:  # OpenAI /v1/chat/completions
            system, user = body["messages"][0]["content"], body["messages"][1]["content"]
            Handler.calls.append(system[:60])
            self._send({"choices": [{"message": {"content": answer(system, user)}}]})
        else:  # Ollama /api/generate fallback: system and user joined by a blank line
            system, _, user = body["prompt"].partition("\n\n")
            Handler.calls.append(system[:60])
            self._send({"response": answer(system, user)})

    def log_message(self, *args):
        pass


def start(port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class LLMLinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_no_link_means_no_llm(self):
        self.assertIsNone(EventAwareRepositioning._connect_llm({}))

    def test_bad_link_fails_loudly(self):
        with self.assertRaises(RuntimeError):
            EventAwareRepositioning._connect_llm({"op_event_llm_url": "http://127.0.0.1:9"})

    def test_llm_reads_reports_into_beliefs(self):
        Handler.calls.clear()
        llm = EventAwareRepositioning._connect_llm({"op_event_llm_url": self.url})
        cfg = ing_mod.IngestorConfig()
        cfg.extractor = "remote"
        truth = contracts.Event("msg", "basketball game", 186, pd.Timestamp("2018-11-12 09:00"), 15000)
        gen = gen_mod.EventStreamGenerator(ZONES, gen_mod.GeneratorConfig(realtime=False, db_path=":memory:"),
                                           seed=0, db_path=":memory:", config_path=None)
        reports = gen.generate(truth, STAMP - pd.Timedelta(hours=1), STAMP + pd.Timedelta(hours=1), None, seed=0)
        ing = ing_mod.EventIngestor(ZONES, cfg, trusted_channel=lambda a, n: [], config_path=None, llm=llm, use_llm=1.0)
        self.assertIs(ing.llm, llm)
        ing.ingest([r for r in reports if r.timestamp <= STAMP])
        self.assertGreater(llm.call_count, 0)
        self.assertEqual(llm.error_count, 0)
        self.assertEqual(ing.stats.get("llm_failed", 0), 0)
        beliefs = {k: ing.get_belief(STAMP, k) for k in ing._event_claims}
        best = max(beliefs.values(), key=lambda b: b.exists)
        self.assertEqual(best.map_value("location"), 186)
        self.assertEqual(pd.Timestamp(best.map_value("end_time")), truth.end_time)
        self.assertGreater(best.exists, 0.5)

    def test_llm_answers_drive_the_belief(self):
        """If the model says 50,000 people, the belief must say so too (the regex would say 15,000)."""
        global read
        real_read = read

        def wrong_size(text):
            out = real_read(text)
            out["magnitude"] = 50000 if out.get("magnitude") else None
            return out

        read = wrong_size
        try:
            llm = EventAwareRepositioning._connect_llm({"op_event_llm_url": self.url})
            cfg = ing_mod.IngestorConfig()
            cfg.extractor = "remote"
            truth = contracts.Event("msg", "basketball game", 186, pd.Timestamp("2018-11-12 09:00"), 15000)
            gen = gen_mod.EventStreamGenerator(ZONES, gen_mod.GeneratorConfig(realtime=False, db_path=":memory:"),
                                               seed=0, db_path=":memory:", config_path=None)
            reports = gen.generate(truth, STAMP - pd.Timedelta(hours=1), STAMP + pd.Timedelta(hours=1), None, seed=0)
            ing = ing_mod.EventIngestor(ZONES, cfg, trusted_channel=lambda a, n: [], config_path=None,
                                        llm=llm, use_llm=1.0)
            ing.ingest([r for r in reports if r.timestamp <= STAMP])
            best = max((ing.get_belief(STAMP, k) for k in ing._event_claims), key=lambda b: b.exists)
            self.assertEqual(best.map_value("magnitude"), 50000)
        finally:
            read = real_read


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        server = start(int(sys.argv[2]))
        print(f"Fake LLM listening on http://127.0.0.1:{server.server_address[1]} (Ctrl+C to stop)", flush=True)
        threading.Event().wait()
    else:
        unittest.main()
