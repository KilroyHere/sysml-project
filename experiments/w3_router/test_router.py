import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import unittest
from urllib.request import Request, urlopen

try:
    import numpy as np
except ModuleNotFoundError:
    if __name__ == "__main__":
        raise
    raise unittest.SkipTest("The CPU router has a separate environment. See experiments/w3_router/setup.sh.")
from router import MiniLM, Router, make_server


def encode(question):
    return np.eye(4, dtype=np.float32)[int(question.split()[0])]


def initialized(history_size=64):
    router = Router(encode, history_size=history_size, warmup_questions=8)
    for i in range(8):
        decision = router.assign(str(i), f"{i % 4} example {i}")
        assert decision["phase"] == "warmup"
        router.finish(str(i))
    assert router.status()["phase"] == "specialized"
    return router


class PolicyTests(unittest.TestCase):
    def test_running_means_match_all_vectors_after_profile_evictions(self):
        rng = np.random.default_rng(17)
        vectors = rng.normal(size=(220, 24)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        calls = []
        def embedding(question):
            calls.append(question)
            return vectors[int(question)]
        router = Router(embedding, history_size=5, warmup_questions=16)
        for i, v in enumerate(vectors):
            before = [float(np.mean(np.stack(h) @ v)) for h in router.history if h]
            d = router.assign(str(i), str(i), include_embedding=True)
            self.assertEqual(d["question_embedding"], v.tolist())
            if before:
                np.testing.assert_allclose(d["similarities"], before, atol=1e-7)
            again = router.assign(str(i), str(i), include_embedding=True)
            self.assertTrue(again["reused_assignment"])
            self.assertEqual(again["question_embedding"], v.tolist())
            router.finish(str(i))
        self.assertEqual(len(calls), len(vectors))
        self.assertEqual([len(h) for h in router.history], [5]*4)

    def test_random_cold_start_each_agent_once_even_with_immediate_completions(self):
        def cold(seed):
            r = Router(encode, seed)
            workers = []
            for i in range(4):
                d = r.assign(str(i), str(i))
                self.assertEqual(d["phase"], "warmup")
                workers.append(d["worker"])
                r.finish(str(i))
            return workers
        self.assertEqual(sorted(cold(0)), [0, 1, 2, 3])
        self.assertEqual(cold(0), cold(0))
        self.assertNotEqual(cold(0), cold(1))

    def test_capacity_and_fallback_under_burst(self):
        r = initialized()
        spills = 0
        for i in range(100):
            d = r.assign(str(i), str(min(i, 3)))
            eligible = [w for w in d["ranked"] if (d["active_before"][w] + 1) * 10 <= 3 * (i + 1)]
            if eligible:
                self.assertEqual(d["worker"], eligible[0])
            else:
                self.assertEqual(d["active_before"][d["worker"]], min(d["active_before"]))
            spills += d["reason"] == "capacity_spill"
        self.assertGreater(spills, 0)
        self.assertLessEqual(max(r.status()["active"]), 30)

    def test_mean_recent_history_and_release(self):
        r = initialized(history_size=2)
        d = r.assign("again", "2")
        self.assertEqual(d["similarities"][d["worker"]], 1.0)
        self.assertEqual(sorted(d["similarities"]), [0.0, 0.0, 0.0, 1.0])
        self.assertTrue(r.assign("again", "2")["reused_assignment"])
        with self.assertRaises(ValueError):
            r.assign("again", "0")
        self.assertTrue(r.finish("again"))
        self.assertFalse(r.finish("again"))
        self.assertEqual(r.status()["active"], [0] * 4)
        self.assertLessEqual(max(r.status()["history_sizes"]), 2)

    def test_groups_emerge_after_random_dispatch_and_survive_spillover(self):
        r = initialized()
        self.assertEqual(r.status()["initialization"]["cluster_sizes"], [2] * 4)
        workers = []
        for i in range(4):
            workers.append(r.assign(str(i), str(i))["worker"])
            r.finish(str(i))
        self.assertEqual(len(set(workers)), 4)
        for i in range(60):
            r.assign(f"burst-{i}", "0")
        for i in range(60):
            r.finish(f"burst-{i}")
        for i in range(4):
            d = r.assign(str(i), str(i))
            self.assertEqual((d["worker"], d["similarities"][d["worker"]]), (workers[i], 1.0))
            r.finish(str(i))

    def test_homogeneous_prefix_waits_for_diversity(self):
        r = Router(encode, warmup_questions=8)
        for i in range(40):
            r.assign(str(i), "0 identical" if i % 2 else f"0 paraphrase {i}")
            r.finish(str(i))
        self.assertEqual(r.status()["phase"], "warmup")
        self.assertLessEqual(r.status()["warmup_collected"], 16)
        for i in range(8):
            r.assign(str(i), f"{i % 4} example {i}")
            r.finish(str(i))
        self.assertEqual(r.status()["phase"], "specialized")

    def test_simultaneous_duplicate_and_distinct_requests(self):
        r = Router(encode)
        with ThreadPoolExecutor(8) as pool:
            assignments = list(pool.map(lambda _: r.assign("same", "0"), range(20)))
            self.assertEqual(sum(not d["reused_assignment"] for d in assignments), 1)
            self.assertEqual(sum(r.status()["active"]), 1)
            list(pool.map(lambda i: r.assign(str(i), "0"), range(50)))
        self.assertEqual(sum(r.status()["active"]), 51)

    def test_http_contract(self):
        with make_server(Router(encode), 0) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            addr = f"http://127.0.0.1:{server.server_port}"
            try:
                def post(path, value):
                    req = Request(addr + path, data=json.dumps(value).encode(), headers={"Content-Type": "application/json"})
                    with urlopen(req, timeout=5) as response:
                        return json.load(response)
                d = post("/assign", {"task_id": "test", "question": "1"})
                self.assertIn(d["worker"], range(4))
                self.assertTrue(post("/finish", {"task_id": "test"})["released"])
                with urlopen(addr + "/status", timeout=5) as response:
                    self.assertEqual(json.load(response)["active"], [0] * 4)
            finally:
                server.shutdown()
                thread.join()


def check_prefix(encoder, path, directory):
    from itertools import islice
    from collections import Counter
    from w3trace import Trace
    trace = Trace(directory, "router")
    r = Router(encoder, trace=trace)
    trace.emit("replay_config", stream=str(path), seed=0, prefix=64, mode="sequential")
    assigned = Counter()
    switched = None
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(islice(stream, 64), 1):
            record = json.loads(line)
            question = record["question"]
            trace.emit("arrival", task_id=str(n), stream_index=n-1,
                       reference={k:record[k] for k in ("qid","template_id","phrasing_id","bench","tenant")})
            decision = r.assign(str(n), question)
            r.finish(str(n))
            if decision["phase"] == "specialized":
                assigned[decision["worker"]] += 1
            elif r.initialization:
                switched = n
    print(json.dumps(dict(first_n=n, initialized_after=switched, initialization=r.initialization,
                          later_assignments=dict(sorted(assigned.items())))))
    trace.close()
    print(f"Replay trace: {trace.path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "--model-dir":
        encoder = MiniLM(Path(sys.argv[2]))
        qs = ("What were total sales by store last month?", "How much did each store sell last month?",
              "How many suppliers have missing telephone numbers?")
        vectors = [encoder(q) for q in qs]
        assert all(v.shape == (384,) and np.isclose(np.linalg.norm(v), 1) for v in vectors)
        related, unrelated = (float(vectors[0] @ v) for v in vectors[1:])
        assert related > unrelated
        print(f"{encoder.model.get_providers()}: store-sales paraphrase {related:.3f}, supplier question {unrelated:.3f}")
        if len(sys.argv) >= 5 and sys.argv[3] == "--w3-stream":
            import uuid
            directory = (Path(sys.argv[6]) if len(sys.argv) == 7 and sys.argv[5] == "--trace-dir"
                         else Path("traces") / uuid.uuid4().hex)
            check_prefix(encoder, Path(sys.argv[4]), directory)
        del sys.argv[1:]
    unittest.main()
