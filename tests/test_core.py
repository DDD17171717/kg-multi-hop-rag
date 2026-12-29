"""核心模块单元测试：python -m unittest discover -s tests -v"""
import unittest

from src.calibration import EvidenceVerifier, FewShotCalibrator
from src.graph import KnowledgeGraph, char_ngrams, normalize
from src.pipeline import ReasoningSystem, SystemConfig
from src.reasoning import _end_dict, _start_dict


class TestGraph(unittest.TestCase):
    def setUp(self):
        self.kg = KnowledgeGraph()

    def test_stats(self):
        s = self.kg.stats()
        self.assertEqual(s["entities"], 576)
        self.assertEqual(s["edges"], 558)
        self.assertEqual(s["questions"], 198)
        self.assertEqual(s["unanswerable"], 30)

    def test_char_ngrams(self):
        self.assertTrue(char_ngrams("知识图谱"))
        self.assertEqual(normalize("《回声文集》！"), "回声文集")

    def test_neighbors_respect_removed(self):
        eid = next(iter(self.kg.edges))
        src, removed = self.kg.edges[eid]["subj"], {eid}
        self.assertNotIn(eid, [x[4] for x in self.kg.neighbors(src, removed)])


class TestReasoning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = KnowledgeGraph()
        cls.system = ReasoningSystem(cls.kg, SystemConfig())
        cls.system.fit(cls.kg.splits("few_shot"), cls.kg.splits("dev"))

    def test_answerable_case(self):
        s = next(x for x in self.kg.splits("test") if x["answerable"] and x["lang"] == "zh")
        r = self.system.answer(s["question"], s["lang"])
        self.assertFalse(r.abstain)
        self.assertEqual(r.answer, s["answer"])
        self.assertTrue(r.paths)

    def test_unanswerable_abstention(self):
        s = next(x for x in self.kg.splits("test") if not x["answerable"])
        r = self.system.answer(s["question"], s["lang"], set(s.get("removed_edges", [])))
        self.assertTrue(r.abstain)
        self.assertIsNone(r.answer)

    def test_evidence_chain_consistency(self):
        s = next(x for x in self.kg.splits("test") if x["answerable"])
        r = self.system.answer(s["question"], s["lang"])
        path = r.paths[0]
        for i, step in enumerate(path):
            self.assertEqual(self.kg.edges[step["edge_id"]]["rel"], step["rel"])
            if i > 0:
                self.assertEqual(_start_dict(step), _end_dict(path[i - 1]))


class TestCalibration(unittest.TestCase):
    def test_three_line_evidence_verifier(self):
        kg = KnowledgeGraph()
        v = EvidenceVerifier(kg)
        s = next(x for x in kg.splits("test") if x["answerable"])
        ok, _ = v.verify(s["gold_path"], s["hops"], set())
        self.assertTrue(ok)

    def test_calibrator_output_range(self):
        c = FewShotCalibrator()
        self.assertGreaterEqual(c.calibrate(1.0), 0.5)
        self.assertLess(c.calibrate(-1.0), 0.5)


if __name__ == "__main__":
    unittest.main()
