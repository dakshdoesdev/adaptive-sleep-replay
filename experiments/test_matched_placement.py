"""Independent audit of a completed matched placement CLI artifact."""
import json
import sys
import unittest
from pathlib import Path


def audit(report):
    smoke = report["smoke"]
    windows = 2 if smoke else 108
    rows = report["tasks"]
    if len(rows) != (2 if smoke else 5):
        raise ValueError("missing task")
    for t, row in enumerate(rows):
        if row["task"] != t or row["memory"] != (t+1)*100:
            raise ValueError("task or capacity")
        for name, pattern in [("alternating", "WRWRWRWR"), ("grouped", "WWWWRRRR")]:
            if row["events"][name] != (pattern if t else "WWWW")*windows:
                raise ValueError("order")
        if row["hashes"]["alternating"] != row["hashes"]["grouped"]:
            raise ValueError("stream")
    print("verified per arm", windows*4*len(rows), "wake", windows*4*(len(rows)-1), "replay")


class TestAudit(unittest.TestCase):
    def test_mismatches(self):
        rows = [dict(task=t, memory=100*(t+1),
                     hashes=dict(alternating="x", grouped="x"),
                     events=dict(alternating=("WR"*8 if t else "W"*8),
                                 grouped=("WWWWRRRR"*2 if t else "W"*8))) for t in range(2)]
        report = dict(smoke=True, tasks=rows)
        audit(report)
        rows[1]["events"]["grouped"] = "WR"*8
        with self.assertRaisesRegex(ValueError, "order"):
            audit(report)
        rows[1]["events"]["grouped"] = "WWWWRRRR"*2
        rows[1]["hashes"]["grouped"] = "y"
        with self.assertRaisesRegex(ValueError, "stream"):
            audit(report)


if __name__ == "__main__":
    audit(json.loads(Path(sys.argv[1]).read_text()))
