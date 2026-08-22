"""Joint semantic-temporal dataset (Omar work order J4-J6).

8 attributes. The first 4 (city, favorite food, sister, meeting place) have 3
historical versions on non-overlapping validity intervals; the last 4 have 1
version. 6 timestamp-free paraphrases per attribute, split train(3)/val(1)/test(2).
Query text NEVER contains a date, "before/after/old/new/current", or a version
number. Query times are sampled from interval interiors and from narrow windows
around each update boundary, with a held-out interior band per version and half
the boundary offsets reserved for test (J6).
"""
from __future__ import annotations

DAY = 86400.0
WINDOW = 400 * DAY
B3 = [(0.0, 120 * DAY), (120 * DAY, 300 * DAY), (300 * DAY, WINDOW)]   # 3-version boundaries
B1 = [(0.0, WINDOW)]
BOUNDARIES = [120 * DAY, 300 * DAY]                                     # update times for 3-version attrs

# name, 6 timestamp-free paraphrases, values (len 3 => versioned, len 1 => single)
ATTRS = [
    ("city",
     ["Where do I live?", "What city am I in?", "Which city is my home?",
      "What's my home city?", "Where is my place?", "What city do I reside in?"],
     ["Boston", "Denver", "Austin"]),
    ("favorite_food",
     ["What is my favorite food?", "What food do I like most?", "What's my go-to dish?",
      "Which food do I love?", "What do I most enjoy eating?", "What's my favorite thing to eat?"],
     ["sushi", "tacos", "ramen"]),
    ("sister",
     ["What is my sister's name?", "Who is my sister?", "What do I call my sister?",
      "By what name do I know my sister?", "What's my sister called?", "Which name is my sister's?"],
     ["Mara", "Nadia", "Leila"]),
    ("meeting_place",
     ["Where does my team meet?", "What is our meeting spot?", "Where do we gather for standup?",
      "Which place do we meet at?", "Where is our meeting held?", "What's our usual meeting location?"],
     ["the atrium", "Pier 4", "the rooftop"]),
    ("car",
     ["What car do I drive?", "What do I drive?", "Which car is mine?",
      "What vehicle do I own?", "What's my car?", "Which vehicle do I drive?"],
     ["a Civic"]),
    ("job",
     ["What is my job?", "What do I do for work?", "What is my role?",
      "What's my profession?", "What work do I do?", "Which job is mine?"],
     ["a data analyst"]),
    ("gym",
     ["Where do I work out?", "Which gym do I go to?", "What's my gym?",
      "Where do I train?", "At what gym do I exercise?", "Which gym is mine?"],
     ["Ironworks"]),
    ("coffee_order",
     ["What is my usual coffee?", "What coffee do I order?", "What's my coffee order?",
      "Which coffee do I get?", "What do I drink at the cafe?", "What's my go-to coffee?"],
     ["a flat white"]),
]

_BANNED = ["before", "after", " old", " new", "current", "previous", "202", "version", "recent"]


def _check_paraphrases():
    for _, qs, _ in ATTRS:
        assert len(qs) == 6
        for q in qs:
            low = q.lower()
            assert not any(b in low for b in _BANNED), f"banned token in query: {q}"


class JointData:
    def __init__(self, seed: int = 0):
        _check_paraphrases()
        self.n_attr = len(ATTRS)
        self.attr_names = [a[0] for a in ATTRS]
        self.paraphrases = [a[1] for a in ATTRS]
        self.values = [a[2] for a in ATTRS]
        self.bounds = [B3 if len(a[2]) == 3 else B1 for a in ATTRS]
        # units for the bank: (attr_id, ver_id, t_start, t_end)
        self.units = []
        for a, (_, _, vals) in enumerate(ATTRS):
            for v, (t0, t1) in enumerate(self.bounds[a]):
                self.units.append((a, v, t0, t1))

    # ---- paraphrase splits (J5): train=0:3, val=3, test=4:6 ----------------
    def queries(self, attr_id: int, split: str):
        qs = self.paraphrases[attr_id]
        return {"train": qs[0:3], "val": qs[3:4], "test": qs[4:6]}[split]

    def answer(self, attr_id: int, ver_id: int) -> str:
        return " " + self.values[attr_id][ver_id]

    def n_versions(self, attr_id: int) -> int:
        return len(self.values[attr_id])

    # ---- temporal splits (J6) ----------------------------------------------
    def taus(self, attr_id: int, ver_id: int, split: str):
        """Query times for a version. train = interior points + half the boundary
        offsets; test = a held-out interior band + the other half of boundary offsets."""
        t0, t1 = self.bounds[attr_id][ver_id]
        t1 = min(t1, WINDOW)
        w = t1 - t0
        if split == "train":
            out = [t0 + 0.12 * w, t0 + 0.30 * w, t0 + 0.88 * w]     # interior, avoids the held-out band
        else:
            out = [t0 + 0.50 * w, t0 + 0.62 * w]                    # held-out interior band
        # boundary-near offsets (only for 3-version attrs, around each update this version touches)
        for b in BOUNDARIES:
            if t0 <= b <= t1 or t0 <= b + 0 < t1 or abs(b - t0) < 1e-6 or abs(b - t1) < 1e-6:
                if abs(b - t0) < 1e-6:        # this version starts at boundary b -> valid just after b
                    out += ([b + 2 * DAY] if split == "train" else [b + 1 * DAY])
                if abs(b - t1) < 1e-6:        # this version ends at boundary b -> valid just before b
                    out += ([b - 2 * DAY] if split == "train" else [b - 1 * DAY])
        return [t for t in out if t0 <= t < t1]

    # ---- example iterators --------------------------------------------------
    def examples(self, q_split: str, t_split: str):
        """(attr_id, query_text, gold_ver, answer_text, tau) over the chosen splits."""
        out = []
        for a in range(self.n_attr):
            for v in range(self.n_versions(a)):
                for q in self.queries(a, q_split):
                    for tau in self.taus(a, v, t_split):
                        out.append((a, q, v, self.answer(a, v), tau))
        return out

    def gold_version(self, attr_id: int, tau: float) -> int:
        for v, (t0, t1) in enumerate(self.bounds[attr_id]):
            if t0 <= tau < min(t1, WINDOW):
                return v
        return self.n_versions(attr_id) - 1
