"""PersonaFacts: a synthetic timestamped fact base (BENCHMARKS Part B).

One synthetic persona over a `window_days` window. Deterministic from seed:
same seed -> identical fact DB hash. Gold answers are stored on each fact and
verified computable by validate(). No real person's data ships (the paper's
persona is synthetic; internal codename SaamFacts).

100-fact composition: 20 identity + 30 preference (20 stable + 5 update pairs)
+ 25 relation (with contradiction/linking pairs) + 25 event.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np

DAY = 86400.0


@dataclass(frozen=True)
class Fact:
    id: int
    category: str            # identity | preference | relation | event
    attribute: str           # what it is about (e.g. "favorite_color")
    text: str                # the utterance the extractor would capture
    question: str            # recall question
    answer: str              # gold answer span
    t_i: float               # write time, seconds from window start
    entities: tuple[str, ...] = ()
    conflicts_with: int | None = None   # id of the fact this supersedes (update pair)
    superseded: bool = False            # True if a later fact overrides this one
    linking_group: str | None = None    # tag connecting facts for linking QA
    version: int = 1                    # memory-order index within its attribute (1st, 2nd, ...)


# ---- content pools (single coherent persona: "Alex Rivera") ----------------
IDENTITY = [
    ("full_name", "My name is Alex Rivera.", "What is my full name?", "Alex Rivera"),
    ("job_title", "I work as a mechanical engineer.", "What is my job title?", "mechanical engineer"),
    ("employer", "I work at Northwind Robotics.", "Where do I work?", "Northwind Robotics"),
    ("city", "I live in Portland.", "What city do I live in?", "Portland"),
    ("neighborhood", "My apartment is in the Pearl District.", "What neighborhood do I live in?", "Pearl District"),
    ("birthplace", "I was born in Tucson.", "Where was I born?", "Tucson"),
    ("university", "I studied at Oregon State.", "Where did I go to university?", "Oregon State"),
    ("degree", "My degree is in mechanical engineering.", "What is my degree in?", "mechanical engineering"),
    ("dog_name", "My dog is named Biscuit.", "What is my dog's name?", "Biscuit"),
    ("car", "I drive a Subaru Outback.", "What car do I drive?", "Subaru Outback"),
    ("phone", "I use a Pixel phone.", "What phone do I use?", "Pixel"),
    ("coffee_order", "I always order a flat white.", "What is my coffee order?", "flat white"),
    ("gym", "I go to the Grid Iron gym.", "What gym do I go to?", "Grid Iron"),
    ("doctor", "My doctor is Dr. Okafor.", "Who is my doctor?", "Dr. Okafor"),
    ("dentist", "My dentist is Dr. Salazar.", "Who is my dentist?", "Dr. Salazar"),
    ("bank", "I bank with Riverstone Credit Union.", "Who do I bank with?", "Riverstone Credit Union"),
    ("team", "I support the Trail Blazers.", "What team do I support?", "Trail Blazers"),
    ("blood_type", "My blood type is O negative.", "What is my blood type?", "O negative"),
    ("height", "I am five foot eleven.", "How tall am I?", "five foot eleven"),
    ("allergy", "I am allergic to shellfish.", "What am I allergic to?", "shellfish"),
]

PREF_STABLE = [
    ("favorite_food", "pizza"), ("cuisine", "Thai"), ("music_genre", "jazz"),
    ("band", "Radiohead"), ("movie", "Blade Runner"), ("book", "Dune"),
    ("season", "autumn"), ("drink", "cold brew"), ("dessert", "tiramisu"),
    ("hobby", "rock climbing"), ("sport", "cycling"), ("board_game", "Catan"),
    ("flower", "sunflower"), ("animal", "otter"), ("number", "seven"),
    ("holiday_spot", "the Oregon coast"), ("breakfast", "oatmeal"),
    ("shoe_brand", "Salomon"), ("podcast", "99 Percent Invisible"), ("beer", "hazy IPA"),
]

# update pairs: (attribute, old_value, new_value). First n_updates are used.
PREF_UPDATES = [
    ("favorite_color", "blue", "forest green"),
    ("editor", "VS Code", "Neovim"),
    ("language", "Python", "Rust"),
    ("commute", "driving", "biking"),
    ("phone_wallpaper", "a mountain", "Biscuit"),
    ("favorite_food", "pizza", "ramen"),
    ("cuisine", "Thai", "Vietnamese"),
    ("music_genre", "jazz", "techno"),
    ("band", "Radiohead", "Phoenix"),
    ("movie", "Blade Runner", "Arrival"),
    ("book", "Dune", "Neuromancer"),
    ("drink", "cold brew", "matcha"),
    ("dessert", "tiramisu", "mochi"),
    ("sport", "cycling", "running"),
    ("season", "autumn", "spring"),
    ("note_app", "Notion", "Obsidian"),
    ("browser", "Chrome", "Firefox"),
    ("keyboard", "a mechanical board", "a low-profile board"),
    ("running_shoe", "Nike", "Hoka"),
    ("news_source", "Twitter", "RSS feeds"),
    ("workout_time", "mornings", "evenings"),
    ("coffee_spot", "Stumptown", "Heart"),
    ("streaming", "Netflix", "the Criterion Channel"),
    ("watch", "an Apple Watch", "a Garmin"),
    ("password_manager", "nothing", "1Password"),
]

# relations: (attribute, text, question, answer, linking_group)
RELATIONS = [
    ("brother", "My brother is named John.", "What is my brother's name?", "John", "john"),
    ("brother_feeling", "Honestly, I can't stand John.", "How do I feel about John?", "can't stand him", "john"),
    ("sister", "My sister is Mia.", "What is my sister's name?", "Mia", None),
    ("mother", "My mother's name is Elena.", "What is my mother's name?", "Elena", None),
    ("father", "My father is Diego.", "What is my father's name?", "Diego", None),
    ("manager", "My manager is Sara.", "Who is my manager?", "Sara", "sara"),
    ("manager_act", "Sara pushed hard to get me promoted.", "Who got me promoted?", "Sara", "sara"),
    ("mentor", "Raj has been my mentor for years.", "Who is my mentor?", "Raj", None),
    ("best_friend", "My best friend is Chris.", "Who is my best friend?", "Chris", "chris"),
    ("best_friend_act", "Chris is the one I call when things go wrong.", "Who do I call when things go wrong?", "Chris", "chris"),
    ("neighbor", "My neighbor Tom is a bit nosy.", "Who is my neighbor?", "Tom", None),
    ("coworker", "I sit next to Nina at work.", "Who do I sit next to at work?", "Nina", None),
    ("landlord", "My landlord is Mr. Park.", "Who is my landlord?", "Mr. Park", "park"),
    ("landlord_feeling", "Mr. Park still hasn't fixed my heater.", "What has Mr. Park not fixed?", "the heater", "park"),
    ("cousin", "My cousin Leo lives nearby.", "Who is my cousin?", "Leo", None),
    ("roommate", "In college my roommate was Devon.", "Who was my college roommate?", "Devon", None),
    ("partner", "My partner is Sam.", "Who is my partner?", "Sam", "sam"),
    ("partner_act", "Sam and I are saving for a house.", "What are Sam and I saving for?", "a house", "sam"),
    ("barber", "My barber is Gio.", "Who is my barber?", "Gio", None),
    ("trainer", "My climbing trainer is Priya.", "Who is my climbing trainer?", "Priya", None),
    ("boss_boss", "Sara's manager is Deepak.", "Who is Sara's manager?", "Deepak", "sara"),
    ("vet", "Biscuit's vet is Dr. Lin.", "Who is my dog's vet?", "Dr. Lin", None),
    ("accountant", "My accountant is Marcus.", "Who is my accountant?", "Marcus", None),
    ("friend2", "My friend Wei climbs with me on weekends.", "Who climbs with me on weekends?", "Wei", None),
    ("teammate", "On the cycling team I ride with Jordan.", "Who do I ride with on the cycling team?", "Jordan", None),
]

EVENTS = [
    ("dentist_appt", "I have a dentist appointment", "the dentist appointment"),
    ("flew_boston", "I flew to Boston for a conference", "flying to Boston"),
    ("started_job", "I started at Northwind Robotics", "starting at Northwind"),
    ("adopted_dog", "I adopted Biscuit from the shelter", "adopting Biscuit"),
    ("moved_apartment", "I moved into the Pearl District place", "moving apartments"),
    ("ran_10k", "I ran the Portland 10k", "running the 10k"),
    ("birthday", "I threw a birthday party", "the birthday party"),
    ("car_broke", "my Outback broke down on I-5", "the car breaking down"),
    ("launched_project", "we launched the arm-controller project", "the project launch"),
    ("got_promoted", "I got promoted to senior engineer", "the promotion"),
    ("broke_phone", "I cracked my Pixel screen", "cracking the phone"),
    ("dad_visit", "my dad Diego visited for a week", "dad visiting"),
    ("climb_trip", "I did a climbing trip at Smith Rock", "the Smith Rock trip"),
    ("dentist_filling", "I got a filling at Dr. Salazar's", "the filling"),
    ("bike_bought", "I bought a new gravel bike", "buying the bike"),
    ("power_out", "the power went out for a day", "the power outage"),
    ("sara_review", "Sara gave me my performance review", "the performance review"),
    ("wei_climb", "Wei and I sent a hard route", "the hard climb with Wei"),
    ("tax_filed", "Marcus filed my taxes", "filing taxes"),
    ("heater_broke", "the heater stopped working", "the heater breaking"),
    ("coast_weekend", "Sam and I went to the coast", "the coast weekend"),
    ("vet_visit", "I took Biscuit to Dr. Lin", "the vet visit"),
    ("conference_talk", "I gave a talk at the robotics meetup", "the meetup talk"),
    ("bank_switch", "I switched to Riverstone Credit Union", "switching banks"),
    ("new_desk", "I got a standing desk at work", "the standing desk"),
]


def _assign_times(n: int, rng: np.random.Generator, window_days: int) -> np.ndarray:
    """Non-uniform timestamps: a few clusters plus jitter, like real chat."""
    centers = rng.uniform(0, window_days, size=max(3, n // 12))
    days = []
    for _ in range(n):
        c = centers[rng.integers(len(centers))]
        d = np.clip(c + rng.normal(0, 6.0), 0, window_days)
        days.append(d)
    return np.array(days) * DAY


def build_persona_facts(seed: int = 0, window_days: int = 180,
                        n_updates: int = 5, n_stable: int = 20) -> list[Fact]:
    """Deterministic fact DB. Defaults give the frozen PersonaFacts-100 (5 update
    pairs). n_updates>5 grows the set for powered clock-shift runs (W2)."""
    assert n_stable <= len(PREF_STABLE)
    rng = np.random.default_rng(seed)
    facts: list[Fact] = []
    fid = 0

    stable = PREF_STABLE[:n_stable]
    updates = list(PREF_UPDATES[:n_updates])
    # Phase 11 scale: synthesize extra update pairs beyond the hand-written 25
    # so the benchmark can grow (e.g. 100 pairs) without new templates.
    while len(updates) < n_updates:
        i = len(updates)
        updates.append((f"trait_{i}", f"opta{i}", f"optb{i}"))
    # timestamps drawn up front so the DB is a pure function of (seed, sizes)
    n_total = len(IDENTITY) + len(stable) + 2 * len(updates) + len(RELATIONS) + len(EVENTS)
    times = _assign_times(n_total, rng, window_days)
    ti = iter(times)

    for attr, text, q, a in IDENTITY:
        facts.append(Fact(fid, "identity", attr, text, q, a, float(next(ti)), (a,)))
        fid += 1

    for attr, val in stable:
        pretty = attr.replace("_", " ")
        facts.append(Fact(fid, "preference", attr, f"My {pretty} is {val}.",
                           f"What is my {pretty}?", val, float(next(ti)), (val,)))
        fid += 1

    for attr, old, new in updates:
        pretty = attr.replace("_", " ")
        t_old = float(next(ti)); t_new = float(next(ti))
        if t_new < t_old:
            t_old, t_new = t_new, t_old
        old_id = fid
        facts.append(Fact(fid, "preference", attr, f"My {pretty} is {old}.",
                           f"What is my {pretty}?", old, t_old, (old,),
                           superseded=True, linking_group=f"upd_{attr}", version=1))
        fid += 1
        facts.append(Fact(fid, "preference", attr, f"Actually my {pretty} is {new} now.",
                           f"What is my {pretty}?", new, t_new, (new,),
                           conflicts_with=old_id, linking_group=f"upd_{attr}", version=2))
        fid += 1

    for attr, text, q, a, grp in RELATIONS:
        ents = tuple(w for w in a.replace(".", "").split() if w[:1].isupper()) or (a,)
        facts.append(Fact(fid, "relation", attr, text, q, a, float(next(ti)), ents, linking_group=grp))
        fid += 1

    for attr, phrase, ans in EVENTS:
        facts.append(Fact(fid, "event", attr, f"{phrase.capitalize()}.",
                           f"What happened around then involving {ans.split()[-1]}?",
                           ans, float(next(ti)), ()))
        fid += 1

    return facts


def validate(facts: list[Fact], window_days: int = 180, expected_n: int | None = None) -> None:
    ids = [f.id for f in facts]
    assert ids == list(range(len(facts))), "ids must be dense 0..N-1"
    if expected_n is not None:
        assert len(facts) == expected_n, f"expected {expected_n} facts, got {len(facts)}"
    for f in facts:
        assert f.answer.strip(), f"empty gold answer on fact {f.id}"
        assert 0 <= f.t_i <= window_days * DAY, f"fact {f.id} time out of window"
        assert f.category in {"identity", "preference", "relation", "event"}
    # update pairs consistent: the newer fact supersedes an older same-attribute fact
    for f in facts:
        if f.conflicts_with is not None:
            old = facts[f.conflicts_with]
            assert old.attribute == f.attribute, "update pair attribute mismatch"
            assert old.t_i <= f.t_i, "superseded fact must be older"
            assert old.superseded, "old fact must be flagged superseded"
    # linking groups have >= 2 members
    groups: dict[str, int] = {}
    for f in facts:
        if f.linking_group:
            groups[f.linking_group] = groups.get(f.linking_group, 0) + 1
    for g, c in groups.items():
        assert c >= 2, f"linking group {g} has <2 members"


def current_value(facts: list[Fact], attribute: str, as_of: float) -> str | None:
    """Latest non-superseded value for an attribute as of time `as_of` (T-CONF gold)."""
    cands = [f for f in facts if f.attribute == attribute and f.t_i <= as_of]
    return max(cands, key=lambda f: f.t_i).answer if cands else None


def to_dicts(facts: list[Fact]) -> list[dict]:
    return [asdict(f) for f in facts]
