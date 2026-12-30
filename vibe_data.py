#!/usr/bin/env python3
"""vibe_data.py - training data for the vibe-writing decoder.

Blind keyboard mashes carry no literal meaning, but they carry learnable
signals: word count, word lengths, punctuation, and which keyboard zones
the fingers lived in. This builder pairs simulated mashes with fluent prose.

  python vibe_data.py build --examples 4000 --out vibe_train.jsonl
  python vibe_data.py build --corpus my_writing.txt --examples 4000
  python vibe_data.py record --out vibe_train.jsonl
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

SYSTEM = (
    "You are a vibe-writing decoder. The user hits the keyboard blindly, "
    "guided by feeling instead of letters. Translate the mash into fluent "
    "prose that matches its mood, rhythm and approximate length. "
    "Reply with the translated text only."
)

MOODS = ["calm", "joyful", "melancholy", "angry", "dreamy", "chaotic"]

# keyboard zone per mood: this is the actual "vibe" channel
POOLS = {
    "calm": "asdfghjkl;",
    "joyful": "qwertyuiopasdfghjklzxcvbnm",
    "melancholy": "qwertasdfgzxcvb",
    "angry": "ASDFGHJKLZXCVBNM",
    "dreamy": "uiopjkl;bnm,.",
    "chaotic": "qwertyuiopasdfghjklzxcvbnm1234567890!@#$%&*",
}
HOME = set("asdfghjkl;")
LEFT = set("qwertasdfgzxcvb")
RIGHT = set("yuiophjkl;nm,./")

TEMPLATES = [
    "{subj} {verb} {comp}.",
    "{subj} {verb} {comp}, and that is that.",
    "i watch as {subj} {verb} {comp}.",
    "today {subj} {verb} {comp}.",
]

BANKS = {
    "calm": {
        "subj": ["the morning light", "a quiet room", "the slow river", "my breathing", "the old house", "warm tea", "the garden", "soft rain"],
        "verb": ["settles", "rests", "drifts", "softens", "waits", "breathes", "stays", "slows down"],
        "comp": ["against the window", "without a sound", "into the afternoon", "like an old friend", "under the pale sky", "on the wooden table", "for a little while"],
        "solo": ["nothing is urgent here.", "i let the hour pass without counting it.", "the kettle hums somewhere behind me.", "there is enough time for everything.", "i am not trying to be anywhere else.", "the day asks nothing from me."],
    },
    "joyful": {
        "subj": ["the morning sun", "this little win", "the open road", "my favorite song", "a good idea", "the whole weekend", "fresh coffee", "the city today"],
        "verb": ["sparkles", "lifts me up", "keeps giving", "turns golden", "runs ahead of me", "feels brand new", "lands perfectly"],
        "comp": ["like a small celebration", "and i am here for it", "straight into my hands", "before the day even starts", "with room to spare", "right on time"],
        "solo": ["today everything feels possible!", "i could run the whole way home.", "small wins keep finding me.", "the sun is out and so am i.", "i keep smiling at nothing in particular."],
    },
    "melancholy": {
        "subj": ["the empty chair", "an old photograph", "the last train", "this slow evening", "a name i forgot", "the rain again", "november", "the unread letter"],
        "verb": ["stays", "fades", "keeps returning", "sits with me", "drifts away", "reminds me", "waits unanswered", "settles in"],
        "comp": ["long after everyone left", "like it always does", "in the corner of the room", "without saying why", "the way old things do", "just out of reach", "for one more day"],
        "solo": ["some days arrive heavier than others.", "i miss things i cannot name.", "the light leaves early this time of year.", "i keep the old messages i should delete.", "it is quiet in a way that aches."],
    },
    "angry": {
        "subj": ["the noise", "this mess", "the same excuse", "their promise", "the deadline", "that comment", "the broken plan", "every shortcut"],
        "verb": ["slams", "cuts in", "lands wrong", "keeps piling up", "crosses the line", "hits a nerve", "falls apart", "grinds on"],
        "comp": ["again and again", "right in my face", "past the last warning", "and i am done", "without a single apology", "one more time"],
        "solo": ["enough is enough!", "i am done pretending this is fine.", "say it straight or do not say it.", "the same excuse, again!", "i will not carry this for everyone."],
    },
    "dreamy": {
        "subj": ["a city of glass", "the pale moon", "a half-remembered song", "the slow clouds", "a door in the fog", "the sleeping sea", "a paper boat", "the violet hour"],
        "verb": ["floats", "glows", "drifts", "hums", "opens", "dissolves", "waits", "echoes"],
        "comp": ["somewhere behind my eyes", "like a scene from another life", "at the edge of sleep", "through the soft static", "under an upside-down sky", "without touching the ground", "in colors i cannot name"],
        "solo": ["somewhere between sleep and morning i saw a city of glass.", "the clouds looked like slow animals.", "i half remember a song from another life.", "the moon followed me the whole way home.", "time bent a little around the afternoon."],
    },
    "chaotic": {
        "subj": ["the toaster", "seven moons", "a sideways elevator", "my shadow", "the office printer", "a rogue semicolon", "tuesday itself", "the vending machine"],
        "verb": ["files a complaint", "declares independence", "tastes like static", "goes sideways", "multiplies", "quotes philosophy", "reboots the weather", "hums backwards"],
        "comp": ["for no documented reason", "at exactly 3:33", "in exchange for a map", "while nobody was looking", "under maritime law", "with great confidence", "again, allegedly"],
        "solo": ["the toaster filed a complaint.", "seven moons, one bus ticket.", "static tastes like tuesdays.", "i traded my shadow for a map.", "the elevator only goes sideways today."],
    },
}

HINTS = {
    "joyful": ["happy", "glad", "love", "sun", "smile", "laugh", "great", "wonderful"],
    "angry": ["angry", "hate", "furious", "enough", "stop", "damn"],
    "melancholy": ["sad", "miss", "lonely", "grey", "gray", "tired", "lost"],
    "dreamy": ["dream", "moon", "cloud", "imagine", "float", "sleep"],
    "chaotic": ["weird", "chaos", "random", "glitch", "absurd"],
}


def build_messages(mash, mood):
    """Shared prompt format: training and inference must stay identical."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"mood: {mood}\nmash: {mash}"},
    ]


def render_chat(tokenizer, messages, add_generation_prompt=False):
    """Chat template rendering that tolerates old and new tokenizers."""
    kw = dict(tokenize=False, add_generation_prompt=add_generation_prompt)
    try:
        # Qwen3-family templates accept this; others ignore or reject it
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kw)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kw)


def detect_mood(mash):
    """Infer mood from key zones, caps and punctuation. Mirrors POOLS."""
    s = mash.strip()
    if not s:
        return "calm"
    letters = [c for c in s if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.5:
        return "angry"
    if sum(c.isdigit() or c in "!@#$%&*~^" for c in s) / len(s) > 0.12:
        return "chaotic"
    if s.count("!") >= 2:
        return "joyful"
    if "..." in s:
        return "melancholy"
    base = [c for c in s.lower() if c.isalpha() or c in ";,."]
    n = max(1, len(base))
    if sum(c in LEFT for c in base) / n > 0.62:
        return "melancholy"
    if sum(c in HOME for c in base) / n > 0.72:
        return "calm"
    if sum(c in RIGHT for c in base) / n > 0.62:
        return "dreamy"
    return "joyful"


def simulate_mash(text, mood, rng):
    """Blind-typing simulation: keeps rhythm and length, destroys letters."""
    pool = POOLS[mood]
    out = []
    for word in text.split():
        core = re.sub(r"[^A-Za-z]", "", word)
        n = max(1, round(len(core) * rng.uniform(0.6, 1.3))) if core else 1
        if core and rng.random() < 0.10:
            piece = core[0] + "".join(rng.choice(pool) for _ in range(n - 1))
        else:
            piece = "".join(rng.choice(pool) for _ in range(n))
        tail = word[len(core):] if core else ""
        if tail.endswith("."):
            if mood == "melancholy" and rng.random() < 0.5:
                tail = "..."
            elif mood == "angry":
                tail = "!!"
            elif mood == "joyful" and rng.random() < 0.4:
                tail = "!"
        out.append(piece + tail)
    return " ".join(out)


def case_style(s, mood):
    if mood in ("calm", "dreamy", "melancholy"):
        return s[0].lower() + s[1:]
    s = s[0].upper() + s[1:]
    return re.sub(r"\bi\b", "I", s)


def synth_text(mood, rng):
    b = BANKS[mood]
    sents = []
    for _ in range(rng.randint(1, 4)):
        if rng.random() < 0.35:
            s = rng.choice(b["solo"])
        else:
            s = rng.choice(TEMPLATES).format(
                subj=rng.choice(b["subj"]), verb=rng.choice(b["verb"]), comp=rng.choice(b["comp"])
            )
        sents.append(case_style(s, mood))
    return " ".join(sents)


def guess_mood(text):
    low = text.lower()
    scores = {m: sum(w in low for w in words) for m, words in HINTS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "calm"


def load_corpus(path):
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    parts = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    out = []
    for p in parts:
        if len(p) > 600:
            sents = re.split(r"(?<=[.!?])\s+", p)
            for i in range(0, len(sents), 3):
                chunk = " ".join(sents[i:i + 3]).strip()
                if chunk:
                    out.append(chunk)
        else:
            out.append(" ".join(p.split()))
    return out


def cmd_build(args):
    rng = random.Random(args.seed)
    rows = []
    corpus = load_corpus(args.corpus) if args.corpus else []
    n_corpus = min(args.examples // 2, len(corpus) * 3) if corpus else 0
    for i in range(n_corpus):
        text = corpus[i % len(corpus)]
        mood = guess_mood(text)
        rows.append({"mash": simulate_mash(text, mood, rng), "mood": mood, "text": text})
    while len(rows) < args.examples:
        mood = rng.choice(MOODS)
        text = synth_text(mood, rng)
        rows.append({"mash": simulate_mash(text, mood, rng), "mood": mood, "text": text})
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} pairs to {args.out}")
    print("moods:", dict(Counter(r["mood"] for r in rows)))
    for r in rows[:2]:
        print("\nmash:", r["mash"], "\nmood:", r["mood"], "\ntext:", r["text"])


def cmd_record(args):
    path = Path(args.out)
    print("record real pairs: type the text you meant, then mash blindly. empty text to finish.")
    n = 0
    while True:
        try:
            text = input("intended text> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        mash = input("blind mash>   ").strip()
        if not mash:
            continue
        mood = detect_mood(mash)
        override = input(f"mood [{mood}]> ").strip()
        if override in MOODS:
            mood = override
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"mash": mash, "mood": mood, "text": text}, ensure_ascii=False) + "\n")
        n += 1
    print(f"appended {n} pairs to {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="generate synthetic pairs")
    b.add_argument("--out", default="vibe_train.jsonl")
    b.add_argument("--examples", type=int, default=3000)
    b.add_argument("--seed", type=int, default=13)
    b.add_argument("--corpus", default=None, help="optional .txt of your own writing")
    r = sub.add_parser("record", help="record real mash -> text pairs")
    r.add_argument("--out", default="vibe_train.jsonl")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        cmd_build(args)
    else:
        cmd_record(args)


if __name__ == "__main__":
    main()
