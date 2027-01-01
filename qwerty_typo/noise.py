"""Physics-grounded QWERTY noise generator (Sumire layout 2D Gaussian + two-thumb
transposition bias + cognitive English misspellings) with strict collision guards:

  1. Equivalent-Romaji collision guard: rejects noisy romaji where `romaji_to_kana(noisy) == to_kana(clean)`.
  2. Context-free real-word collision guard: rejects English/Romaji noises that accidentally
     land on another high-frequency valid word when no left context is present.
  3. 100% Edit-Tag Round-Trip guarantee (including automatic 2-pass decomposition).

Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Optional, Sequence

from .resources import (
    KNOWN_EN_MISSPELLINGS_DENY,
    UNAMBIGUOUS_CONTRACTION_DROPS,
    load_ja_common_words,
)
from .romaji import kana_to_romaji, romaji_to_kana, sample_romaji_profile
from .vocab import (
    CHAR_TO_ID,
    EDIT_TARGET_SET,
    KEEP_TAG,
    MAX_RO_INPUT_LEN,
    MAX_RO_LEFT_CTX_CHARS,
    apply_qwerty_tags,
    classify_edit_type,
    compute_qwerty_edit_tags,
    decompose_to_passes,
    normalize_ro_left_context,
)

if TYPE_CHECKING:
    from .leak_guard import EvalLeakGuard

# Sumire standard 3-row QWERTY physical centers (in key-width units, matching qwerty_layout.xml)
QWERTY_KEY_COORDS: dict[str, tuple[float, float]] = {
    # Row 0 (y=0.0): 10 keys
    "q": (0.0, 0.0), "w": (1.0, 0.0), "e": (2.0, 0.0), "r": (3.0, 0.0), "t": (4.0, 0.0),
    "y": (5.0, 0.0), "u": (6.0, 0.0), "i": (7.0, 0.0), "o": (8.0, 0.0), "p": (9.0, 0.0),
    # Row 1 (y=1.0): 9 keys centered (+0.5 offset)
    "a": (0.5, 1.0), "s": (1.5, 1.0), "d": (2.5, 1.0), "f": (3.5, 1.0), "g": (4.5, 1.0),
    "h": (5.5, 1.0), "j": (6.5, 1.0), "k": (7.5, 1.0), "l": (8.5, 1.0),
    # Row 2 (y=2.0): 7 keys centered (+1.5 offset)
    "z": (1.5, 2.0), "x": (2.5, 2.0), "c": (3.5, 2.0), "v": (4.5, 2.0),
    "b": (5.5, 2.0), "n": (6.5, 2.0), "m": (7.5, 2.0),
    # Hyphen/prolonged key (top-right / shifted on mobile QWERTY, near p/o/l)
    "-": (9.5, 0.4),
}

LEFT_THUMB_KEYS: frozenset[str] = frozenset("qwertasdfgzxcvb")
RIGHT_THUMB_KEYS: frozenset[str] = frozenset("yuiophjklnm-")


def _build_2d_gaussian_neighbor_table(
    sigma_x: float = 0.56,
    sigma_y: float = 0.44,
    max_dist: float = 1.65,
) -> dict[str, list[tuple[str, float]]]:
    """Precompute normalized 2D anisotropic Gaussian confusion probabilities per QWERTY key."""
    table: dict[str, list[tuple[str, float]]] = {}
    two_sx2 = 2.0 * sigma_x * sigma_x
    two_sy2 = 2.0 * sigma_y * sigma_y

    for k1, (x1, y1) in QWERTY_KEY_COORDS.items():
        if k1 == "-":
            continue
        cands: list[tuple[str, float]] = []
        for k2, (x2, y2) in QWERTY_KEY_COORDS.items():
            if k1 == k2 or k2 == "-":
                continue
            dx = x2 - x1
            dy = y2 - y1
            if math.hypot(dx, dy) > max_dist:
                continue
            w = math.exp(-(dx * dx) / two_sx2 - (dy * dy) / two_sy2)
            if w >= 0.01:
                cands.append((k2, w))
        total = sum(w for _, w in cands)
        if total > 0:
            cands = [(k, w / total) for k, w in sorted(cands, key=lambda kv: -kv[1])]
        table[k1] = cands
    # Hyphen confusion (near p/o/l on JP mobile QWERTY)
    table["-"] = [("p", 0.50), ("l", 0.30), ("o", 0.20)]
    return table


_PRIORS_PATH = Path(__file__).resolve().parent.parent / "resources" / "empirical_qwerty_priors.json"
_ASCII_LETTERS_SET: frozenset[str] = frozenset(chr(c) for c in range(ord("a"), ord("z") + 1))


def _load_empirical_key_confusion(priors_path: Path = _PRIORS_PATH) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Load aggregate phone/desktop QWERTY confusion priors (a..z targets only; zero spaces/punct)."""
    if not priors_path.is_file():
        return {}, {}
    try:
        raw = json.loads(priors_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}
    conf = raw.get("empirical_key_confusion", {})
    parsed: list[dict[str, dict[str, float]]] = []
    for dev in ("phone", "desktop"):
        dev_raw = conf.get(dev, {}) if isinstance(conf, dict) else {}
        dev_map: dict[str, dict[str, float]] = {}
        for src_k, items in dev_raw.items():
            if src_k not in _ASCII_LETTERS_SET or not isinstance(items, list):
                continue
            filtered: dict[str, float] = {}
            total = 0.0
            for pair in items:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    continue
                tgt_k, prob = str(pair[0]), float(pair[1])
                if tgt_k in _ASCII_LETTERS_SET and tgt_k != src_k and prob > 0.0:
                    filtered[tgt_k] = filtered.get(tgt_k, 0.0) + prob
                    total += prob
            if total > 0.0:
                dev_map[src_k] = {k: v / total for k, v in filtered.items()}
        parsed.append(dev_map)
    return parsed[0], parsed[1]


def _build_blended_qwerty_neighbor_table(
    w_phone: float = 0.60,
    w_desktop: float = 0.20,
    w_gaussian: float = 0.20,
) -> dict[str, list[tuple[str, float]]]:
    """Blend empirical TSI UIST2024 smartphone/desktop touch priors with analytic 2D Gaussian.

    Guarantees:
      - Every target key for `a..z` is strictly in `a..z` and != source key (zero space/punct leaks).
      - Probabilities per key are strictly positive and sum to 1.0.
      - Falls back gracefully to pure 2D Gaussian for keys absent from empirical observations.
    """
    gauss = _build_2d_gaussian_neighbor_table()
    emp_phone, emp_desktop = _load_empirical_key_confusion()
    if not emp_phone and not emp_desktop:
        return gauss

    blended: dict[str, list[tuple[str, float]]] = {}
    for ch in sorted(_ASCII_LETTERS_SET):
        g_map = dict(gauss.get(ch, ()))
        p_map = emp_phone.get(ch)
        d_map = emp_desktop.get(ch)
        wp = w_phone if p_map else 0.0
        wd = w_desktop if d_map else 0.0
        wg = w_gaussian if g_map else 0.0
        wsum = wp + wd + wg
        if wsum <= 0.0:
            blended[ch] = gauss.get(ch, [])
            continue
        wp /= wsum
        wd /= wsum
        wg /= wsum
        keys = set(g_map.keys()) | (set(p_map.keys()) if p_map else set()) | (set(d_map.keys()) if d_map else set())
        merged: dict[str, float] = {}
        for k in keys:
            if k not in _ASCII_LETTERS_SET or k == ch:
                continue
            val = wp * (p_map.get(k, 0.0) if p_map else 0.0) + wd * (d_map.get(k, 0.0) if d_map else 0.0) + wg * g_map.get(k, 0.0)
            if val > 1e-4:
                merged[k] = val
        tot = sum(merged.values())
        if tot > 0.0:
            blended[ch] = [(k, v / tot) for k, v in sorted(merged.items(), key=lambda kv: -kv[1])]
        else:
            blended[ch] = gauss.get(ch, [])
    blended["-"] = list(gauss.get("-", [("p", 0.50), ("l", 0.30), ("o", 0.20)]))
    return blended


QWERTY_NEIGHBORS: dict[str, list[tuple[str, float]]] = _build_blended_qwerty_neighbor_table()


def build_en_prefix_and_ambiguity_sets(
    words_or_counts: Counter[str] | Iterable[str],
    top_k: int = 30_000,
) -> tuple[frozenset[str], frozenset[str]]:
    """Build two fast O(1) English guard sets from the top-`top_k` English words (~0.2s):

      1. `en_prefix_set`: ALL full-length prefixes `w[:k]` for `3 <= k < len(w)` (eliminates
         long-prefix collisions like `hopefull`/`officiall`/`populat`/`emotiona`).
      2. `ambig_ctx_free_typos`: all non-word strings of length 3..7 reachable via 1-edit
         (omit / 2D-sub / swap) from >= 2 distinct top English words (`dae`, `shae`, `lst`,
         `ight`, `eay`, `fae`, `wae`, `rie`, ...). When `generate_en_sample` encounters one
         of these under context dropout, it preserves `left_ctx` (treating it as contextual
         multi-target) or retries if truly sentence-start!
    """
    if isinstance(words_or_counts, Counter):
        top_words = [w for w, _ in words_or_counts.most_common(top_k)]
    else:
        top_words = list(words_or_counts)[:top_k]

    en_prefix_set = frozenset(w[:k] for w in top_words for k in range(3, len(w)))

    typo_owner: dict[str, str] = {}
    ambig: set[str] = set()

    def _mark(cand: str, owner: str) -> None:
        if cand in ambig:
            return
        prev = typo_owner.get(cand)
        if prev is None:
            typo_owner[cand] = owner
        elif prev != owner:
            ambig.add(cand)

    for w in top_words:
        lw = len(w)
        if lw < 3 or lw > 7:
            continue
        if lw >= 4:
            for i in range(lw - 1):
                _mark(w[:i] + w[i + 1 :], w)
        if lw <= 6:
            for i, ch in enumerate(w):
                for nb, _ in QWERTY_NEIGHBORS.get(ch, ()):
                    _mark(w[:i] + nb + w[i + 1 :], w)
            for i in range(lw - 1):
                if w[i] != w[i + 1]:
                    _mark(w[:i] + w[i + 1] + w[i] + w[i + 2 :], w)

    typo_owner.clear()
    return en_prefix_set, frozenset(ambig)


def sample_qwerty_neighbor(ch: str, rng: random.Random) -> Optional[str]:
    cands = QWERTY_NEIGHBORS.get(ch)
    if not cands:
        return None
    r = rng.random()
    acc = 0.0
    for k, p in cands:
        acc += p
        if r <= acc:
            return k
    return cands[-1][0]


# CC0 rule-based English cognitive spelling errors (pattern -> replacement)
# Covers high-frequency non-keyboard human spelling errors without any CC-BY-SA source.
_EN_COGNITIVE_RULES: tuple[tuple[str, str], ...] = (
    ("ie", "ei"),
    ("ei", "ie"),
    ("definitely", "definately"),
    ("separate", "seperate"),
    ("occurred", "occured"),
    ("occurrence", "occurence"),
    ("tomorrow", "tommorow"),
    ("tomorrow", "tomorow"),
    ("accommodate", "accomodate"),
    ("accommodation", "accomodation"),
    ("necessary", "neccessary"),
    ("necessary", "necesary"),
    ("government", "goverment"),
    ("environment", "enviroment"),
    ("independent", "independant"),
    ("recommend", "recomend"),
    ("successful", "succesful"),
    ("committee", "commitee"),
    ("calendar", "calender"),
    ("until", "untill"),
    ("truly", "truely"),
    ("weird", "wierd"),
    ("their", "thier"),
    ("friend", "freind"),
    ("receive", "recieve"),
    ("believe", "beleive"),
    ("because", "becuase"),
    ("because", "becase"),
    ("probably", "probaly"),
    ("definitely", "definitly"),
    ("immediately", "immediatly"),
    ("unfortunately", "unfortunatly"),
    ("restaurant", "resturant"),
    ("business", "buisness"),
    ("different", "diffrent"),
    ("interesting", "intresting"),
    ("experience", "experiance"),
    ("maintenance", "maintainance"),
    ("schedule", "scedule"),
    ("colleague", "collegue"),
    ("guarantee", "garantee"),
    ("privilege", "priviledge"),
    ("rhythm", "rythm"),
    ("embarrass", "embarass"),
    ("beginning", "begining"),
    ("disappear", "dissapear"),
    ("disappoint", "dissapoint"),
    ("available", "availible"),
    ("beautiful", "beautifull"),
    ("useful", "usefull"),
    ("careful", "carefull"),
    ("helpful", "helpfull"),
    ("wonderful", "wonderfull"),
    ("successful", "successfull"),
    ("grammar", "grammer"),
    ("writer", "writter"),
    ("favorite", "favorit"),
    ("generation", "genaration"),
    ("immediately", "imediately"),
    ("business", "bussines"),
    ("restaurant", "restaraunt"),
    ("questionnaire", "questionaire"),
    ("questionnaire", "questionnare"),
    # Additional CC0 common misspellings aligned with KNOWN_EN_MISSPELLINGS_DENY
    ("argument", "arguement"),
    ("achieve", "acheive"),
    ("across", "accross"),
    ("address", "adress"),
    ("aggressive", "agressive"),
    ("amateur", "amature"),
    ("apparent", "apparant"),
    ("basically", "basicly"),
    ("bizarre", "bizzare"),
    ("coming", "comming"),
    ("completely", "completly"),
    ("conscious", "concious"),
    ("curiosity", "curiousity"),
    ("deceive", "decieve"),
    ("dilemma", "dilemna"),
    ("disappear", "disapear"),
    ("existence", "existance"),
    ("familiar", "familar"),
    ("finally", "finaly"),
    ("foreign", "foriegn"),
    ("forty", "fourty"),
    ("forward", "foward"),
    ("further", "futher"),
    ("grateful", "greatful"),
    ("guard", "gaurd"),
    ("happened", "happend"),
    ("harass", "harrass"),
    ("hierarchy", "heirarchy"),
    ("hygiene", "hygeine"),
    ("ignorance", "ignorence"),
    ("independence", "independance"),
    ("intelligence", "inteligence"),
    ("interrupt", "interupt"),
    ("irresistible", "irresistable"),
    ("knowledge", "knowlege"),
    ("liaison", "liason"),
    ("library", "libary"),
    ("lonely", "lonley"),
    ("millennium", "millenium"),
    ("misspell", "mispell"),
    ("niece", "neice"),
    ("noticeable", "noticable"),
    ("occasion", "occassion"),
    ("occurrence", "occurance"),
    ("opportunity", "oppertunity"),
    ("parliament", "parliment"),
    ("particularly", "particulary"),
    ("peculiar", "pecular"),
    ("perceive", "percieve"),
    ("permanent", "permanant"),
    ("persistent", "persistant"),
    ("piece", "peice"),
    ("possession", "posession"),
    ("precede", "preceed"),
    ("preferred", "prefered"),
    ("presence", "presance"),
    ("pronunciation", "pronounciation"),
    ("prove", "proove"),
    ("really", "realy"),
    ("recommend", "reccommend"),
    ("ridiculous", "rediculous"),
    ("relevant", "relavant"),
    ("remember", "rember"),
    ("repetition", "repitition"),
    ("resistance", "resistence"),
    ("responsibility", "responsability"),
    ("sense", "sence"),
    ("sentence", "sentance"),
    ("separately", "seperately"),
    ("seize", "sieze"),
    ("similar", "similer"),
    ("sincerely", "sincerly"),
    ("speech", "speach"),
    ("strength", "strenght"),
    ("succeed", "succede"),
    ("surprise", "suprise"),
    ("surprise", "surprize"),
    ("temperature", "temperture"),
    ("tendency", "tendancy"),
    ("together", "togehter"),
    ("tongue", "tounge"),
    ("transferred", "transfered"),
    ("twelfth", "twelth"),
    ("tyranny", "tyrany"),
    ("unnecessary", "unecessary"),
    ("usually", "usally"),
    ("vacuum", "vacume"),
    ("vegetable", "vegtable"),
    ("vehicle", "vehical"),
    ("vengeance", "vengence"),
    ("visible", "visable"),
    ("wherever", "whereever"),
    ("writing", "writeing"),
    ("writing", "writting"),
    # General morphological / phonetic patterns (guarded by real-word overcorrection check)
    ("able", "ible"),
    ("ible", "able"),
    ("itive", "ative"),
    ("ative", "itive"),
    ("tion", "sion"),
    ("ance", "ence"),
    ("ence", "ance"),
    ("ci", "si"),
    ("ce", "se"),
    ("ely", "ly"),
    ("ment", "mant"),
    ("ph", "f"),
    ("kn", "n"),
    ("wr", "r"),
)

_VOWELS = frozenset("aiueo")
_RO_PARTICLES = frozenset("はがをにでともへの")
_RO_AUX_PREFIXES = (
    "です", "ます", "ました", "ません", "ない", "たい", "ている", "ていた",
    "から", "まで", "けど", "ので", "のに", "こと", "もの",
)
_RO_AUX_HOMONYMS = frozenset({"ます", "です", "とう", "いい"})
_HIRAGANA_VALID = frozenset([chr(c) for c in range(0x3041, 0x3095)] + ["ー"])


def is_en_real_word_overcorrection(
    eff_ctx: str,
    noisy: str,
    word: str,
    valid_en_words: frozenset[str],
) -> bool:
    """Return True if `(eff_ctx, noisy) -> word` would over-correct ANY word in `valid_en_words`.

    PURE ZERO-EXCEPTION REAL-WORD PROTECTION:
    Because `UNAMBIGUOUS_CONTRACTION_DROPS` (`dont`, `cant`, `wont`, `ive`, `im`, ...) is strictly
    disjoint from `valid_en_words`, ANY `noisy in valid_en_words` (with `noisy != word`) is
    unconditionally forbidden with ZERO exceptions!
    """
    return noisy != word and noisy in valid_en_words


def is_ro_real_word_overcorrection(
    clean_kana: str,
    noisy_kana: str,
    ja_valid_words: frozenset[str],
) -> bool:
    """Return True if `noisy_kana -> clean_kana` would over-correct a natural valid Japanese word/phrase.

    Examples caught (returns True):
      - Whole valid words: `たてる <- たべる`, `かわ <- かま`, `なかの <- ながの`
      - Mutated real-word chunks at clean boundaries: `わたしはかう <- わたしはかく`,
        `くるまをかう <- くるまをかく`, `ほんをのむ <- ほんをよむ`, `でんしゃになる <- でんしゃにのる`,
        `うにをみる <- うみをみる`, `あしたあく <- あしたいく`, `きょうはさむい <- きょうはねむい`
      - Particle-to-particle swaps anywhere in a multi-word phrase: `わたしがかく <- わたしはかく`,
        `がっこうへいく <- がっこうにいく`
    Preserves genuine pure-hiragana typos inside unbroken words (`ありがよう`, `ありがろう`, `かわいう`, `わかりなす`).
    """
    if noisy_kana == clean_kana:
        return False
    # Broken ASCII consonant cluster (`arigatpu -> ありがtぷ`, `watasji -> わたsjい`) is never natural Japanese
    if any(ch not in _HIRAGANA_VALID for ch in noisy_kana):
        return False
    # 1. Whole-string valid Japanese word (any length!)
    if noisy_kana in ja_valid_words:
        return True
    # Do not split inside an unbroken single valid Japanese word (preserves `ありがとう -> ありがよう`, `かわいい -> かわいう`)
    if clean_kana in ja_valid_words:
        return False

    n_len, c_len = len(noisy_kana), len(clean_kana)
    lcp = 0
    lim = min(n_len, c_len)
    while lcp < lim and noisy_kana[lcp] == clean_kana[lcp]:
        lcp += 1
    lcs = 0
    while lcs < (lim - lcp) and noisy_kana[n_len - 1 - lcs] == clean_kana[c_len - 1 - lcs]:
        lcs += 1
    n_end = n_len - lcs

    # 2. Single-kana particle-to-particle swap anywhere in phrase (`わたしはかく` <-> `わたしがかく`)
    if n_len == c_len and n_end == lcp + 1 and lcp >= 2:
        if clean_kana[lcp] in _RO_PARTICLES and noisy_kana[lcp] in _RO_PARTICLES:
            return True

    # 3. Minimal mutated real-word replacement at clean morpheme/particle boundaries
    for s in range(max(0, n_end - 8), lcp + 1):
        prev_is_particle = s > 0 and noisy_kana[s - 1] in _RO_PARTICLES
        left_ok = (s == 0) or prev_is_particle
        if not left_ok:
            for k in range(2, min(8, s) + 1):
                if noisy_kana[s - k : s] in ja_valid_words:
                    left_ok = True
                    break
        if not left_ok:
            continue
        for e in range(max(n_end, s + 2), min(n_len, s + 8) + 1):
            n_span = noisy_kana[s:e]
            if n_span not in ja_valid_words:
                continue
            c_e = c_len - (n_len - e)
            if c_e <= s:
                continue
            c_span = clean_kana[s:c_e]
            if c_span == n_span or c_span not in ja_valid_words:
                continue
            # Avoid false flags on verb-stem + auxiliary homonyms (`わかります -> わかりなす`)
            if c_span in _RO_AUX_HOMONYMS and not prev_is_particle:
                continue
            right_ok = (
                (e == n_len)
                or (noisy_kana[e] in _RO_PARTICLES)
                or noisy_kana[e:].startswith(_RO_AUX_PREFIXES)
            )
            if not right_ok:
                for k in range(2, min(8, n_len - e) + 1):
                    if noisy_kana[e : e + k] in ja_valid_words:
                        right_ok = True
                        break
            if right_ok:
                return True
    return False


def _inject_single_substitution(s: str, rng: random.Random) -> Optional[str]:
    idxs = [i for i, ch in enumerate(s) if ch in QWERTY_NEIGHBORS]
    if not idxs:
        return None
    pos = rng.choice(idxs)
    repl = sample_qwerty_neighbor(s[pos], rng)
    if not repl or repl == s[pos]:
        return None
    return s[:pos] + repl + s[pos + 1 :]


def _inject_single_transposition(s: str, rng: random.Random) -> Optional[str]:
    """Two-thumb transposition: cross-hand adjacent pairs weighted 2.5x higher."""
    if len(s) < 2:
        return None
    candidates: list[tuple[int, float]] = []
    for i in range(len(s) - 1):
        a, b = s[i], s[i + 1]
        if a == b or a not in EDIT_TARGET_SET or b not in EDIT_TARGET_SET:
            continue
        cross_hand = (a in LEFT_THUMB_KEYS and b in RIGHT_THUMB_KEYS) or (
            a in RIGHT_THUMB_KEYS and b in LEFT_THUMB_KEYS
        )
        candidates.append((i, 2.5 if cross_hand else 1.0))
    if not candidates:
        return None
    total = sum(w for _, w in candidates)
    r = rng.random() * total
    acc = 0.0
    pos = candidates[-1][0]
    for i, w in candidates:
        acc += w
        if r <= acc:
            pos = i
            break
    return s[:pos] + s[pos + 1] + s[pos] + s[pos + 2 :]


def _is_ro_triple_n(s: str, idx: int) -> bool:
    """Return True if `s[idx]` belongs to a Romaji `nnn` sequence (`ん + な行`)."""
    if idx < 0 or idx >= len(s) or s[idx] != "n":
        return False
    n = len(s)
    return (
        (idx >= 2 and s[idx - 2 : idx + 1] == "nnn")
        or (1 <= idx <= n - 2 and s[idx - 1 : idx + 2] == "nnn")
        or (idx <= n - 3 and s[idx : idx + 3] == "nnn")
    )


def _inject_single_omission(
    s: str,
    rng: random.Random,
    is_romaji: bool,
    allow_trailing: bool = False,
) -> Optional[str]:
    """Inject realistic omission: leading, internal double-letter collapse, Romaji vowel drop, or internal drop.

    Strictly forbids trailing-position drops when `allow_trailing=False` (including trailing `nn -> n`
    or trailing double vowel `ii -> i`, which collide with mid-typing Clean Prefixes!).
    """
    n = len(s)
    # Never drop a 3-char English word down to an ultra-ambiguous 2-char token (`hw`, `hs`, `nw`, `bt`),
    # and never drop a <=5-char Romaji word (`b-ru`, `m-do`, `ktai`, `aai`, `taio` multi-way collisions!).
    if (not is_romaji and n <= 3) or (is_romaji and n < 6):
        return None

    # 1) Double-letter collapse (respects allow_trailing so trailing `nn`/`ii` is NEVER dropped when False!)
    # For Romaji, never collapse `nnn` (`ん+な行`) into `nn` (`ん+母音`), which causes `nni -> nnni` hallucinations!
    max_dbl = n - 1 if allow_trailing else n - 2
    doubles = [
        i for i in range(max_dbl)
        if s[i] == s[i + 1] and not (is_romaji and _is_ro_triple_n(s, i))
    ]
    if doubles and rng.random() < 0.35:
        pos = rng.choice(doubles)
        return s[:pos] + s[pos + 1 :]

    # 2) Leading omission (<BOS> + $APPEND_* training signal)
    # For English require n >= 6 so 5-letter `_ight`/`_ound`/`_ouse` words don't collapse into 7-way collisions!
    # For Romaji, tighten to n >= 10, p=0.07 and skip leading vowels/w/h to prevent `<BOS_RO>` `$APPEND_*`
    # hallucinations on valid Japanese vowel/particle/h-initial starts (`womotonidezain`, `tohaie...`, `hashinreki`).
    if is_romaji:
        if n >= 10 and rng.random() < 0.07 and s[0] not in "oaiuewh":
            return s[1:]
    else:
        if n >= 6 and rng.random() < 0.16:
            return s[1:]

    # 3) Romaji vowel drop (very common QWERTY romaji slip: arigatou -> arigtou)
    if is_romaji and rng.random() < 0.40:
        hi_v = n if allow_trailing else n - 1
        vowel_idxs = [i for i in range(1, hi_v) if s[i] in _VOWELS]
        if vowel_idxs:
            pos = rng.choice(vowel_idxs)
            return s[:pos] + s[pos + 1 :]

    # 4) Internal (or guarded trailing) omission (never drop apostrophe from possessive `'s` into plural `s`!)
    hi = n - 1 if allow_trailing else n - 2
    if hi < 1:
        return None
    valid_pos = [
        i for i in range(1, hi + 1)
        if not (not is_romaji and s[i] == "'" and s.replace("'", "") not in UNAMBIGUOUS_CONTRACTION_DROPS)
        and not (is_romaji and _is_ro_triple_n(s, i))
    ]
    if not valid_pos:
        return None
    pos = rng.choice(valid_pos)
    return s[:pos] + s[pos + 1 :]


def _sample_neighbor_filtered(
    ch: str,
    rng: random.Random,
    *,
    exclude: frozenset[str] = frozenset(),
) -> Optional[str]:
    cands = [(k, w) for k, w in QWERTY_NEIGHBORS.get(ch, ()) if k not in exclude]
    if not cands:
        return None
    total = sum(w for _, w in cands)
    if total <= 0.0:
        return None
    r = rng.random() * total
    acc = 0.0
    for k, w in cands:
        acc += w
        if r <= acc:
            return k
    return cands[-1][0]


def _inject_single_insertion(
    s: str,
    rng: random.Random,
    is_romaji: bool = False,
    allow_vowel_bounce: bool = False,
) -> Optional[str]:
    """Inject bounce double-tap or adjacent-key graze insertion.

    For Romaji (`is_romaji=True`):
      - By default suppresses ALL doubled-vowel insertions (`aa/ii/uu/ee/oo`), preventing `$DELETE`
        bias against legitimate Japanese long vowels (`byoukippoinaa`, `goukakushitaakashitoshite`).
      - When `allow_vowel_bounce=True` (v5 spatial/multi-guard mode), callers must verify the
        resulting kana is not in `ja_valid_words`.
      - Also suppresses bounce double-tap on `nkstpc` (prevents deleting legitimate sokuon / `nn`).
    """
    n = len(s)
    if n < 2:
        return None
    pos = rng.randint(0, n - 1)
    ch = s[pos]
    if not is_romaji:
        if rng.random() < 0.45:
            ins = ch
        else:
            ins = sample_qwerty_neighbor(ch, rng)
            if not ins:
                ins = ch
        if rng.random() < 0.5:
            return s[:pos] + ins + s[pos:]
        return s[: pos + 1] + ins + s[pos + 1 :]

    # Romaji-safe insertion: zero sokuon/`n` bounce; vowel bounce only when explicitly allowed
    ins_pos = pos if rng.random() < 0.5 else pos + 1
    if ch in _VOWELS:
        if allow_vowel_bounce:
            return s[:pos] + ch + ch + s[pos + 1 :]
        ins = _sample_neighbor_filtered(ch, rng, exclude=_VOWELS)
        if not ins:
            return None
    elif ch not in "nkstpc" and rng.random() < 0.25:
        ins = ch
    else:
        banned: set[str] = set()
        if ins_pos > 0 and s[ins_pos - 1] in _VOWELS:
            banned.add(s[ins_pos - 1])
        if ins_pos < n and s[ins_pos] in _VOWELS:
            banned.add(s[ins_pos])
        ins = _sample_neighbor_filtered(ch, rng, exclude=frozenset(banned)) if banned else sample_qwerty_neighbor(ch, rng)
        if not ins:
            return None

    # Final guard against accidental doubled vowel (`aa/ii/uu/ee/oo`)
    if not allow_vowel_bounce and ins in _VOWELS:
        if (ins_pos > 0 and s[ins_pos - 1] == ins) or (ins_pos < n and s[ins_pos] == ins):
            return None
    return s[:ins_pos] + ins + s[ins_pos:]


def _inject_two_edits(s: str, rng: random.Random, is_romaji: bool) -> Optional[str]:
    """Apply a diversified pair of realistic QWERTY edits for multi-error / 2-pass training."""
    r = rng.random()
    if r < 0.30:
        mid = _inject_single_substitution(s, rng)
        return _inject_single_substitution(mid, rng) if mid else None
    if r < 0.55:
        mid = _inject_single_substitution(s, rng)
        return _inject_single_omission(mid, rng, is_romaji=is_romaji, allow_trailing=False) if mid else None
    if r < 0.75:
        mid = _inject_single_omission(s, rng, is_romaji=is_romaji, allow_trailing=False)
        return _inject_single_substitution(mid, rng) if mid else None
    if r < 0.90:
        mid = _inject_single_substitution(s, rng)
        return _inject_single_transposition(mid, rng) if mid else None
    mid = _inject_single_insertion(s, rng, is_romaji=is_romaji)
    return _inject_single_substitution(mid, rng) if mid else None


def _inject_short_en_two_edits(
    s: str,
    rng: random.Random,
    *,
    subs_only: bool = False,
) -> Optional[str]:
    """Apply 2 realistic mobile fat-finger edits to short 3-5 letter English words."""
    if len(s) < 3:
        return None
    if subs_only or len(s) == 3 or rng.random() < 0.70:
        idxs = [i for i, ch in enumerate(s) if ch in QWERTY_NEIGHBORS]
        if len(idxs) < 2:
            return None
        p1, p2 = rng.sample(idxs, 2)
        r1 = sample_qwerty_neighbor(s[p1], rng)
        r2 = sample_qwerty_neighbor(s[p2], rng)
        if not r1 or not r2 or r1 == s[p1] or r2 == s[p2]:
            return None
        chars = list(s)
        chars[p1] = r1
        chars[p2] = r2
        return "".join(chars)
    mid = _inject_single_substitution(s, rng)
    return _inject_single_transposition(mid, rng) if mid else None


def _inject_en_cognitive(word: str, rng: random.Random) -> Optional[str]:
    """Inject realistic cognitive spelling error or unambiguous contraction apostrophe drop in English."""
    # Apostrophe omission ONLY for unambiguous non-word contractions (don't -> dont, can't -> cant),
    # NEVER for arbitrary possessives (`dog's -> dogs`, `consort's -> consorts`) that collide with plurals!
    if "'" in word and rng.random() < 0.70:
        cand = word.replace("'", "")
        if cand != word and cand in UNAMBIGUOUS_CONTRACTION_DROPS:
            return cand

    # Exact or substring rule matches (prefer exact common misspellings 80% of the time)
    exact_matches: list[str] = []
    sub_matches: list[str] = []
    for pat, repl in _EN_COGNITIVE_RULES:
        if pat == word:
            exact_matches.append(repl)
        elif len(pat) <= 5 and pat in word and len(word) >= 5:
            idx = word.find(pat)
            cand = word[:idx] + repl + word[idx + len(pat) :]
            if cand != word:
                sub_matches.append(cand)
    if exact_matches and (not sub_matches or rng.random() < 0.80):
        return rng.choice(exact_matches)
    if sub_matches:
        return rng.choice(sub_matches)

    # Double consonant add/drop (occurred -> occured, until -> untill)
    for i in range(1, len(word) - 1):
        if word[i] == word[i + 1] and word[i] not in _VOWELS:
            return word[:i] + word[i + 1 :]
    consonants = [i for i in range(1, len(word) - 1) if word[i] in "lmnprstc" and word[i - 1] != word[i] and word[i + 1] != word[i]]
    if consonants and rng.random() < 0.55:
        pos = rng.choice(consonants)
        return word[:pos] + word[pos] + word[pos:]
    return None


@dataclass(frozen=True)
class NoisySample:
    src: str
    tgt: str
    tags: list[str]
    category: str
    left_ctx: str = ""
    mode: str = "en"  # "en" or "ro"
    alt1_ids: Optional[list[int]] = None
    alt2_ids: Optional[list[int]] = None
    spatial_feats: Optional[list[tuple[float, float, float, float]]] = None


# Constants matching Sumire Android `SpatialTouchEstimator.estimateQwerty2D` 1-to-1
_QWERTY_SIGMA = 0.55
_QWERTY_TWO_SIGMA_SQ = 2.0 * _QWERTY_SIGMA * _QWERTY_SIGMA
_QWERTY_MAX_RADIUS = 1.65
_QWERTY_CLEAN_CENTER_PROB = 0.88
_QWERTY_MIN_ALT_PROB = 0.08


def estimate_qwerty_2d(
    tx: float,
    ty: float,
    committed_char: str,
) -> tuple[float, int, float, int, float]:
    """1-to-1 port of Sumire's `SpatialTouchEstimator.estimateQwerty2D` in key-width units.

    Returns `(committed_prob, alt1_id, alt1_prob, alt2_id, alt2_prob)`.
    IDs are `CHAR_TO_ID` indices (0 when clean center or no alternative >= 0.08).
    """
    committed_lower = committed_char.lower()
    scores: dict[str, float] = {}
    for ch, (kx, ky) in QWERTY_KEY_COORDS.items():
        if ch == "-":
            continue
        dx = tx - kx
        dy = ty - ky
        dist = math.hypot(dx, dy)
        if ch != committed_lower and dist > _QWERTY_MAX_RADIUS:
            continue
        w = math.exp(-(dx * dx + dy * dy) / _QWERTY_TWO_SIGMA_SQ)
        prev = scores.get(ch)
        if prev is None or w > prev:
            scores[ch] = w

    if committed_lower not in scores:
        scores[committed_lower] = 1.0

    top_entries = sorted(
        scores.items(),
        key=lambda kv: kv[1] + (1e-6 if kv[0] == committed_lower else 0.0),
        reverse=True,
    )[:4]
    total = max(1e-9, sum(v for _, v in top_entries))
    committed_prob = min(1.0, max(0.0, scores.get(committed_lower, total) / total))

    alts = [
        (ch, v / total)
        for ch, v in top_entries
        if ch != committed_lower and (v / total) >= _QWERTY_MIN_ALT_PROB
    ]
    alts.sort(key=lambda kv: -kv[1])
    alts = alts[:2]

    if committed_prob >= _QWERTY_CLEAN_CENTER_PROB and not alts:
        return committed_prob, 0, 0.0, 0, 0.0
    alt1_id = CHAR_TO_ID.get(alts[0][0], 0) if len(alts) >= 1 else 0
    alt1_prob = float(alts[0][1]) if len(alts) >= 1 else 0.0
    alt2_id = CHAR_TO_ID.get(alts[1][0], 0) if len(alts) >= 2 else 0
    alt2_prob = float(alts[1][1]) if len(alts) >= 2 else 0.0
    return committed_prob, alt1_id, alt1_prob, alt2_id, alt2_prob


def _sample_biased_touch(
    src_ch: str,
    target_ch: str,
    alpha: float,
    rng: random.Random,
    perp_sigma: float = 0.10,
) -> tuple[float, int, float, int, float]:
    cx, cy = QWERTY_KEY_COORDS[src_ch]
    nx, ny = QWERTY_KEY_COORDS[target_ch]
    dx = nx - cx
    dy = ny - cy
    dist = max(1e-6, math.hypot(dx, dy))
    px = -dy / dist
    py = dx / dist
    jitter = rng.gauss(0.0, perp_sigma)
    tx = cx + dx * alpha + px * jitter
    ty = cy + dy * alpha + py * jitter
    return estimate_qwerty_2d(tx, ty, src_ch)


def simulate_qwerty_spatial_features(
    src: str,
    tags: Sequence[str],
    rng: random.Random,
    spatial_dropout_prob: float = 0.25,
) -> tuple[list[int], list[int], list[tuple[float, float, float, float]]]:
    """Simulate realistic Sumire 2D QWERTY touch features aligned to `src[0..len(src)-1]`.

    Each feature tuple is `(has_spatial, uncertainty, alt1_prob, alt2_prob)` where
    `uncertainty = 1.0 - committed_prob`.
    """
    n = len(src)
    if n == 0 or (spatial_dropout_prob > 0.0 and rng.random() < spatial_dropout_prob):
        return [0] * n, [0] * n, [(0.0, 0.0, 0.0, 0.0)] * n

    alt1_ids: list[int] = []
    alt2_ids: list[int] = []
    feats: list[tuple[float, float, float, float]] = []
    has_tags = len(tags) == n + 1

    for i, ch in enumerate(src):
        if ch not in QWERTY_KEY_COORDS or ch == "-":
            alt1_ids.append(0)
            alt2_ids.append(0)
            feats.append((1.0, 0.0, 0.0, 0.0))
            continue

        tag = tags[i + 1] if has_tags else KEEP_TAG
        sampled: Optional[tuple[float, int, float, int, float]] = None

        if tag.startswith("$REPLACE_"):
            tgt_ch = tag[9:]
            if tgt_ch in QWERTY_KEY_COORDS and tgt_ch != "-" and tgt_ch != ch:
                cx, cy = QWERTY_KEY_COORDS[ch]
                nx, ny = QWERTY_KEY_COORDS[tgt_ch]
                if math.hypot(nx - cx, ny - cy) <= _QWERTY_MAX_RADIUS and rng.random() < 0.85:
                    sampled = _sample_biased_touch(ch, tgt_ch, rng.uniform(0.26, 0.49), rng, 0.10)
        elif tag == "$DELETE":
            neighbors: list[str] = []
            for nb_idx in (i - 1, i + 1):
                if 0 <= nb_idx < n:
                    nb_ch = src[nb_idx]
                    if nb_ch in QWERTY_KEY_COORDS and nb_ch != "-" and nb_ch != ch:
                        cx, cy = QWERTY_KEY_COORDS[ch]
                        nx, ny = QWERTY_KEY_COORDS[nb_ch]
                        if math.hypot(nx - cx, ny - cy) <= _QWERTY_MAX_RADIUS:
                            neighbors.append(nb_ch)
            if neighbors and rng.random() < 0.75:
                sampled = _sample_biased_touch(ch, rng.choice(neighbors), rng.uniform(0.26, 0.48), rng, 0.10)

        if sampled is None:
            cx, cy = QWERTY_KEY_COORDS[ch]
            if rng.random() < 0.75:
                ox = rng.gauss(0.0, 0.16)
                oy = rng.gauss(0.0, 0.16)
                rad = math.hypot(ox, oy)
                if rad > 0.35:
                    scale = 0.35 / rad
                    ox *= scale
                    oy *= scale
            else:
                # Realistic sloppy-but-correct near-border hard negative
                ox = rng.gauss(0.0, 0.30)
                oy = rng.gauss(0.0, 0.30)
                rad = math.hypot(ox, oy)
                if rad > 0.48:
                    scale = 0.48 / rad
                    ox *= scale
                    oy *= scale
            sampled = estimate_qwerty_2d(cx + ox, cy + oy, ch)

        c_prob, a1_id, a1_p, a2_id, a2_p = sampled
        alt1_ids.append(a1_id)
        alt2_ids.append(a2_id)
        feats.append((1.0, max(0.0, 1.0 - c_prob), a1_p, a2_p))

    return alt1_ids, alt2_ids, feats


simulate_ro_spatial_features = simulate_qwerty_spatial_features


def generate_en_sample(
    word: str,
    left_ctx: str,
    rng: random.Random,
    high_freq_en_words: frozenset[str],
    en_prefix_set: frozenset[str],
    is_guard: bool = False,
    context_dropout_prob: float = 0.35,
    max_retries: int = 8,
    leak_guard: Optional["EvalLeakGuard"] = None,
    ambig_ctx_free_typos: Optional[frozenset[str]] = None,
    enable_v5_spatial: bool = False,
    spatial_dropout_prob: float = 0.25,
) -> list[NoisySample]:
    """Generate 1 (or 2 for decomposed multi-edit) guaranteed-valid English training sample(s).

    Guards enforced:
      - Zero real-word over-correction (`is_en_real_word_overcorrection`)
      - Zero eval leak before & after context dropout (`leak_guard`)
      - Adaptive context dropout + `ambig_ctx_free_typos`: short/colliding typos (`dae`, `lst`,
        `shae`, `eay`) keep `left_ctx` when available (contextual multi-target disambiguation)
        and retry for an unambiguous edit when truly sentence-start (`left_ctx == ""`).
      - When `enable_v5_spatial=True` (`KTV5`): attaches realistic 2D QWERTY touch features,
        unlocks spatial-guided `sub_2d` typos that collide with rare dictionary prefixes, and
        adds short-word (3-5 char) fat-finger multi-edit training samples.
    """
    eff_drop_p = min(context_dropout_prob, 0.12) if len(word) <= 5 else context_dropout_prob
    eff_ctx = "" if (not left_ctx or rng.random() < eff_drop_p) else left_ctx
    # Post-dropout eval protection: NEVER drop a valid left_ctx to "" if ("", word) is held out in Gold/Val!
    if leak_guard is not None and not eff_ctx and left_ctx and leak_guard.is_en_word_empty_ctx_blocked(word):
        eff_ctx = left_ctx
    has_spatial_this_sample = enable_v5_spatial and (rng.random() >= spatial_dropout_prob)

    def _attach_en_spatial(
        src_s: str,
        tgt_s: str,
        tags_s: list[str],
        cat_s: str,
        ctx_s: str,
        *,
        force_keep_spatial: bool = False,
        force_drop_spatial: bool = False,
    ) -> NoisySample:
        if not enable_v5_spatial:
            return NoisySample(src_s, tgt_s, tags_s, cat_s, ctx_s, "en")
        if force_drop_spatial:
            drop_p = 1.0
        elif has_spatial_this_sample or force_keep_spatial:
            drop_p = 0.0
        else:
            drop_p = 1.0
        a1, a2, sf = simulate_qwerty_spatial_features(src_s, tags_s, rng, spatial_dropout_prob=drop_p)
        return NoisySample(
            src=src_s,
            tgt=tgt_s,
            tags=tags_s,
            category=cat_s,
            left_ctx=ctx_s,
            mode="en",
            alt1_ids=a1,
            alt2_ids=a2,
            spatial_feats=sf,
        )

    def _safe_clean(target_word: str, cat: str) -> list[NoisySample]:
        use_ctx = eff_ctx
        if leak_guard is not None and leak_guard.is_en_sample_leaked(use_ctx, target_word, target_word):
            if not use_ctx and left_ctx and not leak_guard.is_en_sample_leaked(left_ctx, target_word, target_word):
                use_ctx = left_ctx
            else:
                return []
        return [_attach_en_spatial(target_word, target_word, [KEEP_TAG] * (len(target_word) + 1), cat, use_ctx)]

    # Guard words are mostly Clean ($KEEP) to protect proper nouns/brands/abbreviations
    if is_guard:
        if rng.random() < 0.85 or len(word) < 3:
            return _safe_clean(word, "clean_guard")

    is_contraction = "'" in word and word.replace("'", "") in UNAMBIGUOUS_CONTRACTION_DROPS

    # Choose category according to target mix (legacy v2 vs v5 spatial+context)
    clean_cut = 0.19 if enable_v5_spatial else 0.20
    prefix_cut = 0.28 if enable_v5_spatial else 0.29
    r = rng.random()
    if r < clean_cut:
        return _safe_clean(word, "clean")
    if r < prefix_cut:
        # Clean Prefix (mid-typing protection): strictly len >= 3 and NEVER emit a contraction drop
        # or a known misspelling (`beautifull`, `carefull`, `successfull`, `untill`, `comming`)!
        # For contractions, explicitly protect stems before apostrophe (`doesn`, `didn`, `hasn`, ...) 50% of the time.
        if len(word) >= 5:
            if is_contraction and rng.random() < 0.50:
                apos_idx = word.find("'")
                if apos_idx >= 3:
                    stem = word[:apos_idx]
                    if stem not in UNAMBIGUOUS_CONTRACTION_DROPS and stem not in KNOWN_EN_MISSPELLINGS_DENY:
                        use_ctx = eff_ctx
                        if leak_guard is None or not leak_guard.is_en_sample_leaked(use_ctx, stem, stem):
                            return [_attach_en_spatial(stem, stem, [KEEP_TAG] * (len(stem) + 1), "clean_prefix", use_ctx)]
                        if not use_ctx and left_ctx and not leak_guard.is_en_sample_leaked(left_ctx, stem, stem):
                            return [_attach_en_spatial(stem, stem, [KEEP_TAG] * (len(stem) + 1), "clean_prefix", left_ctx)]
            for _ in range(max_retries):
                cut = rng.randint(3, len(word) - 1)
                pref = word[:cut]
                if pref in UNAMBIGUOUS_CONTRACTION_DROPS or pref in KNOWN_EN_MISSPELLINGS_DENY:
                    continue
                use_ctx = eff_ctx
                if leak_guard is not None and leak_guard.is_en_sample_leaked(use_ctx, pref, pref):
                    if not use_ctx and left_ctx and not leak_guard.is_en_sample_leaked(left_ctx, pref, pref):
                        use_ctx = left_ctx
                    else:
                        continue
                return [_attach_en_spatial(pref, pref, [KEEP_TAG] * (len(pref) + 1), "clean_prefix", use_ctx)]
        return _safe_clean(word, "clean")

    # For 2-char words (`if`, `of`, `in`, `at`, `as`, `or`, `to`), ONLY allow cross-hand transposition
    # when the result is non-word and non-ambiguous; never sub/insert/omit tiny 2-char words into chaos.
    if len(word) <= 2:
        if len(word) == 2 and word in ("if", "of", "in", "at", "as", "or", "to", "is", "it"):
            swapped = word[1] + word[0]
            if swapped not in high_freq_en_words and swapped not in ("on", "no", "so", "do", "go", "ti", "si"):
                if leak_guard is None or not leak_guard.is_en_sample_leaked(eff_ctx, swapped, word):
                    tags = compute_qwerty_edit_tags(swapped, word)
                    if tags is not None:
                        return [_attach_en_spatial(swapped, word, tags, "swap", eff_ctx)]
        return _safe_clean(word, "clean")

    # Noisy categories (remaining 71% legacy / 72% v5) for len(word) >= 3.
    # Strictly disable trailing-char omission (`allow_trailing=False`) because `word[:-1]` is a
    # valid mid-typing Clean Prefix (`movemen`, `underneat`, `celebrate`, `pound`)!
    sub_cut = 0.30 if enable_v5_spatial else 0.28
    swap_cut = 0.44 if enable_v5_spatial else 0.43
    omit_cut = 0.67 if enable_v5_spatial else 0.69
    ins_cut = 0.79 if enable_v5_spatial else 0.80
    cog_cut = 0.89 if enable_v5_spatial else 0.92

    for attempt in range(max_retries):
        if attempt == 0 and is_contraction and rng.random() < 0.45:
            noisy = word.replace("'", "")
            cat_hint = "cognitive"
        else:
            nr = rng.random()
            if nr < sub_cut:
                noisy = _inject_single_substitution(word, rng)
                cat_hint = "sub_2d"
            elif nr < swap_cut:
                noisy = _inject_single_transposition(word, rng)
                cat_hint = "swap"
            elif nr < omit_cut:
                noisy = _inject_single_omission(word, rng, is_romaji=False, allow_trailing=False)
                cat_hint = "omit"
            elif nr < ins_cut:
                noisy = _inject_single_insertion(word, rng, is_romaji=False)
                cat_hint = "ins"
            elif nr < cog_cut:
                noisy = _inject_en_cognitive(word, rng)
                cat_hint = "cognitive"
            else:
                # Diversified Multi-edit (2 errors) on longer words (and short mobile fat-finger words in v5)
                if len(word) >= 6:
                    noisy = _inject_two_edits(word, rng, is_romaji=False)
                    cat_hint = "multi"
                elif enable_v5_spatial and len(word) in (4, 5) and (has_spatial_this_sample or bool(eff_ctx)):
                    noisy = _inject_short_en_two_edits(word, rng)
                    cat_hint = "multi"
                elif enable_v5_spatial and len(word) == 3 and has_spatial_this_sample and rng.random() < 0.35:
                    noisy = _inject_short_en_two_edits(word, rng, subs_only=True)
                    cat_hint = "multi"
                else:
                    noisy = _inject_single_substitution(word, rng)
                    cat_hint = "sub_2d"

        if not noisy or noisy == word or len(noisy) < 3:
            continue
        # Rule B (Pure Zero-Exception Real-Word & Full-Length Clean-Prefix Guard):
        # 1) ALWAYS reject noisy strings colliding with ANY valid English word in `high_freq_en_words`.
        # 2) Reject ANY noisy string colliding with `en_prefix_set` (except known misspellings,
        #    spatial-guided sub_2d typos in v5, or `teh`/`helo`) and trailing omissions.
        is_unambiguous_contraction = (
            "'" in word
            and word.replace("'", "") == noisy
            and noisy in UNAMBIGUOUS_CONTRACTION_DROPS
        )
        is_known_misspelling = noisy in KNOWN_EN_MISSPELLINGS_DENY
        unlock_spatial_sub = enable_v5_spatial and has_spatial_this_sample and cat_hint == "sub_2d"
        if is_en_real_word_overcorrection(eff_ctx, noisy, word, high_freq_en_words):
            continue
        if not is_unambiguous_contraction:
            if len(noisy) < len(word) and word.startswith(noisy):
                continue
            if (
                noisy not in ("teh", "helo")
                and not is_known_misspelling
                and not unlock_spatial_sub
                and noisy in en_prefix_set
            ):
                continue

        # Rule C (Context-Aware Multi-Target Disambiguation):
        # If `noisy` collides across >= 2 common English words in empty context (`dae`, `lst`, `shae`, `eay`),
        # keep `left_ctx` when available (contextual disambiguation); retry if truly sentence-start!
        use_ctx = eff_ctx
        if (
            not use_ctx
            and ambig_ctx_free_typos
            and noisy in ambig_ctx_free_typos
            and not is_unambiguous_contraction
            and not is_known_misspelling
        ):
            if left_ctx:
                use_ctx = left_ctx
            elif not unlock_spatial_sub:
                continue

        passes = decompose_to_passes(noisy, word, max_passes=2)
        if not passes:
            continue
        if any(
            is_en_real_word_overcorrection(use_ctx, step_src, step_tgt, high_freq_en_words)
            for step_src, step_tgt, _ in passes
        ):
            continue
        if leak_guard is not None and any(
            leak_guard.is_en_sample_leaked(use_ctx, step_src, step_tgt) for step_src, step_tgt, _ in passes
        ):
            continue
        force_sp_p0 = unlock_spatial_sub or (
            enable_v5_spatial and has_spatial_this_sample and len(word) == 3 and cat_hint == "multi"
        )
        out: list[NoisySample] = []
        for pass_idx, (step_src, step_tgt, step_tags) in enumerate(passes):
            out.append(
                _attach_en_spatial(
                    step_src,
                    step_tgt,
                    step_tags,
                    cat_hint if len(passes) == 1 else f"{cat_hint}_pass",
                    use_ctx,
                    force_keep_spatial=(pass_idx == 0 and force_sp_p0),
                    force_drop_spatial=(pass_idx > 0),
                )
            )
        return out

    # Fallback to clean if retries exhausted
    return _safe_clean(word, "clean")


def generate_ro_sample(
    kana: str,
    rng: random.Random,
    high_freq_kana_words: frozenset[str],
    is_guard: bool = False,
    max_retries: int = 6,
    leak_guard: Optional["EvalLeakGuard"] = None,
    ja_valid_words: Optional[frozenset[str]] = None,
    left_ctx_kana: str = "",
    enable_v5_spatial: bool = False,
    context_dropout_prob: float = 0.35,
    spatial_dropout_prob: float = 0.25,
) -> list[NoisySample]:
    """Generate 1 (or 2 for decomposed multi-edit) guaranteed-valid Romaji training sample(s).

    When `enable_v5_spatial=False`, behavior is 100% identical to legacy KTV4 `ro_v2_15m`.
    When `enable_v5_spatial=True` (`KTV5` spatial + left-context mode):
      - Attaches Hepburn `left_ctx_ro` (with `context_dropout_prob`)
      - Supports native trailing single-`n` (`suminasen -> sumimasen`, clean `nihon -> nihon`)
      - Unlocks valid-kana adjacent-key `sub_2d` typos whenever spatial evidence or left context is active
      - Allows safe vowel-bounce insertions on `len(kana) >= 5` when not in `ja_valid_words`
      - Attaches simulated 2D QWERTY touch features `(alt1_ids, alt2_ids, spatial_feats)`
    """
    eff_ja_words = ja_valid_words if ja_valid_words is not None else load_ja_common_words()
    profile = sample_romaji_profile(rng)
    clean_ro = kana_to_romaji(kana, profile=profile, rng=rng)
    if not clean_ro or len(clean_ro) > MAX_RO_INPUT_LEN or len(clean_ro) < 3:
        return []
    # Sanity check all target chars are supported
    if any(ch not in EDIT_TARGET_SET for ch in clean_ro):
        return []

    eff_ctx = ""
    use_single_n_tail = False
    has_spatial_this_sample = False
    if enable_v5_spatial:
        if left_ctx_kana and rng.random() >= context_dropout_prob:
            eff_ctx = normalize_ro_left_context(
                kana_to_romaji(left_ctx_kana, profile="hepburn"),
                max_chars=MAX_RO_LEFT_CTX_CHARS,
            )
        if clean_ro.endswith("nn") and len(clean_ro) >= 4 and clean_ro[-3] in _VOWELS and rng.random() < 0.40:
            clean_ro = clean_ro[:-1]
            use_single_n_tail = True
        has_spatial_this_sample = rng.random() >= spatial_dropout_prob

    def _to_kana_cmp(s: str) -> str:
        if use_single_n_tail and s.endswith("n") and not s.endswith("nn"):
            return romaji_to_kana(s + "n")
        return romaji_to_kana(s)

    def _attach_spatial(
        src_s: str,
        tgt_s: str,
        tags_s: list[str],
        cat_s: str,
        force_keep_spatial: bool = False,
    ) -> NoisySample:
        if not enable_v5_spatial:
            return NoisySample(src_s, tgt_s, tags_s, cat_s, "", "ro")
        drop_p = 0.0 if (has_spatial_this_sample or force_keep_spatial) else 1.0
        a1, a2, sf = simulate_ro_spatial_features(src_s, tags_s, rng, spatial_dropout_prob=drop_p)
        return NoisySample(
            src=src_s,
            tgt=tgt_s,
            tags=tags_s,
            category=cat_s,
            left_ctx=eff_ctx,
            mode="ro",
            alt1_ids=a1,
            alt2_ids=a2,
            spatial_feats=sf,
        )

    def _safe_ro_clean(cat: str) -> list[NoisySample]:
        if leak_guard is not None and leak_guard.is_ro_sample_leaked(clean_ro, clean_ro, left_ctx_ro=eff_ctx):
            return []
        return [_attach_spatial(clean_ro, clean_ro, [KEEP_TAG] * (len(clean_ro) + 1), cat)]

    if is_guard and rng.random() < 0.85:
        return _safe_ro_clean("clean_guard")

    # Legacy v2: 35% clean/prefix (25/10), 65% noisy (sub_2d=28, swap=15, omit=32, ins=13, multi=12).
    # v5 spatial+context: 33% clean/prefix (23/10), 67% noisy (sub_2d=32, swap=15, omit=26, ins=17 w/ 25% vowel-bounce, multi=10).
    clean_cut = 0.23 if enable_v5_spatial else 0.25
    prefix_cut = 0.33 if enable_v5_spatial else 0.35
    r = rng.random()
    if r < clean_cut:
        return _safe_ro_clean("clean")
    if r < prefix_cut:
        # Clean Prefix (mid-typing protection, including unfinished consonant tails like `arigat`, `konn`)
        if len(clean_ro) >= 5:
            for _ in range(max_retries):
                cut = rng.randint(3, len(clean_ro) - 1)
                pref = clean_ro[:cut]
                if leak_guard is not None and leak_guard.is_ro_sample_leaked(pref, pref, left_ctx_ro=eff_ctx):
                    continue
                return [_attach_spatial(pref, pref, [KEEP_TAG] * (len(pref) + 1), "clean_prefix")]
        return _safe_ro_clean("clean")

    sub_cut = 0.32 if enable_v5_spatial else 0.28
    swap_cut = 0.47 if enable_v5_spatial else 0.43
    omit_cut = 0.73 if enable_v5_spatial else 0.75
    ins_cut = 0.90 if enable_v5_spatial else 0.88
    vb_prob = 0.25 if enable_v5_spatial else 0.15

    for _ in range(max_retries):
        nr = rng.random()
        used_vowel_bounce = False
        if nr < sub_cut:
            noisy = _inject_single_substitution(clean_ro, rng)
            cat_hint = "sub_2d"
        elif nr < swap_cut:
            noisy = _inject_single_transposition(clean_ro, rng)
            cat_hint = "swap"
        elif nr < omit_cut:
            noisy = _inject_single_omission(clean_ro, rng, is_romaji=True, allow_trailing=False)
            cat_hint = "omit"
        elif nr < ins_cut:
            allow_vb = enable_v5_spatial and len(kana) >= 5 and rng.random() < vb_prob
            noisy = _inject_single_insertion(clean_ro, rng, is_romaji=True, allow_vowel_bounce=allow_vb)
            used_vowel_bounce = allow_vb
            cat_hint = "ins"
        else:
            if len(clean_ro) >= 8:
                noisy = _inject_two_edits(clean_ro, rng, is_romaji=True)
                cat_hint = "multi"
            else:
                noisy = _inject_single_substitution(clean_ro, rng)
                cat_hint = "sub_2d"

        if not noisy or noisy == clean_ro or len(noisy) < 3 or len(noisy) > MAX_RO_INPUT_LEN:
            continue

        # Rule A (Equivalent-Romaji collision guard):
        # Never train `watasi -> watashi` or `konnichiwa -> konnnichiwa`!
        noisy_kana = _to_kana_cmp(noisy)
        if noisy_kana == kana:
            continue

        # When trailing single-n was stripped, forbid edits that mutated the trailing 'n' itself
        if use_single_n_tail and not noisy.endswith("n"):
            continue

        # Rule B (Strict Natural-Japanese Over-Correction & Short-word / Particle-swap Guard):
        unlock_valid_kana_sub = (
            enable_v5_spatial
            and cat_hint == "sub_2d"
            and (has_spatial_this_sample or bool(eff_ctx))
        )
        if used_vowel_bounce and noisy_kana in eff_ja_words:
            continue
        if not unlock_valid_kana_sub:
            if len(kana) <= 4 and noisy_kana in high_freq_kana_words:
                continue
            if is_ro_real_word_overcorrection(kana, noisy_kana, eff_ja_words):
                continue
        # Never train ambiguous trailing particle-only swaps without left context
        if (
            not eff_ctx
            and len(noisy_kana) == len(kana)
            and len(kana) >= 2
            and noisy_kana[:-1] == kana[:-1]
            and noisy_kana[-1] in "はがをにでともへの"
            and kana[-1] in "はがをにでともへの"
        ):
            continue
        # Never train trailing `...n -> ...nn` (conflicts with unfinished `n` prefix!)
        if clean_ro.endswith("nn") and noisy == clean_ro[:-1]:
            continue
        # Never train `nnn -> nn` omissions (`ん+な行` -> `ん+母音/ヤ行`, e.g. `jibunnigai -> jibunnnigai`!),
        # which causes `$APPEND_n` hallucinations on valid `ん+い/あ/う/え/お` compounds.
        if len(noisy) < len(clean_ro) and noisy.count("nnn") < clean_ro.count("nnn"):
            continue
        # Never train trailing consonant insertion (`petto -> pettok`, `...kara -> ...karas`),
        # which is indistinguishable from mid-typing the next mora's consonant (Clean Prefix)!
        if noisy.startswith(clean_ro) and noisy[-1] not in _VOWELS:
            continue
        # Never train omissions that collapse a short word into a 1-2 kana pure-hiragana word
        # (`tsukau -> tsuku`, `omou -> oou`, `ooku -> oou`), which is ambiguous with valid Japanese words.
        if (
            len(noisy) < len(clean_ro)
            and len(noisy_kana) <= 2
            and all(("\u3041" <= ch <= "\u3096") or ch == "ー" for ch in noisy_kana)
        ):
            continue

        passes = decompose_to_passes(noisy, clean_ro, max_passes=2)
        if not passes:
            continue
        if not unlock_valid_kana_sub and any(
            is_ro_real_word_overcorrection(_to_kana_cmp(step_tgt), _to_kana_cmp(step_src), eff_ja_words)
            for step_src, step_tgt, _ in passes
        ):
            continue
        if leak_guard is not None and any(
            leak_guard.is_ro_sample_leaked(step_src, step_tgt, left_ctx_ro=eff_ctx) for step_src, step_tgt, _ in passes
        ):
            continue
        force_sp = unlock_valid_kana_sub and has_spatial_this_sample
        out: list[NoisySample] = []
        for step_src, step_tgt, step_tags in passes:
            out.append(
                _attach_spatial(
                    step_src,
                    step_tgt,
                    step_tags,
                    cat_hint if len(passes) == 1 else f"{cat_hint}_pass",
                    force_keep_spatial=force_sp,
                )
            )
        return out

    return _safe_ro_clean("clean")
