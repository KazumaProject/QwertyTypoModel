"""Exact mirror of Sumire's default Romaji-to-Kana converter (`RomajiMapRepository` +
`CustomRomajiScreenConverter`) plus Multi-Romanization generator (Hepburn / Mixed /
Kunrei / Explicit-Small) with strict Identity Preservation.

Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import random

# Exact mirror of Sumire `RomajiMapRepository.getDefaultMapData()`
SUMIRE_ROMAJI_TO_KANA: dict[str, str] = {
    # punctuation / symbols
    "-": "ー",
    "~": "〜",
    ".": "。",
    ",": "、",
    "[": "「",
    "]": "」",
    # v-row
    "va": "ゔぁ", "vi": "ゔぃ", "vu": "ゔ", "ve": "ゔぇ", "vo": "ゔぉ",
    "vya": "ゔゃ", "vyi": "ゔぃ", "vyu": "ゔゅ", "vye": "ゔぇ", "vyo": "ゔょ",
    # k-row youon
    "kya": "きゃ", "kyi": "きぃ", "kyu": "きゅ", "kye": "きぇ", "kyo": "きょ",
    # g-row youon
    "gya": "ぎゃ", "gyi": "ぎぃ", "gyu": "ぎゅ", "gye": "ぎぇ", "gyo": "ぎょ",
    # s-row
    "sya": "しゃ", "syi": "しぃ", "syu": "しゅ", "sye": "しぇ", "syo": "しょ",
    "sha": "しゃ", "shi": "し", "shu": "しゅ", "she": "しぇ", "sho": "しょ",
    "sa": "さ", "si": "し", "su": "す", "se": "せ", "so": "そ",
    # n-row
    "nya": "にゃ", "nyi": "にぃ", "nyu": "にゅ", "nye": "にぇ", "nyo": "にょ",
    "na": "な", "ni": "に", "nu": "ぬ", "ne": "ね", "no": "の",
    "nn": "ん", "xn": "ん", "n'": "ん",
    # k/c/g-row
    "ca": "か", "ka": "か", "ki": "き", "ku": "く", "ke": "け", "ko": "こ",
    "ga": "が", "gi": "ぎ", "gu": "ぐ", "ge": "げ", "go": "ご",
    # z/j-row
    "zya": "じゃ", "zyi": "じぃ", "zyu": "じゅ", "zye": "じぇ", "zyo": "じょ",
    "za": "ざ", "zi": "じ", "zu": "ず", "ze": "ぜ", "zo": "ぞ",
    "jya": "じゃ", "jyi": "じぃ", "jyu": "じゅ", "jye": "じぇ", "jyo": "じょ",
    "ja": "じゃ", "ji": "じ", "ju": "じゅ", "je": "じぇ", "jo": "じょ",
    # t-row
    "tya": "ちゃ", "tyi": "ちぃ", "tyu": "ちゅ", "tye": "ちぇ", "tyo": "ちょ",
    "cha": "ちゃ", "chi": "ち", "chu": "ちゅ", "che": "ちぇ", "cho": "ちょ",
    "cya": "ちゃ", "cyi": "ちぃ", "cyu": "ちゅ", "cye": "ちぇ", "cyo": "ちょ",
    "ta": "た", "ti": "ち", "tu": "つ", "tsu": "つ", "te": "て", "to": "と",
    # d-row
    "dya": "ぢゃ", "dyi": "ぢぃ", "dyu": "ぢゅ", "dye": "ぢぇ", "dyo": "ぢょ",
    "da": "だ", "di": "ぢ", "du": "づ", "de": "で", "do": "ど",
    "dha": "でゃ", "dhi": "でぃ", "d'i": "でぃ", "dhu": "でゅ", "dhe": "でぇ", "dho": "でょ", "d'yu": "でゅ",
    # t-h / t-w / d-w
    "tha": "てゃ", "thi": "てぃ", "t'i": "てぃ", "thu": "てゅ", "the": "てぇ", "tho": "てょ", "t'yu": "てゅ",
    "twa": "とぁ", "twi": "とぃ", "twu": "とぅ", "twe": "とぇ", "two": "とぉ", "t'u": "とぅ",
    "dwa": "どぁ", "dwi": "どぃ", "dwu": "どぅ", "dwe": "どぇ", "dwo": "どぉ", "d'u": "どぅ",
    # h/f/b/p-row
    "hya": "ひゃ", "hyi": "ひぃ", "hyu": "ひゅ", "hye": "ひぇ", "hyo": "ひょ",
    "ha": "は", "hi": "ひ", "hu": "ふ", "fu": "ふ", "he": "へ", "ho": "ほ",
    "bya": "びゃ", "byi": "びぃ", "byu": "びゅ", "bye": "びぇ", "byo": "びょ",
    "ba": "ば", "bi": "び", "bu": "ぶ", "be": "べ", "bo": "ぼ",
    "pya": "ぴゃ", "pyi": "ぴぃ", "pyu": "ぴゅ", "pye": "ぴぇ", "pyo": "ぴょ",
    "pa": "ぱ", "pi": "ぴ", "pu": "ぷ", "pe": "ぺ", "po": "ぽ",
    "fa": "ふぁ", "fi": "ふぃ", "fe": "ふぇ", "fo": "ふぉ",
    "fya": "ふゃ", "fyu": "ふゅ", "fyo": "ふょ",
    "hwa": "ふぁ", "hwi": "ふぃ", "hwe": "ふぇ", "hwo": "ふぉ", "hwyu": "ふゅ",
    # m-row
    "mya": "みゃ", "myi": "みぃ", "myu": "みゅ", "mye": "みぇ", "myo": "みょ",
    "ma": "ま", "mi": "み", "mu": "む", "me": "め", "mo": "も",
    # y-row
    "xya": "ゃ", "lya": "ゃ", "ya": "や",
    "wyi": "ゐ", "xyu": "ゅ", "lyu": "ゅ", "yu": "ゆ",
    "wye": "ゑ", "xyo": "ょ", "lyo": "ょ", "yo": "よ",
    # r-row
    "rya": "りゃ", "ryi": "りぃ", "ryu": "りゅ", "rye": "りぇ", "ryo": "りょ",
    "ra": "ら", "ri": "り", "ru": "る", "re": "れ", "ro": "ろ",
    # w-row
    "xwa": "ゎ", "lwa": "ゎ", "wa": "わ", "wi": "うぃ", "we": "うぇ", "wo": "を",
    "wha": "うぁ", "whi": "うぃ", "whu": "う", "whe": "うぇ", "who": "うぉ",
    # vowels & small vowels
    "a": "あ", "i": "い", "u": "う", "wu": "う", "e": "え", "o": "お",
    "xa": "ぁ", "xi": "ぃ", "xu": "ぅ", "xe": "ぇ", "xo": "ぉ",
    "la": "ぁ", "li": "ぃ", "lu": "ぅ", "le": "ぇ", "lo": "ぉ",
    "lyi": "ぃ", "xyi": "ぃ", "lye": "ぇ", "xye": "ぇ", "ye": "いぇ",
    # q/kw/gw/sw/zw
    "qa": "くぁ", "qi": "くぃ", "qu": "く", "qe": "くぇ", "qo": "くぉ",
    "kwa": "くぁ", "kwi": "くぃ", "kwu": "くぅ", "kwe": "くぇ", "kwo": "くぉ",
    "gwa": "ぐぁ", "gwi": "ぐぃ", "gwu": "ぐぅ", "gwe": "ぐぇ", "gwo": "ぐぉ",
    "swa": "すぁ", "swi": "すぃ", "swu": "すぅ", "swe": "すぇ", "swo": "すぉ",
    "zwa": "ずぁ", "zwi": "ずぃ", "zwu": "ずぅ", "zwe": "ずぇ", "zwo": "ずぉ",
    # small tsu explicit
    "xtu": "っ", "xtsu": "っ", "ltu": "っ", "ltsu": "っ",
}

SOKUON_CONSONANTS: frozenset[str] = frozenset("bcdfghjklmpqrstvwxyz")
MAX_RULE_LEN = max(len(k) for k in SUMIRE_ROMAJI_TO_KANA)


def romaji_to_kana(text: str, auto_sokuon: bool = True, auto_n: bool = True) -> str:
    """Convert raw ASCII romaji to hiragana following Sumire `CustomRomajiScreenConverter.convert()`."""
    s = text.lower()
    out: list[str] = []
    idx = 0
    n = len(s)
    while idx < n:
        cur = s[idx]
        nxt = s[idx + 1] if idx + 1 < n else None
        # Special gemination `tch` -> `っ` + keep `ch`
        if auto_sokuon and s.startswith("tch", idx):
            out.append("っ")
            idx += 1
            continue
        if auto_sokuon and cur in SOKUON_CONSONANTS and cur == nxt:
            # Exclude `www` laughter sequence
            if cur == "w" and s.startswith("www", idx):
                out.append("www")
                idx += 3
                continue
            out.append("っ")
            idx += 1
            continue
        if auto_n and cur == "n" and nxt is not None and "a" <= nxt <= "z" and nxt not in "aiueoyn":
            out.append("ん")
            idx += 1
            continue
        matched = False
        for length in range(min(MAX_RULE_LEN, n - idx), 0, -1):
            seg = s[idx : idx + length]
            kana = SUMIRE_ROMAJI_TO_KANA.get(seg)
            if kana is not None:
                out.append(kana)
                idx += length
                matched = True
                break
        if not matched:
            out.append(cur)
            idx += 1
    return "".join(out)


# Multi-romanization tables per kana unit: (hepburn, kunrei, extra_variants)
_KANA_ROMAJI_OPTIONS: dict[str, dict[str, list[str]]] = {
    # Vowels
    "あ": {"h": ["a"], "k": ["a"]},
    "い": {"h": ["i"], "k": ["i"]},
    "う": {"h": ["u"], "k": ["u"]},
    "え": {"h": ["e"], "k": ["e"]},
    "お": {"h": ["o"], "k": ["o"]},
    # Small vowels
    "ぁ": {"h": ["xa", "la"], "k": ["la", "xa"]},
    "ぃ": {"h": ["xi", "li"], "k": ["li", "xi"]},
    "ぅ": {"h": ["xu", "lu"], "k": ["lu", "xu"]},
    "ぇ": {"h": ["xe", "le"], "k": ["le", "xe"]},
    "ぉ": {"h": ["xo", "lo"], "k": ["lo", "xo"]},
    # K / G
    "か": {"h": ["ka"], "k": ["ka"]}, "き": {"h": ["ki"], "k": ["ki"]}, "く": {"h": ["ku"], "k": ["ku"]},
    "け": {"h": ["ke"], "k": ["ke"]}, "こ": {"h": ["ko"], "k": ["ko"]},
    "が": {"h": ["ga"], "k": ["ga"]}, "ぎ": {"h": ["gi"], "k": ["gi"]}, "ぐ": {"h": ["gu"], "k": ["gu"]},
    "げ": {"h": ["ge"], "k": ["ge"]}, "ご": {"h": ["go"], "k": ["go"]},
    "きゃ": {"h": ["kya"], "k": ["kya"]}, "きゅ": {"h": ["kyu"], "k": ["kyu"]}, "きょ": {"h": ["kyo"], "k": ["kyo"]},
    "ぎゃ": {"h": ["gya"], "k": ["gya"]}, "ぎゅ": {"h": ["gyu"], "k": ["gyu"]}, "ぎょ": {"h": ["gyo"], "k": ["gyo"]},
    # S / Z
    "さ": {"h": ["sa"], "k": ["sa"]},
    "し": {"h": ["shi"], "k": ["si"], "m": ["shi", "si"]},
    "す": {"h": ["su"], "k": ["su"]}, "せ": {"h": ["se"], "k": ["se"]}, "そ": {"h": ["so"], "k": ["so"]},
    "ざ": {"h": ["za"], "k": ["za"]},
    "じ": {"h": ["ji"], "k": ["zi"], "m": ["ji", "zi"]},
    "ず": {"h": ["zu"], "k": ["zu"]}, "ぜ": {"h": ["ze"], "k": ["ze"]}, "ぞ": {"h": ["zo"], "k": ["zo"]},
    "しゃ": {"h": ["sha"], "k": ["sya"], "m": ["sha", "sya"]},
    "しゅ": {"h": ["shu"], "k": ["syu"], "m": ["shu", "syu"]},
    "しょ": {"h": ["sho"], "k": ["syo"], "m": ["sho", "syo"]},
    "しぇ": {"h": ["she"], "k": ["sye"], "m": ["she", "sye"]},
    "じゃ": {"h": ["ja"], "k": ["zya"], "m": ["ja", "jya", "zya"]},
    "じゅ": {"h": ["ju"], "k": ["zyu"], "m": ["ju", "jyu", "zyu"]},
    "じょ": {"h": ["jo"], "k": ["zyo"], "m": ["jo", "jyo", "zyo"]},
    "じぇ": {"h": ["je"], "k": ["zye"], "m": ["je", "jye", "zye"]},
    # T / D
    "た": {"h": ["ta"], "k": ["ta"]},
    "ち": {"h": ["chi"], "k": ["ti"], "m": ["chi", "ti"]},
    "つ": {"h": ["tsu"], "k": ["tu"], "m": ["tsu", "tu"]},
    "て": {"h": ["te"], "k": ["te"]}, "と": {"h": ["to"], "k": ["to"]},
    "だ": {"h": ["da"], "k": ["da"]}, "ぢ": {"h": ["di"], "k": ["di"]},
    "づ": {"h": ["du"], "k": ["du"]}, "で": {"h": ["de"], "k": ["de"]}, "ど": {"h": ["do"], "k": ["do"]},
    "ちゃ": {"h": ["cha"], "k": ["tya"], "m": ["cha", "tya"]},
    "ちゅ": {"h": ["chu"], "k": ["tyu"], "m": ["chu", "tyu"]},
    "ちょ": {"h": ["cho"], "k": ["tyo"], "m": ["cho", "tyo"]},
    "ちぇ": {"h": ["che"], "k": ["tye"], "m": ["che", "tye"]},
    "ぢゃ": {"h": ["dya"], "k": ["dya"]}, "ぢゅ": {"h": ["dyu"], "k": ["dyu"]}, "ぢょ": {"h": ["dyo"], "k": ["dyo"]},
    "てぃ": {"h": ["thi"], "k": ["thi", "texi"]},
    "でぃ": {"h": ["dhi"], "k": ["dhi", "dexi"]},
    "てゅ": {"h": ["thu"], "k": ["thu"]},
    "でゅ": {"h": ["dhu"], "k": ["dhu"]},
    "とぅ": {"h": ["twu"], "k": ["twu"]},
    "どぅ": {"h": ["dwu"], "k": ["dwu"]},
    # N
    "な": {"h": ["na"], "k": ["na"]}, "に": {"h": ["ni"], "k": ["ni"]}, "ぬ": {"h": ["nu"], "k": ["nu"]},
    "ね": {"h": ["ne"], "k": ["ne"]}, "の": {"h": ["no"], "k": ["no"]},
    "にゃ": {"h": ["nya"], "k": ["nya"]}, "にゅ": {"h": ["nyu"], "k": ["nyu"]}, "にょ": {"h": ["nyo"], "k": ["nyo"]},
    # H / B / P / F
    "は": {"h": ["ha"], "k": ["ha"]}, "ひ": {"h": ["hi"], "k": ["hi"]},
    "ふ": {"h": ["fu"], "k": ["hu"], "m": ["fu", "hu"]},
    "へ": {"h": ["he"], "k": ["he"]}, "ほ": {"h": ["ho"], "k": ["ho"]},
    "ば": {"h": ["ba"], "k": ["ba"]}, "び": {"h": ["bi"], "k": ["bi"]}, "ぶ": {"h": ["bu"], "k": ["bu"]},
    "べ": {"h": ["be"], "k": ["be"]}, "ぼ": {"h": ["bo"], "k": ["bo"]},
    "ぱ": {"h": ["pa"], "k": ["pa"]}, "ぴ": {"h": ["pi"], "k": ["pi"]}, "ぷ": {"h": ["pu"], "k": ["pu"]},
    "ぺ": {"h": ["pe"], "k": ["pe"]}, "ぽ": {"h": ["po"], "k": ["po"]},
    "ひゃ": {"h": ["hya"], "k": ["hya"]}, "ひゅ": {"h": ["hyu"], "k": ["hyu"]}, "ひょ": {"h": ["hyo"], "k": ["hyo"]},
    "びゃ": {"h": ["bya"], "k": ["bya"]}, "びゅ": {"h": ["byu"], "k": ["byu"]}, "びょ": {"h": ["byo"], "k": ["byo"]},
    "ぴゃ": {"h": ["pya"], "k": ["pya"]}, "ぴゅ": {"h": ["pyu"], "k": ["pyu"]}, "ぴょ": {"h": ["pyo"], "k": ["pyo"]},
    "ふぁ": {"h": ["fa"], "k": ["fa"]}, "ふぃ": {"h": ["fi"], "k": ["fi"]},
    "ふぇ": {"h": ["fe"], "k": ["fe"]}, "ふぉ": {"h": ["fo"], "k": ["fo"]},
    "ふゅ": {"h": ["fyu"], "k": ["fyu"]},
    # M
    "ま": {"h": ["ma"], "k": ["ma"]}, "み": {"h": ["mi"], "k": ["mi"]}, "む": {"h": ["mu"], "k": ["mu"]},
    "め": {"h": ["me"], "k": ["me"]}, "も": {"h": ["mo"], "k": ["mo"]},
    "みゃ": {"h": ["mya"], "k": ["mya"]}, "みゅ": {"h": ["myu"], "k": ["myu"]}, "みょ": {"h": ["myo"], "k": ["myo"]},
    # Y
    "や": {"h": ["ya"], "k": ["ya"]}, "ゆ": {"h": ["yu"], "k": ["yu"]}, "よ": {"h": ["yo"], "k": ["yo"]},
    "ゃ": {"h": ["xya", "lya"], "k": ["lya", "xya"]},
    "ゅ": {"h": ["xyu", "lyu"], "k": ["lyu", "xyu"]},
    "ょ": {"h": ["xyo", "lyo"], "k": ["lyo", "xyo"]},
    # R
    "ら": {"h": ["ra"], "k": ["ra"]}, "り": {"h": ["ri"], "k": ["ri"]}, "る": {"h": ["ru"], "k": ["ru"]},
    "れ": {"h": ["re"], "k": ["re"]}, "ろ": {"h": ["ro"], "k": ["ro"]},
    "りゃ": {"h": ["rya"], "k": ["rya"]}, "りゅ": {"h": ["ryu"], "k": ["ryu"]}, "りょ": {"h": ["ryo"], "k": ["ryo"]},
    # W / V
    "わ": {"h": ["wa"], "k": ["wa"]}, "を": {"h": ["wo"], "k": ["wo"]},
    "ゎ": {"h": ["xwa", "lwa"], "k": ["lwa", "xwa"]},
    "うぃ": {"h": ["wi"], "k": ["wi"]}, "うぇ": {"h": ["we"], "k": ["we"]}, "うぉ": {"h": ["who"], "k": ["who"]},
    "ゐ": {"h": ["wyi"], "k": ["wyi"]}, "ゑ": {"h": ["wye"], "k": ["wye"]},
    "ゔ": {"h": ["vu"], "k": ["vu"]}, "ゔぁ": {"h": ["va"], "k": ["va"]}, "ゔぃ": {"h": ["vi"], "k": ["vi"]},
    "ゔぇ": {"h": ["ve"], "k": ["ve"]}, "ゔぉ": {"h": ["vo"], "k": ["vo"]},
    # Prolonged mark
    "ー": {"h": ["-"], "k": ["-"]},
}

PROFILE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("hepburn", 0.60),
    ("mixed", 0.25),
    ("kunrei", 0.10),
    ("small_explicit", 0.05),
)


def sample_romaji_profile(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for name, w in PROFILE_WEIGHTS:
        acc += w
        if r <= acc:
            return name
    return "hepburn"


def _pick_kana_romaji(unit: str, profile: str, rng: random.Random) -> str:
    opts = _KANA_ROMAJI_OPTIONS.get(unit)
    if not opts:
        return unit
    if profile == "hepburn":
        arr = opts["h"]
    elif profile == "kunrei":
        arr = opts["k"]
    elif profile == "mixed":
        arr = opts.get("m", opts["h"])
    else:  # small_explicit
        arr = opts.get("m", opts["h"])
    return arr[0] if len(arr) == 1 else rng.choice(arr)


def kana_to_romaji(kana: str, profile: str = "hepburn", rng: random.Random | None = None) -> str:
    """Convert clean hiragana reading into a valid Sumire QWERTY romaji sequence under `profile`.

    Guarantees `romaji_to_kana(kana_to_romaji(kana)) == kana` for all standard hiragana + `ー`.
    """
    if rng is None:
        rng = random.Random(0)

    # First tokenize into kana units (2-char youon when supported, else 1-char)
    units: list[str] = []
    i = 0
    n = len(kana)
    while i < n:
        if i + 1 < n and kana[i : i + 2] in _KANA_ROMAJI_OPTIONS:
            # In `small_explicit` profile, occasionally spell out youon with explicit small kana (e.g. kixya)
            if profile == "small_explicit" and rng.random() < 0.20 and kana[i] in _KANA_ROMAJI_OPTIONS and kana[i + 1] in _KANA_ROMAJI_OPTIONS:
                units.append(kana[i])
                units.append(kana[i + 1])
                i += 2
                continue
            units.append(kana[i : i + 2])
            i += 2
            continue
        units.append(kana[i])
        i += 1

    # Render unit-by-unit with lookahead for `っ` and `ん`
    # Pre-resolve base romaji for non-`っ`/`ん` units so lookahead sees exact next initial char
    resolved: list[str] = []
    for u in units:
        if u in ("っ", "ん"):
            resolved.append(u)
        else:
            resolved.append(_pick_kana_romaji(u, profile, rng))

    out: list[str] = []
    m = len(resolved)
    for idx, tok in enumerate(resolved):
        nxt_romaji = resolved[idx + 1] if idx + 1 < m else ""
        nxt_ch = nxt_romaji[0] if nxt_romaji else ""

        if tok == "っ":
            use_explicit = (profile == "small_explicit" and rng.random() < 0.45) or (rng.random() < 0.03)
            if not use_explicit and nxt_ch in SOKUON_CONSONANTS and nxt_ch != "n":
                # Avoid creating accidental `www` when next starts with `w` and is followed by `w`
                if nxt_ch == "w" and nxt_romaji.startswith("ww"):
                    out.append(rng.choice(["ltu", "xtu"]))
                else:
                    out.append(nxt_ch)
            else:
                out.append(rng.choice(["ltu", "xtu"]))
        elif tok == "ん":
            # Must use `nn` before vowel, `y`, `n`, end-of-string, or non-letter (like `-`)
            if not nxt_ch or not ("a" <= nxt_ch <= "z") or nxt_ch in "aiueoyn":
                out.append("nn")
            else:
                # Before non-n/y consonant: `n` (75%) or `nn` (25%)
                out.append("nn" if rng.random() < 0.25 else "n")
        else:
            out.append(tok)

    return "".join(out)
