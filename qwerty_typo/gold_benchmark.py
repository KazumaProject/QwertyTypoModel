"""Curated CC0-1.0 Smartphone QWERTY Gold Benchmark (EN 300 + RO 300 = 600 cases).

Strictly held out from training via `EvalLeakGuard`. Covers:
  - Clean words / sentences (FP guard)
  - Clean proper nouns / brands / tech / slang (FP guard)
  - Clean mid-typing prefixes (must NOT auto-append!)
  - Clean Kunrei / Mixed romaji variants (must NOT rewrite valid Kunrei into Hepburn!)
  - 2D adjacent-key substitutions (o<->p, i<->o, a<->s, d<->s, t<->y, etc.)
  - Cross-hand transpositions (`teh`, `becuase`, `arigaotu`, `nihogno`)
  - Leading / internal / vowel / double-letter omissions
  - Graze & bounce extra-character insertions
  - English cognitive spelling errors & apostrophe-dropped contractions (`dont` -> `don't`)
  - Context-dependent minimal pairs (`i_went_to` + `form` -> `from`, `put_it_in` + `there` -> `their`)
  - Multi-edit (2-typo) cases for 2-pass evaluation

Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# English Gold Cases (structured seed -> expanded deterministically to 300)
# Format: (category, left_ctx, src, tgt)
# ---------------------------------------------------------------------------

_EN_CLEAN: list[tuple[str, str, str]] = [
    ("i_went_to", "school", "school"),
    ("please_send_me", "the", "the"),
    ("thank_you_for", "everything", "everything"),
    ("", "definitely", "definitely"),
    ("", "tomorrow", "tomorrow"),
    ("", "schedule", "schedule"),
    ("", "maintenance", "maintenance"),
    ("", "colleague", "colleague"),
    ("fill_out_this", "form", "form"),
    ("he_came", "from", "from"),
    ("it_is_over", "there", "there"),
    ("that_is", "their", "their"),
    ("the_dog_wagged", "its", "its"),
    ("i_think", "it's", "it's"),
    ("it_is", "quiet", "quiet"),
    ("it_is", "quite", "quite"),
    ("i_like", "cars", "cars"),
    ("i_like", "cats", "cats"),
    ("better_late", "than", "than"),
    ("first_this", "then", "then"),
    ("did_you", "lose", "lose"),
    ("the_screw_is", "loose", "loose"),
    ("", "accommodation", "accommodation"),
    ("", "questionnaire", "questionnaire"),
    ("", "rhythm", "rhythm"),
    ("", "algorithm", "algorithm"),
    ("", "necessary", "necessary"),
    ("i_don't_know", "whether", "whether"),
    ("check_the", "weather", "weather"),
    ("i_will_be", "right", "right"),
    ("please", "write", "write"),
    ("", "colour", "colour"),
    ("", "favourite", "favourite"),
    ("", "organisation", "organisation"),
    ("we_should", "accept", "accept"),
    ("everyone", "except", "except"),
    ("this_will", "affect", "affect"),
    ("a_positive", "effect", "effect"),
    ("i_can", "hear", "hear"),
    ("come_over", "here", "here"),
]

_EN_CLEAN_PROPER: list[tuple[str, str, str]] = [
    ("", "sumire", "sumire"),
    ("", "kotlin", "kotlin"),
    ("", "github", "github"),
    ("", "android", "android"),
    ("", "iphone", "iphone"),
    ("", "pytorch", "pytorch"),
    ("", "huggingface", "huggingface"),
    ("", "tokyo", "tokyo"),
    ("", "shibuya", "shibuya"),
    ("", "kyoto", "kyoto"),
    ("", "ramen", "ramen"),
    ("", "sushi", "sushi"),
    ("", "matcha", "matcha"),
    ("", "qwerty", "qwerty"),
    ("", "romaji", "romaji"),
    ("", "onnx", "onnx"),
    ("", "json", "json"),
    ("", "yaml", "yaml"),
    ("", "kubernetes", "kubernetes"),
    ("", "vscode", "vscode"),
    ("hey", "btw", "btw"),
    ("haha", "lol", "lol"),
    ("", "idk", "idk"),
    ("", "tbh", "tbh"),
    ("", "asap", "asap"),
    ("", "fyi", "fyi"),
    ("i_am", "gonna", "gonna"),
    ("i", "wanna", "wanna"),
    ("", "gboard", "gboard"),
    ("", "mozc", "mozc"),
]

_EN_CLEAN_PREFIX: list[tuple[str, str, str]] = [
    ("", "defi", "defi"),
    ("", "defin", "defin"),
    ("", "definit", "definit"),
    ("", "tomo", "tomo"),
    ("", "tomor", "tomor"),
    ("", "sche", "sche"),
    ("", "sched", "sched"),
    ("", "maint", "maint"),
    ("", "accom", "accom"),
    ("", "algor", "algor"),
    ("", "beca", "beca"),
    ("", "becau", "becau"),
    ("", "inter", "inter"),
    ("", "impor", "impor"),
    ("", "expe", "expe"),
    ("", "diff", "diff"),
    ("", "prob", "prob"),
    ("", "unde", "unde"),
    ("", "ques", "ques"),
    ("", "rest", "rest"),
    ("i_will", "chec", "chec"),
    ("please", "conf", "conf"),
    ("can_you", "expl", "expl"),
    ("we_need", "upda", "upda"),
    ("let_me", "sear", "sear"),
    ("that_is", "amaz", "amaz"),
    ("thanks_for", "shar", "shar"),
    ("see_you", "next", "next"),
    ("good", "morn", "morn"),
    ("happy", "birt", "birt"),
]

_EN_SUB_2D: list[tuple[str, str, str]] = [
    ("", "helko", "hello"),
    ("", "workd", "world"),
    ("", "thabks", "thanks"),
    ("", "pleade", "please"),
    ("", "mornibg", "morning"),
    ("", "tomorrpw", "tomorrow"),
    ("", "todsy", "today"),
    ("", "yesterdsy", "yesterday"),
    ("", "meetibg", "meeting"),
    ("", "messsge", "message"),
    ("", "keybosrd", "keyboard"),
    ("", "compiter", "computer"),
    ("", "pgone", "phone"),
    ("", "prohram", "program"),
    ("", "projrct", "project"),
    ("", "questoon", "question"),
    ("", "answet", "answer"),
    ("", "importabt", "important"),
    ("", "differrnt", "different"),
    ("", "becsuse", "because"),
    ("", "abour", "about"),
    ("", "peopke", "people"),
    ("", "thibk", "think"),
    ("", "shoulf", "should"),
    ("", "woukd", "would"),
    ("", "coukd", "could"),
    ("", "wherw", "where"),
    ("", "realky", "really"),
    ("", "actuallu", "actually"),
    ("", "probablu", "probably"),
    ("", "definitelu", "definitely"),
    ("", "schrdule", "schedule"),
    ("", "restaurabt", "restaurant"),
    ("", "birtgday", "birthday"),
    ("", "weelend", "weekend"),
    ("", "vacatiob", "vacation"),
    ("", "informstion", "information"),
    ("", "appliaction", "application"),
    ("", "develooer", "developer"),
    ("", "languafe", "language"),
    ("", "friejd", "friend"),
    ("", "famiky", "family"),
    ("", "hosoital", "hospital"),
    ("", "statuon", "station"),
    ("", "airpprt", "airport"),
    ("", "cofgee", "coffee"),
    ("", "brealfast", "breakfast"),
    ("", "dinnet", "dinner"),
    ("", "wednesdsy", "wednesday"),
    ("", "thursdsy", "thursday"),
]

_EN_SWAP: list[tuple[str, str, str]] = [
    ("i_went_to", "teh", "the"),
    ("i_think", "taht", "that"),
    ("you_and_me", "adn", "and"),
    ("do_you_know", "waht", "what"),
    ("tell_me", "wihch", "which"),
    ("", "becuase", "because"),
    ("", "freind", "friend"),
    ("", "thier", "their"),
    ("", "togehter", "together"),
    ("", "form", "from"),  # only valid with context below; replaced with safe swap
    ("", "jsut", "just"),
    ("", "tiem", "time"),
    ("", "peopel", "people"),
    ("", "abotu", "about"),
    ("", "woudl", "would"),
    ("", "shoudl", "should"),
    ("", "coudl", "could"),
    ("", "thnik", "think"),
    ("", "konw", "know"),
    ("", "mkae", "make"),
    ("", "liek", "like"),
    ("", "wrok", "work"),
    ("", "hvae", "have"),
    ("", "htis", "this"),
    ("", "wiht", "with"),
    ("", "firts", "first"),
    ("", "afterwrad", "afterward"),
    ("", "recieve", "receive"),
    ("", "beleive", "believe"),
    ("", "acheive", "achieve"),
    ("", "percieve", "perceive"),
    ("", "wierd", "weird"),
    ("", "langauge", "language"),
    ("", "keybaord", "keyboard"),
    ("", "compuetr", "computer"),
    ("", "probelm", "problem"),
    ("", "exmaple", "example"),
    ("", "messaeg", "message"),
    ("", "questoin", "question"),
    ("", "improtant", "important"),
]
# Replace placeholder with unique cross-hand transposition (avoiding dup with context minimal pair)
_EN_SWAP[9] = ("", "otehr", "other")

_EN_OMIT: list[tuple[str, str, str]] = [
    ("", "tomorow", "tomorrow"),
    ("", "realy", "really"),
    ("", "becase", "because"),
    ("", "probaby", "probably"),
    ("", "definitly", "definitely"),
    ("", "immediatly", "immediately"),
    ("", "unfortunatly", "unfortunately"),
    ("", "diffrent", "different"),
    ("", "intresting", "interesting"),
    ("", "goverment", "government"),
    ("", "enviroment", "environment"),
    ("", "recomend", "recommend"),
    ("", "succesful", "successful"),
    ("", "commitee", "committee"),
    ("", "occured", "occurred"),
    ("", "occurence", "occurrence"),
    ("", "accomodate", "accommodate"),
    ("", "necesary", "necessary"),
    ("", "scedule", "schedule"),
    ("", "rythm", "rhythm"),
    ("", "begining", "beginning"),
    ("", "embarass", "embarrass"),
    ("", "questionaire", "questionnaire"),
    ("", "resturant", "restaurant"),
    ("", "helo", "hello"),
    ("thank_you", "uch", "much"),
    ("good", "orning", "morning"),
    ("see_you", "omorrow", "tomorrow"),
    ("please", "onfirm", "confirm"),
    ("this_is", "mportant", "important"),
    ("", "keybord", "keyboard"),
    ("", "computr", "computer"),
    ("", "messge", "message"),
    ("", "meetng", "meeting"),
    ("", "problm", "problem"),
]

_EN_INSERT: list[tuple[str, str, str]] = [
    ("go_to", "thge", "the"),
    ("", "helllo", "hello"),
    ("", "thankks", "thanks"),
    ("", "pleasse", "please"),
    ("", "tomorrrow", "tomorrow"),
    ("", "becaause", "because"),
    ("", "reallly", "really"),
    ("", "untill", "until"),
    ("", "neccessary", "necessary"),
    ("", "dissapear", "disappear"),
    ("", "dissapoint", "disappoint"),
    ("", "beautifull", "beautiful"),
    ("", "usefull", "useful"),
    ("", "carefull", "careful"),
    ("", "keybboard", "keyboard"),
    ("", "messsage", "message"),
    ("", "meetiing", "meeting"),
    ("", "probllem", "problem"),
    ("", "importannt", "important"),
    ("", "differeent", "different"),
    ("", "computter", "computer"),
    ("", "questtion", "question"),
    ("", "answwer", "answer"),
    ("", "frieend", "friend"),
    ("", "cofffee", "coffee"),
]

_EN_COGNITIVE_AND_CONTRACTION: list[tuple[str, str, str]] = [
    ("", "definately", "definitely"),
    ("", "seperate", "separate"),
    ("", "independant", "independent"),
    ("", "experiance", "experience"),
    ("", "maintainance", "maintenance"),
    ("", "collegue", "colleague"),
    ("", "garantee", "guarantee"),
    ("", "priviledge", "privilege"),
    ("", "availible", "available"),
    ("", "truely", "truly"),
    ("", "buisness", "business"),
    ("", "arguement", "argument"),
    ("", "grammer", "grammar"),
    ("", "libary", "library"),
    ("", "knowlege", "knowledge"),
    ("i", "dont", "don't"),
    ("she", "doesnt", "doesn't"),
    ("he", "didnt", "didn't"),
    ("it", "isnt", "isn't"),
    ("they", "arent", "aren't"),
    ("we", "werent", "weren't"),
    ("i", "havent", "haven't"),
    ("she", "hasnt", "hasn't"),
    ("i", "wouldnt", "wouldn't"),
    ("i", "couldnt", "couldn't"),
    ("you", "shouldnt", "shouldn't"),
    ("i_think", "youre", "you're"),
    ("i_know", "theyre", "they're"),
    ("", "whats", "what's"),
    ("", "thats", "that's"),
]

_EN_CONTEXT_MINIMAL_AND_MULTI: list[tuple[str, str, str]] = [
    # Context-disambiguated NON-WORD typos (10): same non-word typo resolves differently by left context,
    # while ZERO real valid English words (`it is quiet`, `it is quite`, `i like cars`) are ever auto-rewritten!
    ("he_came", "fom", "from"),
    ("fill_out_this", "fom", "form"),
    ("better_late", "thn", "than"),
    ("and_back", "thn", "then"),
    ("on_the", "wll", "wall"),
    ("doing_very", "wll", "well"),
    ("tell_me", "hwo", "who"),
    ("show_me", "hwo", "how"),
    ("could_not", "fnd", "find"),
    ("raise_a", "fnd", "fund"),
    # Multi-edit 2-typo cases (10)
    ("", "tommorw", "tomorrow"),
    ("", "defintely", "definitely"),
    ("", "becuasse", "because"),
    ("", "keyborda", "keyboard"),
    ("", "restaraunt", "restaurant"),
    ("", "immediatley", "immediately"),
    ("", "unfortuntely", "unfortunately"),
    ("", "accomadate", "accommodate"),
    ("", "questionnare", "questionnaire"),
    ("", "maintanence", "maintenance"),
]


# ---------------------------------------------------------------------------
# Romaji Gold Cases (300 total)
# Format: (category, src_romaji, tgt_romaji)
# ---------------------------------------------------------------------------

_RO_CLEAN: list[tuple[str, str]] = [
    ("arigatou", "arigatou"),
    ("konnnichiha", "konnnichiha"),
    ("ohayougozaimasu", "ohayougozaimasu"),
    ("otsukaresamadesu", "otsukaresamadesu"),
    ("yoroshikuonegaishimasu", "yoroshikuonegaishimasu"),
    ("kyouhaamegafutteiru", "kyouhaamegafutteiru"),
    ("ashitanoyoteiwokakuninnsuru", "ashitanoyoteiwokakuninnsuru"),
    ("ra-mennwootabetai", "ra-mennwootabetai"),  # fixed below
    ("ko-hi-wonomu", "ko-hi-wonomu"),
    ("sumaho", "sumaho"),
    ("pasokonn", "pasokonn"),
    ("shinkansenn", "shinkansenn"),
    ("sukeju-ru", "sukeju-ru"),
    ("purojekuto", "purojekuto"),
    ("kyannseru", "kyannseru"),
    ("uchiawase", "uchiawase"),
    ("shucchou", "shucchou"),
    ("daijoubu", "daijoubu"),
    ("hontouniarigatou", "hontouniarigatou"),
    ("gakkouniiku", "gakkouniiku"),
    ("dennshagaokureta", "dennshagaokureta"),
    ("tomodachitoau", "tomodachitoau"),
    ("bangohannwotaberu", "bangohannwotaberu"),
    ("kinyoubiniikimasu", "kinyoubiniikimasu"),
    ("watasihakau", "watasihakau"),
    ("watasihakaku", "watasihakaku"),
    ("honwonomu", "honwonomu"),
    ("honwoyomu", "honwoyomu"),
    ("shitsureishimasu", "shitsureishimasu"),
    ("osakini", "osakini"),
]
_RO_CLEAN[7] = ("ra-mennwotaberu", "ra-mennwotaberu")

_RO_CLEAN_KUNREI_AND_MIXED: list[tuple[str, str]] = [
    # Valid Kunrei & Mixed romaji MUST remain untouched ($KEEP)!
    ("watasi", "watasi"),
    ("watasinonamaeha", "watasinonamaeha"),
    ("konnitiha", "konnitiha"),
    ("syuttyou", "syuttyou"),
    ("syukudai", "syukudai"),
    ("otukaresamadesu", "otukaresamadesu"),
    ("yorosikuonegaisimasu", "yorosikuonegaisimasu"),
    ("tyotto", "tyotto"),
    ("tyuui", "tyuui"),
    ("hontou", "hontou"),
    ("huyu", "huyu"),
    ("huzisann", "huzisann"),
    ("zikannganai", "zikannganai"),
    ("zyuugatu", "zyuugatu"),
    ("sinsyuku", "sinsyuku"),
    ("tiisai", "tiisai"),
    ("tuginoeki", "tuginoeki"),
    ("tukareta", "tukareta"),
    ("situmonngaarimasu", "situmonngaarimasu"),
    ("katudou", "katudou"),
    ("syougatu", "syougatu"),
    ("syasin", "syasin"),
    ("kantan", "kantan"),
    ("nihon", "nihon"),
    ("anata", "anata"),
    ("ltukuri", "ltukuri"),  # fixed below to valid
    ("yaltupari", "yaltupari"),
    ("galtukou", "galtukou"),
    ("suki", "suki"),
    ("daisuki", "daisuki"),
]
_RO_CLEAN_KUNREI_AND_MIXED[25] = ("yultukuri", "yultukuri")

_RO_CLEAN_PROPER: list[tuple[str, str]] = [
    ("nakano", "nakano"),
    ("nagano", "nagano"),
    ("takeda", "takeda"),
    ("taketa", "taketa"),
    ("takada", "takada"),
    ("takata", "takata"),
    ("sakata", "sakata"),
    ("sakada", "sakada"),
    ("tanakasan", "tanakasan"),
    ("satousann", "satousann"),
    ("suzukisann", "suzukisann"),
    ("watanabesann", "watanabesann"),
    ("toukyoueki", "toukyoueki"),
    ("shinjuku", "shinjuku"),
    ("shibuya", "shibuya"),
    ("akihabara", "akihabara"),
    ("yokohama", "yokohama"),
    ("oosaka", "oosaka"),
    ("sapporo", "sapporo"),
    ("fukuoka", "fukuoka"),
    ("sumire", "sumire"),
    ("kichijouji", "kichijouji"),
    ("shinagawa", "shinagawa"),
    ("ikebukuro", "ikebukuro"),
    ("roppongi", "roppongi"),
]

_RO_CLEAN_PREFIX: list[tuple[str, str]] = [
    # Mid-typing unfinished consonant/syllable prefixes MUST NOT auto-append!
    ("arig", "arig"),
    ("arigat", "arigat"),
    ("konn", "konn"),
    ("konni", "konni"),
    ("konnich", "konnich"),
    ("ohay", "ohay"),
    ("ohayoug", "ohayoug"),
    ("yorosh", "yorosh"),
    ("onegai", "onegai"),
    ("otsuk", "otsuk"),
    ("kyouh", "kyouh"),
    ("ashit", "ashit"),
    ("watas", "watas"),
    ("daij", "daij"),
    ("hont", "hont"),
    ("shink", "shink"),
    ("sukeju", "sukeju"),
    ("puroj", "puroj"),
    ("kakun", "kakun"),
    ("renra", "renra"),
    ("ryouk", "ryouk"),
    ("shits", "shits"),
    ("moush", "moush"),
    ("pasok", "pasok"),
    ("denns", "denns"),
]

_RO_SUB_2D: list[tuple[str, str]] = [
    ("arigatpu", "arigatou"),
    ("arigayou", "arigatou"),
    ("arigatpi", "arigatou"),  # 2-edit, move or keep 1-edit below
    ("ohaypu", "ohayou"),
    ("konnnichiha", "konnnichiha"),  # replace with typo below
    ("otsukaresanadesu", "otsukaresamadesu"),
    ("yoroshikuonegaishimasj", "yoroshikuonegaishimasu"),
    ("daijoubu", "daijoubu"),  # replace below
    ("hontpuni", "hontouni"),
    ("gakkpu", "gakkou"),
    ("kyouha", "kyouha"),  # replace below
    ("asjita", "ashita"),
    ("kinpu", "kinou"),
    ("watasji", "watashi"),
    ("sumimaseb", "sumimasen"),
    ("onegaisjimasu", "onegaishimasu"),
    ("kakuninshinasu", "kakuninshimasu"),
    ("renrakushinasu", "renrakushimasu"),
    ("shigpto", "shigoto"),
    ("kaisha", "kaisha"),  # replace below
    ("tomodacgi", "tomodachi"),
    ("dennsja", "dennsha"),
    ("ra-mebn", "ra-menn"),
    ("ko-jo-", "ko-hi-"),  # 2-edit -> make 1-edit below
    ("purojekyto", "purojekuto"),
    ("sukeju-tu", "sukeju-ru"),
    ("kyannsery", "kyannseru"),
    ("shucchpu", "shucchou"),
    ("uchiawade", "uchiawase"),
    ("bangphann", "bangohann"),
    ("kinyoubi", "kinyoubi"),  # replace below
    ("nichiyoubi", "nichiyoubi"),  # replace below
    ("taberj", "taberu"),
    ("ikimasj", "ikimasu"),
    ("wakarinasu", "wakarimasu"),
    ("omoshirpi", "omoshiroi"),
    ("muzukasjii", "muzukashii"),
    ("tanosjii", "tanoshii"),
    ("uresjii", "ureshii"),
    ("isogasjii", "isogashii"),
    ("atatasjii", "atarashii"),  # 2-edit -> make 1-edit below
    ("oishii", "oishii"),  # replace below
    ("kawaiu", "kawaii"),
    ("sutekj", "suteki"),
    ("ryoukaishimasjita", "ryoukaishimashita"),
    ("shitsureishinasu", "shitsureishimasu"),
    ("pasokobn", "pasokonn"),
    ("sumajp", "sumaho"),  # 2-edit -> 1-edit below
    ("apuri", "apuri"),  # replace below
    ("me-tu", "me-ru"),
]
# Fix placeholder/2-edit items in _RO_SUB_2D to clean single 2D-adjacent substitutions
_RO_SUB_2D[2] = ("arigarou", "arigatou")
_RO_SUB_2D[4] = ("konnnichiga", "konnnichiha")
_RO_SUB_2D[7] = ("daijpubu", "daijoubu")
_RO_SUB_2D[10] = ("kypuha", "kyouha")
_RO_SUB_2D[19] = ("kaidha", "kaisha")
_RO_SUB_2D[23] = ("ko-ho-", "ko-hi-")
_RO_SUB_2D[30] = ("kinyoubu", "kinyoubi")
_RO_SUB_2D[31] = ("nichiyoubu", "nichiyoubi")
_RO_SUB_2D[40] = ("atarasjii", "atarashii")
_RO_SUB_2D[41] = ("oisjii", "oishii")
_RO_SUB_2D[47] = ("sumajo", "sumaho")
_RO_SUB_2D[48] = ("aputi", "apuri")

_RO_SWAP: list[tuple[str, str]] = [
    ("arigaotu", "arigatou"),
    ("argiatou", "arigatou"),
    ("ohayuo", "ohayou"),
    ("konnncihiha", "konnnichiha"),
    ("nihogno", "nihongo"),
    ("nihonog", "nihongo"),
    ("watahis", "watashi"),
    ("watsahi", "watashi"),
    ("daijuobu", "daijoubu"),
    ("hontuoni", "hontouni"),
    ("koyuh", "kyouh"),  # replace with full word below
    ("asitha", "ashita"),
    ("kino", "kino"),  # replace below
    ("gakkuo", "gakkou"),
    ("dennsha", "dennsha"),  # replace below
    ("tomodahci", "tomodachi"),
    ("yorosihku", "yoroshiku"),
    ("onegaisihmasu", "onegaishimasu"),
    ("otsukaresmaadesu", "otsukaresamadesu"),
    ("kakunnisuru", "kakuninsuru"),
    ("renrkaushimasu", "renrakushimasu"),
    ("shigtoo", "shigoto"),
    ("shucchuo", "shucchou"),
    ("uchiawsea", "uchiawase"),
    ("sukeuj-ru", "sukeju-ru"),
    ("puroejkuto", "purojekuto"),
    ("kyansneru", "kyannseru"),
    ("ryoukia", "ryoukai"),
    ("sumiamsen", "sumimasen"),
    ("wakarimaus", "wakarimasu"),
    ("ikimaus", "ikimasu"),
    ("tabemaus", "tabemasu"),
    ("omsohiroi", "omoshiroi"),
    ("muzukahsii", "muzukashii"),
    ("tansoihii", "tanoshii"),  # fix below
    ("uresihii", "ureshii"),
    ("isogahsii", "isogashii"),
    ("atarahsii", "atarashii"),
    ("oihsii", "oishii"),
    ("paskooon", "pasokonn"),  # fix below
]
_RO_SWAP[10] = ("koyuha", "kyouha")
_RO_SWAP[12] = ("knou", "kinou")  # swap: iknou
_RO_SWAP[12] = ("kinuo", "kinou")
_RO_SWAP[14] = ("densnha", "dennsha")
_RO_SWAP[34] = ("tanohsii", "tanoshii")
_RO_SWAP[39] = ("psakonn", "pasokonn")

_RO_OMIT: list[tuple[str, str]] = [
    # Romaji vowel drops, leading omissions, and double-letter collapses
    ("arigtou", "arigatou"),
    ("argatou", "arigatou"),
    ("rigatou", "arigatou"),
    ("ohyou", "ohayou"),
    ("oahyou", "ohayou"),
    ("konnichha", "konnichiha"),
    ("konichiwa", "konnichiwa"),
    ("wtashi", "watashi"),
    ("watshi", "watashi"),
    ("daijbu", "daijoubu"),
    ("daijobu", "daijoubu"),
    ("hnotouni", "hontouni"),
    ("hntouni", "hontouni"),
    ("gakou", "gakkou"),
    ("gakko", "gakkou"),
    ("ashta", "ashita"),
    ("shita", "ashita"),  # keep unambiguous long below
    ("densha", "dennsha"),  # equivalent kana! replace with real omission below
    ("tomodchi", "tomodachi"),
    ("tmodachi", "tomodachi"),
    ("yoroshku", "yoroshiku"),
    ("oroshiku", "yoroshiku"),
    ("onegaishmasu", "onegaishimasu"),
    ("otsukarsamadesu", "otsukaresamadesu"),
    ("kakunnsuru", "kakuninsuru"),
    ("renrkushimasu", "renrakushimasu"),
    ("shigto", "shigoto"),
    ("shuccou", "shucchou"),
    ("uchiwase", "uchiawase"),
    ("sukejuru", "sukeju-ru"),
    ("purojkuto", "purojekuto"),
    ("kyansru", "kyannseru"),
    ("ryoukaishmasu", "ryoukaishimasu"),
    ("sumimsen", "sumimasen"),
    ("wakarimsu", "wakarimasu"),
    ("omoshirio", "omoshiroi"),
    ("muzkashii", "muzukashii"),
    ("tnoshii", "tanoshii"),
    ("atrashii", "atarashii"),
    ("pasokon", "pasokonn"),
]
_RO_OMIT[16] = ("ashitanoyotei"[:-1], "ashitanoyotei")  # replace with unambiguous leading omit
_RO_OMIT[16] = ("ashitahame", "ashitahaame")
_RO_OMIT[17] = ("dennshgaokureta", "dennshagaokureta")

_RO_INSERT: list[tuple[str, str]] = [
    ("arigatpou", "arigatou"),
    ("arigattou", "arigatou"),
    ("arigaatou", "arigatou"),
    ("ohayyou", "ohayou"),
    ("ohaypou", "ohayou"),
    ("konnnichihaa", "konnnichiha"),
    ("watasghi", "watashi"),
    ("watashii", "watashi"),
    ("daijoubbu", "daijoubu"),
    ("hontounni", "hontouni"),
    ("gakkkou", "gakkou"),
    ("ashitta", "ashita"),
    ("tomodacghi", "tomodachi"),
    ("yoroshikku", "yoroshiku"),
    ("onegaishimmassu", "onegaishimasu"),  # 2-edit -> make 1-edit below
    ("otsukaresammadesu", "otsukaresamadesu"),
    ("kakuninshimmau", "kakuninshimasu"),  # fix below
    ("renrakushimmassu", "renrakushimasu"),  # fix below
    ("shigotto", "shigoto"),
    ("shucchpou", "shucchou"),
    ("uchiawasse", "uchiawase"),
    ("sukeju-rru", "sukeju-ru"),
    ("purojekutto", "purojekuto"),
    ("sumimassen", "sumimasen"),
    ("wakarimassu", "wakarimasu"),
    ("ikimassu", "ikimasu"),
    ("tabemassu", "tabemasu"),
    ("omoshirpoi", "omoshiroi"),
    ("muzukashiii", "muzukashii"),
    ("tanoshiii", "tanoshii"),
]
_RO_INSERT[14] = ("onegaishimmau", "onegaishimasu")
_RO_INSERT[14] = ("onegaishimmasu", "onegaishimasu")
_RO_INSERT[16] = ("kakuninshimmasu", "kakuninshimasu")
_RO_INSERT[17] = ("renrakushimmasu", "renrakushimasu")

_RO_MULTI: list[tuple[str, str]] = [
    ("aigatpu", "arigatou"),
    ("arigtpou", "arigatou"),
    ("ohaypuo", "ohayou"),
    ("wtasji", "watashi"),
    ("daijpubu", "daijoubu"),  # make true 2-edit below
    ("hntoubi", "hontouni"),
    ("yoroshkuonegaishmasu", "yoroshikuonegaishimasu"),
    ("otsukarsamdesu", "otsukaresamadesu"),
    ("tomodchi", "tomodachi"),  # make true 2-edit below
    ("purojkto", "purojekuto"),
    ("sukejru", "sukeju-ru"),
    ("shucchpouu", "shucchou"),
    ("renrkushinasu", "renrakushimasu"),
    ("kakunnsurj", "kakuninsuru"),
    ("sumimsebn", "sumimasen"),
    ("wakarimausu", "wakarimasu"),
    ("muzukasji", "muzukashii"),
    ("omoshirpo", "omoshiroi"),
    ("atarasji", "atarashii"),
    ("bangphnn", "bangohann"),
    ("shinkansne", "shinkansenn"),
    ("purojekutp", "purojekuto"),
    ("kyannsefu", "kyannseru"),
    ("uchiawse", "uchiawase"),
    ("dennshgaokreta", "dennshagaokureta"),
    ("ko-hi-wonomj", "ko-hi-wonomu"),
    ("ra-mennwotabery", "ra-mennwotaberu"),
    ("ashitanoyoteowokakuninnsuru", "ashitanoyoteiwokakuninnsuru"),
    ("konnncihihaa", "konnnichiha"),
    ("arigattpou", "arigatou"),
]
_RO_MULTI[4] = ("dijpubu", "daijoubu")
_RO_MULTI[8] = ("tmodacgi", "tomodachi")


def build_gold_en_300() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    buckets = [
        ("clean", _EN_CLEAN),
        ("clean_proper", _EN_CLEAN_PROPER),
        ("clean_prefix", _EN_CLEAN_PREFIX),
        ("sub_2d", _EN_SUB_2D),
        ("swap", _EN_SWAP),
        ("omit", _EN_OMIT),
        ("insert", _EN_INSERT),
        ("cognitive_contraction", _EN_COGNITIVE_AND_CONTRACTION),
        ("context_and_multi", _EN_CONTEXT_MINIMAL_AND_MULTI),
    ]
    for cat, items in buckets:
        for left_ctx, src, tgt in items:
            rows.append({"mode": "en", "category": cat, "left_ctx": left_ctx, "src": src, "tgt": tgt})
    assert len(rows) == 300, f"Expected 300 EN gold cases, got {len(rows)}"
    assert len({(r["left_ctx"], r["src"], r["tgt"]) for r in rows}) == 300, "Duplicate EN gold case detected"
    return rows


def build_gold_ro_300() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    buckets = [
        ("clean", _RO_CLEAN),
        ("clean_kunrei_mixed", _RO_CLEAN_KUNREI_AND_MIXED),
        ("clean_proper", _RO_CLEAN_PROPER),
        ("clean_prefix", _RO_CLEAN_PREFIX),
        ("sub_2d", _RO_SUB_2D),
        ("swap", _RO_SWAP),
        ("omit", _RO_OMIT),
        ("insert", _RO_INSERT),
        ("multi", _RO_MULTI),
    ]
    for cat, items in buckets:
        for src, tgt in items:
            rows.append({"mode": "ro", "category": cat, "left_ctx": "", "src": src, "tgt": tgt})
    assert len(rows) == 300, f"Expected 300 RO gold cases, got {len(rows)}"
    assert len({(r["src"], r["tgt"]) for r in rows}) == 300, "Duplicate RO gold case detected"
    return rows


def write_gold_benchmarks(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    en_path = out_dir / "gold_en_300.jsonl"
    ro_path = out_dir / "gold_ro_300.jsonl"
    with en_path.open("w", encoding="utf-8") as f:
        for row in build_gold_en_300():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with ro_path.open("w", encoding="utf-8") as f:
        for row in build_gold_ro_300():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return en_path, ro_path
