"""Permissive lexical resources, English misspelling deny-list, Zipf temperature
caps, Japanese modern reading overrides, and proper-noun/minimal-pair guards.

Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import functools
import gzip
import json
from pathlib import Path

from .vocab import is_valid_en_word

RESOURCES_DIR = Path(__file__).resolve().parent.parent / "resources"

# Guaranteed blocklist of common web misspellings & apostrophe-dropped contractions
# that must NEVER appear as Clean English targets.
KNOWN_EN_MISSPELLINGS_DENY: frozenset[str] = frozenset(
    {
        "teh", "taht", "adn", "nad", "hte", "waht", "wihch", "becuase", "becase",
        "definately", "definitly", "recieve", "beleive", "seperate", "occured",
        "occurence", "untill", "tommorow", "tomorow", "accomodate", "accomodation",
        "neccessary", "necesary", "goverment", "enviroment", "independant",
        "recomend", "succesful", "commitee", "calender", "truely", "wierd",
        "thier", "freind", "refered", "religous", "unfortunatly", "immediatly",
        "probaly", "resturant", "buisness", "diffrent", "intresting", "experiance",
        "maintainance", "scedule", "collegue", "garantee", "priviledge", "rythm",
        "embarass", "begining", "dissapear", "dissapoint", "availible", "publically",
        "arguement", "acheive", "accross", "adress", "agressive", "amature",
        "apparant", "arguements", "assasin", "basicly", "beautifull", "bizzare",
        "calender", "caribbean", "cemetary", "changable", "cheif", "colleage",
        "comming", "completly", "concious", "curiousity", "decieve", "dilemna",
        "disapear", "dissapointed", "ecstacy", "existance", "familar", "finaly",
        "florescent", "foriegn", "fourty", "foward", "freinds", "futher",
        "glamourous", "grammer", "greatful", "gaurd", "happend", "harrass",
        "heighth", "heirarchy", "humourous", "hygeine", "ignorence", "imediately",
        "incidently", "independance", "inteligence", "interupt", "irresistable",
        "knowlege", "liason", "libary", "lightening", "lonley", "maintainence",
        "millenium", "mispell", "misterious", "neice", "noticable", "occassion",
        "occassionally", "occurance", "oppertunity", "outragous", "parliment",
        "particulary", "passtime", "pecular", "percieve", "permanant", "persistant",
        "peice", "posession", "potatos", "preceed", "prefered", "presance",
        "principle", "pronounciation", "proove", "questionaire", "realy",
        "reccommend", "rediculous", "relavant", "rember", "repitition", "resistence",
        "responsability", "sargant", "sence", "sentance", "seperately", "shining",
        "sieze", "similer", "sincerly", "speach", "strenght", "succede",
        "supercede", "suprise", "surprize", "temperture", "tendancy", "therefor",
        "threshhold", "togehter", "tounge", "trafficking", "transfered", "twelth",
        "tyrany", "underate", "unecessary", "untill", "upmost", "usally",
        "usefull", "carefull", "helpfull", "wonderfull", "successfull",
        "vacume", "vegtable", "vehical", "vengence", "visable",
        "wether", "whereever", "whitch", "writeing", "writting",
        # Unambiguous apostrophe-dropped contractions (should correct to `don't`, `can't`, `won't`, `i've`, etc.)
        # Strictly excluded from `clean_en_vocab` so `UNAMBIGUOUS_CONTRACTION_DROPS & clean_en_vocab == set()`!
        "dont", "didnt", "doesnt", "isnt", "arent", "wasnt", "werent",
        "hasnt", "havent", "hadnt", "wouldnt", "couldnt", "shouldnt",
        "youre", "theyre", "youve", "weve", "theyve", "youll", "theyll",
        "youd", "theyd", "whats", "thats", "heres", "theres", "whos",
        "im", "ive", "cant", "wont",
    }
)
# Keep valid English words that accidentally appeared above (`principle`, `shining`, `trafficking`, `caribbean`)
KNOWN_EN_MISSPELLINGS_DENY = KNOWN_EN_MISSPELLINGS_DENY - {
    "principle", "shining", "trafficking", "caribbean", "wether", "calender"
}

# Confusable English pairs used for balanced `$KEEP` preservation & context-disambiguated non-word typo training.
# NOTE: Real-word -> real-word synthetic rewrites (e.g. `it_is quiet -> quite`) are STRICTLY FORBIDDEN!
EN_MINIMAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("from", "form"),
    ("there", "their"),
    ("their", "they're"),
    ("its", "it's"),
    ("your", "you're"),
    ("were", "where"),
    ("were", "we're"),
    ("then", "than"),
    ("quiet", "quite"),
    ("lose", "loose"),
    ("affect", "effect"),
    ("accept", "except"),
    ("weather", "whether"),
    ("here", "hear"),
    ("right", "write"),
)

# Modern Japanese smartphone IME reading overrides (eliminates Sudachi/UniDic archaic readings!)
MODERN_JA_READING_OVERRIDES: dict[str, str] = {
    "私": "わたし", "私たち": "わたしたち", "私達": "わたしたち", "私自身": "わたしじしん",
    "今日": "きょう", "昨日": "きのう", "明日": "あした", "明後日": "あさって", "一昨日": "おととい",
    "今年": "ことし", "来年": "らいねん", "去年": "きょねん", "昨年": "さくねん",
    "今月": "こんげつ", "来月": "らいげつ", "先月": "せんげつ",
    "今週": "こんしゅう", "来週": "らいしゅう", "先週": "せんしゅう",
    "今朝": "けさ", "今夜": "こんや", "今晩": "こんばん", "昨夜": "さくや",
    "日本": "にほん", "日本人": "にほんじん", "日本語": "にほんご", "日本食": "にほんしょく",
    "行く": "いく", "行った": "いった", "行って": "いって", "行きます": "いきます",
    "行かない": "いかない", "行ける": "いける", "行こう": "いこう", "行けば": "いけば",
    "行ったこと": "いったこと", "行ってきます": "いってきます", "行ってらっしゃい": "いってらっしゃい",
    "何": "なに", "何か": "なにか", "何も": "なにも", "何時": "なんじ", "何人": "なんにん",
    "何個": "なんこ", "何円": "なんえん", "何日": "なんにち", "何曜日": "なんようび",
    "夕飯": "ゆうはん", "晩御飯": "ばんごはん", "晩ご飯": "ばんごはん",
    "朝ご飯": "あさごはん", "朝御飯": "あさごはん", "昼ご飯": "ひるごはん", "昼御飯": "ひるごはん",
    "月曜日": "げつようび", "火曜日": "かようび", "水曜日": "すいようび", "木曜日": "もくようび",
    "金曜日": "きんようび", "土曜日": "どようび", "日曜日": "にちようび",
    "一番": "いちばん", "一緒": "いっしょ", "大丈夫": "だいじょうぶ",
    "本当": "ほんとう", "本当に": "ほんとうに", "一応": "いちおう", "普通": "ふつう",
    "最近": "さいきん", "大変": "たいへん", "お疲れ様": "おつかれさま", "お疲れさま": "おつかれさま",
    "打ち間違い": "うちまちがい", "お元気": "おげんき", "お世話": "おせわ",
    "お願いします": "おねがいします", "お願いいたします": "おねがいいたします",
    "ありがとうございます": "ありがとうございます", "申し訳ありません": "もうしわけありません",
    "すみません": "すみません", "失礼します": "しつれいします", "承知しました": "しょうちしました",
    "了解": "りょうかい", "確認": "かくにん", "連絡": "れんらく", "相談": "そうだん",
    "予定": "よてい", "時間": "じかん", "場所": "ばしょ", "天気": "てんき",
    "電車": "でんしゃ", "新幹線": "しんかんせん", "飛行機": "ひこうき", "自転車": "じてんしゃ",
    "携帯": "けいたい", "スマホ": "すまほ", "パソコン": "ぱそこん", "アプリ": "あぷり",
    "メール": "めーる", "メッセージ": "めっせーじ", "動画": "どうが", "写真": "しゃしん",
    "音楽": "おんがく", "映画": "えいが", "友達": "ともだち", "家族": "かぞく",
    "会社": "かいしゃ", "仕事": "しごと", "学校": "がっこう", "大学": "だいがく",
    "病院": "びょういん", "薬局": "やっきょく", "コンビニ": "こんびに", "スーパー": "すーぱー",
    "カフェ": "かふぇ", "コーヒー": "こーひー", "ラーメン": "らーめん", "カレー": "かれー",
    "一個": "いっこ", "二個": "にこ", "三個": "さんこ", "一人": "ひとり", "二人": "ふたり",
    "一日": "いちにち", "二日": "ふつか", "三日": "みっか", "十日": "とおか", "二十日": "はつか",
    "二十歳": "はたち", "上手": "じょうず", "下手": "へた", "得意": "とくい", "苦手": "にがて",
    "素敵": "すてき", "可愛い": "かわいい", "美味しい": "おいしい", "楽しい": "たのしい",
    "嬉しい": "うれしい", "悲しい": "かなしい", "寂しい": "さびしい", "忙しい": "いそがしい",
    "難しい": "むずかしい", "優しい": "やさしい", "厳しい": "きびしい", "新しい": "あたらしい",
    "古い": "ふるい", "早い": "はやい", "遅い": "おそい", "高い": "たかい", "安い": "やすい",
    "多い": "おおい", "少ない": "すくない", "大きい": "おおきい", "小さい": "ちいさい",
    "長い": "ながい", "短い": "みじかい", "近い": "ちかい", "遠い": "とおい",
    "暑い": "あつい", "寒い": "さむい", "暖かい": "あたたかい", "涼しい": "すずしい",
    "明るい": "あかるい", "暗い": "くらい", "強い": "つよい", "弱い": "よわい",
    "重い": "おもい", "軽い": "かるい", "広い": "ひろい", "狭い": "せまい",
    "危ない": "あぶない", "眠い": "ねむい", "痛い": "いたい", "辛い": "つらい",
    "甘い": "あまい", "苦い": "にがい", "酸っぱい": "すっぱい", "しょっぱい": "しょっぱい",
    "柔らかい": "やわらかい", "硬い": "かたい", "固い": "かたい", "細かい": "こまかい",
    "面白い": "おもしろい", "つまらない": "つまらない", "素晴らしい": "すばらしい",
    "懐かしい": "なつかしい", "羨ましい": "うらやましい", "恥ずかしい": "はずかしい",
    "悔しい": "くやしい", "惜しい": "おしい", "欲しい": "ほしい", "詳しい": "くわしい",
    "珍しい": "めずらしい", "正しい": "ただしい", "怪しい": "あやしい", "激しい": "はげしい",
    "等しい": "ひとしい", "親しい": "したしい", "頼もしい": "たのもしい", "誇らしい": "ほこらしい",
    "大人": "おとな", "子供": "こども", "子ども": "こども", "息子": "むすこ", "娘": "むすめ",
    "お父さん": "おとうさん", "お母さん": "おかあさん", "お兄さん": "おにいさん", "お姉さん": "おねえさん",
    "弟": "おとうと", "妹": "いもうと", "彼氏": "かれし", "彼女": "かのじょ",
    "旦那": "だんな", "奥さん": "おくさん", "上司": "じょうし", "部下": "ぶか", "同僚": "どうりょう",
    "先輩": "せんぱい", "後輩": "こうはい", "先生": "せんせい", "生徒": "せいと", "学生": "がくせい",
    "会議": "かいぎ", "打ち合わせ": "うちあわせ", "資料": "しりょう", "報告": "ほうこく",
    "締め切り": "しめきり", "締切": "しめきり", "納期": "のうき", "出張": "しゅっちょう",
    "残業": "ざんぎょう", "有給": "ゆうきゅう", "休み": "やすみ", "連休": "れんきゅう",
    "祝日": "しゅくじつ", "平日": "へいじつ", "週末": "しゅうまつ", "年末": "ねんまつ", "年始": "ねんし",
    "誕生日": "たんじょうび", "結婚式": "けっこんしき", "引っ越し": "ひっこし", "旅行": "りょこう",
    "温泉": "おんせん", "居酒屋": "いざかや", "焼き肉": "やきにく", "焼肉": "やきにく",
    "寿司": "すし", "天ぷら": "てんぷら", "うどん": "うどん", "そば": "そば", "お弁当": "おべんとう",
    "買い物": "かいもの", "支払い": "しはらい", "請求書": "せいきゅうしょ", "領収書": "りょうしゅうしょ",
    "口座": "こうざ", "振込": "ふりこみ", "振り込み": "ふりこみ", "予約": "よやく",
    "キャンセル": "きゃんせる", "スケジュール": "すけじゅーる", "プロジェクト": "ぷろじぇくと",
    "パスワード": "ぱすわーど", "アカウント": "あかうんと", "ログイン": "ろぐいん",
    "ダウンロード": "だうんろーど", "アップロード": "あっぷろーど", "アップデート": "あっぷでーと",
    "インストール": "いんすとーる", "キーボード": "きーぼーど", "スクリーンショット": "すくりーんしょっと",
    "バッテリー": "ばってりー", "チャージ": "ちゃーじ", "ストレージ": "すとれーじ",
    "デザイン": "でざいん", "システム": "しすてむ", "サービス": "さーびす", "データ": "でーた",
    "ファイル": "ふぁいる", "フォルダ": "ふぉるだ", "リンク": "りんく", "コメント": "こめんと",
    "レビュー": "れびゅー", "テスト": "てすと", "バグ": "ばぐ", "リリース": "りりーす",
    "デフォルト": "でふぉると", "オプション": "おぷしょん", "カスタム": "かすたむ",
    "オンライン": "おんらいん", "オフライン": "おふらいん", "リモート": "りもーと",
    "テレワーク": "てれわーく", "ミーティング": "みーてぃんぐ", "プレゼン": "ぷれぜん",
    "アンケート": "あんけーと", "メンテナンス": "めんてなんす", "トラブル": "とらぶる",
    "サポート": "さぽーと", "マニュアル": "まにゅある", "ガイド": "がいど",
    "ポイント": "ぽいんと", "クーポン": "くーぽん", "キャンペーン": "きゃんぺーん",
    "イベント": "いべんと", "チケット": "ちけっと", "ホテル": "ほてる", "レストラン": "れすとらん",
    "メニュー": "めにゅー", "ランチ": "らんち", "ディナー": "でぃなー", "デザート": "でざーと",
    "サラダ": "さらだ", "パスタ": "ぱすた", "ピザ": "ぴざ", "ハンバーガー": "はんばーがー",
    "サンドイッチ": "さんどいっち", "チョコレート": "ちょこれーと", "アイスクリーム": "あいすくりーむ",
    "描き下ろし": "かきおろし", "描きおろし": "かきおろし", "書き下ろし": "かきおろし",
    "描き": "かき", "描く": "かく", "描い": "かい", "描け": "かけ",
    "他": "ほか", "他の": "ほかの", "他に": "ほかに", "他は": "ほかは",
    "ケーキ": "けーき", "ジュース": "じゅーす", "ビール": "びーる", "ワイン": "わいん",
}

JA_PROPER_NOUN_SURNAMES: tuple[str, ...] = (
    "さとう", "すずき", "たかはし", "たなか", "いとう", "わたなべ", "やまもと", "なかむら",
    "こばやし", "かとう", "よしだ", "やまだ", "ささき", "やまぐち", "まつもと", "いのうえ",
    "きむら", "はやし", "さいとう", "しみず", "やまざき", "もり", "あべ", "いけだ",
    "はしもと", "やました", "いしかわ", "なかじま", "まえだ", "ふじた", "おがわ", "ごとう",
    "おかだ", "はせがわ", "むらかみ", "こんどう", "いしい", "さかもと", "えんどう", "あおき",
    "ふじい", "にしむら", "ふくだ", "おおた", "みうら", "ふじわら", "おかざき", "まつだ",
    "はらだ", "なかの", "ながの", "たけうち", "おの", "たむら", "かねこ", "わだ",
    "なかやま", "いしだ", "うえだ", "もりた", "こじま", "しばた", "みやざき", "さかい",
    "たけだ", "たけた", "たかだ", "たかた", "なかた", "なかだ", "さかた", "さかだ",
    "かわむら", "かわぐち", "かわしま", "かわさき", "かわかみ", "かわの", "かわだ",
)

JA_PROPER_NOUN_PLACES: tuple[str, ...] = (
    "とうきょう", "おおさか", "なごや", "さっぽろ", "ふくおか", "せんだい", "ひろしま", "きょうと",
    "よこはま", "こうべ", "しんじゅく", "しぶや", "いけぶくろ", "あきはばら", "しながわ", "ぎんざ",
    "ろっぽんぎ", "うえの", "あさくさ", "おおみや", "ちば", "かわさき", "まちだ", "はちおうじ",
    "たちかわ", "きちじょうじ", "なかの", "ながの", "かなざわ", "にいがた", "しずおか", "はままつ",
    "おかやま", "たかまつ", "まつやま", "こうち", "くまもと", "かごしま", "なは", "ながさき",
)

JA_GUARD_TEMPLATES: tuple[str, ...] = (
    "{name}さんにおねがいしました",
    "{name}さんとあいます",
    "{name}さんにれんらくする",
    "{name}さんからめーるがきた",
    "{name}さんよろしくおねがいします",
    "{name}ですよろしくおねがいします",
    "わたしのなまえは{name}です",
    "{name}くんとごはんにいく",
    "{name}ぶちょうにかくにんします",
    "{name}せんせいにおしえてもらった",
    "あした{place}にいきます",
    "{place}えきでまちあわせ",
    "{place}まででんしゃでいく",
    "こんしゅうまつは{place}にあそびにいく",
    "{place}のてんきをしらべる",
    "{place}にしゅっちょうする",
    "{place}でらんちをたべる",
)

# CC0 curated Japanese colloquial contractions, loanword compounds, and everyday core phrases
# (STRICTLY generic Japanese — zero AJIMEE / Anthy sentences!).
# Format: (kana, is_guard) where is_guard=True keeps mostly Clean ($KEEP) and is_guard=False
# trains BOTH Clean and realistic typo correction.
def _build_ja_colloquial_and_loanword_guards() -> tuple[tuple[str, bool], ...]:
    out: list[tuple[str, bool]] = []
    # 1. Colloquial verb/auxiliary contractions (`〜とく`, `〜ちゃう`, `〜じゃ`, `〜てる`, `〜なきゃ`, `〜って`)
    colloquial_stems = (
        ("たべ", "たべとく", "たべとけば", "たべといた", "たべちゃう", "たべちゃった", "たべちゃ", "たべてる", "たべなきゃ"),
        ("み", "みとく", "みとけば", "みといた", "みちゃう", "みちゃった", "みちゃ", "みてる", "みなきゃ"),
        ("いっ", "いっとく", "いっとけば", "いっといた", "いっちゃう", "いっちゃった", "いってて", "いってる", "いかなきゃ"),
        ("き", "きとく", "きとけば", "きといた", "きちゃう", "きちゃった", "きてる", "きかなきゃ", "きいとく"),
        ("やっ", "やっとく", "やっとけば", "やっといた", "やっちゃう", "やっちゃった", "やっちゃ", "やってる", "やらなきゃ"),
        ("かい", "かいとく", "かいとけば", "かいといた", "かいちゃう", "かいちゃった", "かいてる", "かわなきゃ", "かかなきゃ"),
        ("よん", "よんどく", "よんどけば", "よんどいた", "よんじゃう", "よんじゃった", "よんでる", "よまなきゃ", "よみとく"),
        ("おい", "おいとく", "おいとけば", "おいといた", "おいてる", "おかなきゃ", "もってく", "もっていとく"),
        ("きい", "きいとく", "きいとけば", "きいといた", "きいてる", "きけなきゃ", "いっとく", "いっとけば"),
        ("し", "しとく", "しとけば", "しといた", "しちゃう", "しちゃった", "しちゃ", "してる", "しなきゃ"),
        ("おぼえ", "おぼえとく", "おぼえとけば", "おぼえといた", "おぼえてる", "おぼえなきゃ"),
        ("まとめ", "まとめとく", "まとめとけば", "まとめといた", "まとめてる", "まとめなきゃ"),
        ("しらべ", "しらべとく", "しらべとけば", "しらべといた", "しらべてる", "しらべなきゃ"),
        ("つかっ", "つかいとく", "つかいとけば", "つかっちゃう", "つかっちゃった", "つかってる", "つかわなきゃ"),
        ("のん", "のんどく", "のんどけば", "のんじゃう", "のんじゃった", "のんでる", "のまなきゃ"),
        ("みせ", "みせとく", "みせとけば", "みせちゃう", "みせちゃった", "みせてる", "みせなきゃ"),
    )
    tail_wrappers = ("", "よ", "ね", "から", "かな", "だよね", "って", "ってば", "んだけど", "のに")
    for group in colloquial_stems:
        for form in group[1:]:
            for tw in ("", "よ", "ね", "から", "かな", "だよね", "ってば"):
                cand = form + tw
                if 3 <= len(cand) <= 30:
                    out.append((cand, True))
    # Additional colloquial `〜じゃ` / `〜ちゃ` / `〜てく` endings
    for stem in (
        "それじゃ", "これじゃ", "あれじゃ", "いまじゃ", "ここじゃ", "そこじゃ", "むりじゃ", "だめじゃ",
        "そうじゃ", "ほんとじゃ", "やめとけば", "かえっとく", "つたえとく", "おくっとく", "いれとく",
        "あけとく", "しめとく", "けしとく", "のこしておく", "のこっとく", "まってとく",
        "わすれちゃう", "おとしちゃう", "まちがえちゃう", "こわれちゃう", "なくなっちゃう", "きえちゃう",
    ):
        for tw in tail_wrappers[:4]:
            cand = stem + tw
            if 3 <= len(cand) <= 30:
                out.append((cand, True))

    # 2. Common katakana loanwords & tech/media compounds (rendered in hiragana + prolonged mark)
    loanwords = (
        "でーた", "でざいん", "しすてむ", "さーびす", "めとろ", "ぜーた", "あるふぁ", "べーた",
        "がんま", "ぷろじぇくと", "さーばー", "くらうど", "あぷり", "すまほ", "ぱそこん", "あにめ",
        "げーむ", "かふぇ", "ほてる", "かめら", "てれび", "らーめん", "こーひー", "きーぼーど",
        "ねっとわーく", "せきゅりてぃ", "あぷでーと", "だうんろーど", "あっぷろーど", "いんすとーる",
        "ばってりー", "すとれーじ", "めもりー", "ぷろぐらむ", "こーでぃんぐ", "でばっぐ", "れびゅー",
        "すけじゅーる", "きゃんせる", "みーてぃんぐ", "ぷれぜん", "あんけーと", "めんてなんす",
        "くーぽん", "きゃんぺーん", "いべんと", "ちけっと", "れすとらん", "めにゅー", "ちょこれーと",
    )
    loan_frames = (
        "{w}",
        "{w}です",
        "{w}の",
        "{w}をみる",
        "{w}をつかう",
        "{w}をかくにんする",
        "{w}がべんりです",
        "あたらしい{w}",
        "この{w}はいい",
    )
    for lw in loanwords:
        for fr in loan_frames:
            cand = fr.format(w=lw)
            if 3 <= len(cand) <= 32:
                # Non-empty phrase forms train clean+guard; keep standalone & short compounds guarded
                out.append((cand, True))

    # 3. Standalone everyday Japanese greetings & high-frequency phrases (is_guard=False so BOTH clean & typo are learned!)
    everyday = (
        "ありがとう", "ありがとうございます", "ありがとうございました",
        "おはよう", "おはようございます", "こんにちは", "こんばんは",
        "すみません", "すいません", "ごめんなさい", "おつかれさま", "おつかれさまです", "おつかれさまでした",
        "よろしく", "よろしくおねがいします", "よろしくおねがいいたします",
        "だいじょうぶ", "だいじょうぶです", "だいじょうぶかな",
        "きょうは", "きょうの", "きのう", "きのうは", "きのうの", "あした", "あしたは", "あしたの", "あさって",
        "わたし", "わたしは", "わたしの", "わたしたち",
        "ほんとう", "ほんとうに", "ほんとうですか",
        "うちあわせ", "うちあわせです", "かくにん", "かくにんします", "かくにんしました", "かくにんおねがいします",
        "りょうかい", "りょうかいしました", "しょうちしました", "れんらくします", "れんらくください",
        "かわいい", "かわいいね", "おいしい", "おいしいね", "たのしい", "たのしいね",
        "むずかしい", "おもしろい", "あたらしい", "すばらしい", "うれしい", "いそがしい",
        "すけじゅーる", "きゃんせる", "しゅっちょう", "きんようび", "にちようび", "げつようび",
        "かようび", "すいようび", "もくようび", "どようび",
        "すまほ", "あぷり", "ぱそこん", "こーひー", "らーめん", "きーぼーど", "めっせーじ",
        "でんしゃ", "しんかんせん", "かいしゃ", "がっこう", "ともだち", "かぞく", "しごと", "てんき",
        "おねがいします", "おねがいいたします", "おせわになります", "しつれいします", "しつれいいたします",
        "まってます", "まってください", "いってきます", "ただいま", "おかえり", "おやすみなさい",
    )
    for ev in everyday:
        if 3 <= len(ev) <= 32:
            out.append((ev, False))

    # Deduplicate preserving first occurrence (guard entries first, except everyday overrides to False)
    dedup: dict[str, bool] = {}
    for kana, is_g in out:
        if kana not in dedup or not is_g:
            dedup[kana] = is_g
    return tuple(dedup.items())


JA_COLLOQUIAL_AND_LOANWORD_GUARDS: tuple[tuple[str, bool], ...] = _build_ja_colloquial_and_loanword_guards()


# Strict whitelist for 1-2 character English targets (eliminates ~380 junk 2-letter SCOWL
# abbreviations like `fi`, `fo`, `ni`, `mo`, `ta`, `ro`, `di`, `sa`, `tr`, `te`, `st`, `de`
# that caused 90%+ of Clean-vs-Noisy ambiguity!).
VALID_EN_SHORT_WORDS: frozenset[str] = frozenset(
    {
        "a", "i",
        "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi",
        "if", "in", "is", "it", "me", "my", "no", "of", "oh", "ok",
        "on", "or", "so", "to", "up", "us", "we",
        "ad", "ai", "ax", "cd", "dj", "dr", "ex", "id", "mr", "ms",
        "np", "os", "pc", "pm", "tv", "ty", "ui", "uk", "ux", "vs",
    }
)

# Unambiguous apostrophe-dropped contractions that are NOT valid standard English words
# (excludes real words like `its`, `were`, `well`, `hell`, `shell`, `ill`, `id`, `wed`, `shed`, `lets`!)
UNAMBIGUOUS_CONTRACTION_DROPS: frozenset[str] = frozenset(
    {
        "dont", "didnt", "doesnt", "isnt", "arent", "wasnt", "werent",
        "hasnt", "havent", "hadnt", "wouldnt", "couldnt", "shouldnt",
        "youre", "theyre", "youve", "weve", "theyve", "youll", "theyll",
        "youd", "theyd", "whats", "thats", "heres", "theres", "whos",
        "im", "ive", "cant", "wont",
    }
)

# IME auto-correction safety list: never auto-correct typos into vulgar/offensive words
KNOWN_EN_PROFANITY_DENY: frozenset[str] = frozenset(
    {
        "fuck", "fucks", "fucked", "fucker", "fuckers", "fucking", "motherfucker", "motherfucking",
        "shit", "shits", "shitty", "shitting", "bullshit", "horseshit", "dipshit",
        "bitch", "bitches", "bitching", "bitchy", "sonofabitch",
        "cunt", "cunts", "slut", "sluts", "slutty", "whore", "whores",
        "asshole", "assholes", "bastard", "bastards", "dickhead", "dickheads",
        "cocksucker", "cocksuckers", "twat", "twats", "wanker", "wankers",
        "prick", "pricks", "pussy", "pussies", "tit", "tits", "titties",
        "nigger", "niggers", "nigga", "niggas", "faggot", "faggots", "fag", "fags",
        "retard", "retards", "retarded", "spic", "chink", "kike", "wetback",
        "skank", "skanks", "tramp", "douchebag", "douchebags", "jackass", "jackasses",
    }
)


def load_en_clean_lexicon(resources_dir: Path = RESOURCES_DIR) -> tuple[frozenset[str], dict[str, str], frozenset[str]]:
    """Load SCOWL size-70 clean English words + Sumire manual words (ZERO CC-BY-SA, ZERO web misspellings).

    Returns `(clean_vocab_set, contractions_map, guard_words_set)`.
    """
    scowl_path = resources_dir / "scowl_en_70.txt.gz"
    manual_path = resources_dir / "sumire_en_manual_words.json"

    blocked = KNOWN_EN_MISSPELLINGS_DENY | KNOWN_EN_PROFANITY_DENY
    words: set[str] = set()
    with gzip.open(scowl_path, "rt", encoding="utf-8") as f:
        for ln in f:
            w = ln.strip().lower()
            if not w or w in blocked or not is_valid_en_word(w):
                continue
            if len(w) <= 2 and w not in VALID_EN_SHORT_WORDS:
                continue
            words.add(w)

    manual = json.loads(manual_path.read_text(encoding="utf-8"))
    contractions: dict[str, str] = manual.get("contractions", {})
    for w in manual.get("extra_words", []):
        wl = w.lower()
        if not wl or wl in blocked or not is_valid_en_word(wl):
            continue
        if len(wl) <= 2 and wl not in VALID_EN_SHORT_WORDS:
            continue
        words.add(wl)
    guard_words = frozenset(
        w.lower() for w in manual.get("guard_words", [])
        if w and is_valid_en_word(w.lower()) and (len(w) > 2 or w.lower() in VALID_EN_SHORT_WORDS)
    )
    return frozenset(words), contractions, guard_words


@functools.lru_cache(maxsize=2)
def load_ja_common_words(resources_dir: Path = RESOURCES_DIR) -> frozenset[str]:
    """Load strictly-permissive modern Japanese common hiragana words & inflections (ODC-By + Apache-2.0 + CC0).

    Used to prevent synthetic Romaji typos from turning into valid natural Japanese phrases
    (e.g. `watasihakau -> watasihakaku`, `honwonomu -> honwoyomu`, `dennshaninaru -> dennshaninoru`).
    """
    ja_path = resources_dir / "ja_common_words.txt.gz"
    words: set[str] = set(JA_PROPER_NOUN_SURNAMES) | set(JA_PROPER_NOUN_PLACES)
    words.update(v for v in MODERN_JA_READING_OVERRIDES.values() if 2 <= len(v) <= 8)
    if ja_path.is_file():
        with gzip.open(ja_path, "rt", encoding="utf-8") as f:
            for ln in f:
                w = ln.strip()
                if w:
                    words.add(w)
    return frozenset(words)


def compute_en_word_cap(rank: int, scale: float = 1.0) -> tuple[int, int, float]:
    """Return `(max_cap, freq_tier, p_keep)` for English rank `rank` (1-indexed).

    Combines hard per-word `max_cap` with online Zipf probabilistic subsampling `p_keep`
    so EVERY shard (smoke, pilot 300k, and full 30M) fills smoothly with >1.4x Top-30k
    capacity headroom while strictly keeping Top-100 share <= 10.0% (below Gate 3's 15% cap).
    """
    if rank <= 100:
        cap, tier, p_keep = 30_000, 0, 0.06
    elif rank <= 1_000:
        cap, tier, p_keep = 8_000, 1, 0.30
    elif rank <= 5_000:
        cap, tier, p_keep = 3_200, 2, 0.70
    elif rank <= 15_000:
        cap, tier, p_keep = 1_200, 3, 1.00
    elif rank <= 30_000:
        cap, tier, p_keep = 500, 4, 1.00
    elif rank <= 80_000:
        cap, tier, p_keep = 150, 5, 1.00
    else:
        cap, tier, p_keep = 50, 6, 1.00
    scaled = max(1, int(round(cap * scale)))
    return scaled, tier, p_keep


def compute_ro_kana_cap(kana_len: int, scale: float = 1.0) -> tuple[int, int, float]:
    """Return `(max_cap, soft_knee, tail_p_keep)` for Zipf-balanced `(left_ctx_kana, kana)` sampling in `ro_v3`."""
    if kana_len <= 6:
        max_cap, soft_knee, tail_p = 500, 80, 0.35
    elif kana_len <= 15:
        max_cap, soft_knee, tail_p = 250, 40, 0.40
    else:
        max_cap, soft_knee, tail_p = 60, 20, 0.50
    eff_max = max(2 if kana_len <= 15 else 1, int(round(max_cap * scale)))
    eff_knee = max(1, int(round(soft_knee * scale)))
    return eff_max, eff_knee, tail_p
