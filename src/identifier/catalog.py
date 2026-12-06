"""轻量化 IP / 角色 / 柄名 / 品类词典与纠偏工具（首批覆盖 彩虹社 にじさんじ + 偶像大师 SC/学マス）。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CharacterEntry:
    canonical_jp: str
    canonical_cn: str
    ip_key: str
    aliases: tuple[str, ...] = ()
    unit: str = ""

    @property
    def display_name(self) -> str:
        if self.canonical_cn and self.canonical_cn != self.canonical_jp:
            return f"{self.canonical_cn}({self.canonical_jp})"
        return self.canonical_jp or self.canonical_cn


@dataclass(frozen=True)
class IPProfile:
    key: str
    canonical_jp: str
    canonical_cn: str
    aliases: tuple[str, ...]
    characters: tuple[CharacterEntry, ...] = field(default_factory=tuple)


# 常见谷子品类标准化映射（按匹配优先级排序）
CATEGORY_RULES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("缶バッジ", "缶バッチ", "グリッター缶", "ホログラム缶", "吧唧", "徽章", "badge"), "吧唧", "缶バッジ"),
    (("アクリルスタンド", "アクスタ", "立牌", "亚克力立牌", "acrylic stand"), "立牌", "アクリルスタンド"),
    (("チェキ風", "チェキ", "ぱしゃこれ", "フォトカード", "メタリックプラカード", "ウエハース", "ウェハース", "トレカ", "拍立得", "小卡", "透卡", "卡片", "card"), "拍立得", "チェキ"),
    (("にじぱぺっと", "ちびぐるみ", "もちどる", "ぬいぐるみ", "指娃", "玩偶", "棉花娃娃", "努努", "plush"), "玩偶", "ぬいぐるみ"),
    (("アクリルキーホルダー", "アクキー", "キーホルダー", "チャーム", "ラバーストラップ", "挂件", "钥匙扣", "吊坠"), "挂件", "アクリルキーホルダー"),
    (("色紙", "色纸", "ミニ色紙"), "色纸", "色紙"),
    (("クリアファイル", "文件夹"), "文件夹", "クリアファイル"),
    (("ポストカード", "ブロマイド", "明信片", "相卡", "生写"), "明信片", "ポストカード"),
    (("フィギュア", "ねんどろいど", "手办", "景品", "粘土人"), "手办", "フィギュア"),
    (("ポスター", "タペストリー", "海报", "挂画"), "海报/挂画", "タペストリー"),
    (("特典", "購入特典", "ノベルティ"), "特典", "特典"),
)

# 常见柄名 / 官方企划关键词提取模式
SERIES_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(にじフェス\s*20\d{2}|NIJIFES\s*20\d{2})", re.IGNORECASE),
    re.compile(r"([ァ-ヴー一-龥A-Za-z0-9・]{2,16}\s*(?:\d+(?:\.\d+)?周年|Half\s*Anniversary|\d+(?:st|nd|rd|th)\s*Anniversary))", re.IGNORECASE),
    re.compile(r"(誕生日(?:グッズ)?\s*20\d{2}|バースデー\s*20\d{2}|生日\s*20\d{2})"),
    re.compile(r"(VOLTACTION|ChroNoiR|ROF-MAO|エデン組|Dytica|Oriens|Luxiem|Noctyx|Ranunculus|Idios|3SKM|Speciale|MECHATU-A)", re.IGNORECASE),
    re.compile(r"(ジューンブライド|ホワイトデー|バレンタイン|ハロウィン|クリスマス|ウィンターデート|サマーコレクション|スイパラ|極楽湯|まねきねこ|アニメイトカフェ|コラボカフェ|一番くじ|ウェハース|メタリックプラカード)"),
    re.compile(r"(淘宝新年|新年柄|春节|新春|周年|通常|限定|特典|初星学園|一番くじ|namco|ナムコ|セガ|プライズ)", re.IGNORECASE),
)

_NIJISANJI_CHARACTERS: tuple[CharacterEntry, ...] = (
    # VOLTACTION
    CharacterEntry("風楽奏斗", "风乐奏斗", "nijisanji", ("ふうらかなと", "Fura Kanato", "Kanato Fura", "风乐"), "VOLTACTION"),
    CharacterEntry("渡会雲雀", "渡会云雀", "nijisanji", ("わたらいひばり", "Watarai Hibari", "Hibari Watarai", "渡会", "云雀", "渡会云雀", "渡会云"), "VOLTACTION"),
    CharacterEntry("四季凪アキラ", "四季凪圣来", "nijisanji", ("しきなぎあきら", "Shikinagi Akira", "Akira Shikinagi", "四季凪", "アキラ"), "VOLTACTION"),
    CharacterEntry("セラフ・ダズルガーデン", "塞拉夫", "nijisanji", ("セラフ", "Seraph Dazzlegarden", "Seraph", "塞拉夫·达兹尔加登"), "VOLTACTION"),
    # Dytica / Oriens / MECHATU-A
    CharacterEntry("星導ショウ", "星导晶", "nijisanji", ("ほしるべしょう", "Hoshirube Sho", "Sho Hoshirube", "星導", "星导", "星野翔"), "Dytica"),
    CharacterEntry("叢雲カゲツ", "丛云花月", "nijisanji", ("むらくもかげつ", "Murakumo Kagetsu", "Kagetsu", "丛云"), "Dytica"),
    CharacterEntry("小柳ロウ", "小柳狼", "nijisanji", ("こやなぎろう", "Koyanagi Rou", "Rou Koyanagi", "小柳"), "Dytica"),
    CharacterEntry("伊波ライ", "伊波雷", "nijisanji", ("いなみらい", "Inami Rai", "Rai Inami", "伊波"), "Dytica"),
    CharacterEntry("佐伯イッテツ", "佐伯一彻", "nijisanji", ("さえきいってつ", "Saiki Ittetsu", "Ittetsu"), "Oriens"),
    CharacterEntry("赤城ウェン", "赤城文", "nijisanji", ("あかぎうぇん", "Akagi Wen", "Wen"), "Oriens"),
    CharacterEntry("宇佐美リト", "宇佐美理人", "nijisanji", ("うさみりと", "Usami Rito", "Rito"), "Oriens"),
    CharacterEntry("緋八マナ", "绯八玛那", "nijisanji", ("ひばちまな", "Hibachi Mana", "Mana"), "Oriens"),
    # エデン組
    CharacterEntry("ローレン・イロアス", "劳伦", "nijisanji", ("ローレン", "Lauren Iroas", "Lauren", "劳伦·伊罗阿斯"), "エデン組"),
    CharacterEntry("レオス・ヴィンセント", "雷奥斯", "nijisanji", ("レオス", "Leos Vincent", "Leos"), "エデン組"),
    CharacterEntry("オリバー・エバンス", "奥利弗", "nijisanji", ("オリバー", "Oliver Evans", "Oliver"), "エデン組"),
    CharacterEntry("レイン・パターソン", "蕾恩", "nijisanji", ("レイン", "Lain Paterson", "Lain"), "エデン組"),
    CharacterEntry("アクシア・クローネ", "阿克西亚", "nijisanji", ("アクシア", "Axia Krone", "Axia"), "エデン組"),
    # ChroNoiR / ROF-MAO / 核心人气成员
    CharacterEntry("葛葉", "葛叶", "nijisanji", ("くずは", "Kuzuha", "葛葉"), "ChroNoiR"),
    CharacterEntry("叶", "叶", "nijisanji", ("かなえ", "Kanae"), "ChroNoiR"),
    CharacterEntry("剣持刀也", "剑持刀也", "nijisanji", ("けんもちとうや", "Kenmochi Toya", "剑持"), "ROF-MAO"),
    CharacterEntry("加賀美ハヤト", "加贺美隼人", "nijisanji", ("かがみはやと", "Kagami Hayato", "社长"), "ROF-MAO"),
    CharacterEntry("不破湊", "不破凑", "nijisanji", ("ふわみなと", "Fuwa Minato", "不破"), "ROF-MAO"),
    CharacterEntry("甲斐田晴", "甲斐田晴", "nijisanji", ("かいだはる", "Kaida Haru", "甲斐田"), "ROF-MAO"),
    CharacterEntry("健屋花那", "健屋花那", "nijisanji", ("すこやかな", "Sukoya Kana", "健屋", "花那"), "Crossick"),
    CharacterEntry("白雪巴", "白雪巴", "nijisanji", ("しらゆきともえ", "Shirayuki Tomoe"), "Crossick"),
    CharacterEntry("イブラヒム", "伊布拉希姆", "nijisanji", ("Ibrahim", "イブ"), ""),
    CharacterEntry("エクス・アルビオ", "艾克斯", "nijisanji", ("Ex Albio", "エビオ"), ""),
    CharacterEntry("卯月コウ", "卯月光", "nijisanji", ("Uzuki Kou",), ""),
    CharacterEntry("社築", "社筑", "nijisanji", ("Yashiro Kizuku",), ""),
    CharacterEntry("月ノ美兎", "月之美兔", "nijisanji", ("Tsukino Mito", "委员长"), ""),
    CharacterEntry("樋口楓", "樋口枫", "nijisanji", ("Higuchi Kaede", "でろーん"), ""),
    CharacterEntry("リゼ・ヘルエスタ", "莉泽", "nijisanji", ("Lize Helesta", "リゼ"), "さんばか"),
    CharacterEntry("アンジュ・カトリーナ", "安洁", "nijisanji", ("Ange Katrina", "アンジュ"), "さんばか"),
    CharacterEntry("戌亥とこ", "戌亥床", "nijisanji", ("Inui Toko", "戌亥"), "さんばか"),
    CharacterEntry("笹木咲", "笹木咲", "nijisanji", ("Sasaki Saku",), ""),
    CharacterEntry("椎名唯華", "椎名唯华", "nijisanji", ("Shiina Yuika",), ""),
    CharacterEntry("星川サラ", "星川莎拉", "nijisanji", ("Hoshikawa Sara", "星川"), ""),
    CharacterEntry("魔界ノりりむ", "魔界之莉莉姆", "nijisanji", ("Makaino Ririmu", "りりむ"), ""),
    CharacterEntry("壱百満天原サロメ", "壹百满天原莎乐美", "nijisanji", ("Hyakumantenbara Salome", "サロメ"), ""),
    CharacterEntry("フレン・E・ルスタリオ", "芙莲", "nijisanji", ("Furen E Lustario", "フレン"), ""),
    CharacterEntry("長尾景", "长尾景", "nijisanji", ("Nagao Kei", "長尾"), "VΔLZ"),
    CharacterEntry("弦月藤士郎", "弦月藤士郎", "nijisanji", ("Genzuki Tojiro", "弦月"), "VΔLZ"),
    CharacterEntry("三枝明那", "三枝明那", "nijisanji", ("Saegusa Akina", "アッキーナ"), ""),
    CharacterEntry("夢追翔", "梦追翔", "nijisanji", ("Yumeoi Kakeru",), ""),
    CharacterEntry("シェリン・バーガンディ", "谢林", "nijisanji", ("Shellin Burgundy", "シェリン"), ""),
    CharacterEntry("北見遊征", "北见游征", "nijisanji", ("Kitami Yusei",), "3SKM"),
    CharacterEntry("魁星", "魁星", "nijisanji", ("Kaisei",), "3SKM"),
    CharacterEntry("榊ネス", "榊奈斯", "nijisanji", ("Sakaki Ness",), "3SKM"),
    # EN (Luxiem / Noctyx)
    CharacterEntry("ヴォックス・アクマ", "Vox", "nijisanji", ("Vox Akuma", "ヴォックス"), "Luxiem"),
    CharacterEntry("ルカ・カネシロ", "Luca", "nijisanji", ("Luca Kaneshiro", "ルカ"), "Luxiem"),
    CharacterEntry("アイク・イーヴランド", "Ike", "nijisanji", ("Ike Eveland", "アイク"), "Luxiem"),
    CharacterEntry("ミスタ・リアス", "Mysta", "nijisanji", ("Mysta Rias", "ミスタ"), "Luxiem"),
    CharacterEntry("闇ノシュウ", "Shu", "nijisanji", ("Shu Yamino", "シュウ"), "Luxiem"),
    CharacterEntry("アルバーン・ノックス", "Alban", "nijisanji", ("Alban Knox", "アルバーン"), "Noctyx"),
    CharacterEntry("サニー・ブリスコー", "Sonny", "nijisanji", ("Sonny Brisko", "サニー"), "Noctyx"),
    CharacterEntry("浮奇・ヴィオレタ", "Uki", "nijisanji", ("Uki Violeta", "浮奇"), "Noctyx"),
    CharacterEntry("ファルガー・オーヴィド", "Fulgur", "nijisanji", ("Fulgur Ovid", "ファルガー"), "Noctyx"),
)

_GAKUMAS_CHARACTERS: tuple[CharacterEntry, ...] = (
    CharacterEntry("花海咲季", "花海咲季", "gakumas", ("Hanami Saki", "SAKI HANAMI", "咲季")),
    CharacterEntry("月村手毬", "月村手毬", "gakumas", ("Tsukimura Temari", "TEMARI TSUKIMURA", "手毬")),
    CharacterEntry("藤田ことね", "藤田琴音", "gakumas", ("Fujita Kotone", "KOTONE FUJITA", "ことね", "藤田言音")),
    CharacterEntry("有村麻央", "有村麻央", "gakumas", ("Arimura Mao", "MAO ARIMURA", "麻央")),
    CharacterEntry("葛城リーリヤ", "葛城莉莉娅", "gakumas", ("Katsuragi Lilja", "LILJA KATSURAGI", "リーリヤ")),
    CharacterEntry("倉本千奈", "仓本千奈", "gakumas", ("Kuramoto China", "CHINA KURAMOTO", "千奈")),
    CharacterEntry("紫雲清夏", "紫云清夏", "gakumas", ("Shiun Sumika", "SUMIKA SHIUN", "清夏")),
    CharacterEntry("篠澤広", "筱泽广", "gakumas", ("Shinosawa Hiro", "HIRO SHINOSAWA", "篠沢広")),
    CharacterEntry("十王星南", "十王星南", "gakumas", ("Juo Sena", "SENA JUO", "星南")),
    CharacterEntry("秦谷美鈴", "秦谷美铃", "gakumas", ("Hataya Misuzu", "MISUZU HATAYA", "美鈴")),
    CharacterEntry("花海佑芽", "花海佑芽", "gakumas", ("Hanami Ume", "UME HANAMI", "佑芽")),
    CharacterEntry("姫崎莉波", "姬崎莉波", "gakumas", ("Himesaki Rinami", "RINAMI HIMESAKI", "莉波")),
)

_SHINYCOLORS_CHARACTERS: tuple[CharacterEntry, ...] = (
    CharacterEntry("櫻木真乃", "樱木真乃", "shinycolors", ("Sakuragi Mano", "真乃"), "イルミネーションスターズ"),
    CharacterEntry("風野灯織", "风野灯织", "shinycolors", ("Kazano Hiori", "灯織"), "イルミネーションスターズ"),
    CharacterEntry("八宮めぐる", "八宫巡", "shinycolors", ("Hachimiya Meguru", "めぐる"), "イルミネーションスターズ"),
    CharacterEntry("月岡恋鐘", "月冈恋钟", "shinycolors", ("Tsukioka Kogane", "恋鐘"), "アンティーカ"),
    CharacterEntry("田中摩美々", "田中摩美美", "shinycolors", ("Tanaka Mamimi", "摩美々"), "アンティーカ"),
    CharacterEntry("白瀬咲耶", "白濑咲耶", "shinycolors", ("Shirase Sakuya", "咲耶"), "アンティーカ"),
    CharacterEntry("三峰結華", "三峰结华", "shinycolors", ("Mitsumine Yuika", "結華"), "アンティーカ"),
    CharacterEntry("幽谷霧子", "幽谷雾子", "shinycolors", ("Yukoku Kiriko", "霧子"), "アンティーカ"),
    CharacterEntry("小宮果穂", "小宫果穗", "shinycolors", ("Komiya Kaho", "果穂"), "放課後クライマックスガールズ"),
    CharacterEntry("園田智代子", "园田智代子", "shinycolors", ("Sonoda Chiyoko", "智代子"), "放課後クライマックスガールズ"),
    CharacterEntry("西城樹里", "西城树里", "shinycolors", ("Saijo Juri", "樹里"), "放課後クライマックスガールズ"),
    CharacterEntry("杜野凛世", "杜野凛世", "shinycolors", ("Morino Rinze", "凛世"), "放課後クライマックスガールズ"),
    CharacterEntry("有栖川夏葉", "有栖川夏叶", "shinycolors", ("Arisugawa Natsuha", "夏葉"), "放課後クライマックスガールズ"),
    CharacterEntry("大崎甘奈", "大崎甘奈", "shinycolors", ("Osaki Amana", "甘奈"), "アルストロメリア"),
    CharacterEntry("大崎甜花", "大崎甜花", "shinycolors", ("Osaki Tenka", "甜花"), "アルストロメリア"),
    CharacterEntry("桑山千雪", "桑山千雪", "shinycolors", ("Kuwayama Chiyuki", "千雪"), "アルストロメリア"),
    CharacterEntry("芹沢あさひ", "芹泽朝日", "shinycolors", ("Serizawa Asahi", "あさひ"), "ストレイライト"),
    CharacterEntry("黛冬優子", "黛冬优子", "shinycolors", ("Mayuzumi Fuyuko", "冬優子"), "ストレイライト"),
    CharacterEntry("和泉愛依", "和泉爱依", "shinycolors", ("Izumi Mei", "愛依"), "ストレイライト"),
    CharacterEntry("浅倉透", "浅仓透", "shinycolors", ("Asakura Toru", "透"), "ノクチル"),
    CharacterEntry("樋口円香", "樋口圆香", "shinycolors", ("Higuchi Madoka", "円香"), "ノクチル"),
    CharacterEntry("福丸小糸", "福丸小糸", "shinycolors", ("Fukumaru Koito", "小糸"), "ノクチル"),
    CharacterEntry("市川雛菜", "市川雏菜", "shinycolors", ("Ichikawa Hinana", "雛菜"), "ノクチル"),
    CharacterEntry("七草にちか", "七草日花", "shinycolors", ("Nanakusa Nichika", "にちか"), "シーズ"),
    CharacterEntry("緋田美琴", "绯田美琴", "shinycolors", ("Aketa Mikoto", "美琴"), "シーズ"),
    CharacterEntry("斑鳩ルカ", "斑鸠路加", "shinycolors", ("Ikaruga Luca", "ルカ"), "コメティック"),
    CharacterEntry("鈴木羽那", "铃木羽那", "shinycolors", ("Suzuki Hana", "羽那"), "コメティック"),
    CharacterEntry("郁田はるき", "郁田春希", "shinycolors", ("Ikuta Haruki", "はるき"), "コメティック"),
)

_ENSTARS_CHARACTERS: tuple[CharacterEntry, ...] = (
    CharacterEntry("朔間零", "朔间零", "enstars", ("Sakuma Rei", "零"), "UNDEAD"),
    CharacterEntry("羽風薫", "羽风薰", "enstars", ("Hakaze Kaoru", "薫"), "UNDEAD"),
    CharacterEntry("大神晃牙", "大神晃牙", "enstars", ("Ogami Koga", "晃牙"), "UNDEAD"),
    CharacterEntry("乙狩アドニス", "乙狩阿多尼斯", "enstars", ("Otogari Adonis", "アドニス"), "UNDEAD"),
    CharacterEntry("月永レオ", "月永雷欧", "enstars", ("Tsukinaga Leo", "レオ"), "Knights"),
    CharacterEntry("瀬名泉", "濑名泉", "enstars", ("Sena Izumi", "泉"), "Knights"),
    CharacterEntry("朔間凛月", "朔间凛月", "enstars", ("Sakuma Ritsu", "凛月"), "Knights"),
    CharacterEntry("鳴上嵐", "鸣上岚", "enstars", ("Narukami Arashi", "嵐"), "Knights"),
    CharacterEntry("朱桜司", "朱樱司", "enstars", ("Suou Tsukasa", "司"), "Knights"),
    CharacterEntry("天城燐音", "天城磷音", "enstars", ("Amagi Rinne", "燐音"), "Crazy:B"),
    CharacterEntry("HiMERU", "HiMERU", "enstars", ("ひめる",), "Crazy:B"),
    CharacterEntry("桜河こはく", "樱河琥珀", "enstars", ("Oukawa Kohaku", "こはく"), "Crazy:B"),
    CharacterEntry("椎名ニキ", "椎名丹希", "enstars", ("Shiina Niki", "ニキ"), "Crazy:B"),
    CharacterEntry("天城一彩", "天城一彩", "enstars", ("Amagi Hiiro", "一彩"), "ALKALOID"),
    CharacterEntry("白鳥藍良", "白鸟蓝良", "enstars", ("Shiratori Aira", "藍良"), "ALKALOID"),
    CharacterEntry("礼瀬マヨイ", "礼濑真宵", "enstars", ("Ayase Mayoi", "マヨイ"), "ALKALOID"),
    CharacterEntry("風早巽", "风早巽", "enstars", ("Kazehaya Tatsumi", "巽"), "ALKALOID"),
    CharacterEntry("乱凪砂", "乱凪砂", "enstars", ("Ran Nagisa", "凪砂"), "Eden"),
    CharacterEntry("巴日和", "巴日和", "enstars", ("Tomoe Hiyori", "日和"), "Eden"),
    CharacterEntry("七種茨", "七种茨", "enstars", ("Saegusa Ibara", "茨"), "Eden"),
    CharacterEntry("漣ジュン", "涟纯", "enstars", ("Sazanami Jun", "ジュン"), "Eden"),
    CharacterEntry("斎宮宗", "斋宫宗", "enstars", ("Itsuki Shu", "宗"), "Valkyrie"),
    CharacterEntry("影片みか", "影片美伽", "enstars", ("Kagehira Mika", "みか"), "Valkyrie"),
    CharacterEntry("守沢千秋", "守泽千秋", "enstars", ("Morisawa Chiaki", "千秋"), "流星隊"),
    CharacterEntry("深海奏汰", "深海奏汰", "enstars", ("Shinkai Kanata", "奏汰"), "流星隊"),
    CharacterEntry("逆先夏目", "逆先夏目", "enstars", ("Sakasaki Natsume", "夏目"), "Switch"),
    CharacterEntry("天祥院英智", "天祥院英智", "enstars", ("Tenshouin Eichi", "英智"), "fine"),
    CharacterEntry("日々樹渉", "日日树涉", "enstars", ("Hibiki Wataru", "渉"), "fine"),
    CharacterEntry("氷鷹北斗", "冰鹰北斗", "enstars", ("Hidaka Hokuto", "北斗"), "Trickstar"),
    CharacterEntry("明星スバル", "明星昴流", "enstars", ("Akehoshi Subaru", "スバル"), "Trickstar"),
    CharacterEntry("衣更真緒", "衣更真绪", "enstars", ("Isara Mao", "真緒"), "Trickstar"),
    CharacterEntry("遊木真", "游木真", "enstars", ("Yuuki Makoto",), "Trickstar"),
)

BUILTIN_PROFILES: dict[str, IPProfile] = {
    "nijisanji": IPProfile(
        key="nijisanji",
        canonical_jp="にじさんじ",
        canonical_cn="彩虹社",
        aliases=("にじさんじ", "彩虹社", "nijisanji", "2434", "彩虹", "にじさんじEN", "nijisanji en"),
        characters=_NIJISANJI_CHARACTERS,
    ),
    "gakumas": IPProfile(
        key="gakumas",
        canonical_jp="学園アイドルマスター",
        canonical_cn="学园偶像大师",
        aliases=("学園アイドルマスター", "学园偶像大师", "学マス", "学马仕", "gakumas", "初星学園"),
        characters=_GAKUMAS_CHARACTERS,
    ),
    "shinycolors": IPProfile(
        key="shinycolors",
        canonical_jp="アイドルマスター シャイニーカラーズ",
        canonical_cn="偶像大师 闪耀色彩",
        aliases=("アイドルマスター シャイニーカラーズ", "シャニマス", "闪耀色彩", "偶像大师SC", "shinycolors", "sc"),
        characters=_SHINYCOLORS_CHARACTERS,
    ),
    "enstars": IPProfile(
        key="enstars",
        canonical_jp="あんさんぶるスターズ!!",
        canonical_cn="偶像梦幻祭",
        aliases=("あんさんぶるスターズ", "あんスタ", "偶像梦幻祭", "合奏", "enstars", "ensemble stars"),
        characters=_ENSTARS_CHARACTERS,
    ),
}


def load_profiles(custom_path: str | Path | None = None) -> dict[str, IPProfile]:
    """加载内置 IP 词典，并可选合并用户自定义 JSON（data/ip_catalog.json）。"""
    profiles = dict(BUILTIN_PROFILES)
    overlay = Path(custom_path) if custom_path else Path("data") / "ip_catalog.json"
    if overlay.is_file():
        try:
            raw = json.loads(overlay.read_text(encoding="utf-8"))
            for key, item in (raw or {}).items():
                chars = tuple(
                    CharacterEntry(
                        canonical_jp=str(c.get("canonical_jp", "")),
                        canonical_cn=str(c.get("canonical_cn", "")),
                        ip_key=key,
                        aliases=tuple(c.get("aliases") or ()),
                        unit=str(c.get("unit", "")),
                    )
                    for c in (item.get("characters") or ())
                )
                profiles[key] = IPProfile(
                    key=key,
                    canonical_jp=str(item.get("canonical_jp") or key),
                    canonical_cn=str(item.get("canonical_cn") or key),
                    aliases=tuple(item.get("aliases") or (key,)),
                    characters=chars,
                )
        except Exception:
            pass
    return profiles


def resolve_ip_scope(ip_hint: str | None, custom_path: str | Path | None = None) -> IPProfile | None:
    """将用户输入的 --ip 或文本线索映射到标准 IPProfile。"""
    if not ip_hint or not ip_hint.strip():
        return None
    needle = ip_hint.strip().lower()
    profiles = load_profiles(custom_path)
    if needle in profiles:
        return profiles[needle]
    for prof in profiles.values():
        candidates = (prof.key, prof.canonical_jp, prof.canonical_cn, *prof.aliases)
        for alias in candidates:
            if alias and (alias.lower() == needle or alias.lower() in needle or needle in alias.lower()):
                return prof
    return None


def match_characters_in_text(
    text: str,
    *,
    ip_scope: str | None = None,
    custom_path: str | Path | None = None,
) -> list[CharacterEntry]:
    """在 OCR 文本或识图标题中匹配已知角色，按匹配长度降序去重返回。"""
    if not text or not text.strip():
        return []
    profiles = load_profiles(custom_path)
    scoped = resolve_ip_scope(ip_scope, custom_path) if ip_scope else None
    search_profiles = [scoped] if scoped else list(profiles.values())

    low_text = text.lower()
    hits: list[tuple[int, CharacterEntry]] = []
    seen: set[str] = set()
    for prof in search_profiles:
        for ch in prof.characters:
            terms = [t for t in (ch.canonical_jp, ch.canonical_cn, *ch.aliases) if t]
            best_len = 0
            for term in terms:
                # 防止单字短名（如 "叶" / "透"）在无上下文文本里误命中
                if len(term) == 1:
                    if not scoped and prof.canonical_jp not in text and prof.canonical_cn not in text:
                        continue
                    if re.search(rf"(?<![一-龥A-Za-z]){re.escape(term)}(?![一-龥A-Za-z])", text):
                        best_len = max(best_len, len(term))
                else:
                    if term.lower() in low_text:
                        best_len = max(best_len, len(term))
            if best_len > 0 and ch.canonical_jp not in seen:
                seen.add(ch.canonical_jp)
                hits.append((best_len, ch))

    hits.sort(key=lambda pair: pair[0], reverse=True)
    return [ch for _, ch in hits]


def normalize_category(text: str) -> str:
    """将日文/中文/英文谷子品类统一映射为闲鱼常用中文品类。"""
    if not text:
        return "周边"
    low = text.lower()
    for keywords, cn_cat, _ in CATEGORY_RULES:
        for kw in keywords:
            if kw.lower() in low:
                return cn_cat
    return "周边"


def category_to_jp(cn_category: str) -> str:
    """将中文品类转为煤炉/骏河屋检索常用的日文品类词。"""
    if not cn_category:
        return ""
    for _, cn_cat, jp_cat in CATEGORY_RULES:
        if cn_cat == cn_category:
            return jp_cat
    return ""


def extract_series_candidates(titles: list[str]) -> list[str]:
    """从多个识图/商品标题中提取高频出现的柄名/官方企划名。"""
    counts: dict[str, int] = {}
    for title in titles:
        if not title:
            continue
        for pat in SERIES_PATTERNS:
            for m in pat.finditer(title):
                token = m.group(1).strip()
                if len(token) >= 2:
                    counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (kv[1], len(kv[0])), reverse=True)
    return [k for k, _ in ranked[:5]]


def score_candidate_for_ip(title: str, ip_scope: str | None) -> int:
    """按 IP 范围给外部以图搜图候选打分，用于在无服务端过滤时排优。"""
    if not title:
        return 0
    score = 0
    prof = resolve_ip_scope(ip_scope) if ip_scope else None
    low = title.lower()
    if prof:
        if any(a.lower() in low for a in (prof.canonical_jp, prof.canonical_cn, *prof.aliases)):
            score += 5
        if match_characters_in_text(title, ip_scope=prof.key):
            score += 4
    if extract_series_candidates([title]):
        score += 2
    # 过滤掉纯「〇〇様専用」占位商品
    if "専用" in title and score == 0:
        score -= 5
    return score
