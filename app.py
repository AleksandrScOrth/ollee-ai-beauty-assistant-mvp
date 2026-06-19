import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
PRODUCTS_PATH = BASE_DIR / "products.json"
FAQS_PATH = BASE_DIR / "faqs.json"
LEADS_PATH = BASE_DIR / "leads.csv"

LEAD_COLUMNS = [
    "created_at", "name", "contact", "channel", "request_type",
    "product_interest", "skin_type", "concerns", "comment", "status",
]

st.set_page_config(
    page_title="Ollee AI Beauty Assistant MVP",
    page_icon="✨",
    layout="wide",
)


@st.cache_data
def load_products() -> List[Dict[str, Any]]:
    return json.loads(PRODUCTS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_faqs() -> List[Dict[str, str]]:
    return json.loads(FAQS_PATH.read_text(encoding="utf-8"))


PRODUCTS = load_products()
FAQS = load_faqs()
FAQ_BY_QUESTION = {item["question"]: item["answer"] for item in FAQS}
PRODUCT_BY_ID = {p["id"]: p for p in PRODUCTS}

BRAND_CONTEXT = {
    "name": "Ollee",
    "origin": "Южная Корея",
    "founded": "2020",
    "positioning": "корейская косметика для солнечного, жаркого и сухого климата Средней Азии",
    "markets": "Узбекистан, Казахстан, Киргизстан, Корея, Россия, Таджикистан",
    "stores": "более 2000 магазинов",
}

CATEGORY_ORDER = [
    "Очищение", "Тонер / Мист", "Тонер-пэды / Пилинг", "Сыворотка", "Сыворотка / Ампула",
    "Крем для лица", "Крем для глаз", "SPF", "Макияж + SPF", "Макияж", "Проблемная кожа",
    "Маски", "Уход за руками", "Уход за губами", "Уход за волосами", "Уход за волосами + SPF",
    "Уход за телом", "Внутренний уход / БАД", "Активный уход", "Универсальный уход",
]

FAQ_PATTERNS = [
    # Specific intents first. Order matters.
    (["микроиг", "бустер", "spicule", "спикул"], "Бустер с микроиглами подходит для чувствительной кожи?"),
    (["цена", "стоим", "сколько стоит", "налич", "купить", "заказ", "остат"], "Есть ли в наличии и какая цена?"),
    (["сотруднич", "блогер", "микроблог", "инфлю", "коллаб"], "Сотрудничество с микроблогерами"),

    # Product/skin specific FAQ before broad FAQ.
    (["какой spf для сух", "какой спф для сух", "spf для сух", "спф для сух", "сухая кожа spf", "сухой кожи spf"], "Какой SPF выбрать для сухой кожи?"),
    (["какой spf для жир", "какой спф для жир", "spf для жир", "спф для жир", "комбинированной кожи spf", "жирной кожи spf", "себум spf", "блеск spf"], "Какой SPF выбрать для жирной или комбинированной кожи?"),
    (["акне", "прыщ", "комед", "пост-акне"], "Что посоветовать при акне и прыщах?"),

    # Brand / general FAQ.
    (["где производ", "производ", "корея", "сделано"], "Где производится косметика Ollee?"),
    (["климат", "жар", "сухой климат", "средней азии"], "Для какого климата разработана косметика?"),
    (["гипоаллер", "аллерг"], "Косметика гипоаллергенная?"),
    (["результат", "когда поможет", "сколько ждать", "эффект"], "В течение какого времени будет заметен результат?"),
    (["spf", "спф", "солнц", "защита от солн"], "Действительно ли работают SPF продукты?"),
    (["чувств", "проблем"], "Подходит ли косметика для чувствительной или проблемной кожи?"),
    (["магазин", "физичес"], "Почему нет физического магазина?"),
    (["где прода", "странах", "страны"], "Где продаются продукты Ollee?"),
]

HANDOFF_KEYWORDS = [
    "цена", "стоимость", "стоит", "наличие", "налич", "остаток", "остатки", "купить", "заказать",
    "заказ", "доставка", "оплата", "адрес", "магазин", "сотрудничество", "сотруднич", "блогер",
    "микроблогер", "коллаб", "партнер", "опт", "дистрибьютор",
]

MEDICAL_RISK_KEYWORDS = [
    "лечит", "вылечит", "дерматит", "экзема", "розацеа", "ожог", "гной", "болезн", "беремен",
    "лактац", "аллергия сильная", "кров", "рана", "инфекц",
]

SENSITIVE_SAFE_HINTS = ["центел", "пантенол", "алоэ", "ромаш", "аллантоин", "барьер", "чувств", "увлаж"]
MICRONEEDLE_HINTS = ["микроиг", "hydrolyzed sponge", "spicule", "спикул"]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower().replace("ё", "е").replace("/", " ")).strip()


def money(value: Optional[float]) -> str:
    if value is None or pd.isna(value):
        return "уточнить у менеджера"
    return f"{int(value):,}".replace(",", " ") + " сум"


def product_text(product: Dict[str, Any]) -> str:
    parts = [
        product.get("id", ""), product.get("name", ""), product.get("category", ""), product.get("how_to_use", ""),
        " ".join(product.get("skin_types", [])), " ".join(product.get("concerns", [])),
        " ".join(product.get("benefits", [])), " ".join(product.get("active_ingredients", [])), product.get("cautions", ""),
    ]
    return normalize(" ".join(parts))


def contains_any(text: str, keywords: List[str]) -> bool:
    return any(k in text for k in keywords)


def detect_handoff_intent(user_text: str) -> bool:
    text = normalize(user_text)
    return contains_any(text, HANDOFF_KEYWORDS)


def detect_recommendation_intent(user_text: str) -> bool:
    """True when user is asking us to choose/recommend products, not just explain facts."""
    text = normalize(user_text)
    keywords = [
        "подбери", "подобрать", "подбор", "посоветуй", "посоветуйте", "совет",
        "рекомендуй", "рекоменд", "что взять", "что выбрать", "какой выбрать",
        "какой spf", "какой спф", "мне нужен", "мне нужна", "нужен", "нужна",
        "для моей кожи", "у меня", "хочу уход", "подойдет мне", "подойдут мне",
        "что лучше", "что можно", "помоги выбрать", "нужен уход", "собери уход",
    ]
    return contains_any(text, keywords)


def detect_info_question(user_text: str) -> bool:
    """True for explanation/FAQ questions where we should answer first, not dump product cards."""
    text = normalize(user_text)
    keywords = [
        "что такое", "как работает", "работает", "работают", "действительно",
        "правда", "почему", "зачем", "можно ли", "подходит ли", "безопасно ли",
        "где производится", "где производ", "из чего", "состав", "на основе",
        "как использовать", "как наносить", "как применять", "гипоаллер", "аллерг",
        "результат", "эффект", "для какого климата", "чем отличается",
        "сколько ждать", "когда поможет", "что делает", "для чего",
    ]
    return contains_any(text, keywords) or text.endswith("?")


def detect_specific_product_intent(user_text: str) -> bool:
    """True when user asks about a named product/action, so return one product explanation."""
    text = normalize(user_text)
    product_words = [
        "bb", "бб", "кушон", "консилер", "пудра", "тушь", "подводка",
        "пенка", "мицелляр", "гидрофильное", "тонер", "мист", "сыворотка",
        "ампула", "крем", "spf", "спф", "стик", "патчи", "патч", "пэды",
        "пэды", "пилинг", "бустер", "микроиг", "шампунь", "масло",
        "бальзам", "маска", "коллаген",
    ]
    action_words = [
        "как использовать", "как наносить", "как применять", "для чего",
        "что это", "подходит", "кому подходит", "состав", "компоненты",
        "эффект", "что делает", "описание",
    ]
    return contains_any(text, product_words) and contains_any(text, action_words)


def detect_medical_risk(user_text: str) -> bool:
    text = normalize(user_text)
    return contains_any(text, MEDICAL_RISK_KEYWORDS)


def find_faq(user_text: str) -> Optional[Tuple[str, str]]:
    text = normalize(user_text)
    for keywords, question in FAQ_PATTERNS:
        if any(k in text for k in keywords):
            answer = FAQ_BY_QUESTION.get(question)
            if answer:
                return question, answer
    return None


def find_products_in_text(user_text: str, limit: int = 3) -> List[Dict[str, Any]]:
    """Conservative search: fewer but more relevant cards for chat."""
    text = normalize(user_text)
    if not text:
        return []

    # Specific product shortcuts prevent irrelevant cards.
    specific_rules = [
        (["bb кушон", "бб кушон", "кушон"], ["bb_cushion_spf50_pa"]),
        (["bb крем", "бб крем", "matte skin"], ["bb_matte_skin_spf50"]),
        (["консилер"], ["concealer_hydrating"]),
        (["пудра", "матирующая пудра", "mineral powder"], ["mineral_powder_super_matte"]),
        (["микроиг", "бустер", "spicule", "спикул"], ["micro_needle_booster"]),
        (["патч", "патчи"], ["acne_patches_day_night"]),
    ]
    for triggers, ids in specific_rules:
        if any(t in text for t in triggers):
            found = [PRODUCT_BY_ID[i] for i in ids if i in PRODUCT_BY_ID]
            if found:
                return found[:limit]

    tokens = [t for t in re.findall(r"[a-zа-я0-9+]+", text) if len(t) > 3]
    matches = []
    for p in PRODUCTS:
        hay = product_text(p)
        score = 0
        for token in tokens:
            if token in hay:
                score += 1
        if "спф" in text and "spf" in hay:
            score += 4
        if "spf" in text and "spf" in hay:
            score += 4
        if ("акне" in text or "прыщ" in text) and any(w in hay for w in ["акне", "прыщ", "problem", "проблем"]):
            score += 4
        if ("жир" in text or "блеск" in text or "себум" in text) and any(w in hay for w in ["жир", "себум", "матир", "поры"]):
            score += 3
        if ("сух" in text or "чувств" in text) and any(w in hay for w in ["сух", "чувств", "увлаж", "барьер"]):
            score += 3
        if score >= 3:
            matches.append((score, p))
    matches.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in matches[:limit]]


def score_product(product: Dict[str, Any], skin_type: str, concerns: str, budget: Optional[int], sensitive: bool) -> int:
    score = 0
    hay = product_text(product)
    skin = normalize(skin_type)
    con = normalize(concerns)

    if skin and skin != "не знаю":
        for stype in product.get("skin_types", []):
            st = normalize(stype)
            if st in skin or skin in st:
                score += 6
    if "все типы" in product.get("skin_types", []):
        score += 1

    rules = [
        (["spf", "спф", "солн"], "spf солнцезащит uv uva uvb", 6),
        (["акне", "прыщ", "комед", "пост-акне"], "акне прыщ проблем aha bha pha пэды патчи", 6),
        (["жир", "себум", "блеск", "поры"], "жир себум матир поры гамамелис зеленый чай", 5),
        (["сух", "барьер", "чувств", "покрас"], "сух чувств барьер увлаж пантенол центел алоэ ромаш", 6),
        (["пигмент", "пост", "освет"], "пигмент пост освет витамин ниацинамид", 4),
        (["волос"], "волос шампунь масло spf арган", 5),
        (["макияж", "тон", "bb", "бб", "кушон"], "макияж тон bb кушон консилер пудра", 5),
        (["морщ", "лифт", "возраст"], "морщ лифт возраст коллаген пептид", 4),
        (["очищ"], "очищ пенка мицелляр гидрофильное", 4),
        (["губ"], "губ бальзам", 4),
        (["тело"], "тело крем", 4),
    ]
    for triggers, target, points in rules:
        if any(t in con for t in triggers) and any(t in hay for t in target.split()):
            score += points

    for token in con.split():
        if len(token) > 3 and token in hay:
            score += 1

    if sensitive:
        if any(x in hay for x in MICRONEEDLE_HINTS):
            score -= 20
        if any(x in hay for x in SENSITIVE_SAFE_HINTS):
            score += 5
        if any(x in hay for x in ["кислот", "aha", "bha", "pha", "пилинг"]):
            score -= 3

    if budget and product.get("price_sum"):
        score += 2 if product["price_sum"] <= budget else -3
    return score


def routine_priority(product: Dict[str, Any], skin_type: str, concerns: str, sensitive: bool) -> int:
    hay = product_text(product)
    category = product.get("category", "")
    con = normalize(concerns)

    # For dry/sensitive demo: intentionally show gentle routine first.
    if sensitive or "чувств" in con or "сух" in normalize(skin_type):
        priority_ids = [
            "cleansing_foam_blue",
            "toner_mist_hydration",
            "moisturizing_serum_dry_sensitive",
            "moisturizing_face_cream_dry",
            "spf_dry_normal_skin",
        ]
        if product.get("id") in priority_ids:
            return priority_ids.index(product["id"])

    # General skincare order.
    if "Очищение" in category:
        return 10
    if "Тонер" in category or "Мист" in category:
        return 20
    if "Сыворотка" in category or "Ампула" in category:
        return 30
    if "Крем" in category or "Универсальный" in category:
        return 40
    if "SPF" in category or "Макияж" in category:
        return 50
    if "Проблемная" in category or "Пилинг" in category:
        return 60
    if any(w in hay for w in ["волос", "тело", "губ"]):
        return 80
    return 99


def recommend_products(skin_type: str, concerns: str, budget: Optional[int], sensitive: bool, top_n: int = 5) -> List[Dict[str, Any]]:
    ranked = [(score_product(p, skin_type, concerns, budget, sensitive), p) for p in PRODUCTS]
    ranked.sort(key=lambda x: (x[0], -routine_priority(x[1], skin_type, concerns, sensitive)), reverse=True)
    selected = [p for score, p in ranked if score > 0]
    selected.sort(key=lambda p: routine_priority(p, skin_type, concerns, sensitive))

    # Ensure SPF appears when asked.
    con = normalize(concerns)
    if ("spf" in con or "спф" in con or "солн" in con) and not any("SPF" in p.get("category", "") for p in selected[:top_n]):
        spf_candidates = [p for p in PRODUCTS if "SPF" in p.get("category", "")]
        if "жир" in normalize(skin_type) or "жир" in con or "блеск" in con:
            spf_candidates.sort(key=lambda p: 0 if "жир" in product_text(p) or "комбинир" in product_text(p) else 1)
        elif "сух" in normalize(skin_type) or "сух" in con:
            spf_candidates.sort(key=lambda p: 0 if "сух" in product_text(p) else 1)
        if spf_candidates:
            selected.insert(min(len(selected), 4), spf_candidates[0])

    deduped = []
    seen = set()
    for p in selected:
        if p["id"] not in seen:
            deduped.append(p)
            seen.add(p["id"])
    if deduped:
        return deduped[:top_n]

    fallback_ids = ["cleansing_foam_blue", "toner_mist_hydration", "moisturizing_serum_dry_sensitive", "moisturizing_face_cream_dry", "spf_dry_normal_skin"]
    return [PRODUCT_BY_ID[i] for i in fallback_ids if i in PRODUCT_BY_ID][:top_n]


def format_product_short(p: Dict[str, Any]) -> str:
    benefits = ", ".join(p.get("benefits", [])[:3])
    return f"**{p['name']}** — {p['category']}. {benefits}. Цена: {money(p.get('price_sum'))}."


def format_product_card(p: Dict[str, Any]) -> str:
    benefits = ", ".join(p.get("benefits", [])[:5])
    actives = ", ".join(p.get("active_ingredients", [])[:6])
    return (
        f"**{p['name']}**\n"
        f"Категория: {p['category']} | Цена: {money(p.get('price_sum'))} | Источник: стр. {p.get('source_page', '-')}\n\n"
        f"Преимущества: {benefits}.\n"
        f"Активные компоненты: {actives}.\n"
        f"Как использовать: {p['how_to_use']}\n"
        f"Важно: {p['cautions']}"
    )


def get_gemini_api_key() -> Optional[str]:
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return str(key)
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY")


def build_grounded_context(user_text: str, faq: Optional[Tuple[str, str]], products: List[Dict[str, Any]]) -> str:
    product_lines = []
    for p in products[:3]:
        product_lines.append(
            f"- {p['name']} | category={p.get('category')} | skin_types={', '.join(p.get('skin_types', []))} | "
            f"concerns={', '.join(p.get('concerns', []))} | benefits={', '.join(p.get('benefits', [])[:5])} | "
            f"ingredients={', '.join(p.get('active_ingredients', [])[:8])} | usage={p.get('how_to_use')} | cautions={p.get('cautions')} | price={money(p.get('price_sum'))}"
        )
    faq_text = ""
    if faq:
        faq_text = f"FAQ question: {faq[0]}\nFAQ answer: {faq[1]}"
    return f"""
BRAND FACTS:
- Brand: Ollee
- Production/origin: {BRAND_CONTEXT['origin']}
- Founded: {BRAND_CONTEXT['founded']}
- Positioning: {BRAND_CONTEXT['positioning']}
- Markets: {BRAND_CONTEXT['markets']}
- Stores: {BRAND_CONTEXT['stores']}

MATCHED FAQ:
{faq_text if faq_text else 'No exact FAQ matched.'}

MATCHED PRODUCTS FROM CATALOG:
{chr(10).join(product_lines) if product_lines else 'No exact product matched.'}

USER QUESTION:
{user_text}
""".strip()


def gemini_grounded_answer(user_text: str, context: str, model_name: str) -> Optional[str]:
    api_key = get_gemini_api_key()
    if not api_key:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt = f"""
Ты AI beauty-assistant бренда Ollee.

ЖЕСТКИЕ ПРАВИЛА:
1. Отвечай только на русском языке.
2. Используй только факты из CONTEXT.
3. Не выдумывай цены, наличие, состав, свойства, сроки и медицинские обещания.
4. Если данных нет, скажи: "это нужно уточнить у менеджера".
5. Не ставь диагнозы и не обещай лечение акне/аллергии/болезней кожи.
6. Не навязывай товары, если пользователь задал общий вопрос.
7. Если пользователь просит подбор — предложи максимум 3 продукта из CONTEXT.
8. Ответ короткий: 1 абзац или максимум 5 пунктов.

CONTEXT:
{context}

ВОПРОС КЛИЕНТА:
{user_text}

Сформулируй короткий, нормальный, безопасный ответ клиенту.
""".strip()

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        text = (response.text or "").strip()
        return text or None
    except Exception as exc:
        st.session_state["gemini_error"] = str(exc)
        return None


def product_info_reply(product: Dict[str, Any]) -> str:
    benefits = ", ".join(product.get("benefits", [])[:4])
    skin_types = ", ".join(product.get("skin_types", [])[:5])
    concerns = ", ".join(product.get("concerns", [])[:5])
    return (
        f"**{product['name']}** — {product.get('category', 'продукт Ollee')}.\n\n"
        f"Подходит: {skin_types}.\n"
        f"Задачи: {concerns}.\n"
        f"Преимущества: {benefits}.\n"
        f"Как использовать: {product.get('how_to_use', 'уточнить у менеджера')}\n\n"
        f"Цена и наличие: {money(product.get('price_sum'))}."
    )


def rule_based_reply(user_text: str, faq: Optional[Tuple[str, str]], products: List[Dict[str, Any]]) -> str:
    text = normalize(user_text)
    wants_recommendation = detect_recommendation_intent(user_text)
    wants_info = detect_info_question(user_text)
    specific_product = detect_specific_product_intent(user_text)

    # 1) Medical/safety risk.
    if detect_medical_risk(user_text):
        return (
            "По таким симптомам лучше не подбирать косметику вслепую. Косметика может помочь с базовым уходом, "
            "увлажнением и SPF, но при сильном раздражении, боли, аллергической реакции или заболевании кожи "
            "лучше обратиться к дерматологу. Я могу передать заявку менеджеру Ollee для аккуратного уточнения деталей."
        )

    # 2) Price/availability/purchase/cooperation -> manager, no fake data.
    if detect_handoff_intent(user_text):
        base = faq[1] if faq else "Цена, наличие, доставка и условия сотрудничества должны быть актуальными, поэтому в демо они не выдумываются."
        matched = f"\n\nИнтересующий продукт: **{products[0]['name']}**." if products else ""
        return (
            f"{base}{matched}\n\n"
            "Оставьте имя, город и контакт во вкладке **Лиды** — менеджер сможет уточнить цену, наличие или условия сотрудничества. "
            "В боевой версии заявка будет уходить в Telegram, CRM или Google Sheets."
        )

    # 3) Micro-needles are always deterministic and cautious.
    if contains_any(text, ["микроиг", "бустер", "spicule", "спикул"]):
        micro_faq = FAQ_BY_QUESTION.get("Бустер с микроиглами подходит для чувствительной кожи?")
        if micro_faq:
            return micro_faq + "\n\nЕсли кожа чувствительная, лучше начать с мягкого ухода и только потом обсуждать активные средства с менеджером."
        return "Бустер с микроиглами не стоит предлагать как первый продукт для чувствительной или раздраженной кожи."

    # 4) FAQ/informational question -> answer FAQ first, no random product cards.
    if faq and (wants_info or not wants_recommendation):
        return (
            faq[1]
            + "\n\nЕсли хотите, я могу отдельно помочь выбрать продукт под ваш тип кожи: "
            "сухая, жирная, комбинированная или чувствительная."
        )

    # 5) Specific product question without recommendation -> give product info, not random catalog list.
    if specific_product and products and not wants_recommendation:
        return product_info_reply(products[0])

    # 6) Recommendation request -> show products.
    if wants_recommendation:
        if products:
            lines = ["По вашему запросу можно рассмотреть:"]
            for p in products[:3]:
                lines.append("\n" + format_product_short(p))
            if faq:
                lines.append("\nВажно: " + faq[1])
            lines.append("\nДля точного подбора лучше уточнить тип кожи, чувствительность и главную проблему.")
            return "\n".join(lines)

        return (
            "Могу подобрать уход Ollee, но нужно чуть больше данных. Напишите:\n"
            "1) тип кожи; 2) главную проблему; 3) нужна ли SPF-защита/макияж/базовый уход; 4) есть ли чувствительность.\n\n"
            "Пример: `жирная кожа, блеск, нужен SPF`."
        )

    # 7) Product matches but intent unclear -> ask clarification, not dump cards.
    if products:
        return (
            "Я нашел подходящие продукты Ollee по вашему запросу, но чтобы не советовать лишнее, уточните задачу:\n"
            "тип кожи, основная проблема и нужен ли SPF, макияж или базовый уход."
        )

    # 8) General fallback.
    return (
        "Я могу помочь по Ollee: ответить на FAQ, объяснить продукты, подобрать уход или передать заявку менеджеру.\n\n"
        "Напишите коротко запрос, например:\n"
        "— `у меня жирная кожа, нужен SPF`\n"
        "— `подходит ли для чувствительной кожи?`\n"
        "— `есть ли цена BB кушона?`"
    )


def assistant_reply(user_text: str, use_gemini: bool, model_name: str) -> str:
    faq = find_faq(user_text)

    # Do not search/show product cards for pure informational FAQ questions.
    info_question = detect_info_question(user_text)
    wants_recommendation = detect_recommendation_intent(user_text)
    handoff = detect_handoff_intent(user_text)
    specific_product = detect_specific_product_intent(user_text)

    should_search_products = wants_recommendation or handoff or specific_product
    products = find_products_in_text(user_text) if should_search_products else []

    # Deterministic safety routes.
    if handoff or detect_medical_risk(user_text) or contains_any(normalize(user_text), ["микроиг", "бустер", "spicule", "спикул"]):
        return rule_based_reply(user_text, faq, products)

    # If this is a FAQ/information question, rule-based is usually better and safer than LLM.
    if faq and info_question and not wants_recommendation:
        return rule_based_reply(user_text, faq, products)

    # Gemini only formulates answers based on already selected FAQ/products.
    if use_gemini and get_gemini_api_key():
        context = build_grounded_context(user_text, faq, products)
        answer = gemini_grounded_answer(user_text, context, model_name)
        if answer:
            return answer

    return rule_based_reply(user_text, faq, products)


def ensure_leads_file() -> None:
    if not LEADS_PATH.exists() or LEADS_PATH.stat().st_size == 0:
        pd.DataFrame(columns=LEAD_COLUMNS).to_csv(LEADS_PATH, index=False)


def save_lead(data: Dict[str, Any]) -> None:
    ensure_leads_file()
    old = pd.read_csv(LEADS_PATH)
    row = pd.DataFrame([data], columns=LEAD_COLUMNS)
    pd.concat([old, row], ignore_index=True).to_csv(LEADS_PATH, index=False)


def load_leads() -> pd.DataFrame:
    ensure_leads_file()
    try:
        return pd.read_csv(LEADS_PATH)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=LEAD_COLUMNS)


def build_routine(recs: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    buckets = {"1. Очищение": [], "2. Тонер/мист": [], "3. Активный уход": [], "4. Крем/барьер": [], "5. SPF/макияж": [], "Дополнительно": []}
    for p in recs:
        cat = p["category"]
        if "Очищение" in cat:
            buckets["1. Очищение"].append(p)
        elif "Тонер" in cat or "Мист" in cat:
            buckets["2. Тонер/мист"].append(p)
        elif any(x in cat for x in ["Сыворотка", "Ампула", "Активный", "Пилинг", "Проблемная"]):
            buckets["3. Активный уход"].append(p)
        elif any(x in cat for x in ["Крем", "Универсальный"]):
            buckets["4. Крем/барьер"].append(p)
        elif any(x in cat for x in ["SPF", "Макияж"]):
            buckets["5. SPF/макияж"].append(p)
        else:
            buckets["Дополнительно"].append(p)
    return buckets


ensure_leads_file()

with st.sidebar:
    st.header("Настройки MVP")
    gemini_available = bool(get_gemini_api_key())
    use_gemini = st.toggle("Использовать Gemini для формулировки", value=gemini_available, disabled=not gemini_available)
    model_name = st.text_input("Gemini model", value=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    st.caption("Gemini получает только найденный FAQ/каталог. Если API-ключа нет, работает безопасная rule-based версия.")
    if not gemini_available:
        st.info("Чтобы включить Gemini: добавьте GEMINI_API_KEY в .streamlit/secrets.toml или переменные окружения.")
    if st.session_state.get("gemini_error"):
        with st.expander("Gemini error"):
            st.code(st.session_state["gemini_error"])

st.markdown("# ✨ Ollee AI Beauty Assistant — Safe Catalog MVP")
st.caption("MVP на базе каталога Ollee: FAQ, подбор ухода, каталог, лиды и безопасный Gemini-режим без выдумывания фактов.")

with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Производство", BRAND_CONTEXT["origin"])
    c2.metric("Бренд", f"since {BRAND_CONTEXT['founded']}")
    c3.metric("Рынки", "6 стран")
    c4.metric("Точки продаж", "2000+")
    st.write("**Позиционирование:** " + BRAND_CONTEXT["positioning"])

st.warning(
    "Демо не дает медицинских обещаний и не заменяет консультацию специалиста. "
    "Цены и наличие не выдумываются: такие вопросы передаются менеджеру."
)

tab_demo, tab_chat, tab_reco, tab_catalog, tab_faq, tab_leads, tab_admin = st.tabs([
    "🎬 Демо-сценарий", "💬 Чат", "🧴 Подбор ухода", "🛍 Каталог", "❓ FAQ", "📩 Лиды", "⚙️ Админ"
])

with tab_demo:

    st.subheader("Что умеет MVP")

    st.markdown("""
Этот MVP показывает логику AI beauty-assistant для Ollee.  
Это не финальный сайт и не дизайн-проект, а рабочий прототип инструмента, который можно дальше превратить в Telegram-бота, веб-ассистента или модуль для сайта.

### 💬 Чат
Ассистент отвечает на частые вопросы клиентов по бренду и продуктам Ollee:
- где производится косметика;
- подходит ли для чувствительной кожи;
- как работает SPF;
- что делать при акне, сухости, жирности, пигментации;
- как использовать отдельные продукты.

Ответы ограничены базой FAQ и каталогом, чтобы ассистент не придумывал лишнюю информацию.

### 🧴 Подбор ухода
Клиент указывает:
- тип кожи;
- проблему;
- чувствительность;
- бюджет.

После этого ассистент предлагает подходящие продукты из каталога Ollee и объясняет, зачем нужен каждый продукт.

### 🛍 Каталог
В каталоге можно искать продукты по категориям и проблемам:
- SPF;
- акне;
- сухость;
- жирная кожа;
- чувствительная кожа;
- макияж;
- волосы;
- тело.

Это показывает, что у ассистента есть структурированная база продуктов, а не просто свободный чат.

### ❓ FAQ
Раздел с готовыми ответами на частые вопросы клиентов.  
Его можно редактировать и расширять без изменения всей логики приложения.

### 📩 Лиды
Если клиент спрашивает про цену, наличие, покупку, сотрудничество или индивидуальную консультацию, ассистент не выдумывает ответ, а переводит его в заявку для менеджера.

Заявка сохраняется в таблицу:
- имя;
- контакт;
- канал связи;
- тип заявки;
- интересующий продукт;
- комментарий;
- статус.

### ⚙️ Админ
Админ-раздел показывает, как менеджер или владелец может смотреть заявки, каталог и базу вопросов.  
В реальной версии сюда можно добавить редактирование цен, остатков, фото продуктов и статусов заявок.
""")

    st.markdown("### Готовые тестовые запросы")
    examples = [
        "Где производится косметика Ollee?",
        "Подходит ли косметика для чувствительной кожи?",
        "Действительно ли работают SPF?",
        "Бустер с микроиглами подходит чувствительной коже?",
        "У меня жирная кожа и блеск, нужен SPF",
        "У меня сухая чувствительная кожа, нужен мягкий уход и SPF",
        "Есть ли в наличии BB кушон и какая цена?",
        "Хочу сотрудничество как микроблогер",
    ]
    for ex in examples:
        st.code(ex)

with tab_chat:
    st.subheader("Чат с AI beauty-assistant")
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Здравствуйте! Я AI beauty-assistant Ollee. Помогу подобрать уход, SPF, макияж или передам вопрос менеджеру, если нужна цена/наличие/сотрудничество."}
        ]
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    prompt = st.chat_input("Напишите вопрос клиента...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        reply = assistant_reply(prompt, use_gemini=use_gemini, model_name=model_name)
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()

with tab_reco:
    st.subheader("Подбор продукта по анкете клиента")
    col1, col2 = st.columns(2)
    with col1:
        skin_type = st.selectbox("Тип кожи", ["жирная", "сухая", "комбинированная", "нормальная", "чувствительная", "проблемная", "возрастная", "не знаю"])
        concern = st.multiselect(
            "Что беспокоит?",
            ["SPF / защита от солнца", "жирный блеск", "сухость", "чувствительность", "покраснения", "акне / прыщи", "пост-акне", "пигментация", "поры", "морщины / лифтинг", "макияж / тон", "очищение", "волосы", "тело", "губы"],
        )
    with col2:
        budget = st.number_input("Бюджет, сум (0 если неизвестно)", min_value=0, max_value=3000000, value=0, step=10000)
        sensitive = st.checkbox("Кожа чувствительная / бывают реакции", value=(skin_type == "чувствительная"))
        contact_pref = st.selectbox("Куда передать заявку менеджеру?", ["Telegram", "Instagram", "WhatsApp"])
        top_n = st.slider("Сколько рекомендаций показать", 3, 8, 5)

    if st.button("Подобрать продукты", type="primary"):
        recs = recommend_products(skin_type, ", ".join(concern), budget if budget else None, sensitive, top_n=top_n)
        st.success("Рекомендация готова")
        routine = build_routine(recs)
        st.markdown("### Логика ухода")
        for bucket, items in routine.items():
            if items:
                st.markdown(f"**{bucket}**")
                for p in items:
                    st.markdown(f"- {p['name']} — стр. {p.get('source_page', '-')}")

        st.markdown("### Карточки рекомендаций")
        for p in recs:
            with st.container(border=True):
                st.markdown(f"### {p['name']}")
                st.write(f"**Категория:** {p['category']} · **Цена:** {money(p.get('price_sum'))} · **Источник:** стр. {p.get('source_page', '-')}")
                st.write("**Почему подходит:**", ", ".join(p.get("benefits", [])[:5]))
                st.write("**Активные компоненты:**", ", ".join(p.get("active_ingredients", [])[:8]))
                st.write("**Как использовать:**", p["how_to_use"])
                st.warning("Важно: " + p["cautions"])
        st.caption(f"Следующий шаг: передать клиента менеджеру в {contact_pref}, если он хочет наличие, заказ, цену или индивидуальную консультацию.")

with tab_catalog:
    st.subheader("Каталог продуктов из презентации")
    df = pd.DataFrame(PRODUCTS)
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        categories = sorted(df["category"].unique().tolist(), key=lambda c: CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else 99)
        filters = st.multiselect("Категории", categories)
    with col2:
        query = st.text_input("Поиск по продукту / проблеме / ингредиенту")
    with col3:
        show_table = st.checkbox("Таблица", value=False)

    view = df.copy()
    if filters:
        view = view[view["category"].isin(filters)]
    if query:
        q = normalize(query)
        mask = view.apply(lambda row: q in normalize(" ".join([str(row.get(c, "")) for c in view.columns])), axis=1)
        view = view[mask]

    st.caption(f"Найдено продуктов: {len(view)}")
    if show_table:
        st.dataframe(view[["name", "category", "skin_types", "concerns", "source_page"]], use_container_width=True)
    else:
        for _, row in view.iterrows():
            p = row.to_dict()
            with st.container(border=True):
                st.markdown(f"### {p['name']}")
                st.write(f"**Категория:** {p['category']} · **Цена:** {money(p.get('price_sum'))} · **Источник:** стр. {p.get('source_page', '-')}")
                st.write("**Кому подходит:**", ", ".join(p["skin_types"]))
                st.write("**Проблемы:**", ", ".join(p["concerns"]))
                st.write("**Преимущества:**", ", ".join(p["benefits"]))
                st.write("**Активные компоненты:**", ", ".join(p["active_ingredients"]))
                st.write("**Применение:**", p["how_to_use"])
                st.warning("Важно: " + p["cautions"])

with tab_faq:
    st.subheader("Ответы на частые вопросы Ollee")
    for item in FAQS:
        with st.expander(item["question"]):
            st.write(item["answer"])

with tab_leads:
    st.subheader("Сбор заявки для менеджера")
    with st.form("lead_form"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Имя клиента")
            phone = st.text_input("Телефон / Telegram / Instagram")
            channel = st.selectbox("Канал связи", ["Telegram", "Instagram", "WhatsApp", "Phone"])
            skin_type_lead = st.text_input("Тип кожи / если известно")
        with col2:
            request_type = st.selectbox("Тип заявки", ["Подбор ухода", "Покупка", "Наличие", "Цена", "Сотрудничество / микроблогер", "Индивидуальная консультация"])
            product_interest = st.text_input("Интересующий продукт")
            concerns_lead = st.text_input("Проблема / запрос")
            status = st.selectbox("Статус", ["new", "in_progress", "done"])
        comment = st.text_area("Комментарий клиента")
        submitted = st.form_submit_button("Сохранить заявку")
    if submitted:
        save_lead({
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "name": name,
            "contact": phone,
            "channel": channel,
            "request_type": request_type,
            "product_interest": product_interest,
            "skin_type": skin_type_lead,
            "concerns": concerns_lead,
            "comment": comment,
            "status": status,
        })
        st.success("Заявка сохранена. В реальной версии она будет уходить менеджеру в Telegram/CRM/Google Sheets.")

    st.markdown("### Последние заявки")
    leads_df = load_leads()
    st.dataframe(leads_df, use_container_width=True)
    st.download_button("Скачать leads.csv", leads_df.to_csv(index=False).encode("utf-8"), "ollee_leads.csv", "text/csv")

with tab_admin:
    st.subheader("Админ-панель MVP")
    st.write("Каталог и FAQ лежат в JSON. В боевой версии это лучше заменить на Google Sheets/CRM: цена, наличие, описание, фото, статус продукта.")
    products_json = json.dumps(PRODUCTS, ensure_ascii=False, indent=2)
    faqs_json = json.dumps(FAQS, ensure_ascii=False, indent=2)
    st.download_button("Скачать products.json", products_json, "ollee_products_from_presentation.json", "application/json")
    st.download_button("Скачать FAQ", faqs_json, "ollee_faq_from_presentation.json", "application/json")
    st.markdown("### Что добавить в платной версии")
    st.markdown(
        """
        - Telegram-бот или виджет на сайт;
        - Google Sheets/CRM с актуальными ценами и остатками;
        - отправка заявок менеджеру;
        - фото продуктов;
        - админка для редактирования каталога;
        - аналитика частых вопросов и популярных проблем кожи;
        - RU/UZ версии.
        """
    )
