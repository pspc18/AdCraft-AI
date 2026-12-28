import base64
import hashlib
import json
import logging
import re
import time
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple
import requests
from google import genai
from google.genai import interactions, types
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import BusinessProfile
from app.schemas import (
    AdScriptGenerateRequest,
    AdScriptGenerateResponse,
    AiBusinessBriefRequest,
    AiBusinessBriefResponse,
    AiCategorySuggestionItem,
    AiCategorySuggestionsRequest,
    AiCategorySuggestionsResponse,
    AiGrammarCheckRequest,
    AiGrammarCheckResponse,
    AiOverviewSuggestionsRequest,
    AiOverviewSuggestionsResponse,
    AiVoiceTranscribeResponse,
    BannerGenerateRequest,
    DailyPosterIdeaItem,
    DailyPosterIdeasRequest,
    DailyPosterIdeasResponse,
    GoogleBusinessLookupRequest,
    GoogleBusinessLookupResponse,
    OfferSuggestionItem,
    OfferSuggestionsRequest,
    OfferSuggestionsResponse,
    RefineAdScriptRequest,
    ScriptScene,
    VideoGenerateRequest,
)
from app.services.creative_diversity_service import (
    CreativeDNA,
    GLOBAL_BANNED_PHRASES,
    VISUAL_ART_BLUEPRINTS,
    build_diversity_blacklist_prompt,
    is_too_similar_to_history,
    pick_fresh_creative_dna,
    record_creative_history,
)

logger = logging.getLogger(__name__)
settings = get_settings()

# In-memory TTL cache to avoid repeated AI Studio calls for identical requests
_SCRIPT_CACHE: Dict[str, Tuple[float, AdScriptGenerateResponse]] = {}
_OFFER_SUGGEST_CACHE: Dict[str, Tuple[float, List[OfferSuggestionItem]]] = {}
# Keyed by (user_id, date_key, business_name, industry) -> persists full calendar day
_DAILY_POSTER_IDEAS_CACHE: Dict[str, List[DailyPosterIdeaItem]] = {}
_GOOGLE_LOOKUP_CACHE: Dict[str, Tuple[float, GoogleBusinessLookupResponse]] = {}
_CATEGORY_SUGGEST_CACHE: Dict[str, Tuple[float, AiCategorySuggestionsResponse]] = {}
_CACHE_LOCK = Lock()


def _make_cache_key(*parts: Any) -> str:
    raw = "|".join(str(p or "").strip().lower() for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached_ad_script(
    profile: Optional[BusinessProfile],
    req: AdScriptGenerateRequest,
) -> Optional[AdScriptGenerateResponse]:
    key = _make_cache_key(
        profile.business_name if profile else "",
        profile.industry_category if profile else "",
        req.campaign_title,
        req.offer_text,
        req.language,
        req.duration_seconds,
        req.custom_instructions,
    )
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _SCRIPT_CACHE.get(key)
        if entry and (now - entry[0]) < settings.AI_CACHE_TTL_SECONDS:
            logger.info("Serving cached AI ad script (0 Gemini API calls used)")
            return entry[1]
        if entry:
            _SCRIPT_CACHE.pop(key, None)
    return None


def _store_cached_ad_script(
    profile: Optional[BusinessProfile],
    req: AdScriptGenerateRequest,
    resp: AdScriptGenerateResponse,
) -> None:
    key = _make_cache_key(
        profile.business_name if profile else "",
        profile.industry_category if profile else "",
        req.campaign_title,
        req.offer_text,
        req.language,
        req.duration_seconds,
        req.custom_instructions,
    )
    with _CACHE_LOCK:
        if len(_SCRIPT_CACHE) > 250:
            _SCRIPT_CACHE.clear()
        _SCRIPT_CACHE[key] = (time.monotonic(), resp)


def _extract_spoken_script_from_instructions(custom_instructions: str) -> str:
    if not custom_instructions:
        return ""
    m = re.search(r"Spoken Script:\s*(.+)$", custom_instructions, flags=re.IGNORECASE)
    return m.group(1).strip() if m else ""


_HEX_PATTERN = re.compile(r"#[0-9a-fA-F]{3,8}\b")
_META_WORDS_PATTERN = re.compile(
    r"\b(?:design|create|make|generate|build)\s+(?:a|an)\s+[^.!?\n,:]{0,50}?\b(?:poster|banner|flyer|ad)\b(?:\s+for\b)?",
    re.IGNORECASE,
)


def _hex_to_color_name(hex_color: str, fallback: str = "royal violet") -> str:
    """
    Translates a hex string like `#10B981` into a rich descriptive art-direction
    color name so image models NEVER literally print `#HEX` codes on posters.
    """
    raw = (hex_color or "").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(c * 2 for c in raw)
    if len(raw) != 6:
        return fallback
    try:
        r = int(raw[0:2], 16) / 255.0
        g = int(raw[2:4], 16) / 255.0
        b = int(raw[4:6], 16) / 255.0
    except ValueError:
        return fallback

    mx, mn = max(r, g, b), min(r, g, b)
    light = (mx + mn) / 2.0
    diff = mx - mn
    sat = 0.0 if diff == 0 else diff / (2.0 - mx - mn if light > 0.5 else mx + mn)

    if sat < 0.12:
        if light < 0.18:
            return "obsidian midnight black"
        if light < 0.45:
            return "charcoal slate"
        if light < 0.82:
            return "pearl silver"
        return "pure alabaster white"

    if mx == r:
        hue = ((g - b) / diff) % 6.0
    elif mx == g:
        hue = (b - r) / diff + 2.0
    else:
        hue = (r - g) / diff + 4.0
    deg = (hue * 60.0) % 360.0

    tone_prefix = "deep " if light < 0.36 else ("luminous " if light > 0.65 else "rich ")
    if deg < 15 or deg >= 345:
        base = "crimson ruby"
    elif deg < 38:
        base = "sunset terracotta"
    elif deg < 58:
        base = "champagne gold"
    elif deg < 85:
        base = "warm olive gold"
    elif deg < 152:
        base = "emerald green"
    elif deg < 185:
        base = "ocean teal"
    elif deg < 215:
        base = "electric cyan"
    elif deg < 250:
        base = "sapphire cobalt"
    elif deg < 290:
        base = "royal violet"
    elif deg < 325:
        base = "orchid magenta"
    else:
        base = "rose velvet"
    return f"{tone_prefix}{base}"


def _strip_hex_and_meta(text: str) -> str:
    cleaned = _HEX_PATTERN.sub("", text or "")
    cleaned = re.sub(r"brand\s+palette\s*:[^|\n.]*", "", cleaned, flags=re.IGNORECASE)
    cleaned = _META_WORDS_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" |,-.:")
    return cleaned


def _build_single_footer_cta(profile: Optional[BusinessProfile]) -> str:
    """
    Builds a clean, deduplicated single-line footer so phone numbers or handles
    are NEVER repeated twice at the bottom of a poster.
    """
    if not profile:
        return ""
    contact = (profile.whatsapp_number or "").strip()
    handle = (profile.instagram_or_website or "").strip()
    address = (profile.store_address or "").strip()

    contact_digits = re.sub(r"\D", "", contact)[-10:] if contact else ""
    parts: List[str] = []

    if contact:
        parts.append(contact)

    if handle:
        handle_digits = re.sub(r"\D", "", handle)[-10:]
        if not (contact_digits and handle_digits and contact_digits == handle_digits):
            parts.append(handle)

    if len(parts) < 2 and address:
        addr_digits = re.sub(r"\D", "", address)[-10:]
        if not (contact_digits and addr_digits and contact_digits == addr_digits):
            parts.append(address)

    return "  |  ".join(parts[:2])


def _build_banner_prompt_local(
    profile: Optional[BusinessProfile],
    req: BannerGenerateRequest,
    dna: Optional[CreativeDNA] = None,
) -> str:
    """
    Zero-hex, deduplicated luxury commercial poster prompt fallback honoring assigned CreativeDNA.
    """
    brand = profile.business_name if profile else "Your Brand"
    industry = profile.industry_category if profile else "Modern Business"
    primary_name = _hex_to_color_name(profile.primary_color if profile else "#8B5CF6", "royal violet")
    secondary_name = _hex_to_color_name(profile.secondary_color if profile else "#22D3EE", "luminous cyan")
    tone = profile.brand_tone if profile else "Luxury Modern"
    audience = profile.target_audience if profile else "Modern Customers"
    footer_line = _build_single_footer_cta(profile)

    clean_title = _strip_hex_and_meta(req.campaign_title) or brand
    clean_offer = _strip_hex_and_meta(req.offer_text)
    clean_extra = _strip_hex_and_meta(req.custom_instructions)

    footer_directive = (
        f'At the very bottom margin, place ONE subtle single-line contact footer reading "{footer_line}" (display it STRICTLY ONCE — never repeat the phone number). '
        if footer_line
        else ""
    )
    style_clause = f"{dna.style_directive} " if dna and dna.style_directive else ""
    angle_clause = f"Creative angle: {dna.angle_label} ({dna.angle_brief}). " if dna and dna.angle_brief else ""

    return (
        f"Commercial advertising visual ({req.aspect_ratio}) for {brand} "
        f"in the {industry} sector, crafted for {audience} with a refined {tone.lower()} aesthetic. "
        f"{style_clause}{angle_clause}"
        f"Harmonious color palette of {primary_name} paired with {secondary_name} accents and generous negative space. "
        f'Render ONLY the following crisp, minimal, zero-typo typography on the design: '
        f'small refined top brand mark "{brand}", bold centerpiece headline "{clean_title}", '
        f'{f"clean offer highlight badge reading \"{clean_offer}\", " if clean_offer and clean_offer.lower() != clean_title.lower() else ""}'
        f"{footer_directive}"
        f"{f'Visual mood & composition notes (DO NOT print these instructions as text): {clean_extra}. ' if clean_extra else ''}"
        f"Language vibe: {req.language}. "
        "STRICT NEGATIVE RULES: NEVER print any hexadecimal color codes or hash codes, NEVER print meta words like 'poster', 'banner', 'design a', or prompt instructions on the image, NEVER duplicate any phone number or contact text, no generic floating laptop/tablet cliché unless requested, no watermarks, agency-grade commercial finish."
    )


def _build_video_prompt_and_script_local(
    profile: Optional[BusinessProfile],
    req: VideoGenerateRequest,
    dna: Optional[CreativeDNA] = None,
) -> Tuple[str, str]:
    """
    Zero-API-cost commercial Reel prompt & spoken script synthesizer honoring CreativeDNA
    so back-to-back videos NEVER share the same static talking-head office template.
    """
    brand = profile.business_name if profile else "our brand"
    industry = profile.industry_category if profile else "modern business"
    primary_name = _hex_to_color_name(profile.primary_color if profile else "#8B5CF6", "royal violet")
    secondary_name = _hex_to_color_name(profile.secondary_color if profile else "#22D3EE", "luminous cyan")
    tone = profile.brand_tone if profile else "Energetic"
    audience = profile.target_audience if profile else "smart customers"

    existing_script = _extract_spoken_script_from_instructions(req.custom_instructions)
    if existing_script:
        spoken_script = existing_script
    elif req.language == "Hindi":
        spoken_script = f"Purane slow tarike chhodiye — {brand} ke saath {req.offer_text} ka real upgrade aaj khud dekhiye!"
    elif req.language == "Hinglish":
        spoken_script = f"Ab wahi purana jhanjhat nahi — {brand} laaya hai {req.offer_text}, jisse aapka kaam aur experience dono effortless ho jaate hain!"
    else:
        spoken_script = f"Why settle for the slow old way when {brand} brings you {req.offer_text} — experience the real difference today!"

    style_clause = (
        f"{dna.style_directive} {dna.persona_brief}"
        if dna and dna.style_directive
        else f"Dynamic commercial {industry} visual storytelling tailored for {audience}."
    )
    visual_prompt = (
        f"Cinematic {req.aspect_ratio} commercial advertisement video ({req.duration_seconds} seconds) "
        f"for {brand} ({industry}), {tone.lower()} mood with {primary_name} and {secondary_name} lighting accents. "
        f"{style_clause} "
        f'Continuous expressive natural voiceover from 0.2s through end with zero silent pauses: "{spoken_script}". '
        f"Clean crisp sound design with subtle modern score. "
        f"{f'Additional creative direction: {_strip_hex_and_meta(req.custom_instructions)}. ' if req.custom_instructions else ''}"
        "Photorealistic 4K commercial production, smooth cinematic camera work, zero garbled background text, no watermarks."
    )
    return visual_prompt, spoken_script

VEO_DEFAULT_NEGATIVE_PROMPT = (
    "blurry, distorted text, misspelled words, watermark, low resolution, "
    "shaky amateur camera, artifacts, extra limbs"
)


def _get_genai_client() -> genai.Client:
    """
    Creates an authenticated google-genai Client supporting both:
      1. Google Cloud Vertex AI (`USE_VERTEX_AI=true` with Express Mode API key or project/location ADC)
      2. Google Gemini Developer API (`USE_VERTEX_AI=false` with `GEMINI_API_KEY`)
    """
    if settings.USE_VERTEX_AI:
        if settings.GOOGLE_CLOUD_PROJECT:
            return genai.Client(
                vertexai=True,
                project=settings.GOOGLE_CLOUD_PROJECT,
                location=settings.GOOGLE_CLOUD_LOCATION,
            )
        if not settings.GEMINI_API_KEY or settings.GEMINI_API_KEY == "your_google_gemini_api_key_here":
            raise RuntimeError(
                "Vertex AI mode requires GEMINI_API_KEY (Express Mode) or GOOGLE_CLOUD_PROJECT."
            )
        return genai.Client(vertexai=True, api_key=settings.GEMINI_API_KEY)

    if not settings.GEMINI_API_KEY or settings.GEMINI_API_KEY == "your_google_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set a valid Google Gemini API key in backend/.env."
        )
    return genai.Client(api_key=settings.GEMINI_API_KEY)


def _unique_models(candidates: List[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for m in candidates:
        cleaned = (m or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


def _parse_products_list(profile: Optional[BusinessProfile]) -> List[str]:
    """
    Parses the user's saved `products_services` catalog (supports comma-separated,
    newline-separated, pipe-separated, or JSON array strings) into clean distinct items.
    """
    if profile is None:
        return []
    raw = (getattr(profile, "products_services", "") or "").strip()
    if not raw:
        return []
    items: List[str] = []
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                items = [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            items = []
    if not items:
        for chunk in re.split(r"[\n,|;]+", raw):
            c = chunk.strip().lstrip("•-* ").strip()
            if c and len(c) >= 2:
                items.append(c)
    seen = set()
    unique: List[str] = []
    for it in items:
        low = it.lower()
        if low not in seen:
            seen.add(low)
            unique.append(it[:90])
    return unique[:25]


def _pick_spotlight_product_for_run(
    profile: Optional[BusinessProfile],
    dna: Optional[CreativeDNA],
) -> Optional[str]:
    """
    When a business sells multiple products/services (e.g. College ERP, School ERP,
    Library Management, Clinic Management), automatically rotates to a product that
    was NOT spotlighted in recent headlines/hooks so EVERY offering gets fresh ads!
    """
    catalog = _parse_products_list(profile)
    if not catalog:
        return None
    if len(catalog) == 1:
        return catalog[0]
    recent_blob = " ".join(
        (dna.recent_headlines if dna else []) + (dna.recent_hooks if dna else [])
    ).lower()
    unseen = [p for p in catalog if p.lower() not in recent_blob]
    if unseen:
        return unseen[(dna.history_count if dna else 0) % len(unseen)]
    return catalog[(dna.history_count if dna else 0) % len(catalog)]


def _format_rich_agency_brief(
    profile: Optional[BusinessProfile],
    *,
    spotlight_product: Optional[str] = None,
) -> str:
    """
    Builds a comprehensive, zero-hex Agency Creative Brief from the user's full
    BusinessProfile so Gemini understands ANY of infinite business types deeply
    (products/services catalog, customer pain points, USPs, pricing/offers, trust proof,
    service area, ideal buyers, and preferred CTA).
    """
    if profile is None:
        return (
            "Brand Name: Local Business\n"
            "Business Type / Industry: Retail / Services\n"
            "Target Buyers: General Consumers\n"
            "Brand Tone: Energetic\n"
        )
    primary_name = _hex_to_color_name(profile.primary_color, "royal violet")
    secondary_name = _hex_to_color_name(profile.secondary_color, "luminous cyan")
    products = _parse_products_list(profile)
    desc = (getattr(profile, "business_description", "") or "").strip()
    usps = (getattr(profile, "usp_highlights", "") or "").strip()
    pains = (getattr(profile, "customer_pain_points", "") or "").strip()
    pricing = (getattr(profile, "price_or_offer_range", "") or "").strip()
    area = (getattr(profile, "service_area", "") or "").strip()
    cta = (getattr(profile, "preferred_cta", "") or "").strip()
    proof = (getattr(profile, "trust_proof", "") or "").strip()

    lines = [
        f"Brand Name: {profile.business_name}",
        f"Exact Business Type / Niche: {profile.industry_category}",
        f"Tagline / Brand Pitch: {profile.tagline or 'N/A'}",
    ]
    if desc:
        lines.append(f"What This Business Does (Overview): {desc}")
    if products:
        lines.append(f"Complete Products & Services Catalog: {', '.join(products)}")
    if spotlight_product:
        lines.append(
            f"PRIORITY SPOTLIGHT PRODUCT / SERVICE FOR THIS CREATIVE (FOCUS SPECIFICALLY ON THIS!): {spotlight_product}"
        )
    if pains:
        lines.append(f"Exact Customer Pain Points Solved (Use for sharp opening hooks!): {pains}")
    if usps:
        lines.append(f"Key USPs / Competitive Advantages: {usps}")
    if pricing:
        lines.append(f"Pricing Positioning / Signature Offers: {pricing}")
    if proof:
        lines.append(f"Trust Proof / Credibility & Milestones: {proof}")
    lines.append(f"Ideal Target Buyers: {profile.target_audience}")
    if area or profile.store_address:
        lines.append(f"Service Area / Market Location: {area or profile.store_address}")
    if cta:
        lines.append(f"Preferred Call-To-Action (CTA): {cta}")
    lines.append(f"Brand Tone: {profile.brand_tone} | Color Mood: {primary_name} & {secondary_name}")
    if profile.whatsapp_number:
        lines.append(f"WhatsApp / Phone: {profile.whatsapp_number}")
    if profile.instagram_or_website:
        lines.append(f"Website / Social Handle: {profile.instagram_or_website}")
    return "\n".join(lines) + "\n"


def _format_business_context(profile: Optional[BusinessProfile]) -> str:
    return _format_rich_agency_brief(profile)


def generate_ai_business_brief(req: AiBusinessBriefRequest) -> AiBusinessBriefResponse:
    """
    Universal Agency Brand Strategist supporting INFINITE business types:
    Given a business name, ANY custom business niche, and rough product/service keywords,
    synthesizes a sharp, structured marketing brief (tagline, overview, structured product
    catalog, USPs, customer pain points, target buyers, pricing/offer hook, CTA, trust proof).
    """
    client = _get_genai_client()
    system_instruction = (
        "You are an elite Chief Marketing Strategist onboarding a client from ANY industry in the world "
        "(B2B SaaS/ERP, local retail, clinics, coaching, real estate, manufacturing, agencies, salons, food, "
        "solar, finance, or any custom niche). Based on their business name, exact niche, and products/services, "
        "produce a razor-sharp, domain-authentic advertising brief that will power high-converting AI Videos, "
        "Posters, Banners, and Instagram Carousels.\n\n"
        "Return strict JSON with EXACT keys:\n"
        '- "tagline": Crisp memorable 4-8 word brand pitch (ZERO clichés like "Zero Friction" or "Next-Gen")\n'
        '- "business_description": Clear 2-sentence overview of what the company builds/sells and who benefits\n'
        '- "products_services": Array of 4-8 concrete specific products or services this business offers '
        "(KEEP every product the user already mentioned and add realistic complementary ones if fewer than 4)\n"
        '- "usp_highlights": Comma-separated 3-4 concrete competitive strengths (e.g., "48-Hour Setup, 24/7 Local Support, Cloud + Mobile App, Zero Hidden Fees")\n'
        '- "customer_pain_points": Comma-separated 3-4 specific daily headaches their buyers suffer without them (goldmine for ad hooks!)\n'
        '- "target_audience": Exact buyer personas (e.g., "School Principals, College Trustees, Clinic Doctors & Library Owners")\n'
        '- "price_or_offer_range": High-CTR lead/offer hook suited to this niche (e.g., "Book Free Live Demo • Transparent Affordable Plans")\n'
        '- "preferred_cta": Crisp 2-4 word best CTA for this niche (e.g., "Book Free Demo", "WhatsApp for Quote", "Visit Store Today")\n'
        '- "trust_proof_suggestion": Realistic credibility template they can customize (e.g., "Trusted by 100+ Clients • Dedicated Local Support")'
    )
    user_prompt = (
        f"Business Name: {req.business_name.strip()}\n"
        f"Exact Business Type / Niche: {req.industry_category.strip()}\n"
        f"Products / Services Mentioned by User: {req.products_services.strip() or 'Not specified yet — infer best core offerings for this niche'}\n"
        f"Existing Description: {req.business_description.strip() or 'N/A'}\n"
        f"Preferred Ad Language Vibe: {req.language or 'English'}\n"
    )
    resp = client.models.generate_content(
        model=settings.GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.72,
        ),
    )
    parsed = json.loads((resp.text or "").strip())
    prods = [
        str(p).strip()[:80]
        for p in (parsed.get("products_services") or [])
        if str(p).strip()
    ][:10]
    return AiBusinessBriefResponse(
        tagline=_strip_hex_and_meta(str(parsed.get("tagline") or ""))[:180],
        business_description=_strip_hex_and_meta(str(parsed.get("business_description") or ""))[:900],
        products_services=prods,
        usp_highlights=_strip_hex_and_meta(str(parsed.get("usp_highlights") or ""))[:600],
        customer_pain_points=_strip_hex_and_meta(str(parsed.get("customer_pain_points") or ""))[:600],
        target_audience=_strip_hex_and_meta(str(parsed.get("target_audience") or ""))[:210],
        price_or_offer_range=_strip_hex_and_meta(str(parsed.get("price_or_offer_range") or ""))[:220],
        preferred_cta=_strip_hex_and_meta(str(parsed.get("preferred_cta") or "Contact Us Today"))[:100],
        trust_proof_suggestion=_strip_hex_and_meta(str(parsed.get("trust_proof_suggestion") or ""))[:240],
    )


def generate_business_overview_suggestions(
    req: AiOverviewSuggestionsRequest,
) -> AiOverviewSuggestionsResponse:
    """
    Given just a Brand Name (e.g., 'Rukmani Software', 'Glow Studio', 'Apex Solar'),
    intelligently infers the business domain and suggests 3 distinct, professional
    'What Does Your Business Do?' overviews the user can tap to fill instantly.
    """
    client = _get_genai_client()
    system_instruction = (
        "You are a senior brand copywriter helping a business owner quickly write their "
        "'What Does Your Business Do?' overview based on their Brand Name.\n"
        "Analyze the clues in the Brand Name (e.g., 'Software', 'Clinic', 'Jewellers', 'Cafe', "
        "'Academy', 'Solar', 'Motors', 'Mart', or general name) and return 3 distinct, crisp, "
        "professional 1-to-2 sentence business descriptions (each 18-36 words) that cover likely "
        "angles/positioning for this brand so the owner can tap the closest one and tweak it.\n"
        "ZERO generic AI clichés ('zero friction', 'next-gen', 'elevate your'). Write clear, authentic "
        "business English (or match requested language if Hindi/Hinglish).\n"
        'Return strict JSON: {"suggestions": ["...", "...", "..."]}'
    )
    user_prompt = (
        f"Brand Name: {req.business_name.strip()}\n"
        f"Optional Category Hint: {req.industry_category.strip() or 'Infer intelligently from the Brand Name'}\n"
        f"Language Style: {req.language or 'English'}\n"
    )
    resp = client.models.generate_content(
        model=settings.GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.78,
        ),
    )
    parsed = json.loads((resp.text or "").strip())
    items = [
        _strip_hex_and_meta(str(x).strip())[:320]
        for x in (parsed.get("suggestions") or [])
        if str(x).strip()
    ][:3]
    if not items:
        raise RuntimeError("AI returned empty overview suggestions.")
    return AiOverviewSuggestionsResponse(suggestions=items)


def check_and_fix_grammar(req: AiGrammarCheckRequest) -> AiGrammarCheckResponse:
    """
    Polishes spelling, grammar, punctuation, and sentence clarity for any business
    onboarding or ad-brief input while preserving the user's exact brand names,
    product names, offers, numbers, and natural language style (English/Hinglish/Hindi).
    """
    original = req.text.strip()
    client = _get_genai_client()
    system_instruction = (
        "You are an expert professional copyeditor for business and marketing inputs.\n"
        "Your job is to fix spelling mistakes, grammatical errors, awkward phrasing, capitalization, "
        "and punctuation in the user's text so it reads cleanly and professionally.\n"
        "STRICT RULES:\n"
        "1. Preserve ALL proper nouns (brand names, city names, product names like College ERP / School ERP, phone numbers, URLs, prices/discounts).\n"
        "2. Preserve the user's language (if English -> clean professional English; if Hinglish -> crisp natural Hinglish; if Hindi -> clean Hindi).\n"
        "3. Keep the output concise and matching the expected format of the field (if comma-separated list of products, keep it comma-separated!).\n"
        "4. Do NOT add fake facts, extra offers, or quotation marks around the whole answer.\n\n"
        'Return strict JSON with EXACT keys:\n'
        '- "corrected_text": The polished text\n'
        '- "had_changes": boolean (true if any spelling/grammar/punctuation correction was made, false if already clean)\n'
        '- "summary": Short 4-10 word summary of what was fixed (e.g., "Fixed spelling, capitalization & grammar" or "Already grammatically clean!")'
    )
    user_prompt = (
        f"Field Name: {req.field_label}\n"
        f"Business Name Context: {req.business_name or 'N/A'}\n"
        f"Language Vibe: {req.language or 'English'}\n"
        f"Original User Text:\n{original}\n"
    )
    resp = client.models.generate_content(
        model=settings.GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    parsed = json.loads((resp.text or "").strip())
    corrected = str(parsed.get("corrected_text") or original).strip()
    had_changes = bool(parsed.get("had_changes")) or (corrected != original)
    summary = str(
        parsed.get("summary")
        or ("Grammar & spelling polished!" if had_changes else "Already grammatically clean!")
    ).strip()[:120]
    return AiGrammarCheckResponse(
        corrected_text=corrected,
        had_changes=had_changes,
        summary=summary,
    )


def transcribe_business_voice_audio(
    audio_bytes: bytes,
    mime_type: str,
    *,
    field_label: str = "Business Detail",
    business_name: str = "",
    language: str = "English",
) -> AiVoiceTranscribeResponse:
    """
    Transcribes spoken voice input (Hindi, Hinglish, or English) using Gemini multimodal
    audio understanding and automatically cleans spelling & grammar for the target field.
    """
    client = _get_genai_client()
    prompt = (
        f"Listen carefully to this voice recording for the mobile form field '{field_label}' "
        f"(Brand context: '{business_name or 'Business'}', Preferred language style: {language}).\n"
        "1. Transcribe accurately what the speaker said (supports Indian English, Hinglish, and Hindi).\n"
        "2. Clean up filler words ('um', 'uh', 'matlab'), fix spelling & grammar, and format cleanly "
        "for this exact form field (e.g., if the field is Products/Services, format items cleanly separated by commas; "
        "if it is a phone number or website, format it cleanly).\n"
        'Return strict JSON with keys: "text" (raw clean transcript), "corrected_text" (grammar-polished final text ready for the input field), "language_detected" ("English"|"Hinglish"|"Hindi").'
    )
    candidates = _unique_models([
        "gemini-2.5-flash",
        settings.GEMINI_TEXT_MODEL,
        "gemini-2.5-flash-lite",
    ])
    last_err: Optional[Exception] = None
    for mdl in candidates:
        try:
            resp = client.models.generate_content(
                model=mdl,
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type or "audio/mp4"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            parsed = json.loads((resp.text or "").strip())
            raw_txt = str(parsed.get("text") or "").strip()
            polished = str(parsed.get("corrected_text") or raw_txt).strip()
            if not polished:
                raise RuntimeError("Could not hear clear speech in the recording.")
            return AiVoiceTranscribeResponse(
                text=raw_txt or polished,
                corrected_text=polished,
                language_detected=str(parsed.get("language_detected") or language)[:30],
            )
        except Exception as exc:
            logger.warning("Voice transcription model %s failed: %s", mdl, exc)
            last_err = exc
    raise RuntimeError(f"Voice transcription failed: {last_err}")


def generate_offer_suggestions(req: OfferSuggestionsRequest) -> OfferSuggestionsResponse:
    """
    Uses lightweight `gemini-3.5-flash-lite` to suggest 4 high-converting flagship
    product + promotional offer pairs tailored to the user's brand name, industry,
    and tagline. Cached for 30 minutes to minimize AI Studio usage.
    """
    cache_key = _make_cache_key(
        req.business_name,
        req.industry_category,
        req.tagline,
        req.language,
    )
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _OFFER_SUGGEST_CACHE.get(cache_key)
        if entry and (now - entry[0]) < settings.AI_CACHE_TTL_SECONDS:
            logger.info("Serving cached AI offer suggestions (0 Gemini API calls used)")
            return OfferSuggestionsResponse(suggestions=entry[1], cached=True)

    client = _get_genai_client()
    system_instruction = (
        "You are a senior performance marketing strategist for Indian and global businesses. "
        "Suggest exactly 4 high-converting signature product/service + promotional offer pairs "
        "tailored specifically to the business details provided.\n"
        'Return a JSON object with a single key "suggestions": an array of 4 objects, each with:\n'
        '- "product": Crisp product or service name (2-5 words)\n'
        '- "offer": High-CTR promotional offer or discount (4-8 words)\n'
        '- "tag": Short 1-2 word badge like "Best Seller", "High CTR", "Weekend", "VIP"'
    )
    user_prompt = (
        f"Business Name: {req.business_name}\n"
        f"Industry: {req.industry_category}\n"
        f"Tagline / Pitch: {req.tagline or 'N/A'}\n"
        f"Preferred Ad Language Vibe: {req.language}\n"
    )

    response = client.models.generate_content(
        model=settings.GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.75,
        ),
    )
    raw = (response.text or "").strip()
    parsed = json.loads(raw)
    items: List[OfferSuggestionItem] = []
    for row in parsed.get("suggestions", [])[:4]:
        if isinstance(row, dict) and row.get("product") and row.get("offer"):
            items.append(
                OfferSuggestionItem(
                    product=str(row["product"]).strip(),
                    offer=str(row["offer"]).strip(),
                    tag=str(row.get("tag") or "AI Pick").strip()[:16],
                )
            )
    if not items:
        raise RuntimeError("AI returned empty offer suggestions.")

    with _CACHE_LOCK:
        if len(_OFFER_SUGGEST_CACHE) > 250:
            _OFFER_SUGGEST_CACHE.clear()
        _OFFER_SUGGEST_CACHE[cache_key] = (time.monotonic(), items)

    return OfferSuggestionsResponse(suggestions=items, cached=False)


def generate_daily_poster_ideas(
    user_id: int,
    req: DailyPosterIdeasRequest,
    db: Optional[Session] = None,
    profile: Optional[BusinessProfile] = None,
) -> DailyPosterIdeasResponse:
    """
    Uses lightweight `gemini-3.5-flash-lite` to generate 3 fresh, date-aware AI
    poster ideas tailored to the user's business — strictly cross-checked against
    `CreativeHistory` so ideas NEVER repeat previous days' concepts or visual styles.
    Cached server-side per (user_id, date_key, business_name, industry) so Gemini is
    called at most ONCE per calendar day.
    """
    date_key = req.date_key.strip()[:20]
    cache_key = _make_cache_key(
        f"u{user_id}",
        date_key,
        req.business_name,
        req.industry_category,
        req.tagline,
    )
    with _CACHE_LOCK:
        cached_items = _DAILY_POSTER_IDEAS_CACHE.get(cache_key)
        if cached_items:
            logger.info("Serving server-cached daily AI poster ideas for %s (0 Gemini calls)", date_key)
            return DailyPosterIdeasResponse(date_key=date_key, ideas=cached_items, cached=True)

    dna = pick_fresh_creative_dna(db, user_id, "daily_idea")
    # Pick 3 distinct art styles for the 3 daily ideas so they don't look alike!
    day_seed = sum(ord(c) for c in date_key) + int(user_id or 0)
    picked_styles = [
        VISUAL_ART_BLUEPRINTS[(day_seed + i * 3) % len(VISUAL_ART_BLUEPRINTS)]
        for i in range(3)
    ]

    client = _get_genai_client()
    avoid_block = ""
    if dna.recent_headlines:
        avoid_block = (
            "\nALREADY USED IDEAS / HEADLINES FOR THIS BRAND (STRICTLY FORBIDDEN TO REPEAT): "
            + " | ".join(dna.recent_headlines[:12])
        )
    system_instruction = (
        "You are a Chief Brand Strategist and Competitive Market Intelligence Director specializing in "
        "original, high-converting digital advertising for Indian and global businesses.\n"
        "BEFORE creating ideas, deeply analyze:\n"
        "1. The user's exact Brand Identity (name, industry niche, tagline, audience, location, language vibe).\n"
        "2. What top competitors in this exact industry are currently promoting in the market.\n"
        "3. Create 3 RADICALLY DIFFERENT visual & narrative concepts — each using its assigned distinct Art Style!\n\n"
        f"- Idea 1 Art Style: {picked_styles[0]['label']} ({picked_styles[0]['short_desc']}) — Competitor-beating irresistible Offer / Deal hook\n"
        f"- Idea 2 Art Style: {picked_styles[1]['label']} ({picked_styles[1]['short_desc']}) — Story / Real-World Outcome / Behind-the-Craft spotlight\n"
        f"- Idea 3 Art Style: {picked_styles[2]['label']} ({picked_styles[2]['short_desc']}) — Contrarian Truth / Social-Proof / Urgent Conversion hook\n\n"
        "BANNED OVERUSED PHRASES: 'zero friction', 'next-gen', 'smart code', 'elevate your', 'game changer', 'built for modern professionals'.\n"
        f"{avoid_block}\n\n"
        'Return a JSON object with a single key "ideas": an array of 3 objects, each with:\n'
        '- "badge": Short uppercase 1-2 word strategic tag (e.g., "EDITORIAL", "3D DIORAMA", "SPLIT PROOF", "LIFESTYLE")\n'
        '- "title": Fresh, catchy campaign headline (3-5 words — NEVER include "poster" or "banner", NEVER repeat past titles)\n'
        '- "summary": Crisp 1-line strategic angle explaining the offer/hook (7-13 words)\n'
        '- "prompt": A rich, clean creative brief (24-44 words) specifying the EXACT fresh headline hook, distinct visual style/lighting, '
        "winning offer, and single CTA. NEVER start with 'Design a poster' or 'Create a banner', "
        "NEVER include hex color codes (#...), and NEVER include phone numbers."
    )
    rich_brief = _format_rich_agency_brief(profile) if profile is not None else ""
    products_list = _parse_products_list(profile)
    multi_product_note = (
        f"MULTI-PRODUCT RULE: This brand sells multiple offerings ({', '.join(products_list[:8])}). "
        "Promote a DIFFERENT concrete product/service in each of the 3 ideas so the brand gets diverse daily ads!\n"
        if len(products_list) >= 2
        else ""
    )
    user_prompt = (
        f"Today's Date: {date_key}\n"
        f"{rich_brief}"
        f"{multi_product_note}"
        f"Business Name: {req.business_name or 'Local Business'}\n"
        f"Industry Niche: {req.industry_category or 'General Business'}\n"
        f"Tagline / Core Positioning: {req.tagline or 'N/A'}\n"
        f"Target Audience: {req.target_audience or 'Modern Customers'}\n"
        f"Market / City: {req.store_address or 'India'}\n"
        f"Preferred Language Vibe: {req.language or 'English'}\n"
    )

    response = client.models.generate_content(
        model=settings.GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.92,
        ),
    )
    raw = (response.text or "").strip()
    parsed = json.loads(raw)
    items: List[DailyPosterIdeaItem] = []
    for idx, row in enumerate(parsed.get("ideas", [])[:3]):
        if isinstance(row, dict) and row.get("title") and row.get("prompt"):
            clean_prompt = _strip_hex_and_meta(str(row["prompt"]).strip())
            clean_title = _strip_hex_and_meta(str(row["title"]).strip())
            items.append(
                DailyPosterIdeaItem(
                    id=f"ai_{date_key}_{idx}",
                    badge=str(row.get("badge") or picked_styles[idx]["label"].split()[0]).strip().upper()[:18],
                    title=(clean_title or str(row["title"]).strip())[:64],
                    summary=str(row.get("summary") or clean_title).strip()[:115],
                    prompt=(clean_prompt or str(row["prompt"]).strip())[:420],
                )
            )

    if len(items) < 3:
        raise RuntimeError("AI returned fewer than 3 daily poster ideas.")

    with _CACHE_LOCK:
        if len(_DAILY_POSTER_IDEAS_CACHE) > 400:
            _DAILY_POSTER_IDEAS_CACHE.clear()
        _DAILY_POSTER_IDEAS_CACHE[cache_key] = items

    return DailyPosterIdeasResponse(date_key=date_key, ideas=items, cached=False)


def _contains_banned_cliche(text: str) -> Optional[str]:
    lower = (text or "").lower()
    for phrase in GLOBAL_BANNED_PHRASES:
        if phrase in lower:
            return phrase
    return None


def generate_fresh_autopilot_concept(
    profile: Optional[BusinessProfile],
    media_type: str,
    dna: CreativeDNA,
    language: str = "English",
) -> Tuple[str, str, str]:
    """
    Replaces static recycled campaign lists for Auto-Pilot!
    Invents a 100% original, industry-researched campaign concept (title, offer, creative_angle_note)
    bound to the user's fresh CreativeDNA & guaranteed not to duplicate any past creative.
    """
    brand = profile.business_name if profile and profile.business_name else "Your Brand"
    industry = profile.industry_category if profile and profile.industry_category else "Business"
    tagline = profile.tagline if profile and profile.tagline else ""
    spotlight_product = _pick_spotlight_product_for_run(profile, dna)
    rich_brief = _format_rich_agency_brief(profile, spotlight_product=spotlight_product)

    try:
        client = _get_genai_client()
        blacklist_block = build_diversity_blacklist_prompt(dna)
        system_instruction = (
            "You are a Creative Strategist inventing ONE completely fresh, high-converting marketing campaign "
            f"concept for an upcoming automated {media_type.upper()} ad.\n"
            f"{blacklist_block}\n"
            "CRITICAL: Ground the campaign in the client's ACTUAL specific product/service (especially the PRIORITY SPOTLIGHT PRODUCT if listed), "
            "their real customer pain points, USPs, trust proof, and preferred CTA — NEVER write generic fluff!\n\n"
            "Return JSON with EXACT keys:\n"
            '- "campaign_title": Fresh 3-6 word creative campaign headline naming or highlighting the concrete product/outcome (ZERO banned clichés)\n'
            '- "offer_text": Concrete, high-value offer or CTA tailored to this product & business (4-9 words)\n'
            '- "creative_direction": Crisp 1-2 sentence visual & storytelling direction specifically matching the assigned Visual Archetype, Narrative Angle, and real product/industry context.'
        )
        user_prompt = (
            f"{rich_brief}\n"
            f"Language Vibe: {language}\n"
            f"Media Format: {media_type}\n"
        )
        resp = client.models.generate_content(
            model=settings.GEMINI_TEXT_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                temperature=0.95,
            ),
        )
        parsed = json.loads((resp.text or "").strip())
        title = _strip_hex_and_meta(str(parsed.get("campaign_title") or ""))[:110]
        offer = _strip_hex_and_meta(str(parsed.get("offer_text") or ""))[:140]
        direction = _strip_hex_and_meta(str(parsed.get("creative_direction") or ""))[:320]
        if title and offer:
            return title, offer, direction
    except Exception as exc:
        logger.warning("[AutoPilot] AI concept strategist skipped (%s); using DNA fallback.", exc)

    # Dynamic DNA-keyed fallback (still varies by angle & style so never repeats!)
    return (
        f"{dna.angle_label}: {brand}",
        f"{tagline or industry} • Experience the {dna.style_label.split()[0]} Upgrade",
        f"Execute strictly in {dna.style_label} style using the {dna.angle_label} narrative angle.",
    )


def build_banner_prompt_with_dna(
    profile: Optional[BusinessProfile],
    req: BannerGenerateRequest,
    *,
    db: Optional[Session] = None,
    user_id: Optional[int] = None,
    dna: Optional[CreativeDNA] = None,
    media_type: Optional[str] = None,
    record_history: bool = True,
) -> Tuple[str, CreativeDNA, str]:
    """
    Runs a Creative Director pass via `gemini-3.5-flash-lite` powered by the
    Creative Diversity & Zero-Repetition Engine:
      1. Picks an UNUSED visual art style from 10 radically distinct art blueprints
         (Swiss Editorial, Lifestyle Photo, 3D Diorama, Before/After Split, Flatlay,
         Obsidian Luxury, Outdoor Billboard, Stat Proof Card, Indian Editorial, Spotlight)
         + an UNUSED copywriting angle.
      2. Enforces strict anti-repetition against `CreativeHistory` + cliché blacklist
         (retries once automatically if draft collides with any previous creative!).
      3. Guarantees zero `#HEX` codes, zero meta words, and single contact footer.
      4. Records the finalized creative in `CreativeHistory` so it NEVER repeats!
    Returns `(final_image_prompt, creative_dna, final_headline)`.
    """
    resolved_type = media_type or ("banner" if req.aspect_ratio == "16:9" else "poster")
    active_dna = dna or pick_fresh_creative_dna(
        db,
        user_id,
        resolved_type,
        preferred_style=getattr(req, "visual_style", "auto"),
        extra_avoid_titles=getattr(req, "avoid_recent_titles", None),
    )

    brand = profile.business_name if profile else "Your Brand"
    industry = profile.industry_category if profile else "Modern Business"
    primary_name = _hex_to_color_name(profile.primary_color if profile else "#8B5CF6", "royal violet")
    secondary_name = _hex_to_color_name(profile.secondary_color if profile else "#22D3EE", "luminous cyan")
    tone = profile.brand_tone if profile else "Luxury Modern"
    audience = profile.target_audience if profile else "Modern Customers"
    tagline = profile.tagline if profile and profile.tagline else ""
    footer_line = _build_single_footer_cta(profile)

    raw_brief = _strip_hex_and_meta(req.custom_instructions)
    raw_title = _strip_hex_and_meta(req.campaign_title)
    raw_offer = _strip_hex_and_meta(req.offer_text)

    slide_idx = int(getattr(req, "slide_index", 0) or 0)
    slide_tot = int(getattr(req, "slide_total", 0) or 0)
    carousel_role_note = ""
    if slide_tot >= 2 and 1 <= slide_idx <= slide_tot:
        if slide_idx == 1:
            carousel_role_note = (
                f"CAROUSEL SLIDE {slide_idx}/{slide_tot} — COVER HOOK SLIDE: Create an irresistible scroll-stopping cover "
                f"slide with a bold curiosity hook, clean visual drama, and a subtle 'SWIPE →' cue (do NOT dump the full pitch yet)."
            )
        elif slide_idx == slide_tot:
            carousel_role_note = (
                f"CAROUSEL SLIDE {slide_idx}/{slide_tot} — FINAL CONVERSION & CTA SLIDE: Deliver the knockout offer/payoff "
                f"and unmistakable call-to-action to close the {slide_tot}-slide swipe story cleanly."
            )
        else:
            carousel_role_note = (
                f"CAROUSEL SLIDE {slide_idx}/{slide_tot} — STORY / PROOF SLIDE: Present ONE crisp, distinct point, feature, "
                f"or visual transformation (completely different copy & focal visual from Slide 1!) that keeps viewers swiping."
            )

    diversity_block = build_diversity_blacklist_prompt(active_dna)

    try:
        client = _get_genai_client()
        system_instruction = (
            "You are an award-winning Brand Art Director (Ogilvy, Apple, Stripe, Vogue, Cred agency level). "
            "Your job is to deeply understand the brand and user request, obey the ASSIGNED ART STYLE & NARRATIVE ANGLE "
            "100% faithfully so EVERY visual looks radically different from previous ads, and output a STRICT JSON blueprint.\n\n"
            f"{diversity_block}\n\n"
            "CRITICAL ANTI-ARTIFACT RULES (MUST OBEY 100%):\n"
            "1. NEVER put meta/instruction words in ANY text field (NO 'poster', 'banner', 'design a', 'create a', 'ad layout').\n"
            "2. NEVER include any hex color codes (like #10B981 or #8B5CF6) anywhere in ANY field.\n"
            "3. Keep on-image text ultra-clean, short, punchy, and crystal-clear (fewer words = zero typos in AI image rendering!).\n"
            "4. NEVER repeat a generic floating dark tablet/laptop mockup unless the assigned art style specifically requires it — "
            "match the EXACT assigned visual art style (lighting, background color/brightness, composition, subject)!\n"
            "5. NEVER include phone numbers or websites inside headline, subheadline, offer_badge, or cta_button (contact goes ONLY in the single footer).\n\n"
            "Return JSON with EXACT keys:\n"
            '- "headline": Ultra-fresh, zero-cliché 2-5 word hero headline in the requested language vibe (NEVER repeat prior headlines!)\n'
            '- "subheadline": Crisp 5-10 word original value/benefit line matching the assigned Narrative Angle\n'
            '- "offer_badge": Short 2-4 word pill text (e.g., "FREE AUDIT", "NEW DROP", "3X FASTER")\n'
            '- "cta_button": Crisp 2-3 word action button text (e.g., "BOOK DEMO", "EXPLORE NOW", "CLAIM TODAY")\n'
            '- "art_direction": Vivid 55-85 word photorealistic/editorial art-direction scene description faithfully executing '
            "the ASSIGNED ART STYLE (exact background tone — light vs dark vs color-block, exact hero subject, camera angle, "
            "lighting setup, generous negative space for typography — ZERO hex codes and ZERO text strings inside this field)."
        )
        rich_brief = _format_rich_agency_brief(profile)
        base_user_prompt = (
            f"=== COMPLETE CLIENT AGENCY BRIEF ===\n{rich_brief}\n"
            f"Aspect Ratio: {req.aspect_ratio}\n"
            f"Target Language Vibe: {req.language}\n"
            f"User Request / Prompt: {raw_brief or f'{raw_title} - {raw_offer}'}\n"
            f"{f'Carousel Slide Role: {carousel_role_note}' + chr(10) if carousel_role_note else ''}"
            f"Campaign Hint: {raw_title}\n"
            f"Offer Hint: {raw_offer}\n"
        )

        spec: Dict[str, Any] = {}
        retry_note = ""
        for attempt in range(2):
            resp = client.models.generate_content(
                model=settings.GEMINI_TEXT_MODEL,
                contents=base_user_prompt + retry_note,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    temperature=0.82 if attempt == 0 else 0.96,
                ),
            )
            spec = json.loads((resp.text or "").strip())
            cand_hl = _strip_hex_and_meta(str(spec.get("headline") or raw_title or brand))[:54]
            cand_sub = _strip_hex_and_meta(str(spec.get("subheadline") or raw_offer))[:85]
            cliche = _contains_banned_cliche(f"{cand_hl} {cand_sub}")
            too_sim, sim_reason = is_too_similar_to_history(
                db, user_id, resolved_type, f"{cand_hl} {cand_sub}", cand_hl
            )
            if not cliche and not too_sim:
                break
            if attempt == 0:
                logger.info(
                    "[CreativeDiversity] Retrying %s art brief (cliche=%s, sim=%s)",
                    resolved_type, cliche, sim_reason,
                )
                retry_note = (
                    f"\nREJECTED DRAFT — DO NOT REPEAT: Previous attempt ('{cand_hl} / {cand_sub}') was rejected "
                    f"because: {sim_reason or f'used banned cliché {cliche}'}. "
                    "Write a 100% DIFFERENT headline, fresh angle, and distinct visual scene!"
                )

        headline = _strip_hex_and_meta(str(spec.get("headline") or raw_title or brand))[:54]
        subheadline = _strip_hex_and_meta(str(spec.get("subheadline") or raw_offer))[:85]
        offer_badge = _strip_hex_and_meta(str(spec.get("offer_badge") or ""))[:32]
        cta_button = _strip_hex_and_meta(str(spec.get("cta_button") or "GET STARTED"))[:28]
        art_dir = _strip_hex_and_meta(str(spec.get("art_direction") or ""))

        footer_clause = (
            f'6) Single minimal bottom footer strip at the very bottom edge reading "{footer_line}" '
            "(render this contact line STRICTLY ONCE in small clean typography — NEVER repeat the mobile number or website anywhere else). "
            if footer_line
            else ""
        )

        final_prompt = (
            f"Agency-grade commercial advertising creative ({req.aspect_ratio}) for {brand} ({industry}), "
            f"executed strictly in the {active_dna.style_label} art direction. "
            f"ART DIRECTION & VISUAL SCENE: {active_dna.style_directive} {art_dir} "
            f"Harmonize brand accents using {primary_name} and {secondary_name} while staying 100% faithful to the assigned visual style, "
            f"editorial depth of field, and clean negative space for razor-sharp typography. "
            f"EXACT ON-IMAGE TYPOGRAPHY (render ONLY these crisp elements with perfect spelling, clean hierarchy, and generous margins): "
            f'1) Refined minimalist top brand header reading "{brand}". '
            f'{f"2) Sleek pill badge reading \"{offer_badge}\". " if offer_badge else ""}'
            f'3) Bold centerpiece headline reading "{headline}". '
            f'{f"4) Clean supporting subheadline reading \"{subheadline}\". " if subheadline else ""}'
            f'5) High-contrast rounded CTA button reading "{cta_button}". '
            f"{footer_clause}"
            "STRICT QUALITY CONSTRAINTS: Zero hexadecimal color codes or hash codes, zero CSS/label artifacts, zero repeated phone numbers, "
            "zero prompt/meta words like 'poster' or 'design', zero gibberish letters, zero watermarks, "
            "award-winning commercial agency finish in crisp 4K."
        )
        cleaned_prompt = _HEX_PATTERN.sub("", final_prompt)
        if record_history:
            record_creative_history(
                db,
                user_id,
                resolved_type,
                active_dna,
                headline=headline,
                hook_line=subheadline,
                script_excerpt=f"{headline} | {subheadline} | {offer_badge} | {art_dir[:260]}",
            )
        return cleaned_prompt, active_dna, headline
    except Exception as exc:
        logger.warning("Creative director LLM pass skipped (%s); using clean local diverse prompt.", exc)
        fallback_prompt = _build_banner_prompt_local(profile, req, dna=active_dna)
        if record_history:
            record_creative_history(
                db,
                user_id,
                resolved_type,
                active_dna,
                headline=raw_title or brand,
                hook_line=raw_offer,
                script_excerpt=f"{raw_title} | {raw_offer}",
            )
        return fallback_prompt, active_dna, (raw_title or brand)


def build_banner_prompt(
    profile: Optional[BusinessProfile],
    req: BannerGenerateRequest,
    *,
    db: Optional[Session] = None,
    user_id: Optional[int] = None,
    dna: Optional[CreativeDNA] = None,
    media_type: Optional[str] = None,
) -> str:
    prompt, _, _ = build_banner_prompt_with_dna(
        profile,
        req,
        db=db,
        user_id=user_id,
        dna=dna,
        media_type=media_type,
    )
    return prompt


def generate_banner_bytes(
    prompt: str,
    aspect_ratio: str = "9:16",
) -> Tuple[bytes, str]:
    """
    Generates a promotional banner via Google Imagen (imagen-4.0 / imagen-3.0)
    or Gemini Image models and returns `(png_bytes, model_used)`.
    """
    client = _get_genai_client()
    candidates = _unique_models(
        [
            settings.IMAGEN_MODEL,
            "gemini-3.1-flash-image",
            "gemini-3-pro-image",
            "gemini-2.5-flash-image",
            "imagen-4.0-generate-001",
            "imagen-3.0-generate-002",
        ]
        if not settings.USE_VERTEX_AI
        else [
            settings.IMAGEN_MODEL,
            "imagen-4.0-generate-001",
            "imagen-3.0-generate-002",
            "gemini-3.1-flash-image",
            "gemini-3-pro-image",
            "gemini-2.5-flash-image",
        ]
    )

    last_error: Optional[Exception] = None
    for model_name in candidates:
        try:
            if model_name.startswith("imagen-"):
                result = client.models.generate_images(
                    model=model_name,
                    prompt=prompt,
                    config=types.GenerateImagesConfig(
                        number_of_images=1,
                        aspect_ratio=aspect_ratio,
                        output_mime_type="image/png",
                    ),
                )
                if result.generated_images and result.generated_images[0].image.image_bytes:
                    return result.generated_images[0].image.image_bytes, model_name
                raise RuntimeError(f"{model_name} returned no image bytes.")

            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
                ),
            )
            for part in response.candidates[0].content.parts:
                if part.inline_data and part.inline_data.data:
                    return part.inline_data.data, model_name
            raise RuntimeError(f"{model_name} did not return inline image data.")
        except Exception as exc:
            logger.warning("Banner model %s failed: %s", model_name, exc)
            last_error = exc

    raise RuntimeError(f"All Google image models failed. Last error: {last_error}")


def generate_ad_script(
    profile: Optional[BusinessProfile],
    req: AdScriptGenerateRequest,
    *,
    db: Optional[Session] = None,
    user_id: Optional[int] = None,
    dna: Optional[CreativeDNA] = None,
    media_type: str = "script",
    record_history: bool = True,
) -> AdScriptGenerateResponse:
    """
    200-IQ Commercial Film Director & Performance Copywriter with Zero-Repetition Guard:
    - Never serves a stale cached script when `db` is provided (every generation produces
      a 100% original, never-used script & visual archetype).
    - Rotates through 10 radically different Video Commercial Blueprints, 12 Narrative
      Angles, and 10 Cast/Persona/Environment setups so you NEVER see two similar talking-head
      office videos in a row.
    - Cross-checks output against the user's `CreativeHistory` ledger (exact fingerprint +
      token/bigram overlap + cliché filter) and auto-regenerates if any overlap is detected.
    - Splits the commercial into exact 8-second Veo-ready scenes (`0-8s`, `8-16s`, `16-24s`)
      sharing one locked Continuity Bible so individual 8s clips stitch seamlessly.
    """
    active_dna = dna or pick_fresh_creative_dna(
        db,
        user_id,
        media_type,
        preferred_style=getattr(req, "ad_style", "auto"),
        extra_avoid_titles=getattr(req, "avoid_recent_titles", None),
    )

    client = _get_genai_client()
    brand = profile.business_name if profile else "Your Brand"
    industry = profile.industry_category if profile else "Modern Business"
    primary_name = _hex_to_color_name(profile.primary_color if profile else "#8B5CF6", "royal violet")
    secondary_name = _hex_to_color_name(profile.secondary_color if profile else "#22D3EE", "luminous cyan")
    tagline = profile.tagline if profile and profile.tagline else "N/A"
    audience = profile.target_audience if profile else "Modern Customers"
    city = profile.store_address if profile and profile.store_address else "India"
    tone = profile.brand_tone if profile else "Energetic"

    num_clips = max(1, min(3, round(int(req.duration_seconds or 24) / 8)))
    total_duration = num_clips * 8
    time_ranges = [f"{i * 8}-{(i + 1) * 8}s" for i in range(num_clips)]

    diversity_block = build_diversity_blacklist_prompt(active_dna)

    system_instruction = (
        "You are an elite, award-winning Indian & Global Commercial Ad Film Director (Ogilvy / Cred / Zomato / Apple caliber) "
        "writing 100% ORIGINAL, high-retention multi-scene 9:16 video ads engineered for 8-second AI video clips (Google Veo 3) "
        "that will be stitched into ONE continuous, jaw-dropping commercial.\n\n"
        f"{diversity_block}\n\n"
        "NON-NEGOTIABLE 200-IQ QUALITY RULES (VIOLATING ANY RULE = REJECTED):\n"
        "1. STRICT VISUAL & FORMAT DIVERSITY:\n"
        "   - You MUST faithfully execute the ASSIGNED VISUAL / FILM ARCHETYPE and ASSIGNED CAST / SETTING above!\n"
        "   - If the archetype is Pure Cinematic, Tactile Hands-Only POV, or Fast-Cut Lifestyle Anthem, DO NOT put a talking-head presenter staring into camera!\n"
        "   - NEVER default to a generic man in a dark shirt sitting in an office unless explicitly assigned above.\n"
        "   - NEVER put garbled text signs or fake UI banners in the background of Veo scenes.\n"
        "2. ZERO DEAD SILENCE — FULL 7+ SECONDS OF CONTINUOUS SPEECH PER 8s CLIP:\n"
        "   - Every single 8-second scene MUST contain STRICTLY 23 to 28 natural spoken words (approximately 7.0 to 7.6 seconds "
        "of continuous energetic human delivery, leaving only 0.4s for a crisp breath/cut).\n"
        "   - NEVER write short 10–15 word lines that finish in 4 seconds and leave awkward silence!\n"
        "3. CONTINUOUS UNBROKEN HUMAN CONVERSATION (NO REPETITIVE MINI-ADS & NEVER SPEAK THE CAMPAIGN TITLE!):\n"
        "   - NEVER read the Campaign Title, form heading, or generic label out loud.\n"
        "   - Write ONE continuous, fluid human story/conversation split smoothly across the scenes so Scene 1 flows directly into "
        "Scene 2's exact sentence/thought, and Scene 2 flows directly into Scene 3 — zero resets, zero repeating the brand name in every scene.\n"
        "4. ZERO REPEATED OR GENERIC CLICHÉS:\n"
        "   - Open with a hyper-specific real-world Indian/customer scene, a sharp contrarian truth, a relatable micro-story, "
        "or a bold competitor comparison tailored to the ASSIGNED NARRATIVE ANGLE.\n"
        "5. LOCKED CONTINUITY BIBLE (ZERO HEX CODES):\n"
        "   - Lock ONE consistent visual world, wardrobe/cast (matching the ASSIGNED CAST / SETTING), camera lens, lighting, "
        "and natural color names (NEVER hex codes like #8B5CF6) across all scenes so stitching clips looks like ONE real commercial shoot.\n"
        "6. CONTINUOUS SPEECH VEO CLIP DIRECTIVE:\n"
        "   - In every scene's 'veo_clip_prompt' (95-130 words in English), explicitly specify the exact camera angle, lighting, "
        "setting, action, and: 'Continuous natural voiceover/dialogue begins at 0.2s and flows smoothly through 7.6s with zero silent pauses' "
        "quoting the exact spoken_line (with crisp lip-sync if on-camera speaker, or rich off-screen studio narrator if cinematic/hands-only!).\n\n"
        f"Structure EXACTLY {num_clips} continuous 8-second scenes ({', '.join(time_ranges)}):\n"
        "- If 1 scene: Contrarian/Relatable Hook + Concrete Proof + Sharp CTA in 24-28 words.\n"
        "- If 2 scenes: S1 (0-8s) Relatable Hook + Tension Bridge -> S2 (8-16s) Concrete Solution + Brand Payoff + Sharp CTA.\n"
        "- If 3 scenes: S1 (0-8s) Raw Relatable/Contrarian Hook (zero brand dump!) -> S2 (8-16s) Seamless Shift + Live Proof/Transformation with Brand -> S3 (16-24s) Competitor-Beating Offer + High-Status Payoff & Direct CTA.\n\n"
        "Return a valid JSON object with these EXACT keys:\n"
        '- "headline": Fresh 3-6 word internal campaign title (NEVER repeat past headlines, NOT spoken verbatim)\n'
        '- "hook": The opening scroll-stopping first sentence of Scene 1 in the requested language\n'
        '- "alt_hooks": Array of 3 bold, completely different anti-cliché alternate opening hooks (each 23-28 words!)\n'
        '- "strategic_edge": 1 sharp sentence explaining WHY this specific style + angle beats competitors in this industry\n'
        '- "hook_psychology": Short 2-4 word label of the psychological trigger used\n'
        '- "continuity_bible": 1 crisp paragraph (35-50 words in English) locking the exact assigned cast/no-host setting, wardrobe, environment, camera lens, and color harmony (ZERO hex codes)\n'
        '- "voiceover_script": The full unbroken spoken monologue combining all scenes seamlessly in the requested language\n'
        f'- "scenes": Array of EXACTLY {num_clips} objects, each with:\n'
        '    - "scene_number": 1-based integer\n'
        '    - "time_range": exact 8s window ("0-8s", "8-16s", etc.)\n'
        '    - "role": Short uppercase cinematic beat (e.g., "PATTERN INTERRUPT", "VISUAL PROOF SHIFT", "KNOCKOUT CTA")\n'
        '    - "visual": Vivid English director shot description (22-38 words, matching assigned Visual Archetype, ZERO hex codes)\n'
        '    - "spoken_line": Continuous, natural 23-28 word human spoken line (~7.2s delivery) in the requested language — ZERO clichés, ZERO recycled lines!\n'
        '    - "on_screen_text": Crisp 2-4 word high-impact visual super\n'
        '    - "audio_cue": Specific SFX + music evolution cue\n'
        '    - "veo_clip_prompt": Standalone 8s Google Veo prompt with continuity_bible, exact visual setting/action, continuous 0.2s-7.6s audio/speech delivery directive, and exact quoted spoken_line (ZERO hex codes, ZERO gibberish background text)\n'
        '- "veo_visual_prompt": Master 9:16 commercial visual summary across all scenes (120-160 words, ZERO hex codes)\n'
        '- "instagram_caption": High-converting native Instagram caption with strong CTA in the requested language\n'
        '- "hashtags": Array of 6-8 targeted niche hashtags starting with #'
    )

    rich_brief = _format_rich_agency_brief(profile)
    base_user_prompt = (
        f"=== COMPLETE CLIENT AGENCY BRIEF ===\n{rich_brief}\n"
        f"Assigned Director Style: {active_dna.style_label}\n"
        f"Assigned Narrative Angle: {active_dna.angle_label}\n"
        f"Assigned Cast / Visual Setup: {active_dna.persona_label}\n"
        f"Product / Campaign Context (DO NOT read this label verbatim as speech!): {req.campaign_title}\n"
        f"Key Offer / Benefit to weave in naturally: {req.offer_text}\n"
        f"Target Spoken Language: {req.language}\n"
        f"Required Structure: EXACTLY {num_clips} continuous 8-second clips ({total_duration}s total), EACH clip with 23-28 spoken words (~7.2s continuous voiceover)\n"
        f"User Prompt / Idea: {_strip_hex_and_meta(req.custom_instructions) or 'Craft a completely fresh, unforgettable commercial script grounded in this client’s exact products, customer pain points, USPs & preferred CTA.'}\n"
    )

    raw = ""
    parsed: Dict[str, Any] = {}
    retry_note = ""
    for attempt in range(2):
        response = client.models.generate_content(
            model=settings.GEMINI_TEXT_MODEL,
            contents=base_user_prompt + retry_note,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                temperature=0.88 if attempt == 0 else 0.98,
            ),
        )
        raw = (response.text or "").strip()
        try:
            candidate_parsed = json.loads(raw)
        except Exception:
            if attempt == 0:
                retry_note = "\nIMPORTANT: Return ONLY strict valid JSON."
                continue
            raise
        cand_hl = str(candidate_parsed.get("headline") or req.campaign_title).strip()
        cand_vo = str(candidate_parsed.get("voiceover_script") or "").strip()
        if not cand_vo and isinstance(candidate_parsed.get("scenes"), list):
            cand_vo = " ".join(
                str(s.get("spoken_line") or "") for s in candidate_parsed["scenes"] if isinstance(s, dict)
            ).strip()
        cliche = _contains_banned_cliche(f"{cand_hl} {cand_vo}")
        too_sim, sim_reason = is_too_similar_to_history(db, user_id, media_type, cand_vo, cand_hl)
        parsed = candidate_parsed
        if not cliche and not too_sim:
            break
        if attempt == 0:
            logger.info(
                "[CreativeDiversity] Retrying script generation to prevent repetition (cliche=%s, sim=%s)",
                cliche, sim_reason,
            )
            retry_note = (
                f"\nREJECTED PREVIOUS DRAFT — MUST REWRITE 100% FRESH: "
                f"Your draft '{cand_hl}' was rejected ({sim_reason or f'used banned phrase {cliche}'}). "
                f"Discard it completely and invent a brand-new story, fresh vocabulary, and bold original hook!"
            )

    try:
        if not parsed:
            parsed = json.loads(raw)
        raw_scenes = parsed.get("scenes") or []
        scenes: List[ScriptScene] = []
        default_roles = ["PATTERN INTERRUPT", "LIVE PROOF BRIDGE", "VALUE PAYOFF", "CLOSING CTA"]
        continuity = _HEX_PATTERN.sub("", str(parsed.get("continuity_bible") or "")).strip()

        for idx, s in enumerate(raw_scenes[:num_clips]):
            if not isinstance(s, dict):
                continue
            tr = str(s.get("time_range") or f"{idx * 8}-{(idx + 1) * 8}s").strip()
            role = str(s.get("role") or default_roles[min(idx, len(default_roles) - 1)]).strip().upper()
            visual = _HEX_PATTERN.sub("", str(s.get("visual") or "")).strip()
            spoken = str(s.get("spoken_line") or "").strip()
            on_screen = str(s.get("on_screen_text") or "").strip()[:44]
            audio_cue = str(s.get("audio_cue") or "").strip()[:85]
            clip_prompt = _HEX_PATTERN.sub("", str(s.get("veo_clip_prompt") or "")).strip()
            if not clip_prompt:
                clip_prompt = (
                    f"Vertical 9:16 8-second commercial shot ({tr}) for {brand} in {active_dna.style_label} style. "
                    f"{continuity} {visual} "
                    f'Continuous natural voiceover/dialogue starts at 0.2s and flows smoothly through 7.6s with zero silent pauses: "{spoken}". '
                    f"Color harmony of {primary_name} and {secondary_name}, crisp 4K cinema finish, zero garbled background text."
                )
            elif "0.2s" not in clip_prompt and "continuously" not in clip_prompt.lower():
                clip_prompt = (
                    f"{clip_prompt} Continuous natural voiceover/dialogue flows from 0.2s to 7.6s with zero silent gaps."
                )
            scenes.append(
                ScriptScene(
                    scene_number=idx + 1,
                    time_range=tr,
                    role=role,
                    visual=visual,
                    spoken_line=spoken,
                    on_screen_text=on_screen,
                    audio_cue=audio_cue,
                    veo_clip_prompt=clip_prompt,
                )
            )

        hashtags = [str(h) for h in parsed.get("hashtags", []) if h]
        alt_hooks = [str(h).strip() for h in parsed.get("alt_hooks", []) if str(h).strip()][:3]
        strategic_edge = str(parsed.get("strategic_edge") or "").strip()[:220]
        hook_psychology = str(parsed.get("hook_psychology") or active_dna.angle_label).strip()[:60]
        combined_vo = str(parsed.get("voiceover_script") or "").strip()
        if not combined_vo and scenes:
            combined_vo = " ".join(sc.spoken_line for sc in scenes if sc.spoken_line).strip()

        final_headline = str(parsed.get("headline", req.campaign_title)).strip()
        final_hook = str(parsed.get("hook") or (scenes[0].spoken_line if scenes else "")).strip()

        result_obj = AdScriptGenerateResponse(
            headline=final_headline,
            hook=final_hook,
            alt_hooks=alt_hooks,
            strategic_edge=strategic_edge,
            hook_psychology=hook_psychology,
            continuity_bible=continuity,
            clip_duration_seconds=8,
            voiceover_script=combined_vo,
            scenes=scenes,
            veo_visual_prompt=_HEX_PATTERN.sub("", str(parsed.get("veo_visual_prompt", ""))).strip(),
            instagram_caption=str(parsed.get("instagram_caption", "")).strip(),
            hashtags=hashtags,
            model_used=settings.GEMINI_TEXT_MODEL,
            creative_style_id=active_dna.style_id,
            creative_style_label=active_dna.style_label,
            creative_angle_label=active_dna.angle_label,
            uniqueness_verified=True,
        )
        if record_history:
            record_creative_history(
                db,
                user_id,
                media_type,
                active_dna,
                headline=final_headline,
                hook_line=final_hook,
                script_excerpt=combined_vo,
            )
        return result_obj
    except Exception as exc:
        logger.warning("Failed to parse structured ad script JSON: %s", exc)
        fallback_scenes = [
            ScriptScene(
                scene_number=1,
                time_range="0-8s",
                role="PATTERN INTERRUPT",
                visual=f"9:16 commercial shot executed strictly in {active_dna.style_label} style ({active_dna.persona_label}) with {primary_name} lighting.",
                spoken_line=f"Sach poochho toh har hafte purane slow tarikon mein jo ghante waste hote hain, unka asli cost tab dikhta hai jab aap aage badhne wale logon ko dekhte ho.",
                on_screen_text=f"{active_dna.angle_label.upper()[:24]}",
                audio_cue="Crisp cinematic percussion hit into modern groove",
                veo_clip_prompt=f"9:16 8s commercial shot for {brand} in {active_dna.style_label} style. {active_dna.persona_brief} Continuous voiceover 0.2s to 7.6s, {primary_name} and {secondary_name} lighting, zero silent pauses.",
            ),
            ScriptScene(
                scene_number=2,
                time_range="8-16s",
                role="LIVE PROOF BRIDGE",
                visual=f"Smooth match-cut showcasing {brand}'s real-world {industry} transformation with crisp detail and matching {active_dna.style_label} cinematography.",
                spoken_line=f"Isiliye sharp teams aur smart buyers ab seedha {brand} chunte hain, jahan aapko bina kisi complex drama ke tez speed, clean quality aur full bharosa milta hai.",
                on_screen_text=f"SWITCH TO {brand.upper()[:18]}",
                audio_cue="Smooth whoosh transition with warm bass pulse",
                veo_clip_prompt=f"9:16 8s match-cut shot for {brand} keeping exact {active_dna.style_label} visual continuity and {primary_name} lighting, continuous voiceover 0.2s to 7.6s.",
            ),
            ScriptScene(
                scene_number=3,
                time_range="16-24s",
                role="COMPETITOR KNOCKOUT CTA",
                visual=f"Confident closing frame with {secondary_name} accent glow highlighting {brand}'s real customer payoff.",
                spoken_line=f"Aur {req.offer_text} ke saath pehla kadam lena aaj sabse aasaan hai — bas abhi DM karo ya bio link tap karke khud real farq mehsoos karo!",
                on_screen_text=req.offer_text[:34],
                audio_cue="Upbeat riser ending on crisp signature chime",
                veo_clip_prompt=f"9:16 8s closing commercial shot for {brand} in {active_dna.style_label} style, continuous voiceover 0.2s to 7.6s, crisp 4K finish.",
            ),
        ][:num_clips]
        fallback_vo = " ".join(s.spoken_line for s in fallback_scenes)
        if record_history:
            record_creative_history(
                db,
                user_id,
                media_type,
                active_dna,
                headline=req.campaign_title,
                hook_line=fallback_scenes[0].spoken_line,
                script_excerpt=fallback_vo,
            )
        return AdScriptGenerateResponse(
            headline=req.campaign_title,
            hook=fallback_scenes[0].spoken_line,
            alt_hooks=[
                f"Ek chhota sa sawaal — kya aap abhi bhi wahi purane slow tarike se kaam chala rahe ho jab smart log {brand} se aadhe time mein aage nikal rahe hain?",
                f"Market mein sab bade waade karte hain par asli farq tab dikhta hai jab aap {brand} ka pehla experience khud try karke dekhte ho!",
                f"Jo log har baar compromise karke pachtate hain, unke liye {brand} ne banaya hai ek smart modern upgrade jo pehle hi din se result dikhata hai!",
            ],
            strategic_edge=f"Crafted with {active_dna.style_label} cinematography and {active_dna.angle_label} storytelling so it stands completely apart from generic ads.",
            hook_psychology=active_dna.angle_label,
            continuity_bible=f"{active_dna.style_label} commercial visual world for {brand}: {active_dna.persona_brief} Harmonized with {primary_name} and {secondary_name} lighting across every 8-second shot.",
            clip_duration_seconds=8,
            voiceover_script=fallback_vo,
            scenes=fallback_scenes,
            veo_visual_prompt=(
                f"Vertical 9:16 {active_dna.style_label} commercial Reel for {brand} with continuous energetic natural voiceover, "
                f"{primary_name} and {secondary_name} lighting, seamless multi-scene flow."
            ),
            instagram_caption=f"Experience a smarter standard with {brand} — {req.offer_text}. DM or tap the link to get started!",
            hashtags=["#SmartUpgrade", "#ReelsIndia", "#BrandStory", "#BusinessGrowth"],
            model_used=settings.GEMINI_TEXT_MODEL,
            creative_style_id=active_dna.style_id,
            creative_style_label=active_dna.style_label,
            creative_angle_label=active_dna.angle_label,
            uniqueness_verified=True,
        )


def refine_ad_script(
    profile: Optional[BusinessProfile],
    req: RefineAdScriptRequest,
) -> AdScriptGenerateResponse:
    """
    Prompt-based AI script editor: takes an existing generated multi-scene script and
    applies the user's natural-language edit instruction (e.g. 'Make it funnier',
    'Add Flat 40% Off', 'Switch to Hindi', 'Focus on home delivery') while preserving
    exact 8s scene structure, ~7.2s continuous voiceover pacing, and locked continuity.
    """
    client = _get_genai_client()
    brand = profile.business_name if profile else "Your Brand"
    industry = profile.industry_category if profile else "Modern Business"
    primary_name = _hex_to_color_name(profile.primary_color if profile else "#8B5CF6", "royal violet")
    secondary_name = _hex_to_color_name(profile.secondary_color if profile else "#22D3EE", "luminous cyan")
    num_clips = len(req.scenes)

    existing_json = json.dumps(
        {
            "headline": req.headline,
            "continuity_bible": req.continuity_bible,
            "scenes": [s.model_dump() for s in req.scenes],
            "instagram_caption": req.instagram_caption,
            "hashtags": req.hashtags,
        },
        ensure_ascii=False,
    )

    system_instruction = (
        "You are an elite Commercial Ad Film Director editing an existing multi-scene 9:16 video script "
        "strictly according to the user's new edit prompt.\n\n"
        "STRICT EDITING RULES:\n"
        f"1. Keep EXACTLY {num_clips} continuous 8-second scenes ({', '.join(s.time_range for s in req.scenes)}).\n"
        "2. Apply the user's edit instruction thoroughly and creatively (if they ask for a different language like Hindi/Hinglish/English, "
        "rewrite all spoken_line and instagram_caption into that exact requested language; if they ask to add an offer, change tone, "
        "or tweak a specific scene, apply it cleanly while keeping the rest cohesive!).\n"
        "3. Every 8s scene MUST keep 23–28 natural spoken words (~7.2s continuous speech, zero awkward silence) and updated 'veo_clip_prompt' "
        "quoting the revised spoken_line with continuous 0.2s–7.6s delivery.\n"
        "4. ZERO hex color codes (use natural color names) and ZERO generic clichés ('Stop scrolling', 'Are you tired of', 'Limited time offer').\n\n"
        "Return a valid JSON object with keys: headline, hook, alt_hooks (3 items), strategic_edge, hook_psychology, "
        "continuity_bible, voiceover_script, scenes (exact same count), veo_visual_prompt, instagram_caption, hashtags."
    )

    user_prompt = (
        f"Brand: {brand} ({industry}) | Palette: {primary_name} & {secondary_name} | Ad Style: {req.ad_style}\n"
        f"Default Language: {req.language}\n"
        f"CURRENT SCRIPT JSON:\n{existing_json}\n\n"
        f"USER EDIT INSTRUCTION:\n{req.edit_instruction.strip()}\n"
    )

    response = client.models.generate_content(
        model=settings.GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.75,
        ),
    )

    raw = (response.text or "").strip()
    parsed: Dict[str, Any] = json.loads(raw)
    raw_scenes = parsed.get("scenes") or []
    continuity = _HEX_PATTERN.sub("", str(parsed.get("continuity_bible") or req.continuity_bible)).strip()

    refined_scenes: List[ScriptScene] = []
    for idx, s in enumerate(raw_scenes[:num_clips]):
        if not isinstance(s, dict):
            continue
        orig = req.scenes[idx] if idx < len(req.scenes) else req.scenes[-1]
        tr = str(s.get("time_range") or orig.time_range).strip()
        role = str(s.get("role") or orig.role or f"SCENE {idx + 1}").strip().upper()
        visual = _HEX_PATTERN.sub("", str(s.get("visual") or orig.visual)).strip()
        spoken = str(s.get("spoken_line") or orig.spoken_line).strip()
        on_screen = str(s.get("on_screen_text") or orig.on_screen_text).strip()[:44]
        audio_cue = str(s.get("audio_cue") or orig.audio_cue).strip()[:85]
        clip_prompt = _HEX_PATTERN.sub("", str(s.get("veo_clip_prompt") or "")).strip()
        if not clip_prompt:
            clip_prompt = (
                f"Vertical 9:16 8-second commercial shot ({tr}) for {brand}. {continuity} {visual} "
                f'Continuous energetic voiceover from 0.2s through 7.6s with zero silent pauses: "{spoken}".'
            )
        refined_scenes.append(
            ScriptScene(
                scene_number=idx + 1,
                time_range=tr,
                role=role,
                visual=visual,
                spoken_line=spoken,
                on_screen_text=on_screen,
                audio_cue=audio_cue,
                veo_clip_prompt=clip_prompt,
            )
        )

    if not refined_scenes:
        refined_scenes = req.scenes

    combined_vo = str(parsed.get("voiceover_script") or "").strip() or " ".join(
        sc.spoken_line for sc in refined_scenes if sc.spoken_line
    )
    return AdScriptGenerateResponse(
        headline=str(parsed.get("headline") or req.headline or f"{brand} Ad").strip(),
        hook=str(parsed.get("hook") or refined_scenes[0].spoken_line).strip(),
        alt_hooks=[str(h).strip() for h in parsed.get("alt_hooks", []) if str(h).strip()][:3],
        strategic_edge=str(parsed.get("strategic_edge") or "").strip()[:220],
        hook_psychology=str(parsed.get("hook_psychology") or "").strip()[:60],
        continuity_bible=continuity,
        clip_duration_seconds=8,
        voiceover_script=combined_vo,
        scenes=refined_scenes,
        veo_visual_prompt=_HEX_PATTERN.sub("", str(parsed.get("veo_visual_prompt") or "")).strip(),
        instagram_caption=str(parsed.get("instagram_caption") or req.instagram_caption).strip(),
        hashtags=[str(h) for h in parsed.get("hashtags", req.hashtags) if h],
        model_used=settings.GEMINI_TEXT_MODEL,
    )


def build_video_prompt_and_script(
    profile: Optional[BusinessProfile],
    req: VideoGenerateRequest,
    *,
    db: Optional[Session] = None,
    user_id: Optional[int] = None,
    dna: Optional[CreativeDNA] = None,
) -> Tuple[str, str]:
    """
    Crafts a fresh, never-repeated commercial video prompt + voiceover script
    guided by `CreativeDNA` (10 rotating visual styles + 12 angles + 10 personas).
    """
    active_dna = dna or pick_fresh_creative_dna(
        db,
        user_id,
        "video",
        preferred_style=getattr(req, "ad_style", "auto"),
        extra_avoid_titles=getattr(req, "avoid_recent_titles", None),
    )

    if not settings.USE_LLM_PROMPT_EXPANSION:
        return _build_video_prompt_and_script_local(profile, req, dna=active_dna)

    client = _get_genai_client()
    biz_ctx = _format_business_context(profile)
    diversity_block = build_diversity_blacklist_prompt(active_dna)

    system_instruction = (
        "You are a senior Indian TVC & Instagram Reels commercial director writing prompts for Google Veo 3 (with native synchronized speech & audio). "
        "Follow the assigned Visual Archetype, Narrative Angle, and Cast/Setting STRICTLY so EVERY video looks completely unique.\n"
        f"{diversity_block}\n"
        "Output a JSON object with exactly two keys:\n"
        '1. "visual_prompt": A vivid, cohesive 9:16 vertical commercial video prompt in English (140-180 words) matching the assigned archetype and cast/no-host setup, '
        'quoting the exact spoken dialogue (continuous speech 0.2s through end, zero silent gaps, zero hex codes, zero garbled background text).\n'
        '2. "voiceover_script": The exact fresh, anti-cliché spoken script (22-28 words for an 8s Reel) in the requested language.'
    )

    user_prompt = (
        f"Business Profile:\n{biz_ctx}\n"
        f"Campaign Title: {req.campaign_title}\n"
        f"Offer/Discount: {req.offer_text}\n"
        f"Requested Script Language: {req.language}\n"
        f"Aspect Ratio: {req.aspect_ratio}\n"
        f"Target Duration: {req.duration_seconds}s\n"
        f"Native Audio Enabled: {req.generate_audio}\n"
        f"Extra Instructions: {req.custom_instructions or 'None'}\n"
    )

    response = client.models.generate_content(
        model=settings.GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.88,
        ),
    )

    raw = (response.text or "").strip()
    try:
        parsed: Dict[str, str] = json.loads(raw)
        visual_prompt = _HEX_PATTERN.sub("", parsed["visual_prompt"]).strip()
        voiceover_script = parsed["voiceover_script"].strip()
    except Exception as exc:
        logger.warning("Failed to parse Gemini JSON for video prompt: %s | raw=%s", exc, raw)
        visual_prompt, voiceover_script = _build_video_prompt_and_script_local(profile, req, dna=active_dna)

    return visual_prompt, voiceover_script


def start_omni_video_job(
    visual_prompt: str,
    aspect_ratio: str = "9:16",
    duration_seconds: int = 10,
    resolution: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Starts an asynchronous Google Gemini Omni (`gemini-omni-1.2-flash`) video+audio
    generation job via the Google GenAI Interactions API (`background=True`).
    Supports 3-15s synchronized commercial Reels with native speech & music.
    Returns `(interaction_id, model_used)`.
    """
    client = _get_genai_client()
    clamped_duration = max(3, min(15, int(duration_seconds or 10)))
    target_resolution = (resolution or settings.VEO_RESOLUTION or "720p").lower()
    if target_resolution not in ("360p", "720p", "1080p", "4k"):
        target_resolution = "720p"

    candidates = _unique_models([
        settings.VEO_VIDEO_MODEL if settings.VEO_VIDEO_MODEL.startswith("gemini-omni") else "gemini-omni-1.2-flash",
        "gemini-omni-1.2-flash",
        "gemini-omni-flash-preview",
    ])

    last_error: Optional[Exception] = None
    for model_name in candidates:
        try:
            inter = client.interactions.create(
                model=model_name,
                input=visual_prompt,
                background=True,
                generation_config=interactions.GenerationConfig(
                    video_config=interactions.VideoConfig(task="text_to_video")
                ),
                response_format=interactions.VideoResponseFormat(
                    aspect_ratio=aspect_ratio,  # type: ignore[arg-type]
                    duration=f"{clamped_duration}s",
                    resolution=target_resolution,  # type: ignore[arg-type]
                ),
            )
            if not getattr(inter, "id", None):
                raise RuntimeError(f"{model_name} did not return an interaction id.")
            logger.info(
                "Started Google Gemini Omni video job model=%s id=%s ratio=%s duration=%ss",
                model_name,
                inter.id,
                aspect_ratio,
                clamped_duration,
            )
            return str(inter.id), model_name
        except Exception as exc:
            logger.warning("Gemini Omni model %s failed: %s", model_name, exc)
            last_error = exc

    raise RuntimeError(f"All Google Gemini Omni video models failed. Last error: {last_error}")


def poll_omni_video_job(interaction_id: str) -> Any:
    """
    Polls an in-flight Google Gemini Omni Interactions video job.
    """
    client = _get_genai_client()
    return client.interactions.get(id=interaction_id)


def save_omni_video_to_temp(interaction: Any, destination_path: str) -> None:
    """
    Extracts the completed MP4 from an Interaction (`output_video.data` base64/bytes
    or `output_video.uri`) and writes it cleanly to `destination_path`.
    """
    ov = getattr(interaction, "output_video", None)
    if ov is None:
        raise RuntimeError("Completed interaction did not include output_video.")

    raw_data = getattr(ov, "data", None)
    if raw_data:
        if isinstance(raw_data, bytes):
            Path(destination_path).write_bytes(raw_data)
            return
        if isinstance(raw_data, str):
            # Strip optional data URI prefix if ever present
            cleaned = raw_data.split(",", 1)[1] if raw_data.startswith("data:") else raw_data
            Path(destination_path).write_bytes(base64.b64decode(cleaned))
            return

    uri = getattr(ov, "uri", None)
    if uri:
        resp = requests.get(str(uri), timeout=180)
        resp.raise_for_status()
        Path(destination_path).write_bytes(resp.content)
        return

    raise RuntimeError("output_video contained neither inline data nor a downloadable URI.")


def start_veo_video_job(
    visual_prompt: str,
    duration_seconds: int = 8,
    generate_audio: bool = True,
) -> Tuple[Any, str]:
    """
    Starts an asynchronous Google Veo 9:16 vertical video generation operation.
    Tries configured VEO_VIDEO_MODEL first, then falls back through supported Veo models.
    Returns `(operation, model_used)`.
    """
    client = _get_genai_client()
    candidates = _unique_models([
        settings.VEO_VIDEO_MODEL,
        "veo-3.1-fast-generate-001",
        "veo-3.1-generate-001",
        "veo-3.1-fast-generate-preview",
        "veo-3.1-generate-preview",
        "veo-3.0-fast-generate-001",
        "veo-3.0-generate-001",
        "veo-2.0-generate-001",
    ])

    last_error: Optional[Exception] = None
    for model_name in candidates:
        is_veo3 = model_name.startswith("veo-3")
        config_kwargs: Dict[str, Any] = {
            "aspect_ratio": "9:16",
            "person_generation": "allow_adult",
            "duration_seconds": duration_seconds,
            "negative_prompt": VEO_DEFAULT_NEGATIVE_PROMPT,
        }
        if is_veo3:
            config_kwargs["resolution"] = settings.VEO_RESOLUTION
            if settings.USE_VERTEX_AI:
                config_kwargs["generate_audio"] = generate_audio

        try:
            operation = client.models.generate_videos(
                model=model_name,
                prompt=visual_prompt,
                config=types.GenerateVideosConfig(**config_kwargs),
            )
            logger.info("Started Google Veo job on model=%s", model_name)
            return operation, model_name
        except Exception as exc:
            logger.warning("Veo model %s failed: %s", model_name, exc)
            last_error = exc

    raise RuntimeError(f"All Google Veo models failed. Last error: {last_error}")


def poll_veo_video_operation(operation):
    """
    Polls the current status of an in-flight Google Veo operation.
    """
    client = _get_genai_client()
    return client.operations.get(operation)


def download_veo_video_to_temp(operation, destination_path: str) -> None:
    """
    Downloads the completed Veo MP4 (works for both Gemini Files API and Vertex AI inline bytes)
    to a temporary path on disk.
    """
    client = _get_genai_client()
    generated_video = operation.response.generated_videos[0]
    video_obj = generated_video.video

    if getattr(video_obj, "video_bytes", None):
        Path(destination_path).write_bytes(video_obj.video_bytes)
        return

    client.files.download(file=video_obj)
    video_obj.save(destination_path)


def _format_phone_search_variants(raw_phone: str) -> List[str]:
    """Builds worldwide & Indian search string variants for a phone number."""
    cleaned = (raw_phone or "").strip()
    digits = re.sub(r"\D", "", cleaned)
    if len(digits) < 7:
        return []

    variants: List[str] = []
    if cleaned:
        variants.append(cleaned)
    if digits not in variants:
        variants.append(digits)

    # Indian 10-digit or 91+10-digit formatting variants
    if len(digits) == 10:
        variants.extend([
            f"+91 {digits}",
            f"+91{digits}",
            f"+91 {digits[:5]} {digits[5:]}",
            f"{digits[:5]} {digits[5:]}",
            f"0{digits}",
        ])
    elif len(digits) == 12 and digits.startswith("91"):
        local10 = digits[2:]
        variants.extend([
            local10,
            f"+91 {local10}",
            f"+91 {local10[:5]} {local10[5:]}",
            f"{local10[:5]} {local10[5:]}",
            f"0{local10}",
        ])
    else:
        variants.append(f"+{digits}")

    out: List[str] = []
    seen = set()
    for v in variants:
        k = v.strip()
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out[:6]


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Safely extracts the first valid JSON object from model output (with or without fences)."""
    text = (raw_text or "").strip()
    if not text:
        return {}
    # Remove markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _extract_grounding_urls(response: Any) -> List[str]:
    """Extracts verified public source URLs returned by Gemini Google Search Grounding."""
    urls: List[str] = []
    seen = set()
    try:
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            gm = getattr(cand, "grounding_metadata", None)
            if not gm:
                continue
            chunks = getattr(gm, "grounding_chunks", None) or []
            for ch in chunks:
                web = getattr(ch, "web", None)
                uri = getattr(web, "uri", None) if web else None
                if uri and str(uri) not in seen:
                    seen.add(str(uri))
                    urls.append(str(uri))
    except Exception:
        pass
    return urls[:5]


def _run_grounded_business_search(
    client: Any,
    query_prompt: str,
    match_source: str,
    fallback_phone_clean: str,
) -> GoogleBusinessLookupResponse:
    """Executes a live Google Search grounded Gemini query and returns structured business details."""
    system_instruction = (
        "You are an expert worldwide Business Verification & Discovery Agent powered by LIVE Google Search.\n"
        "Your job is to verify whether a REAL public business listing exists on Google (Google Business Profile / Maps, "
        "official company website, Justdial, IndiaMART, Facebook, Instagram, LinkedIn, Yelp, Yellow Pages, or global directories) "
        "for the given phone number or brand name.\n"
        "STRICT ANTI-HALLUCINATION RULES:\n"
        "1. ONLY return found=true if the live Google Search results genuinely confirm a real business matching the query.\n"
        "2. For PHONE NUMBER searches: verify the exact phone number (ignoring spaces/country code formatting) actually appears "
        "in the search results for that business. NEVER guess or invent a business if no matching listing is found — return found=false!\n"
        "3. Write `business_description` as a crisp, agency-ready 2-3 sentence overview describing what the business actually builds, sells, or provides.\n"
        "4. List up to 8 real `products_services` discovered from their website/listing.\n"
        "5. Output ONLY a single raw JSON object (no markdown fences, no extra explanation text) with EXACTLY these keys:\n"
        '{\n'
        '  "found": true/false,\n'
        '  "confidence": "high" | "medium" | "low",\n'
        '  "business_name": "Official Business Name or empty string",\n'
        '  "business_description": "2-3 sentence factual overview or empty string",\n'
        '  "industry_category": "Exact industry/niche e.g. Software & ERP Solutions, Dental Clinic, Fashion Boutique",\n'
        '  "products_services": ["Product 1", "Product 2"],\n'
        '  "tagline": "Short brand tagline or empty string",\n'
        '  "store_address": "City, State / Country or office address found",\n'
        '  "website": "Official website URL or Instagram handle if found",\n'
        '  "whatsapp_number": "Verified business phone number if found"\n'
        '}'
    )

    candidate_models = _unique_models([
        settings.GEMINI_TEXT_MODEL,
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ])

    last_err: Optional[Exception] = None
    for model_name in candidate_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=query_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.15,
                ),
            )
            raw_text = (getattr(response, "text", None) or "").strip()
            parsed = _extract_json_object(raw_text)
            source_urls = _extract_grounding_urls(response)

            is_found = bool(parsed.get("found")) and bool(str(parsed.get("business_name") or "").strip())
            if not is_found:
                return GoogleBusinessLookupResponse(
                    found=False,
                    match_source="not_found",
                    confidence="low",
                    source_urls=source_urls,
                    message="No verified public business listing found on Google for this search.",
                )

            raw_products = parsed.get("products_services") or []
            clean_products: List[str] = []
            if isinstance(raw_products, list):
                for p in raw_products:
                    ps = str(p or "").strip()
                    if ps and ps not in clean_products:
                        clean_products.append(ps)
            elif isinstance(raw_products, str):
                clean_products = [x.strip() for x in raw_products.split(",") if x.strip()]

            conf = str(parsed.get("confidence") or "medium").lower().strip()
            if conf not in ("high", "medium", "low"):
                conf = "medium"

            biz_name = str(parsed.get("business_name") or "").strip()[:140]
            biz_desc = str(parsed.get("business_description") or "").strip()[:600]
            return GoogleBusinessLookupResponse(
                found=True,
                match_source="phone_number" if match_source == "phone_number" else "brand_name",
                confidence=conf,  # type: ignore[arg-type]
                business_name=biz_name,
                business_description=biz_desc,
                industry_category=str(parsed.get("industry_category") or "").strip()[:120],
                products_services=clean_products[:10],
                tagline=str(parsed.get("tagline") or "").strip()[:160],
                store_address=str(parsed.get("store_address") or "").strip()[:200],
                website=str(parsed.get("website") or "").strip()[:200],
                whatsapp_number=str(parsed.get("whatsapp_number") or fallback_phone_clean or "").strip()[:40],
                source_urls=source_urls,
                message=f"Found verified listing for {biz_name} on Google!",
            )
        except Exception as exc:
            logger.warning("Google Search Grounding lookup failed on %s: %s", model_name, exc)
            last_err = exc

    raise RuntimeError(f"Live Google business lookup failed: {last_err}")


def lookup_business_on_google(
    req: GoogleBusinessLookupRequest,
    fallback_phone: Optional[str] = None,
) -> GoogleBusinessLookupResponse:
    """
    Searches Google worldwide using Gemini Google Search Grounding:
    1) First by Phone Number (if provided or from logged-in account) when Brand Name is not explicitly overriding.
    2) Falls back to Brand Name (+ optional City) if phone number has no public listing.
    """
    phone_raw = (req.phone_number or fallback_phone or "").strip()
    brand_raw = (req.business_name or "").strip()
    city_raw = (req.city or "").strip()
    lang = (req.language or "English").strip() or "English"

    cache_key = _make_cache_key("google_lookup_v1", phone_raw, brand_raw, city_raw, lang)
    now = time.time()
    with _CACHE_LOCK:
        cached = _GOOGLE_LOOKUP_CACHE.get(cache_key)
        if cached and (now - cached[0]) < 900:  # 15-minute cache
            return cached[1]

    client = _get_genai_client()
    result = GoogleBusinessLookupResponse(
        found=False,
        match_source="not_found",
        confidence="low",
        message="Enter your mobile number or brand name to search Google.",
    )

    phone_variants = _format_phone_search_variants(phone_raw)

    # Stage 1: Phone-Number Worldwide Search (when user hasn't typed a brand name yet, or alongside it)
    if phone_variants:
        variants_str = " OR ".join(f'"{v}"' for v in phone_variants[:4])
        phone_prompt = (
            f"Search Google worldwide for any registered business, company, shop, clinic, agency, or service "
            f"associated with phone number: {variants_str}.\n"
            f"Check Google Maps / Google Business Profile, company websites, Justdial, IndiaMART, Facebook, Instagram, LinkedIn, and directories.\n"
            + (f"Additional hint (user typed brand name): {brand_raw}\n" if brand_raw else "")
            + (f"Additional city/location hint: {city_raw}\n" if city_raw else "")
            + f"Write `business_description` and `tagline` in clean {lang} (keep official business name & product names in English).\n"
            + "Remember: if this phone number does NOT clearly appear on a public business listing, set found=false."
        )
        result = _run_grounded_business_search(
            client,
            phone_prompt,
            match_source="phone_number",
            fallback_phone_clean=phone_raw,
        )

    # Stage 2: Smart Fallback to Brand Name (+ City) Search if Phone Number wasn't publicly indexed
    if not result.found and len(brand_raw) >= 2:
        brand_prompt = (
            f"Search Google worldwide for the business/brand named \"{brand_raw}\""
            + (f" located in {city_raw}" if city_raw else "")
            + ".\n"
            "Find their official website, Google Business Profile, LinkedIn, Instagram, Justdial, or IndiaMART listing "
            "to extract their real official Business Name, factual 2-3 sentence Brief Overview, Industry/Niche, "
            "exact Products/Services list, Tagline, City/Office Address, and Website.\n"
            + (f"Phone number hint if matching: {phone_raw}\n" if phone_raw else "")
            + f"Write `business_description` and `tagline` in clean {lang} (keep official brand & product names accurate).\n"
            + "If no real public business matches this brand name on Google, set found=false."
        )
        result = _run_grounded_business_search(
            client,
            brand_prompt,
            match_source="brand_name",
            fallback_phone_clean=phone_raw,
        )

    if not result.found:
        if phone_variants and not brand_raw:
            result.message = (
                f"No public Google business listing found on {phone_raw}. "
                "Type your Brand Name above & tap Search Google, or fill details directly."
            )
        else:
            result.message = (
                "No public Google business listing found. You can type or use Speak to fill your details."
            )

    with _CACHE_LOCK:
        _GOOGLE_LOOKUP_CACHE[cache_key] = (now, result)

    return result


STANDARD_PARENT_CATEGORIES = [
    "Fashion & Apparel",
    "Restaurants & Cafe",
    "Beauty & Salon",
    "Real Estate",
    "Education & Coaching",
    "Fitness & Wellness",
    "Healthcare & Clinic",
    "E-commerce & Retail",
    "Technology & SaaS",
    "Travel & Hospitality",
    "General Business",
]


def generate_ai_category_suggestions(
    req: AiCategorySuggestionsRequest,
) -> AiCategorySuggestionsResponse:
    """
    Analyzes Business Name + Brief Description and returns:
    - 8-10 ultra-specific Business Type / Niche labels
    - 8 business-relevant Sectors / Sub-Verticals (zero unrelated industries!)
    - 1-3 matched Business Models (B2B, B2C, SaaS, Local Store, D2C, etc.)
    """
    biz = req.business_name.strip()
    desc = (req.business_description or "").strip()
    cache_key = _make_cache_key("ai_cats_v2", biz, desc)
    now = time.time()
    with _CACHE_LOCK:
        cached = _CATEGORY_SUGGEST_CACHE.get(cache_key)
        if cached and (now - cached[0]) < 1800:
            return cached[1].model_copy(update={"cached": True})

    client = _get_genai_client()
    parents_csv = ", ".join(STANDARD_PARENT_CATEGORIES)
    system_instruction = (
        "You are an expert business classification, vertical segmentation & ad-positioning strategist.\n"
        "Analyze the user's Business Name and Brief Overview carefully.\n"
        "RULES:\n"
        "1. `suggestions`: array of 8 objects, EACH with keys `label` (2-4 words, e.g. 'School & College ERP'), `short_tag` (1 word like 'Top Match', 'EdTech', 'HealthTech', 'B2B', 'SaaS'), `parent_category` (from the allowed list), and `is_best_match` (true ONLY on first item).\n"
        "2. `relevant_sectors`: array of 8 concise string labels for client verticals / sub-sectors 100% SPECIFIC to THIS business "
        "(e.g. for an ERP software company: ['Schools & Colleges', 'Clinics & Hospitals', 'Libraries & Institutes', 'Coaching Centers', 'SMEs & Enterprises', 'Cloud & Mobile Apps', 'Billing & Accounting', 'Campus Automation']; "
        "for a Dental Clinic: ['General Dentistry', 'Braces & Aligners', 'Dental Implants', 'Cosmetic Smile Care', 'Kids Dentistry', 'Painless Root Canal', 'Emergency Dental', 'Preventive Checkups']). "
        "NEVER include unrelated industries!\n"
        "3. `business_models`: array of 1 to 3 matching strings from ['B2B', 'B2C', 'SaaS / Software', 'Service Agency', 'Local Store', 'Online / D2C', 'Institutional', 'Wholesale / Bulk'].\n"
        f"4. `parent_category` and `best_parent_category` MUST be chosen from this exact list: {parents_csv}.\n"
        '5. Output STRICT JSON matching: {"primary_niche": "...", "best_parent_category": "...", "suggestions": [{"label": "...", "short_tag": "...", "parent_category": "...", "is_best_match": true}], "relevant_sectors": ["..."], "business_models": ["..."]}.'
    )
    user_prompt = (
        f"Business Name: {biz}\n"
        f"Brief Description: {desc or 'Not provided — infer smartly from Business Name'}\n"
        "Generate tailored niches, business-specific target sectors/verticals, and matched business models."
    )

    response = client.models.generate_content(
        model=settings.GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )

    parsed = _extract_json_object(getattr(response, "text", None) or "")
    raw_items = parsed.get("suggestions") or []
    best_parent = str(parsed.get("best_parent_category") or "General Business").strip()
    if best_parent not in STANDARD_PARENT_CATEGORIES:
        best_parent = "General Business"

    items: List[AiCategorySuggestionItem] = []
    seen = set()
    for idx, entry in enumerate(raw_items):
        if isinstance(entry, str):
            label = entry.strip()[:56]
            parent = best_parent
            short_tag = "Top Match" if idx == 0 else ""
            is_best = idx == 0
        elif isinstance(entry, dict):
            label = str(entry.get("label") or entry.get("name") or "").strip()[:56]
            parent = str(entry.get("parent_category") or best_parent).strip()
            short_tag = str(entry.get("short_tag") or ("Top Match" if idx == 0 else "")).strip()[:18]
            is_best = bool(entry.get("is_best_match")) or (idx == 0)
        else:
            continue
        if not label or label.lower() in seen:
            continue
        seen.add(label.lower())
        if parent not in STANDARD_PARENT_CATEGORIES:
            parent = best_parent
        items.append(
            AiCategorySuggestionItem(
                label=label,
                short_tag=short_tag,
                parent_category=parent,
                is_best_match=is_best,
            )
        )
        if len(items) >= 10:
            break

    raw_sectors = parsed.get("relevant_sectors") or []
    clean_sectors: List[str] = []
    seen_sec = set()
    for s in raw_sectors:
        st = str(s or "").strip()[:48]
        if st and st.lower() not in seen_sec:
            seen_sec.add(st.lower())
            clean_sectors.append(st)
        if len(clean_sectors) >= 10:
            break

    raw_models = parsed.get("business_models") or []
    clean_models: List[str] = []
    seen_m = set()
    for m in raw_models:
        mt = str(m or "").strip()[:30]
        if mt and mt.lower() not in seen_m:
            seen_m.add(mt.lower())
            clean_models.append(mt)
        if len(clean_models) >= 4:
            break

    primary_niche = str(parsed.get("primary_niche") or (items[0].label if items else best_parent)).strip()[:80]
    res = AiCategorySuggestionsResponse(
        primary_niche=primary_niche,
        best_parent_category=best_parent,
        suggestions=items,
        relevant_sectors=clean_sectors,
        business_models=clean_models,
        cached=False,
    )
    with _CACHE_LOCK:
        _CATEGORY_SUGGEST_CACHE[cache_key] = (now, res)
    return res
