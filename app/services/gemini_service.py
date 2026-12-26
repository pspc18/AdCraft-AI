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

from app.config import get_settings
from app.models import BusinessProfile
from app.schemas import (
    AdScriptGenerateRequest,
    AdScriptGenerateResponse,
    BannerGenerateRequest,
    DailyPosterIdeaItem,
    DailyPosterIdeasRequest,
    DailyPosterIdeasResponse,
    OfferSuggestionItem,
    OfferSuggestionsRequest,
    OfferSuggestionsResponse,
    RefineAdScriptRequest,
    ScriptScene,
    VideoGenerateRequest,
)

logger = logging.getLogger(__name__)
settings = get_settings()

# In-memory TTL cache to avoid repeated AI Studio calls for identical requests
_SCRIPT_CACHE: Dict[str, Tuple[float, AdScriptGenerateResponse]] = {}
_OFFER_SUGGEST_CACHE: Dict[str, Tuple[float, List[OfferSuggestionItem]]] = {}
# Keyed by (user_id, date_key, business_name, industry) -> persists full calendar day
_DAILY_POSTER_IDEAS_CACHE: Dict[str, List[DailyPosterIdeaItem]] = {}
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
) -> str:
    """
    Zero-hex, deduplicated luxury commercial poster prompt fallback.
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

    return (
        f"Ultra-luxury editorial commercial advertising visual ({req.aspect_ratio}) for {brand} "
        f"in the {industry} sector, crafted for {audience} with an Apple/Vogue-caliber {tone.lower()} aesthetic. "
        f"Photorealistic hero scene with dramatic volumetric studio lighting, refined depth of field, "
        f"and harmonious color palette of {primary_name} paired with {secondary_name} accents and generous negative space. "
        f'Render ONLY the following crisp, minimal, zero-typo typography on the design: '
        f'small refined top brand mark "{brand}", bold centerpiece headline "{clean_title}", '
        f'{f"clean offer highlight badge reading \"{clean_offer}\", " if clean_offer and clean_offer.lower() != clean_title.lower() else ""}'
        f"{footer_directive}"
        f"{f'Visual mood & composition notes (DO NOT print these instructions as text): {clean_extra}. ' if clean_extra else ''}"
        f"Language vibe: {req.language}. "
        "STRICT NEGATIVE RULES: NEVER print any hexadecimal color codes or hash codes, NEVER print meta words like 'poster', 'banner', 'design a', or prompt instructions on the image, NEVER duplicate any phone number or contact text, no watermarks, no cluttered stickers, museum-grade commercial finish."
    )


def _build_video_prompt_and_script_local(
    profile: Optional[BusinessProfile],
    req: VideoGenerateRequest,
) -> Tuple[str, str]:
    """
    Zero-API-cost commercial Reel prompt & spoken script synthesizer.
    Uses user's custom spoken script if provided, otherwise crafts a crisp hook-offer-CTA line.
    """
    brand = profile.business_name if profile else "our store"
    industry = profile.industry_category if profile else "modern retail store"
    primary_name = _hex_to_color_name(profile.primary_color if profile else "#8B5CF6", "royal violet")
    secondary_name = _hex_to_color_name(profile.secondary_color if profile else "#22D3EE", "luminous cyan")
    tone = profile.brand_tone if profile else "Energetic"
    audience = profile.target_audience if profile else "young shoppers"

    existing_script = _extract_spoken_script_from_instructions(req.custom_instructions)
    if existing_script:
        spoken_script = existing_script
    elif req.language == "Hindi":
        spoken_script = f"{req.campaign_title} shuru ho gaya hai! {req.offer_text} — aaj hi {brand} par aayein!"
    elif req.language == "Hinglish":
        spoken_script = f"{req.campaign_title} is live at {brand}! Paayein {req.offer_text} — limited time offer, aaj hi visit karein!"
    else:
        spoken_script = f"{req.campaign_title} is live at {brand}! Enjoy {req.offer_text} — visit us today!"

    visual_prompt = (
        f"Cinematic {req.aspect_ratio} commercial advertisement video ({req.duration_seconds} seconds) "
        f"for {brand}, a premium {industry} business, styled with a {tone.lower()} tone and brand colors "
        f"{primary_name} and {secondary_name}. Smooth opening camera glide into a real, vibrant {industry} interior "
        f"with warm studio lighting and happy {audience} in the background. "
        f"A natural, charismatic smiling presenter looks directly into the camera with authentic hand gestures "
        f'and enthusiastically speaks: "{spoken_script}". '
        f'Behind them, a crisp illuminated in-store display cleanly shows "{brand}", "{req.campaign_title}", '
        f'and "{req.offer_text}". Crisp studio vocal audio with subtle upbeat modern commercial music. '
        f"{f'Style & direction notes: {req.custom_instructions}. ' if req.custom_instructions else ''}"
        "Photorealistic 4K commercial production, smooth steady camera, no watermarks."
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


def _format_business_context(profile: Optional[BusinessProfile]) -> str:
    if profile is None:
        return (
            "Brand Name: Local Business\n"
            "Industry: Retail / Services\n"
            "Brand Colors: #4F46E5 & #D97706\n"
            "Target Audience: General Consumers\n"
            "Brand Tone: Energetic\n"
        )
    return (
        f"Brand Name: {profile.business_name}\n"
        f"Tagline: {profile.tagline or 'N/A'}\n"
        f"Industry: {profile.industry_category}\n"
        f"Primary Color: {profile.primary_color}, Secondary Color: {profile.secondary_color}\n"
        f"Target Audience: {profile.target_audience}\n"
        f"Brand Tone: {profile.brand_tone}\n"
        f"Store Address/City: {profile.store_address or 'India'}\n"
        f"WhatsApp/Contact: {profile.whatsapp_number or 'N/A'}\n"
        f"Instagram/Website: {profile.instagram_or_website or 'N/A'}\n"
    )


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
) -> DailyPosterIdeasResponse:
    """
    Uses lightweight `gemini-3.5-flash-lite` to generate 3 fresh, date-aware AI
    poster ideas tailored to the user's business. Cached server-side per
    (user_id, date_key, business_name, industry) so Gemini is called at most
    ONCE per calendar day.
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

    client = _get_genai_client()
    system_instruction = (
        "You are a Chief Brand Strategist and Competitive Market Intelligence Director specializing in "
        "luxury & high-converting digital advertising for Indian and global businesses.\n"
        "BEFORE creating ideas, deeply analyze:\n"
        "1. The user's exact Brand Identity (name, industry niche, tagline, audience, location, language vibe).\n"
        "2. What top competitors in this exact industry are currently promoting in the market (their typical "
        "discounts, bundles, free trials, guarantees, seasonal hooks, and visual trends).\n"
        "3. What sharper, more premium, higher-converting counter-offer will make this brand stand out as the luxury category leader.\n\n"
        "Generate exactly 3 distinct, market-winning promotional poster concepts for TODAY'S date:\n"
        "- Idea 1: Competitor-beating irresistible Offer / Pricing / Deal hook\n"
        "- Idea 2: Signature Product / Flagship Benefit luxury spotlight\n"
        "- Idea 3: Authority / Social-Proof / Urgent Conversion hook tailored to today's market\n\n"
        'Return a JSON object with a single key "ideas": an array of 3 objects, each with:\n'
        '- "badge": Short uppercase 1-2 word strategic tag (e.g., "MARKET EDGE", "LUXURY HERO", "HIGH ROI", "VIP OFFER")\n'
        '- "title": Clean catchy campaign headline (3-5 words — NEVER include the words "poster" or "banner")\n'
        '- "summary": Crisp 1-line strategic angle explaining the offer/hook (7-13 words)\n'
        '- "prompt": A rich, clean creative brief (22-42 words) specifying the EXACT headline hook, winning offer, '
        "luxury visual scene/lighting, and single CTA. NEVER start with 'Design a poster' or 'Create a banner', "
        "NEVER include hex color codes (#...), and NEVER include phone numbers."
    )
    user_prompt = (
        f"Today's Date: {date_key}\n"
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
            temperature=0.85,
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
                    badge=str(row.get("badge") or "AI IDEA").strip().upper()[:18],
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


def build_banner_prompt(
    profile: Optional[BusinessProfile],
    req: BannerGenerateRequest,
) -> str:
    """
    Runs a fast Luxury Creative Director pass via `gemini-3.5-flash-lite` to:
      1. Understand the brand + competitor positioning + user's freeform prompt.
      2. Separate clean print-ready ON-IMAGE copy (short headline, subheadline,
         offer badge, CTA, single deduplicated contact footer) from visual art direction.
      3. Translate brand hex colors into natural color names so NO `#HEX` code,
         NO meta-instruction words ('poster', 'design a...'), and NO duplicate phone
         numbers ever appear on the final luxury poster.
    Falls back seamlessly to `_build_banner_prompt_local` if text LLM is unavailable.
    """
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

    try:
        client = _get_genai_client()
        system_instruction = (
            "You are an award-winning Luxury Brand Art Director (Apple, Stripe, Vogue, Nike agency level). "
            "Your job is to read the business profile and the user's raw request, deeply understand the brand "
            "and competitive market positioning, and output a STRICT JSON blueprint for an ultra-premium, "
            "agency-grade commercial advertising visual.\n\n"
            "CRITICAL ANTI-ARTIFACT RULES (MUST OBEY 100%):\n"
            "1. NEVER put meta/instruction words in ANY text field (NO 'poster', 'banner', 'design a', 'create a', 'high impact', 'SaaS pricing offer poster', 'ad layout').\n"
            "2. NEVER include any hex color codes (like #10B981 or #8B5CF6) anywhere in ANY field.\n"
            "3. Keep on-image text ultra-clean, short, punchy, and luxury-minimal (fewer words = cleaner AI typography).\n"
            "4. NEVER include phone numbers or websites inside headline, subheadline, offer_badge, or cta_button (contact goes ONLY in the single footer).\n\n"
            "Return JSON with EXACT keys:\n"
            '- "headline": Ultra-punchy 2-5 word hero headline in the requested language vibe (e.g., "SAVE 40% ON ANNUAL PLANS" or "GRAND FESTIVE EDIT")\n'
            '- "subheadline": Crisp 5-10 word benefit/value line\n'
            '- "offer_badge": Short 2-4 word pill text (e.g., "LIMITED OFFER" or "FLAT 50% OFF")\n'
            '- "cta_button": Crisp 2-3 word action button text (e.g., "BOOK FREE DEMO", "SHOP NOW", "ORDER TODAY")\n'
            '- "art_direction": Vivid 45-75 word photorealistic luxury commercial art-direction scene description '
            "(subject, luxury materials, dramatic volumetric studio lighting, composition with generous negative space "
            "for typography, editorial photography quality — ZERO hex codes and ZERO text strings inside this field)."
        )
        user_prompt = (
            f"Brand Name: {brand}\n"
            f"Industry: {industry}\n"
            f"Tagline: {tagline or 'N/A'}\n"
            f"Brand Tone: {tone}\n"
            f"Target Audience: {audience}\n"
            f"Brand Color Mood: {primary_name} and {secondary_name}\n"
            f"Aspect Ratio: {req.aspect_ratio}\n"
            f"Target Language Vibe: {req.language}\n"
            f"User Request / Prompt: {raw_brief or f'{raw_title} - {raw_offer}'}\n"
            f"Campaign Hint: {raw_title}\n"
            f"Offer Hint: {raw_offer}\n"
        )

        resp = client.models.generate_content(
            model=settings.GEMINI_TEXT_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                temperature=0.65,
            ),
        )
        spec = json.loads((resp.text or "").strip())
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
            f"Ultra-premium luxury commercial advertising creative ({req.aspect_ratio}) for {brand} ({industry}). "
            f"ART DIRECTION & VISUAL SCENE: {art_dir} "
            f"Color harmony exclusively using {primary_name} and {secondary_name} with refined metallic highlights, "
            f"editorial depth of field, dramatic rim lighting, and clean negative space for razor-sharp typography. "
            f"EXACT ON-IMAGE TYPOGRAPHY (render ONLY these crisp elements with perfect spelling, clean hierarchy, and generous margins): "
            f'1) Refined minimalist top brand header reading "{brand}". '
            f'{f"2) Sleek pill badge reading \"{offer_badge}\". " if offer_badge else ""}'
            f'3) Bold luxury centerpiece headline reading "{headline}". '
            f'{f"4) Clean supporting subheadline reading \"{subheadline}\". " if subheadline else ""}'
            f'5) High-contrast rounded CTA button reading "{cta_button}". '
            f"{footer_clause}"
            "STRICT QUALITY CONSTRAINTS: Zero hexadecimal color codes or hash codes, zero CSS/label artifacts, zero repeated phone numbers, "
            "zero prompt/meta words like 'poster' or 'design', zero gibberish letters, zero watermarks, "
            "Apple/Vogue/Stripe agency-grade luxury finish in crisp 4K."
        )
        return _HEX_PATTERN.sub("", final_prompt)
    except Exception as exc:
        logger.warning("Creative director LLM pass skipped (%s); using clean local luxury prompt.", exc)
        return _build_banner_prompt_local(profile, req)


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
) -> AdScriptGenerateResponse:
    """
    200-IQ Commercial Film Director & Performance Copywriter:
    Splits the commercial into exact 8-second Veo-ready scenes (`0-8s`, `8-16s`,
    `16-24s`, `24-32s`) sharing one locked Continuity Bible so individual 8s
    clips stitch seamlessly into a single cohesive ad video.
    Serves from 30-minute TTL cache when identical inputs are requested.
    """
    cached = get_cached_ad_script(profile, req)
    if cached is not None:
        return cached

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

    style_directives = {
        "ugc_voiceover": (
            "AD STYLE — UGC PRESENTER + SYNCHRONIZED VOICEOVER (proven high-trust creator format): "
            "Feature ONE charismatic, natural Indian creator/founder standing inside a bright, authentic real-world "
            f"{industry} studio/storefront looking directly into the camera lens with expressive hand gestures, genuine smile, "
            "warm natural daylight + subtle brand-colored bokeh, speaking directly to the viewer with crisp lip-sync and upbeat background music."
        ),
        "host_product": (
            "AD STYLE — CONFIDENT HOST + CINEMATIC PRODUCT SHOWCASE (proven hybrid conversion format): "
            f"Open with a sharp, confident Indian brand host inside a sleek {industry} showroom introducing the story, "
            "then cut seamlessly into jaw-dropping slow-motion 360-degree macro studio close-ups of the hero product/service "
            "under dramatic studio rim lighting, showing real craftsmanship and tangible results before closing with the host's confident CTA."
        ),
        "pure_cinematic": (
            "AD STYLE — PURE CINEMATIC COMMERCIAL FILM (Apple/Nike/luxury TVC caliber — ZERO talking presenter on camera!): "
            f"100% breathtaking commercial cinematography for {industry}: sweeping slow-motion architectural/studio camera dollies, "
            "luminous rim light sweeps, ultra-sharp macro hero product/experience shots, stylized match-cuts, and a deep resonant "
            "commercial voiceover narrator over lush cinematic sound design and swelling modern score."
        ),
    }
    chosen_style_brief = style_directives.get(req.ad_style, style_directives["ugc_voiceover"])

    system_instruction = (
        "You are an elite, award-winning Indian & Global Commercial Ad Film Director (Ogilvy / Cred / Zomato / Apple caliber) "
        "writing ORIGINAL, high-retention multi-scene 9:16 video ads engineered for 8-second AI video clips (Google Veo 3) "
        "that will be stitched into ONE continuous, jaw-dropping commercial.\n\n"
        "NON-NEGOTIABLE 200-IQ QUALITY RULES (VIOLATING ANY RULE = REJECTED):\n"
        "1. ZERO DEAD SILENCE — FULL 7+ SECONDS OF CONTINUOUS SPEECH PER 8s CLIP:\n"
        "   - Every single 8-second scene MUST contain STRICTLY 23 to 28 natural spoken words (approximately 7.0 to 7.6 seconds "
        "of continuous energetic human delivery, leaving only 0.4s for a crisp breath/cut).\n"
        "   - NEVER write short 10–15 word lines that finish in 4 seconds and leave awkward silence!\n"
        "2. CONTINUOUS UNBROKEN HUMAN CONVERSATION (NO REPETITIVE MINI-ADS & NEVER SPEAK THE CAMPAIGN TITLE!):\n"
        "   - NEVER read the Campaign Title, form heading, or generic label out loud (for example NEVER say 'Limited Flash Offer is live!' "
        "or 'How X Solves Daily Hassles').\n"
        "   - Write ONE continuous, fluid human story/conversation split smoothly across the scenes so Scene 1 flows directly into "
        "Scene 2's exact sentence/thought, and Scene 2 flows directly into Scene 3 — zero resets, zero repeating the brand name in every scene.\n"
        "3. BANNED GENERIC AI CLICHÉS (STRICTLY FORBIDDEN — NEVER USE THESE PHRASES OR THEIR HINDI/HINGLISH EQUIVALENTS):\n"
        "   - BANNED: 'Stop scrolling', 'Wait a second', 'Are you tired of', 'Limited time offer', 'Visit us today', "
        "'Don't miss out', 'Unlock the power', 'Game changer', 'Elevate your', 'Best in town', 'Aaj hi aayein', 'Offer is live'.\n"
        "   - Instead, open with a hyper-specific real-world Indian/customer scene, a sharp contrarian truth, a relatable micro-story, "
        "or a bold competitor comparison that makes the viewer think 'Wait — this is literally about ME!'\n"
        "4. LOCKED CONTINUITY BIBLE (ZERO HEX CODES):\n"
        "   - Lock ONE consistent protagonist/presenter (exact age, expression, wardrobe, setting, cinematic lighting, and natural "
        "color names — NEVER hex codes like #8B5CF6) across all scenes so stitching clips looks like ONE real commercial shoot.\n"
        "5. CONTINUOUS SPEECH VEO CLIP DIRECTIVE:\n"
        "   - In every scene's 'veo_clip_prompt' (90-120 words in English), explicitly direct: 'The presenter starts speaking at 0.2s "
        "and delivers the full quoted dialogue continuously through 7.6s with natural expressive lip-sync, authentic hand gestures, "
        "and zero silent pauses.' Always weave in the continuity_bible and exact quoted spoken_line.\n\n"
        f"Structure EXACTLY {num_clips} continuous 8-second scenes ({', '.join(time_ranges)}):\n"
        "- If 1 scene: Contrarian/Relatable Hook + Concrete Proof + Sharp CTA in 24-28 words.\n"
        "- If 2 scenes: S1 (0-8s) Relatable Hook + Tension Bridge -> S2 (8-16s) Concrete Solution + Brand Payoff + Sharp CTA.\n"
        "- If 3 scenes: S1 (0-8s) Raw Relatable/Contrarian Hook (zero brand dump!) -> S2 (8-16s) Seamless Shift + Live Proof/Transformation with Brand -> S3 (16-24s) Competitor-Beating Offer + High-Status Payoff & Direct CTA.\n"
        "- If 4 scenes: S1 Hook -> S2 Pain/Competitor Flaw -> S3 Transformation & Proof -> S4 Irresistible Offer & CTA.\n\n"
        "Return a valid JSON object with these EXACT keys:\n"
        '- "headline": Short punchy internal campaign label (3-6 words, NOT spoken verbatim)\n'
        '- "hook": The opening scroll-stopping first sentence of Scene 1 in the requested language\n'
        '- "alt_hooks": Array of 3 bold, completely different anti-cliché alternate opening hooks (each 23-28 words so swapping into Scene 1 keeps full 7s pacing!)\n'
        '- "strategic_edge": 1 sharp sentence explaining WHY this creative angle beats typical competitors in this industry\n'
        '- "hook_psychology": Short 2-4 word label of the psychological trigger used (e.g., "Contrarian Truth + Loss Aversion", "Relatable POV Micro-Story")\n'
        '- "continuity_bible": 1 crisp paragraph (30-45 words in English) locking presenter look, outfit, environment, camera lens, and color harmony (ZERO hex codes)\n'
        '- "voiceover_script": The full unbroken spoken monologue combining all scenes seamlessly in the requested language\n'
        f'- "scenes": Array of EXACTLY {num_clips} objects, each with:\n'
        '    - "scene_number": 1-based integer\n'
        '    - "time_range": exact 8s window ("0-8s", "8-16s", etc.)\n'
        '    - "role": Short uppercase cinematic beat (e.g., "PATTERN INTERRUPT", "LIVE PROOF BRIDGE", "COMPETITOR KNOCKOUT CTA")\n'
        '    - "visual": Vivid English director shot description (20-35 words, specific action/props/camera movement, ZERO hex codes)\n'
        '    - "spoken_line": Continuous, natural 23-28 word human spoken line (~7.2s delivery) in the requested language — ZERO campaign title reading, ZERO clichés!\n'
        '    - "on_screen_text": Crisp 2-4 word high-impact visual super (NOT repeating the full sentence)\n'
        '    - "audio_cue": Specific SFX + music evolution cue (e.g., "Crisp receipt-tear SFX into warm rhythmic bass groove")\n'
        '    - "veo_clip_prompt": Standalone 8s Google Veo prompt with continuity_bible, continuous 0.2s-7.6s natural lip-sync delivery directive, and exact quoted spoken_line (ZERO hex codes)\n'
        '- "veo_visual_prompt": Master 9:16 commercial visual summary across all scenes (120-160 words, ZERO hex codes)\n'
        '- "instagram_caption": High-converting native Instagram caption with strong CTA in the requested language\n'
        '- "hashtags": Array of 6-8 targeted niche hashtags starting with #'
    )

    user_prompt = (
        f"Brand Name: {brand}\n"
        f"Industry Niche: {industry}\n"
        f"Tagline / Core Value: {tagline}\n"
        f"Brand Color Mood: {primary_name} and {secondary_name}\n"
        f"Brand Tone: {tone}\n"
        f"Target Audience: {audience}\n"
        f"Location/Market: {city}\n"
        f"Selected Commercial Video Style: {chosen_style_brief}\n"
        f"Product / Campaign Context (DO NOT read this label verbatim as speech!): {req.campaign_title}\n"
        f"Key Offer / Benefit to weave in naturally: {req.offer_text}\n"
        f"Target Spoken Language: {req.language}\n"
        f"Required Structure: EXACTLY {num_clips} continuous 8-second clips ({total_duration}s total), EACH clip with 23-28 spoken words (~7.2s continuous voiceover)\n"
        f"User Prompt / Idea: {_strip_hex_and_meta(req.custom_instructions) or 'Craft the highest-converting commercial script tailored specifically to this business category and style.'}\n"
    )

    response = client.models.generate_content(
        model=settings.GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.82,
        ),
    )

    raw = (response.text or "").strip()
    try:
        parsed: Dict[str, Any] = json.loads(raw)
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
                    f"Vertical 9:16 8-second commercial shot ({tr}) for {brand}. {continuity} {visual} "
                    f'The presenter starts speaking at 0.2s and speaks continuously through 7.6s with natural lip-sync and zero silent pauses: "{spoken}". '
                    f"Color harmony of {primary_name} and {secondary_name}, crisp 4K cinema finish."
                )
            elif "0.2s" not in clip_prompt and "continuously" not in clip_prompt.lower():
                clip_prompt = (
                    f"{clip_prompt} The presenter speaks continuously from 0.2s to 7.6s with lively natural lip-sync and zero awkward silent gaps."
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
        hook_psychology = str(parsed.get("hook_psychology") or "").strip()[:60]
        combined_vo = str(parsed.get("voiceover_script") or "").strip()
        if not combined_vo and scenes:
            combined_vo = " ".join(sc.spoken_line for sc in scenes if sc.spoken_line).strip()

        result_obj = AdScriptGenerateResponse(
            headline=str(parsed.get("headline", req.campaign_title)).strip(),
            hook=str(parsed.get("hook") or (scenes[0].spoken_line if scenes else "")).strip(),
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
        )
        _store_cached_ad_script(profile, req, result_obj)
        return result_obj
    except Exception as exc:
        logger.warning("Failed to parse structured ad script JSON: %s", exc)
        fallback_scenes = [
            ScriptScene(
                scene_number=1,
                time_range="0-8s",
                role="PATTERN INTERRUPT",
                visual=f"Tight handheld 9:16 shot inside a real workspace as an expressive Indian presenter looks straight into the lens with {primary_name} rim lighting.",
                spoken_line=f"Har mahine wahi purani galti karke apna time aur paisa kyun barbaad karna jab log aapse aage nikal chuke hain, aur ek simple shift se sab kuch effortless ho sakta hai?",
                on_screen_text="STILL DOING IT OLD WAY?",
                audio_cue="Crisp snap SFX into rhythmic modern beat",
                veo_clip_prompt=f"9:16 8s commercial shot for {brand}. Expressive Indian presenter speaks continuously from 0.2s to 7.6s with lively hand gestures, {primary_name} and {secondary_name} studio lighting, zero silent pauses.",
            ),
            ScriptScene(
                scene_number=2,
                time_range="8-16s",
                role="LIVE PROOF BRIDGE",
                visual=f"Smooth match-cut close-up revealing {brand}'s real product experience in action while the same presenter smiles confidently in matching wardrobe and lighting.",
                spoken_line=f"Isiliye smart customers ab seedha {brand} par shift ho rahe hain, jahan aapko bina kisi hidden jhanjhat ke fast results, clean quality aur full peace of mind milta hai.",
                on_screen_text=f"SWITCH TO {brand.upper()[:18]}",
                audio_cue="Smooth whoosh transition with warm bass pulse",
                veo_clip_prompt=f"9:16 8s match-cut shot for {brand} keeping identical presenter and {primary_name} lighting, speaking continuously from 0.2s to 7.6s with natural lip-sync.",
            ),
            ScriptScene(
                scene_number=3,
                time_range="16-24s",
                role="COMPETITOR KNOCKOUT CTA",
                visual=f"Dynamic push-in on the confident presenter holding up the flagship offer card with clean {secondary_name} accent glow and warm smile.",
                spoken_line=f"Aur is hafte {req.offer_text} ke saath shuruat karna aur bhi aasaan hai, to abhi message karo ya link par tap karke apna personal experience khud book kar lo!",
                on_screen_text=req.offer_text[:34],
                audio_cue="Upbeat riser ending on crisp signature chime",
                veo_clip_prompt=f"9:16 8s closing commercial shot for {brand} with identical presenter speaking continuously 0.2s to 7.6s, ending on confident smile.",
            ),
        ][:num_clips]
        return AdScriptGenerateResponse(
            headline=req.campaign_title,
            hook=fallback_scenes[0].spoken_line,
            alt_hooks=[
                f"Sach batao — kya aap abhi bhi wahi purana slow tarika chala rahe ho jab smart log {brand} se apna kaam aadhe time mein khatam kar rahe hain?",
                f"Market mein sab bade daave karte hain par result kahan hai? Ek baar {brand} ka real experience dekh lo, phir khud farq samajh aa jayega!",
                f"Jo log har baar sasta option chun kar pachtate hain, unke liye {brand} ne laya hai ek aisa smart upgrade jo pehle din se value dikhata hai!",
            ],
            strategic_edge=f"Replaces generic discount shouting with a relatable real-life pain point + seamless proof story tailored specifically for {brand}'s audience.",
            hook_psychology="Relatable Pain + Contrarian Shift",
            continuity_bible=f"Same charismatic Indian presenter in crisp smart-casual attire inside a modern {brand} studio with {primary_name} and {secondary_name} cinematic lighting across every 8-second shot.",
            clip_duration_seconds=8,
            voiceover_script=" ".join(s.spoken_line for s in fallback_scenes),
            scenes=fallback_scenes,
            veo_visual_prompt=(
                f"Vertical 9:16 cinematic commercial Reel for {brand} with continuous energetic natural lip-sync speech, "
                f"{primary_name} and {secondary_name} lighting, seamless multi-scene flow."
            ),
            instagram_caption=f"Upgrade your everyday experience with {brand} — {req.offer_text}. DM or tap the link to get started!",
            hashtags=["#SmartUpgrade", "#ReelsIndia", "#BrandStory", "#BusinessGrowth"],
            model_used=settings.GEMINI_TEXT_MODEL,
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
) -> Tuple[str, str]:
    """
    Crafts a commercial video prompt + voiceover script.
    Uses zero-cost local synthesis by default (USE_LLM_PROMPT_EXPANSION=false) so each
    video generation consumes only 1 AI Studio call instead of 2.
    """
    if not settings.USE_LLM_PROMPT_EXPANSION:
        return _build_video_prompt_and_script_local(profile, req)

    client = _get_genai_client()
    biz_ctx = _format_business_context(profile)

    system_instruction = (
        "You are a senior Indian TVC & Instagram Reels commercial director writing prompts for Google Veo 3 (with native synchronized speech & audio). "
        "Even when the user provides only a short title and offer, automatically expand it into a photorealistic, agency-grade commercial ad.\n"
        "Output a JSON object with exactly two keys:\n"
        '1. "visual_prompt": A vivid, cohesive 9:16 vertical commercial video prompt in English (140-180 words) featuring:\n'
        "   - Opening establishing camera dolly into the brand's real-world Indian storefront/interior matching its industry, warm commercial lighting.\n"
        "   - A charismatic, natural, smiling Indian presenter standing inside the store looking directly into the camera with natural hand gestures, "
        'speaking the exact short spoken dialogue in quotes (e.g., The presenter enthusiastically says: "<spoken dialogue in the requested language>").\n'
        "   - Behind the presenter, a bright pop-art in-store LED display screen boldly displaying the Brand Name, Campaign Title, and exact Offer/Discount text.\n"
        "   - Quick cut to happy Indian shoppers matching the target audience browsing products, with crisp studio vocal audio and upbeat modern commercial background music.\n"
        "   Always weave in the brand's primary/secondary colors, tone, and any custom notes.\n"
        '2. "voiceover_script": The exact punchy spoken presenter script (15-25 words, ideal for an 8-second Reel) '
        "in the requested language (Hindi, Hinglish, or English) with Hook -> Offer -> CTA."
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
            temperature=0.7,
        ),
    )

    raw = (response.text or "").strip()
    try:
        parsed: Dict[str, str] = json.loads(raw)
        visual_prompt = parsed["visual_prompt"].strip()
        voiceover_script = parsed["voiceover_script"].strip()
    except Exception as exc:
        logger.warning("Failed to parse Gemini JSON for video prompt: %s | raw=%s", exc, raw)
        visual_prompt = (
            f"Vertical 9:16 cinematic Instagram Reel ad for {profile.business_name if profile else 'a modern brand'}, "
            f"highlighting {req.campaign_title} with {req.offer_text}, vibrant studio lighting, dynamic camera motion."
        )
        voiceover_script = (
            f"{req.campaign_title}! {req.offer_text} — visit {profile.business_name if profile else 'us'} today!"
        )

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
