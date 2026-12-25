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


def _build_banner_prompt_local(
    profile: Optional[BusinessProfile],
    req: BannerGenerateRequest,
) -> str:
    """
    Zero-API-cost agency-grade commercial banner prompt synthesizer.
    Eliminates an extra Gemini text call on every Banner/Poster generation.
    """
    brand = profile.business_name if profile else "Local Brand"
    industry = profile.industry_category if profile else "Retail & Lifestyle"
    primary = profile.primary_color if profile else "#8B5CF6"
    secondary = profile.secondary_color if profile else "#22D3EE"
    tone = profile.brand_tone if profile else "Energetic"
    audience = profile.target_audience if profile else "Modern Shoppers"
    address = profile.store_address if profile and profile.store_address else ""
    contact = profile.whatsapp_number if profile and profile.whatsapp_number else ""
    handle = profile.instagram_or_website if profile and profile.instagram_or_website else ""

    cta_parts = [p for p in [address, contact, handle] if p]
    cta_line = " • ".join(cta_parts[:2]) if cta_parts else "Visit Store or Order Today"

    return (
        f"Photorealistic, high-converting {req.aspect_ratio} commercial marketing poster for {brand} "
        f"({industry}), tailored for {audience} with a {tone.lower()} aesthetic. "
        f"Rich studio photography showcasing authentic {industry} visuals in dramatic lighting with "
        f"brand color accents {primary} and {secondary}. "
        f'Display crisp, clean, zero-typo modern typography featuring: top brand header "{brand}", '
        f'bold headline "{req.campaign_title}", standout promotional offer badge "{req.offer_text}", '
        f'and a sleek bottom CTA bar reading "{cta_line}". '
        f"Language vibe: {req.language}. "
        f"{f'Additional creative direction: {req.custom_instructions}. ' if req.custom_instructions else ''}"
        "Ultra-sharp 4K advertising layout, balanced margins, no watermarks, no garbled text."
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
    primary = profile.primary_color if profile else "#8B5CF6"
    secondary = profile.secondary_color if profile else "#22D3EE"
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
        f"{primary} and {secondary}. Smooth opening camera glide into a real, vibrant {industry} interior "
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
        "You are a world-class performance creative director for Instagram & WhatsApp marketing posters. "
        "Generate exactly 3 fresh, distinct, high-converting promotional poster ideas for TODAY'S date "
        "tailored specifically to the user's business.\n"
        "Make each of the 3 ideas clearly different in angle (e.g., 1: Offer/Sale, 2: Product/Benefit Spotlight, "
        "3: Trust/Engagement/Seasonal Hook).\n"
        'Return a JSON object with a single key "ideas": an array of 3 objects, each with:\n'
        '- "badge": Short uppercase 1-2 word tag (e.g., "FLASH SALE", "NEW DROP", "PRO TIP", "WEEKEND")\n'
        '- "title": Catchy concise poster idea title (3-5 words)\n'
        '- "summary": Crisp 1-line preview description (6-12 words)\n'
        '- "prompt": Complete, vivid, ready-to-generate AI poster instruction (20-40 words) mentioning '
        "the business name, offer/hook, visual style, lighting, and call-to-action."
    )
    user_prompt = (
        f"Today's Date: {date_key}\n"
        f"Business Name: {req.business_name or 'Local Business'}\n"
        f"Industry: {req.industry_category or 'General Business'}\n"
        f"Tagline / Core Pitch: {req.tagline or 'N/A'}\n"
        f"Target Audience: {req.target_audience or 'General Customers'}\n"
        f"City / Location: {req.store_address or 'India'}\n"
        f"Preferred Ad Language Vibe: {req.language or 'English'}\n"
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
            items.append(
                DailyPosterIdeaItem(
                    id=f"ai_{date_key}_{idx}",
                    badge=str(row.get("badge") or "AI IDEA").strip().upper()[:18],
                    title=str(row["title"]).strip()[:64],
                    summary=str(row.get("summary") or row["title"]).strip()[:110],
                    prompt=str(row["prompt"]).strip()[:420],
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
    Synthesizes the business profile and campaign details into a commercial poster prompt.
    Uses zero-cost local synthesis by default (USE_LLM_PROMPT_EXPANSION=false) to minimize
    Google AI Studio usage; set USE_LLM_PROMPT_EXPANSION=true to call Gemini text LLM first.
    """
    if not settings.USE_LLM_PROMPT_EXPANSION:
        return _build_banner_prompt_local(profile, req)

    client = _get_genai_client()
    biz_ctx = _format_business_context(profile)

    system_instruction = (
        "You are an expert Indian commercial art director creating marketing poster prompts for Ideogram v3 / Imagen. "
        "Write a single, vivid, photorealistic commercial poster prompt in English (under 170 words). "
        "Explicitly include the exact text that must appear on the poster in quotation marks: "
        "the Brand Name, the Campaign Title, and the Offer/Discount text, plus a clean bottom CTA bar. "
        "Specify studio commercial photography, brand color palette, bold modern typography hierarchy, "
        "and vibrant Indian retail aesthetics. Return ONLY the final prompt text."
    )

    user_prompt = (
        f"Business Profile:\n{biz_ctx}\n"
        f"Campaign Title: {req.campaign_title}\n"
        f"Offer/Discount: {req.offer_text}\n"
        f"Target Ad Language Vibe: {req.language}\n"
        f"Aspect Ratio: {req.aspect_ratio}\n"
        f"Extra Instructions: {req.custom_instructions or 'None'}\n"
    )

    response = client.models.generate_content(
        model=settings.GEMINI_TEXT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.7,
        ),
    )
    optimized = (response.text or "").strip()
    if not optimized:
        raise RuntimeError("Gemini returned an empty banner prompt.")
    return optimized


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
    Generates a complete, production-ready Ad Script package (Hook, 4-Beat Scenes,
    Voiceover Script, Veo Visual Prompt, Instagram Caption, and Hashtags).
    Serves from 30-minute TTL cache when identical inputs are requested.
    """
    cached = get_cached_ad_script(profile, req)
    if cached is not None:
        return cached

    client = _get_genai_client()
    biz_ctx = _format_business_context(profile)

    system_instruction = (
        "You are an award-winning Indian performance marketing copywriter and Reels director. "
        "Given a business profile and short campaign inputs, create a complete commercial ad script "
        "tailored for Instagram Reels and Google Veo video generation.\n"
        "Return a valid JSON object with these exact keys:\n"
        '- "headline": Short punchy ad headline (max 8 words)\n'
        '- "hook": Attention-grabbing opening 2-second hook line in the requested language\n'
        '- "voiceover_script": Full natural spoken voiceover script in the requested language\n'
        '- "scenes": Array of 4 objects, each with keys "time_range" (e.g. "0-2s"), '
        '"visual" (English cinematic camera/lighting direction), and "spoken_line" (line in requested language)\n'
        '- "veo_visual_prompt": A single cohesive 9:16 vertical Google Veo video generation prompt '
        "(120-160 words in English) describing all 4 beats, store setting, presenter, LED offer board, "
        "lighting, and brand colors\n"
        '- "instagram_caption": High-converting Instagram post caption with CTA in the requested language\n'
        '- "hashtags": Array of 6-8 relevant Instagram hashtags (strings starting with #)'
    )

    user_prompt = (
        f"Business Profile:\n{biz_ctx}\n"
        f"Campaign Title: {req.campaign_title}\n"
        f"Offer/Discount: {req.offer_text}\n"
        f"Target Language: {req.language}\n"
        f"Target Duration: {req.duration_seconds} seconds\n"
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
        parsed: Dict[str, Any] = json.loads(raw)
        scenes = [
            ScriptScene(
                time_range=str(s.get("time_range", "")),
                visual=str(s.get("visual", "")),
                spoken_line=str(s.get("spoken_line", "")),
            )
            for s in parsed.get("scenes", [])
            if isinstance(s, dict)
        ]
        hashtags = [str(h) for h in parsed.get("hashtags", []) if h]
        result_obj = AdScriptGenerateResponse(
            headline=str(parsed.get("headline", req.campaign_title)).strip(),
            hook=str(parsed.get("hook", "")).strip(),
            voiceover_script=str(parsed.get("voiceover_script", "")).strip(),
            scenes=scenes,
            veo_visual_prompt=str(parsed.get("veo_visual_prompt", "")).strip(),
            instagram_caption=str(parsed.get("instagram_caption", "")).strip(),
            hashtags=hashtags,
            model_used=settings.GEMINI_TEXT_MODEL,
        )
        _store_cached_ad_script(profile, req, result_obj)
        return result_obj
    except Exception as exc:
        logger.warning("Failed to parse structured ad script JSON: %s", exc)
        brand = profile.business_name if profile else "our store"
        return AdScriptGenerateResponse(
            headline=req.campaign_title,
            hook=f"{req.campaign_title} is live at {brand}!",
            voiceover_script=f"{req.campaign_title}! {req.offer_text} — visit {brand} today!",
            scenes=[
                ScriptScene(
                    time_range="0-2s",
                    visual=f"Cinematic dolly-in into {brand} storefront with warm lights.",
                    spoken_line=f"{req.campaign_title} aa gaya hai!",
                ),
                ScriptScene(
                    time_range="2-6s",
                    visual=f"Indian presenter gesturing toward bold LED board showing {req.offer_text}.",
                    spoken_line=f"Paayein {req.offer_text} sabhi collections par.",
                ),
            ],
            veo_visual_prompt=(
                f"Vertical 9:16 cinematic commercial Reel for {brand}, highlighting "
                f"{req.campaign_title} with {req.offer_text}, warm studio lighting, Indian presenter."
            ),
            instagram_caption=f"{req.campaign_title} — {req.offer_text}! Visit {brand} today.",
            hashtags=["#Sale", "#ReelsIndia", "#PromoOffer", "#ShopNow"],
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
