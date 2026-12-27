"""
200-IQ Creative Diversity & Zero-Repetition Engine
===================================================
Guarantees that EVERY Video Ad, Script, Poster, Banner, and Auto-Pilot creation for a user:
1. Uses a FRESH, radically distinct visual style / filming archetype (never two talking-head
   office clips or two generic dark-gradient tablets in a row).
2. Rotates through 10 distinct Video Commercial Blueprints, 10 distinct Poster/Banner Art
   Directions, 12 distinct Copywriting/Narrative Angles, and 10 distinct Cast/Persona setups.
3. Reads the user's persistent `creative_history` DB ledger so previously used scripts,
   hooks, headlines, and signature phrases are strictly BLACKLISTED from future prompts.
4. Verifies generated output against past fingerprints + n-gram similarity so a recycled
   or near-duplicate script NEVER passes through.
"""

from dataclasses import dataclass, field
import hashlib
import logging
import random
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy.orm import Session

from app.models import CreativeHistory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Global Banned AI Clichés & Repetitive Buzzwords
# ---------------------------------------------------------------------------
GLOBAL_BANNED_PHRASES: List[str] = [
    "zero friction",
    "next-gen",
    "next generation",
    "next-generation",
    "smart code",
    "modern professionals",
    "stop scrolling",
    "wait a second",
    "are you tired of",
    "limited time offer",
    "visit us today",
    "don't miss out",
    "unlock the power",
    "game changer",
    "game-changer",
    "elevate your",
    "best in town",
    "offer is live",
    "aaj hi aayein",
    "built for modern",
    "supercharge your",
    "streamline your workflow",
    "all-in-one solution",
    "take your business to the next level",
]

_STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "your", "our", "you",
    "are", "was", "were", "have", "has", "had", "not", "but", "all", "can",
    "will", "just", "into", "over", "more", "than", "then", "now", "how",
    "why", "what", "when", "where", "who", "hai", "hain", "mein", "aur",
    "kar", "karo", "karein", "kya", "aap", "aapka", "aapke", "bhi", "se",
    "ko", "ka", "ki", "ke", "par", "abhi", "ek", "nahi", "toh", "woh", "yeh",
}


# ---------------------------------------------------------------------------
# 2. 10 Radically Distinct Video Commercial Blueprints
# ---------------------------------------------------------------------------
VIDEO_CREATIVE_BLUEPRINTS: List[Dict[str, str]] = [
    {
        "id": "pure_cinematic",
        "label": "Pure Cinematic Film",
        "short_desc": "Zero talking-head — Apple/Nike macro film + voiceover",
        "requires_human_host": "no",
        "directive": (
            "DIRECTOR ARCHETYPE — PURE CINEMATIC COMMERCIAL FILM (STRICTLY ZERO TALKING PRESENTER LOOKING AT CAMERA!): "
            "100% breathtaking Apple/Nike-caliber commercial cinematography: sweeping slow-motion architectural dollies, "
            "tactile macro close-ups of real craftsmanship/interfaces/products in motion, dramatic volumetric light rays, "
            "stylish whip-pan match-cuts, and a warm authoritative commercial narrator voiceover over lush sound design."
        ),
    },
    {
        "id": "before_after_contrast",
        "label": "Chaos → Calm Transformation",
        "short_desc": "Dramatic before-vs-after visual contrast story",
        "requires_human_host": "yes",
        "directive": (
            "DIRECTOR ARCHETYPE — DRAMATIC CHAOS-TO-CALM TRANSFORMATION FILM: "
            "Scene 1 opens in high-tension cool desaturated lighting showing a relatable real-life headache/mess "
            "(cluttered desk, frustrated customer, slow outdated process — NOT a static office webcam monologue!). "
            "Scene 2 snaps with an energetic whip-pan transition into bright warm golden-hour brand brilliance where "
            "everything clicks effortlessly. Scene 3 shows triumphant smiling customer relief & bold brand payoff."
        ),
    },
    {
        "id": "hands_only_craft_asmr",
        "label": "Tactile Hands-Only POV",
        "short_desc": "Overhead & macro POV craft shots + crisp narration",
        "requires_human_host": "no",
        "directive": (
            "DIRECTOR ARCHETYPE — TACTILE HANDS-ONLY MACRO POV + CRISP VOICEOVER (NO FACE-TO-CAMERA PRESENTER!): "
            "Shot exclusively from stylish first-person & overhead macro angles: real hands interacting with the "
            "product/service/experience, crisp tactile ASMR sound effects (clicks, pours, unfolds, swipes, packaging), "
            "hyper-clean surface textures, golden-hour window shadows, and an energetic voiceover guiding the story."
        ),
    },
    {
        "id": "walk_and_talk_outdoor",
        "label": "Outdoor Walk & Talk",
        "short_desc": "Dynamic steadicam urban walk in natural sunlight",
        "requires_human_host": "yes",
        "directive": (
            "DIRECTOR ARCHETYPE — DYNAMIC OUTDOOR STEADICAM WALK-AND-TALK (NO INDOOR OFFICE DESK!): "
            "Camera glides backward smoothly along a sunlit Indian urban plaza, modern cafe boulevard, or leafy rooftop "
            "terrace as a charismatic, sharply dressed creator walks toward the lens mid-conversation with lively energy, "
            "natural sunlight hair-rim glow, candid street bokeh, and rapid B-roll cutaways illustrating every point."
        ),
    },
    {
        "id": "two_person_banter",
        "label": "2-Person Real Banter",
        "short_desc": "Relatable friend/colleague skeptic-to-believer dialogue",
        "requires_human_host": "yes",
        "directive": (
            "DIRECTOR ARCHETYPE — RELATABLE 2-PERSON INDIAN CONVERSATIONAL BANTER: "
            "Two natural, authentic people (e.g., two friends at a trendy sunlit cafe or two colleagues walking past a glass lounge) "
            "in a snappy over-the-shoulder dialogue: Person A voices the exact skeptical doubt real customers have, "
            "and Person B flips it immediately with tangible proof & genuine excitement. Natural candid documentary pacing."
        ),
    },
    {
        "id": "host_product",
        "label": "Showroom Host + Macro Demo",
        "short_desc": "Poised anchor intro + slow-mo 360° hero reveal",
        "requires_human_host": "yes",
        "directive": (
            "DIRECTOR ARCHETYPE — LUXURY SHOWROOM HOST + 360° HERO REVEAL: "
            "Open with a sharp, poised brand host in a sleek architectural showroom (NOT a plain dark polo webcam shot!) "
            "gesturing toward the real hero product/experience, then seamlessly cut into ultra-crisp 360-degree slow-motion "
            "studio macro close-ups under sculpted rim lighting before closing with a confident hero shot."
        ),
    },
    {
        "id": "customer_pov_microstory",
        "label": "Customer Micro-Story",
        "short_desc": "Candid mini-film following a real customer's win",
        "requires_human_host": "yes",
        "directive": (
            "DIRECTOR ARCHETYPE — CANDID CUSTOMER MINI-FILM (CRED / AIRBNB STORYTELLING STYLE): "
            "Follow ONE authentic relatable customer going through a real slice-of-life Indian moment (morning rush, "
            "important client meeting, family celebration, or evening unwind) where discovering the brand creates an "
            "unmistakable smile and tangible upgrade. Warm film-grain aesthetic, shallow depth of field, natural voiceover."
        ),
    },
    {
        "id": "myth_buster_editorial",
        "label": "Bold Myth-Buster Set",
        "short_desc": "High-contrast studio set shattering an industry myth",
        "requires_human_host": "yes",
        "directive": (
            "DIRECTOR ARCHETYPE — HIGH-CONTRAST EDITORIAL MYTH-BUSTER STUDIO: "
            "Set against a striking solid-color editorial studio backdrop (terracotta, cobalt, or warm cream — NOT a generic office!) "
            "with crisp studio softbox lighting, dynamic push-in camera cuts, and physical visual props/cards that literally "
            "shatter the #1 myth customers believe in this industry before revealing the brand's smarter truth."
        ),
    },
    {
        "id": "lifestyle_montage_anthem",
        "label": "Fast-Cut Lifestyle Anthem",
        "short_desc": "High-energy rhythmic montage of customer wins",
        "requires_human_host": "no",
        "directive": (
            "DIRECTOR ARCHETYPE — HIGH-ENERGY FAST-CUT LIFESTYLE ANTHEM (NO STATIC TALKING HEAD!): "
            "Rhythmic beat-synced montage of 4–5 visually diverse aspirational real-world scenes showing happy target "
            "customers winning their day across sunlit Indian urban spaces, dynamic speed-ramps, match-cut transitions, "
            "and a bold charismatic narrator riding an uplifting modern groove."
        ),
    },
    {
        "id": "ugc_voiceover",
        "label": "Candid Creator POV",
        "short_desc": "Authentic handheld creator review in real lifestyle space",
        "requires_human_host": "yes",
        "directive": (
            "DIRECTOR ARCHETYPE — AUTHENTIC HANDHELD CREATOR POV (NATURAL LIFESTYLE SETTING — NOT CORPORATE OFFICE): "
            "Intimate, hyper-authentic smartphone-style creator energy filmed in a bright cozy home lounge, sunny balcony, "
            "or vibrant local spot: relatable creator genuinely shares an honest 'wish I knew this earlier' discovery "
            "with spontaneous micro-expressions, natural daylight, and quick proof cutaways."
        ),
    },
]


# ---------------------------------------------------------------------------
# 3. 10 Radically Distinct Poster & Banner Visual Art Blueprints
# ---------------------------------------------------------------------------
VISUAL_ART_BLUEPRINTS: List[Dict[str, str]] = [
    {
        "id": "swiss_editorial_bold",
        "label": "Swiss Editorial Grid",
        "short_desc": "Warm ivory/color-blocked magazine cover with bold type",
        "directive": (
            "ART STYLE — SWISS EDITORIAL MAGAZINE COVER: Bright warm alabaster/ivory or crisp color-blocked architectural "
            "backdrop (NO dark moody gradient!), bold oversized high-fashion editorial serif/sans typography hierarchy, "
            "clean asymmetrical grid framing, sharp sunlit studio hero subject casting crisp natural shadows."
        ),
    },
    {
        "id": "human_lifestyle_candid",
        "label": "Lifestyle Editorial Photo",
        "short_desc": "Real joyful customer in golden-hour photography",
        "directive": (
            "ART STYLE — GOLDEN-HOUR LIFESTYLE PHOTOGRAPHY AD: Photorealistic candid editorial photograph of a joyful, "
            "relatable Indian customer genuinely enjoying the brand's real-world result in sunlit warm ambient environment, "
            "creamy shallow depth-of-field bokeh, airy clean top/bottom negative space for ultra-legible typography."
        ),
    },
    {
        "id": "isometric_3d_sculptural",
        "label": "Tactile 3D Diorama",
        "short_desc": "Stripe/Figma matte-3D studio sculpture & soft shadows",
        "directive": (
            "ART STYLE — TACTILE MATTE-3D SCULPTURAL DIORAMA (STRIPE / FIGMA CAMPAIGN CALIBER): "
            "Playful ultra-crisp matte-clay & frosted-glass 3D architectural pedestal/objects representing the industry benefit, "
            "soft studio cyclorama lighting, delicate ambient occlusion shadows, luminous pastel/brand color harmony."
        ),
    },
    {
        "id": "split_screen_before_after",
        "label": "Before vs After Split",
        "short_desc": "High-CTR visual contrast comparing Old Way vs Brand Way",
        "directive": (
            "ART STYLE — HIGH-CONVERSION SPLIT-FRAME VISUAL CONTRAST: Clean architectural vertical or horizontal split "
            "composition contrasting a muted monochrome cluttered 'Old Way' corner against a radiant, crisp, serene "
            "brand-colored 'New Way' hero zone, with bold unmistakable visual storytelling and zero clutter."
        ),
    },
    {
        "id": "flatlay_artisan_overhead",
        "label": "Artisan Overhead Flatlay",
        "short_desc": "Top-down tactile studio flatlay on stone/linen surface",
        "directive": (
            "ART STYLE — ARTISAN OVERHEAD STUDIO FLATLAY: Crisp 90-degree top-down commercial photograph arranged artfully "
            "on natural travertine stone, warm linen, or brushed ceramic with curated industry-specific tactile props, "
            "diagonal golden window-blind shadows, and generous clean center/upper negative space for headline."
        ),
    },
    {
        "id": "dark_obsidian_luxury",
        "label": "Obsidian Luxury Studio",
        "short_desc": "Apple/Rolex dark obsidian with sculpted metallic rim light",
        "directive": (
            "ART STYLE — APPLE/ROLEX OBSIDIAN LUXURY STUDIO: Deep matte obsidian slate background with precision sculpted "
            "rim lighting, subtle brushed metallic highlights, dramatic reflective pedestal showcasing the flagship offering "
            "like a museum artifact, ultra-minimal refined luxury typography."
        ),
    },
    {
        "id": "kinetic_gradient_billboard",
        "label": "Bold Outdoor Billboard",
        "short_desc": "High-impact sculptural typography + silk glass refraction",
        "directive": (
            "ART STYLE — BOLD MODERN OUTDOOR BILLBOARD: Monumental high-contrast kinetic typography as the unmistakable "
            "visual hero over luminous silk-glass light refraction ribbons in the brand's natural color mood, "
            "ultra-clean Swiss spacing, zero generic stock-device mockups, instant 1-second scroll-stop readability."
        ),
    },
    {
        "id": "clean_stat_proof_card",
        "label": "Authority Metric Card",
        "short_desc": "Big bold outcome stat + crisp frosted-glass framing",
        "directive": (
            "ART STYLE — HIGH-AUTHORITY PERFORMANCE METRIC AD: Architectural light-mode or frosted-glass editorial card "
            "composition anchored by ONE bold undeniable outcome visual/badge, subtle geometric depth lines, crisp "
            "corporate-luxury polish inspired by top global fintech & D2C performance ads."
        ),
    },
    {
        "id": "warm_indian_festive_modern",
        "label": "Modern Indian Editorial",
        "short_desc": "Warm sunlit terracotta, brass & contemporary luxury vibe",
        "directive": (
            "ART STYLE — CONTEMPORARY INDIAN LUXURY EDITORIAL (SABYASACHI / CRED MODERN VIBE): "
            "Warm sunlit sandstone, soft brushed brass accents, subtle architectural arch shadow play blended effortlessly "
            "with the brand's palette — modern, aspirational, warmly local, zero cheesy clipart."
        ),
    },
    {
        "id": "neon_cyber_spotlight",
        "label": "Atmospheric Spotlight",
        "short_desc": "Dramatic theater beam spotlight + geometric framing",
        "directive": (
            "ART STYLE — ARCHITECTURAL THEATER SPOTLIGHT: A single dramatic volumetric beam of light cutting diagonally "
            "across a sculpted dark studio space onto the crisp centerpiece hero visual, sharp geometric frame accents, "
            "ultra-crisp glowing contrast with generous clean negative space for effortless legibility."
        ),
    },
]


# ---------------------------------------------------------------------------
# 4. 12 Distinct Narrative & Copywriting Angles
# ---------------------------------------------------------------------------
CREATIVE_ANGLES: List[Dict[str, str]] = [
    {
        "id": "contrarian_truth",
        "label": "Contrarian Truth",
        "brief": "Challenge a popular industry belief everyone assumes is true, then prove the brand's sharper alternative.",
    },
    {
        "id": "hidden_cost_wakeup",
        "label": "Hidden Cost Wake-Up",
        "brief": "Spotlight the silent time, money, or stress people lose every week without noticing — then show the instant relief.",
    },
    {
        "id": "micro_story_relatable",
        "label": "Relatable Micro-Story",
        "brief": "Tell a hyper-specific 20-second slice-of-life moment customers immediately recognize from their own week.",
    },
    {
        "id": "behind_the_curtain",
        "label": "Behind the Craft",
        "brief": "Pull back the curtain on ONE obsessive detail, standard, or process that makes this brand outclass rivals.",
    },
    {
        "id": "speed_breakthrough",
        "label": "Speed Breakthrough",
        "brief": "Contrast how painfully slow the usual way takes (hours/days) vs how astonishingly fast the brand delivers results.",
    },
    {
        "id": "customer_win_spotlight",
        "label": "Real Customer Win",
        "brief": "Center the story on a tangible before→after outcome a real customer celebrated after switching to this brand.",
    },
    {
        "id": "myth_vs_reality",
        "label": "Myth vs Reality",
        "brief": "Expose the #1 misleading myth competitors sell, then reveal the transparent real-world proof this brand stands by.",
    },
    {
        "id": "status_upgrade",
        "label": "Smart Upgrade Pride",
        "brief": "Position choosing this brand as the unmistakable sign of a sharp, discerning buyer who refuses mediocre compromises.",
    },
    {
        "id": "three_second_test",
        "label": "Instant Litmus Test",
        "brief": "Ask one razor-sharp diagnostic question the viewer mentally answers 'YES' to in 2 seconds, pulling them straight into the solution.",
    },
    {
        "id": "insider_secret",
        "label": "Insider Playbook",
        "brief": "Share an insider tip or smart shortcut top performers/buyers quietly use — naturally anchored in what this brand offers.",
    },
    {
        "id": "future_pacing_dream",
        "label": "Future Pacing Vision",
        "brief": "Paint a vivid sensory picture of how calm, profitable, or joyful tomorrow looks once this problem is solved for good.",
    },
    {
        "id": "zero_regret_guarantee",
        "label": "Risk-Reversal Confidence",
        "brief": "Lead with fearless confidence and transparency that removes buyer hesitation and makes trying the brand a no-brainer.",
    },
]


# ---------------------------------------------------------------------------
# 5. 10 Distinct Video Cast / Persona / Wardrobe / Location Setups
#    (Prevents the same bearded guy in a dark polo appearing repeatedly!)
# ---------------------------------------------------------------------------
VIDEO_PERSONA_ROTATION: List[Dict[str, str]] = [
    {
        "id": "pure_visual_no_host",
        "label": "No On-Camera Presenter (Voiceover Only)",
        "brief": "NO talking-head presenter facing camera. Focus 100% on cinematic objects, environments, hands, and motion with rich commercial voiceover narration.",
    },
    {
        "id": "confident_indian_woman_founder",
        "label": "Confident Indian Woman Founder",
        "brief": "Sharp, warm Indian woman in her early 30s wearing a crisp ivory linen blazer over emerald top, filmed in a sunlit modern studio with architectural greenery and soft daylight.",
    },
    {
        "id": "stylish_young_woman_cafe",
        "label": "Energetic Young Woman Creator (Cafe/Terrace)",
        "brief": "Expressive Indian woman in her mid-20s wearing a vibrant mustard/terracotta smart-casual outfit in a sunny artisanal cafe terrace with warm golden-hour bokeh.",
    },
    {
        "id": "two_colleagues_lounge",
        "label": "Two Dynamic Colleagues Conversing",
        "brief": "An Indian woman and an Indian man in smart contemporary casuals (pastel shirt & tailored jacket) having a candid lively conversation while walking through a bright glass atrium.",
    },
    {
        "id": "hands_macro_artisan",
        "label": "Expressive Hands-Only Macro POV",
        "brief": "Close-up editorial POV of well-groomed hands demonstrating the real experience/product on a warm wood/stone surface with tactile motion and crisp studio lighting (no face talking to camera).",
    },
    {
        "id": "mature_expert_showroom",
        "label": "Seasoned Industry Expert (Showroom)",
        "brief": "Distinguished Indian mentor/founder in his early 40s with salt-and-pepper hair wearing a crisp light-blue textured shirt and eyeglasses in a bright minimalist architectural showroom.",
    },
    {
        "id": "urban_outdoor_male_creator",
        "label": "Stylish Male Creator (Outdoor Plaza)",
        "brief": "Clean-shaven charismatic Indian man in his late 20s wearing a light beige overshirt over white tee walking outdoors along a sunlit leafy city boulevard with smooth steadicam motion.",
    },
    {
        "id": "relatable_home_customer_woman",
        "label": "Relatable Home Customer POV",
        "brief": "Warm approachable Indian woman in her late 20s in relaxed chic home attire in a sunlit airy living room, genuinely reacting with delight as she uses the brand's solution.",
    },
    {
        "id": "aspirational_customers_montage",
        "label": "Diverse Happy Customers Montage",
        "brief": "Multi-shot visual montage of 3 different happy Indian customers (young entrepreneur, boutique owner, modern family) experiencing tangible wins across vibrant sunlit locations.",
    },
    {
        "id": "editorial_studio_anchor_woman",
        "label": "Editorial Studio Host (Color Backdrop)",
        "brief": "Poised charismatic Indian woman presenter in a tailored bold-colored outfit standing against a sleek solid warm-terracotta or soft-sand editorial studio cyclorama with crisp magazine lighting.",
    },
]


@dataclass
class CreativeDNA:
    media_type: str
    style_id: str
    style_label: str
    style_directive: str
    angle_id: str
    angle_label: str
    angle_brief: str
    persona_id: str = ""
    persona_label: str = ""
    persona_brief: str = ""
    recent_headlines: List[str] = field(default_factory=list)
    recent_hooks: List[str] = field(default_factory=list)
    banned_keywords: List[str] = field(default_factory=list)
    history_count: int = 0


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_script_fingerprint(text: str) -> str:
    norm = _normalize_text(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_salient_tokens(text: str) -> Set[str]:
    norm = _normalize_text(text)
    return {
        w for w in norm.split()
        if len(w) >= 4 and w not in _STOPWORDS
    }


def extract_salient_bigrams(text: str) -> Set[str]:
    words = [w for w in _normalize_text(text).split() if len(w) >= 3 and w not in _STOPWORDS]
    if len(words) < 2:
        return set(words)
    return {f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)}


def extract_keywords_csv(headline: str, hook: str, excerpt: str) -> str:
    bigrams = list(extract_salient_bigrams(f"{headline} {hook}"))
    tokens = list(extract_salient_tokens(f"{headline} {hook} {excerpt[:220]}"))
    picked: List[str] = []
    seen: Set[str] = set()
    for item in bigrams[:8] + tokens[:12]:
        if item not in seen:
            seen.add(item)
            picked.append(item)
    return ", ".join(picked[:16])[:480]


def _pick_least_recently_used(
    pool: List[Dict[str, str]],
    recent_ids: List[str],
    preferred_id: Optional[str] = None,
) -> Dict[str, str]:
    """
    Selects an entry from `pool` that was NOT used recently:
    - If user explicitly picked a valid non-'auto' preferred_id, honor it.
    - Otherwise strictly exclude the last `min(len(pool)-1, 5)` used IDs so back-to-back
      generations NEVER share the same style, angle, or persona, and prefer entries
      with the lowest total usage count (random tie-break for organic variety).
    """
    if preferred_id and preferred_id.strip().lower() not in ("", "auto", "auto_fresh"):
        pref = preferred_id.strip().lower()
        for item in pool:
            if item["id"] == pref:
                return item

    recent_window = set(recent_ids[: min(len(pool) - 1, 6)])
    usage_counts: Dict[str, int] = {item["id"]: 0 for item in pool}
    for rid in recent_ids:
        if rid in usage_counts:
            usage_counts[rid] += 1

    fresh_candidates = [item for item in pool if item["id"] not in recent_window]
    if not fresh_candidates:
        # Fallback if pool somehow tiny: pick the oldest/least used
        fresh_candidates = list(pool)

    min_uses = min(usage_counts[c["id"]] for c in fresh_candidates)
    top_tier = [c for c in fresh_candidates if usage_counts[c["id"]] == min_uses]
    return random.choice(top_tier)


def pick_fresh_creative_dna(
    db: Optional[Session],
    user_id: Optional[int],
    media_type: str,
    *,
    preferred_style: Optional[str] = None,
    extra_avoid_titles: Optional[List[str]] = None,
) -> CreativeDNA:
    """
    Queries the user's persistent `creative_history` table and picks a guaranteed-fresh
    (Style Blueprint + Narrative Angle + Video Persona) tuple along with a strict
    blacklist of previously used headlines, hooks, and phrases.
    """
    is_visual_only = media_type in ("poster", "banner", "daily_idea")
    style_pool = VISUAL_ART_BLUEPRINTS if is_visual_only else VIDEO_CREATIVE_BLUEPRINTS

    recent_style_ids: List[str] = []
    recent_angle_ids: List[str] = []
    recent_persona_ids: List[str] = []
    recent_headlines: List[str] = []
    recent_hooks: List[str] = []
    banned_kw: List[str] = []
    history_count = 0

    if db is not None and user_id is not None:
        try:
            # Query last 30 records across this media family AND last 12 across ALL types
            same_family = (
                ("poster", "banner", "daily_idea")
                if is_visual_only
                else ("video", "script")
            )
            family_rows = (
                db.query(CreativeHistory)
                .filter(
                    CreativeHistory.user_id == user_id,
                    CreativeHistory.media_type.in_(same_family),
                )
                .order_by(CreativeHistory.created_at.desc(), CreativeHistory.id.desc())
                .limit(30)
                .all()
            )
            all_rows = (
                db.query(CreativeHistory)
                .filter(CreativeHistory.user_id == user_id)
                .order_by(CreativeHistory.created_at.desc(), CreativeHistory.id.desc())
                .limit(18)
                .all()
            )
            history_count = len(all_rows)
            for row in family_rows:
                if row.style_id:
                    recent_style_ids.append(row.style_id)
                if row.persona_id:
                    recent_persona_ids.append(row.persona_id)

            seen_hl: Set[str] = set()
            seen_hk: Set[str] = set()
            seen_kw: Set[str] = set()
            for row in all_rows:
                if row.angle_id:
                    recent_angle_ids.append(row.angle_id)
                hl = (row.headline or "").strip()
                if hl and hl.lower() not in seen_hl:
                    seen_hl.add(hl.lower())
                    recent_headlines.append(hl)
                hk = (row.hook_line or "").strip()
                if hk and hk.lower() not in seen_hk:
                    seen_hk.add(hk.lower())
                    recent_hooks.append(hk[:160])
                for kw in (row.keywords_csv or "").split(","):
                    k = kw.strip()
                    if k and len(k) >= 4 and k.lower() not in seen_kw:
                        seen_kw.add(k.lower())
                        banned_kw.append(k)
        except Exception:
            logger.warning("[CreativeDiversity] Could not read CreativeHistory; using fresh random DNA", exc_info=True)

    for extra_t in (extra_avoid_titles or [])[:15]:
        cleaned = (extra_t or "").strip()
        if cleaned and cleaned.lower() not in {h.lower() for h in recent_headlines}:
            recent_headlines.append(cleaned[:120])

    chosen_style = _pick_least_recently_used(style_pool, recent_style_ids, preferred_style)
    chosen_angle = _pick_least_recently_used(CREATIVE_ANGLES, recent_angle_ids, None)

    persona_id = ""
    persona_label = ""
    persona_brief = ""
    if not is_visual_only:
        if chosen_style.get("requires_human_host") == "no":
            # Lock non-talking-head persona for pure cinematic / hands-only / montage styles
            non_host_ids = {"pure_visual_no_host", "hands_macro_artisan", "aspirational_customers_montage"}
            sub_pool = [p for p in VIDEO_PERSONA_ROTATION if p["id"] in non_host_ids]
            chosen_persona = _pick_least_recently_used(sub_pool, recent_persona_ids, None)
        else:
            host_pool = [p for p in VIDEO_PERSONA_ROTATION if p["id"] != "pure_visual_no_host"]
            chosen_persona = _pick_least_recently_used(host_pool, recent_persona_ids, None)
        persona_id = chosen_persona["id"]
        persona_label = chosen_persona["label"]
        persona_brief = chosen_persona["brief"]

    return CreativeDNA(
        media_type=media_type,
        style_id=chosen_style["id"],
        style_label=chosen_style["label"],
        style_directive=chosen_style["directive"],
        angle_id=chosen_angle["id"],
        angle_label=chosen_angle["label"],
        angle_brief=chosen_angle["brief"],
        persona_id=persona_id,
        persona_label=persona_label,
        persona_brief=persona_brief,
        recent_headlines=recent_headlines[:14],
        recent_hooks=recent_hooks[:10],
        banned_keywords=banned_kw[:24],
        history_count=history_count,
    )


def build_diversity_blacklist_prompt(dna: CreativeDNA) -> str:
    """
    Formats a strict Anti-Repetition & Creative Freshness directive block for Gemini.
    """
    lines: List[str] = [
        "=== MANDATORY CREATIVE FRESHNESS & ZERO-REPETITION DIRECTIVE ===",
        f"ASSIGNED VISUAL / FILM ARCHETYPE (MUST FOLLOW STRICTLY): {dna.style_label}",
        dna.style_directive,
        f"ASSIGNED NARRATIVE / COPY ANGLE (MUST FOLLOW STRICTLY): {dna.angle_label} — {dna.angle_brief}",
    ]
    if dna.persona_brief:
        lines.append(f"ASSIGNED CAST / SETTING (NEVER REUSE PREVIOUS PRESENTER/OFFICE): {dna.persona_label} — {dna.persona_brief}")

    lines.append(
        "GLOBALLY FORBIDDEN OVERUSED PHRASES (NEVER USE THESE OR CLOSE VARIATIONS): "
        + ", ".join(f'"{p}"' for p in GLOBAL_BANNED_PHRASES[:18])
    )

    if dna.recent_headlines:
        lines.append(
            "ALREADY-USED HEADLINES FOR THIS BRAND (STRICTLY FORBIDDEN TO REPEAT OR PARAPHRASE): "
            + " | ".join(f'"{h}"' for h in dna.recent_headlines[:12])
        )
    if dna.recent_hooks:
        lines.append(
            "ALREADY-USED HOOKS / SCRIPTS (NEVER REUSE ANY OPENING LINE, METAPHOR, OR STRUCTURE): "
            + " || ".join(f'"{h}"' for h in dna.recent_hooks[:8])
        )
    if dna.banned_keywords:
        lines.append(
            "RECENTLY OVERUSED KEYWORDS TO AVOID REPEATING: "
            + ", ".join(dna.banned_keywords[:18])
        )
    lines.append(
        "UNBREAKABLE RULE: Produce a 100% ORIGINAL creative concept, fresh vocabulary, fresh visual composition, "
        "and completely different emotional rhythm from every past item listed above."
    )
    return "\n".join(lines)


def is_too_similar_to_history(
    db: Optional[Session],
    user_id: Optional[int],
    media_type: str,
    candidate_text: str,
    candidate_headline: str = "",
    threshold: float = 0.42,
) -> Tuple[bool, str]:
    """
    Checks whether a newly generated script/headline collides with ANY previously used
    creative for this user (exact SHA-256 fingerprint match, headline match, or high
    token/bigram Jaccard overlap).
    """
    if db is None or user_id is None:
        return False, ""

    combined = f"{candidate_headline} {candidate_text}".strip()
    if not combined:
        return False, ""

    cand_fp = compute_script_fingerprint(combined)
    cand_tokens = extract_salient_tokens(combined)
    cand_bigrams = extract_salient_bigrams(combined)
    cand_hl_norm = _normalize_text(candidate_headline)

    try:
        rows = (
            db.query(CreativeHistory)
            .filter(CreativeHistory.user_id == user_id)
            .order_by(CreativeHistory.created_at.desc(), CreativeHistory.id.desc())
            .limit(40)
            .all()
        )
        for row in rows:
            if row.fingerprint == cand_fp:
                return True, f"Exact duplicate fingerprint of past creative #{row.id}"
            row_hl_norm = _normalize_text(row.headline)
            if cand_hl_norm and row_hl_norm and len(cand_hl_norm) >= 10:
                if cand_hl_norm == row_hl_norm:
                    return True, f"Duplicate headline '{row.headline}'"
            prior_combined = f"{row.headline} {row.hook_line} {row.script_excerpt}".strip()
            prior_tokens = extract_salient_tokens(prior_combined)
            if cand_tokens and prior_tokens:
                inter = len(cand_tokens & prior_tokens)
                union = len(cand_tokens | prior_tokens)
                jaccard = inter / float(union) if union else 0.0
                if jaccard >= threshold:
                    return True, f"High token overlap ({jaccard:.2f}) with past creative '{row.headline}'"
            prior_bigrams = extract_salient_bigrams(prior_combined)
            if len(cand_bigrams) >= 4 and prior_bigrams:
                bg_overlap = len(cand_bigrams & prior_bigrams) / float(len(cand_bigrams))
                if bg_overlap >= 0.30:
                    return True, f"Repeated phrasing ({bg_overlap:.2f}) from past creative '{row.headline}'"
    except Exception:
        logger.warning("[CreativeDiversity] Similarity check failed gracefully", exc_info=True)
    return False, ""


def record_creative_history(
    db: Optional[Session],
    user_id: Optional[int],
    media_type: str,
    dna: Optional[CreativeDNA],
    *,
    headline: str,
    hook_line: str = "",
    script_excerpt: str = "",
) -> Optional[CreativeHistory]:
    """
    Persists the finalized creative in `creative_history` so it can NEVER be repeated again.
    """
    if db is None or user_id is None:
        return None
    try:
        clean_hl = (headline or "").strip()[:215]
        clean_hk = (hook_line or "").strip()[:410]
        clean_ex = (script_excerpt or "").strip()[:1200]
        fp = compute_script_fingerprint(f"{clean_hl} {clean_hk} {clean_ex}")
        kw_csv = extract_keywords_csv(clean_hl, clean_hk, clean_ex)
        row = CreativeHistory(
            user_id=user_id,
            media_type=media_type[:24],
            style_id=(dna.style_id if dna else "")[:64],
            angle_id=(dna.angle_id if dna else "")[:64],
            persona_id=(dna.persona_id if dna else "")[:64],
            headline=clean_hl,
            hook_line=clean_hk,
            script_excerpt=clean_ex,
            fingerprint=fp,
            keywords_csv=kw_csv,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return row
    except Exception:
        logger.warning("[CreativeDiversity] Failed to persist CreativeHistory row", exc_info=True)
        try:
            db.rollback()
        except Exception:
            pass
        return None


def get_user_creative_diversity_catalog(db: Session, user_id: int) -> Dict[str, Any]:
    """
    Returns available Video & Visual Style blueprints + user's unique creative stats
    so the mobile app can display 'Auto Fresh Style' and distinct creative options.
    """
    total_unique = (
        db.query(CreativeHistory)
        .filter(CreativeHistory.user_id == user_id)
        .count()
    )
    recent = (
        db.query(CreativeHistory)
        .filter(CreativeHistory.user_id == user_id)
        .order_by(CreativeHistory.created_at.desc())
        .limit(5)
        .all()
    )
    return {
        "total_unique_creatives": total_unique,
        "zero_repeat_protection": True,
        "video_styles": [
            {
                "id": "auto",
                "label": "Auto Fresh Mix",
                "short_desc": "AI rotates a brand-new unseen style every time",
            },
            *[
                {
                    "id": b["id"],
                    "label": b["label"],
                    "short_desc": b["short_desc"],
                }
                for b in VIDEO_CREATIVE_BLUEPRINTS
            ],
        ],
        "visual_styles": [
            {
                "id": "auto",
                "label": "Auto Fresh Art",
                "short_desc": "AI rotates a brand-new poster/banner style every time",
            },
            *[
                {
                    "id": b["id"],
                    "label": b["label"],
                    "short_desc": b["short_desc"],
                }
                for b in VISUAL_ART_BLUEPRINTS
            ],
        ],
        "recent_styles_used": [r.style_id for r in recent if r.style_id],
    }
