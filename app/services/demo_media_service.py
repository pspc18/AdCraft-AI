import asyncio
from io import BytesIO
from pathlib import Path
from typing import List, Optional, Tuple
import logging
import subprocess
import textwrap

import edge_tts
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

from app.config import get_settings
from app.models import BusinessProfile

logger = logging.getLogger(__name__)
settings = get_settings()


def _hex_to_rgb(hex_color: Optional[str], fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    if not hex_color:
        return fallback
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return fallback
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return fallback


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _paste_logo(img: Image.Image, profile: Optional[BusinessProfile], center_y: int, max_size: int) -> int:
    if profile and profile.logo_path and Path(profile.logo_path).exists():
        try:
            with Image.open(profile.logo_path) as logo:
                logo = logo.convert("RGBA")
                logo.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                lx = (img.width - logo.width) // 2
                img.paste(logo, (lx, center_y), logo)
                return center_y + logo.height + 28
        except Exception as exc:
            logger.warning("Could not composite brand logo: %s", exc)
    return center_y


def _gradient_canvas(
    width: int,
    height: int,
    top_rgb: Tuple[int, int, int],
    bottom_rgb: Tuple[int, int, int],
    accent_rgb: Tuple[int, int, int],
) -> Image.Image:
    img = Image.new("RGB", (width, height), bottom_rgb)
    draw = ImageDraw.Draw(img)
    for y in range(height):
        t = y / max(height - 1, 1)
        r = int(top_rgb[0] * (1 - t) + bottom_rgb[0] * t)
        g = int(top_rgb[1] * (1 - t) + bottom_rgb[1] * t)
        b = int(top_rgb[2] * (1 - t) + bottom_rgb[2] * t)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    margin = int(width * 0.05)
    draw.rounded_rectangle(
        [margin, margin, width - margin, height - margin],
        radius=36,
        outline=accent_rgb,
        width=6,
    )
    return img


def _create_branded_image(
    profile: Optional[BusinessProfile],
    campaign_title: str,
    offer_text: str,
    width: int,
    height: int,
) -> Image.Image:
    primary = _hex_to_rgb(profile.primary_color if profile else None, (99, 102, 241))
    secondary = _hex_to_rgb(profile.secondary_color if profile else None, (245, 158, 11))
    dark_bg = (11, 15, 25)
    top_tinted = (int(primary[0] * 0.55), int(primary[1] * 0.55), int(primary[2] * 0.55))

    img = _gradient_canvas(width, height, top_tinted, dark_bg, secondary)
    draw = ImageDraw.Draw(img)

    cursor_y = _paste_logo(img, profile, int(height * 0.09), int(width * 0.22))

    brand_name = (profile.business_name if profile else "PROMOAI STUDIO").upper()
    font_brand = _load_font(int(width * 0.052))
    font_title = _load_font(int(width * 0.072))
    font_offer = _load_font(int(width * 0.056))
    font_cta = _load_font(int(width * 0.034))

    draw.text((width // 2, cursor_y), brand_name, fill=(255, 255, 255), font=font_brand, anchor="ma")
    cursor_y += int(height * 0.08)

    for line in textwrap.wrap(campaign_title, width=18)[:3]:
        draw.text((width // 2, cursor_y), line, fill=(248, 250, 252), font=font_title, anchor="ma")
        cursor_y += int(width * 0.088)

    cursor_y += int(height * 0.04)
    wrapped_offer = textwrap.wrap(offer_text, width=22)[:3]
    pill_h = max(140, len(wrapped_offer) * int(width * 0.075) + 60)
    pill_x1 = int(width * 0.1)
    draw.rounded_rectangle(
        [pill_x1, cursor_y, width - pill_x1, cursor_y + pill_h],
        radius=28,
        fill=secondary,
    )
    offer_y = cursor_y + 32
    for line in wrapped_offer:
        draw.text((width // 2, offer_y), line, fill=(17, 24, 39), font=font_offer, anchor="ma")
        offer_y += int(width * 0.07)

    cta_y = int(height * 0.80)
    if profile and profile.store_address:
        draw.text((width // 2, cta_y), profile.store_address[:42], fill=(226, 232, 240), font=font_cta, anchor="ma")
        cta_y += int(width * 0.05)
    if profile and (profile.whatsapp_number or profile.instagram_or_website):
        contact = "  |  ".join(p for p in [profile.whatsapp_number, profile.instagram_or_website] if p)
        draw.text((width // 2, cta_y), contact[:48], fill=secondary, font=font_cta, anchor="ma")

    return img


def render_demo_banner_png(
    profile: Optional[BusinessProfile],
    campaign_title: str,
    offer_text: str,
    aspect_ratio: str = "9:16",
) -> bytes:
    width = 1080
    height = 1920 if aspect_ratio == "9:16" else 1080
    img = _create_branded_image(profile, campaign_title, offer_text, width, height)
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _render_four_reel_scenes(
    scenes_dir: Path,
    profile: Optional[BusinessProfile],
    campaign_title: str,
    offer_text: str,
) -> List[Path]:
    w, h = 720, 1280
    primary = _hex_to_rgb(profile.primary_color if profile else None, (99, 102, 241))
    secondary = _hex_to_rgb(profile.secondary_color if profile else None, (245, 158, 11))
    dark_bg = (11, 15, 25)
    brand_name = (profile.business_name if profile else "PROMOAI STUDIO").upper()
    tagline = (profile.tagline if profile and profile.tagline else "Exclusive Collection Just For You")
    audience = (profile.target_audience if profile else "Everyone")

    font_tag = _load_font(28)
    font_brand = _load_font(44)
    font_big = _load_font(62)
    font_offer = _load_font(54)
    font_sub = _load_font(32)

    paths: List[Path] = []

    # Scene 1: Hook & Campaign Title
    s1 = _gradient_canvas(w, h, (int(primary[0] * 0.65), int(primary[1] * 0.65), int(primary[2] * 0.65)), dark_bg, secondary)
    d1 = ImageDraw.Draw(s1)
    y1 = _paste_logo(s1, profile, 160, 180)
    d1.text((w // 2, y1 + 30), f"{brand_name} PRESENTS", fill=secondary, font=font_tag, anchor="ma")
    ty = y1 + 120
    for line in textwrap.wrap(campaign_title.upper(), width=14)[:4]:
        d1.text((w // 2, ty), line, fill=(255, 255, 255), font=font_big, anchor="ma")
        ty += 76
    p1 = scenes_dir / "scene_1.png"
    s1.save(p1, format="PNG")
    paths.append(p1)

    # Scene 2: Brand Story & Audience
    s2 = _gradient_canvas(w, h, (20, 28, 48), (int(primary[0] * 0.35), int(primary[1] * 0.35), int(primary[2] * 0.35)), secondary)
    d2 = ImageDraw.Draw(s2)
    d2.text((w // 2, 340), brand_name, fill=(255, 255, 255), font=font_brand, anchor="ma")
    d2.rounded_rectangle([90, 440, w - 90, 740], radius=28, fill=(19, 26, 42), outline=primary, width=4)
    qy = 500
    for line in textwrap.wrap(f'"{tagline}"', width=22)[:3]:
        d2.text((w // 2, qy), line, fill=secondary, font=font_sub, anchor="ma")
        qy += 48
    d2.text((w // 2, 840), f"Curated for {audience}", fill=(226, 232, 240), font=font_sub, anchor="ma")
    p2 = scenes_dir / "scene_2.png"
    s2.save(p2, format="PNG")
    paths.append(p2)

    # Scene 3: Pop-Art Offer Reveal
    s3 = _gradient_canvas(w, h, (127, 29, 29), dark_bg, secondary)
    d3 = ImageDraw.Draw(s3)
    d3.text((w // 2, 260), "LIMITED TIME DEAL", fill=secondary, font=font_tag, anchor="ma")
    wrapped_offer = textwrap.wrap(offer_text.upper(), width=14)[:4]
    box_h = max(240, len(wrapped_offer) * 72 + 90)
    d3.rounded_rectangle([70, 380, w - 70, 380 + box_h], radius=36, fill=secondary)
    oy = 430
    for line in wrapped_offer:
        d3.text((w // 2, oy), line, fill=(17, 24, 39), font=font_offer, anchor="ma")
        oy += 68
    d3.text((w // 2, 430 + box_h + 70), "HURRY! DON'T MISS OUT", fill=(255, 255, 255), font=font_sub, anchor="ma")
    p3 = scenes_dir / "scene_3.png"
    s3.save(p3, format="PNG")
    paths.append(p3)

    # Scene 4: Store & WhatsApp CTA
    s4 = _gradient_canvas(w, h, dark_bg, (int(primary[0] * 0.5), int(primary[1] * 0.5), int(primary[2] * 0.5)), secondary)
    d4 = ImageDraw.Draw(s4)
    y4 = _paste_logo(s4, profile, 220, 160)
    d4.text((w // 2, y4 + 30), "VISIT OR ORDER TODAY", fill=secondary, font=font_brand, anchor="ma")
    cy = y4 + 130
    if profile and profile.store_address:
        for line in textwrap.wrap(profile.store_address, width=26)[:2]:
            d4.text((w // 2, cy), line, fill=(248, 250, 252), font=font_sub, anchor="ma")
            cy += 46
    if profile and profile.whatsapp_number:
        d4.text((w // 2, cy + 30), f"WhatsApp: {profile.whatsapp_number}", fill=(16, 185, 129), font=font_sub, anchor="ma")
        cy += 76
    if profile and profile.instagram_or_website:
        d4.text((w // 2, cy + 20), profile.instagram_or_website, fill=secondary, font=font_sub, anchor="ma")
    p4 = scenes_dir / "scene_4.png"
    s4.save(p4, format="PNG")
    paths.append(p4)

    return paths


def _synthesize_gemini_tts_wav(script: str, language: str, out_wav: Path) -> bool:
    """
    Uses Google Gemini native expressive TTS (`gemini-3.8-flash-lite-tts`)
    for realistic, warm, commercial-grade Indian presenter voiceover.
    """
    if not script.strip() or not settings.GEMINI_API_KEY:
        return False
    try:
        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        prompt = (
            f"Speak like a charismatic, energetic Indian TV commercial presenter in {language}, "
            f"with warm excitement, natural human pacing, and clear pronunciation:\n\n{script.strip()}"
        )
        response = client.models.generate_content(
            model=settings.GEMINI_TTS_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=settings.GEMINI_TTS_VOICE
                        )
                    )
                ),
            ),
        )
        for part in response.candidates[0].content.parts:
            if part.inline_data and part.inline_data.data:
                out_wav.write_bytes(part.inline_data.data)
                logger.info("Synthesized realistic Gemini TTS voiceover (%s bytes)", len(part.inline_data.data))
                return True
    except Exception as exc:
        logger.warning("Gemini expressive TTS failed (%s); trying edge-tts fallback.", exc)
    return False


def _synthesize_voiceover_audio(script: str, language: str, scenes_dir: Path) -> Optional[Path]:
    if not script.strip():
        return None

    # 1. Primary: Realistic Google Gemini Expressive TTS
    out_wav = scenes_dir / "voiceover.wav"
    if _synthesize_gemini_tts_wav(script, language, out_wav):
        return out_wav

    # 2. Fallback: edge-tts
    out_mp3 = scenes_dir / "voiceover.mp3"
    voice = "hi-IN-SwaraNeural" if language == "Hindi" else "en-IN-NeerjaNeural"

    async def _run() -> None:
        comm = edge_tts.Communicate(text=script.strip(), voice=voice)
        await comm.save(str(out_mp3))

    try:
        asyncio.run(_run())
        if out_mp3.exists() and out_mp3.stat().st_size > 0:
            return out_mp3
    except Exception as exc:
        logger.warning("edge-tts voiceover synthesis failed (%s); falling back to silent audio.", exc)
    return None


def render_demo_reel_mp4(
    destination_path: Path,
    profile: Optional[BusinessProfile],
    campaign_title: str,
    offer_text: str,
    voiceover_script: str = "",
    language: str = "Hinglish",
) -> Path:
    """
    Renders a 10-second, 4-scene animated 720x1280 (9:16) commercial Reel with
    zoompan motion, xfade transitions, and realistic Gemini Expressive TTS voiceover.
    """
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    scenes_dir = destination_path.parent / f"{destination_path.stem}_assets"
    scenes_dir.mkdir(parents=True, exist_ok=True)

    scene_paths = _render_four_reel_scenes(scenes_dir, profile, campaign_title, offer_text)
    audio_path = _synthesize_voiceover_audio(voiceover_script, language, scenes_dir)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    # 4 scenes x 2.8s each with 0.4s xfade overlaps => ~10.0s total duration
    filter_complex = (
        "[0:v]scale=800:1422,zoompan=z='min(zoom+0.0018,1.10)':d=70:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=720x1280:fps=25,setsar=1[v0];"
        "[1:v]scale=800:1422,zoompan=z='min(zoom+0.0018,1.10)':d=70:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=720x1280:fps=25,setsar=1[v1];"
        "[2:v]scale=800:1422,zoompan=z='min(zoom+0.0018,1.10)':d=70:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=720x1280:fps=25,setsar=1[v2];"
        "[3:v]scale=800:1422,zoompan=z='min(zoom+0.0018,1.10)':d=75:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=720x1280:fps=25,setsar=1[v3];"
        "[v0][v1]xfade=transition=slideleft:duration=0.4:offset=2.4[xf1];"
        "[xf1][v2]xfade=transition=fade:duration=0.4:offset=4.8[xf2];"
        "[xf2][v3]xfade=transition=slideright:duration=0.4:offset=7.2,format=yuv420p[vout];"
        "[4:a]apad[aout]"
    )

    cmd = [
        ffmpeg_exe,
        "-y",
        "-loop", "1", "-t", "2.8", "-i", str(scene_paths[0]),
        "-loop", "1", "-t", "2.8", "-i", str(scene_paths[1]),
        "-loop", "1", "-t", "2.8", "-i", str(scene_paths[2]),
        "-loop", "1", "-t", "3.0", "-i", str(scene_paths[3]),
    ]

    if audio_path is not None:
        cmd.extend(["-i", str(audio_path)])
    else:
        cmd.extend(["-f", "lavfi", "-t", "10", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"])

    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "[aout]",
        "-t", "10",
        "-c:v", "libx264",
        "-profile:v", "baseline",
        "-level", "3.1",
        "-c:a", "aac",
        "-b:a", "160k",
        "-movflags", "+faststart",
        str(destination_path),
    ])

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        for f in scenes_dir.glob("*"):
            f.unlink(missing_ok=True)
        try:
            scenes_dir.rmdir()
        except OSError:
            pass

    return destination_path
