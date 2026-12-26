"""
Generates 3 permanent, universal 30-second 9:16 commercial sample videos + crisp HD thumbnails
stored in backend/storage/samples/ so every logged-in customer sees 3 distinct ad formats:
  1. sample_ugc_voiceover     -> UGC Presenter + AI Voiceover (30s)
  2. sample_presenter_product -> Host + Cinematic Product Showcase (30s)
  3. sample_pure_cinematic    -> Pure Cinematic Commercial Ad (30s)
"""

import asyncio
import io
import logging
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import edge_tts
import imageio_ffmpeg
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

logger = logging.getLogger(__name__)

TARGET_W = 540
TARGET_H = 960
FPS = 24
CLIP_SECONDS = 7.5  # 4 scenes x 7.5s = 30.0s exact!

UNIVERSAL_SAMPLES: List[Dict] = [
    {
        "id": "sample_ugc_voiceover",
        "category_badge": "UGC + VOICEOVER",
        "title": "UGC Creator + AI Voiceover",
        "subtitle": "Human presenter with energetic voiceover & captions",
        "offer": "Turn 1 Offer Into 3× Daily Inquiries",
        "duration_seconds": 30,
        "aspect_ratio": "9:16",
        "voice": "en-IN-NeerjaNeural",
        "rate": "+2%",
        "accent_rgb": (139, 92, 246),
        "secondary_rgb": (34, 211, 238),
        "script": (
            "Stop scrolling for five seconds! Whether you run a cafe, fashion boutique, salon, clinic, "
            "or growing startup, customers buy from real faces they trust. "
            "With AdCraft AI, turn any simple business offer into a scroll-stopping presenter Reel "
            "complete with energetic studio voiceover, clean captions, and your own brand identity in minutes. "
            "No camera crew, no expensive agency retainers! "
            "Tap below to launch your first thirty-second viral video ad today."
        ),
        "scenes": [
            {
                "url": "https://images.unsplash.com/photo-1573496359142-b8d87734a5a2?w=900&q=85",
                "kicker": "01 • SCROLL-STOP HOOK",
                "headline": "PEOPLE BUY FROM",
                "highlight": "FACES THEY TRUST",
                "caption": "Authentic presenter hooks stop scrollers in 1.5s",
                "motion": "zoom_in",
            },
            {
                "url": "https://images.unsplash.com/photo-1556742049-0cfed4f6a45d?w=900&q=85",
                "kicker": "02 • ANY BUSINESS TYPE",
                "headline": "BUILT FOR EVERY",
                "highlight": "LOCAL & ONLINE BRAND",
                "caption": "Cafes • Fashion • Salons • Clinics • SaaS • Retail",
                "motion": "pan_right",
            },
            {
                "url": "https://images.unsplash.com/photo-1522202176988-66273c2fd55f?w=900&q=85",
                "kicker": "03 • AI VOICEOVER + CAPTIONS",
                "headline": "STUDIO VOICEOVER",
                "highlight": "ZERO CAMERA CREW",
                "caption": "Ready-to-post 9:16 Reels in Hindi, Hinglish & English",
                "motion": "zoom_out",
            },
            {
                "url": "https://images.unsplash.com/photo-1551836022-d5d88e9218df?w=900&q=85",
                "kicker": "04 • DIRECT INSTAGRAM CTA",
                "headline": "PUBLISH IN 1 TAP",
                "highlight": "GROW 3× FASTER",
                "caption": "Create your 30s presenter ad with AdCraft AI",
                "motion": "zoom_in",
            },
        ],
    },
    {
        "id": "sample_presenter_product",
        "category_badge": "HOST + PRODUCT",
        "title": "Presenter + Product Cinematic",
        "subtitle": "Brand host paired with macro studio product shots",
        "offer": "Showcase Craftsmanship & Irresistible Offers",
        "duration_seconds": 30,
        "aspect_ratio": "9:16",
        "voice": "en-IN-PrabhatNeural",
        "rate": "+0%",
        "accent_rgb": (16, 185, 129),
        "secondary_rgb": (34, 211, 238),
        "script": (
            "Great products deserve to be seen in cinema quality. "
            "Start with a confident human host who grabs attention immediately, "
            "then cut straight into razor-sharp macro studio views of your flagship product or service. "
            "Spotlight your craftsmanship, highlight an irresistible limited-time offer, "
            "and close with a clear call to action that drives instant WhatsApp orders and store visits. "
            "Make your brand look like a category leader — create your product Reel now!"
        ),
        "scenes": [
            {
                "url": "https://images.unsplash.com/photo-1560250097-0b93528c311a?w=900&q=85",
                "kicker": "01 • CONFIDENT HOST INTRO",
                "headline": "HUMAN CONNECTION",
                "highlight": "MEETS LUXURY STUDIO",
                "caption": "Open with a warm host to build instant authority",
                "motion": "zoom_in",
            },
            {
                "url": "https://images.unsplash.com/photo-1523275335684-37898b6baf30?w=900&q=85",
                "kicker": "02 • MACRO PRODUCT VIEW",
                "headline": "CINEMATIC PRODUCT",
                "highlight": "DETAIL SPOTLIGHT",
                "caption": "Dramatic studio lighting makes every item irresistible",
                "motion": "pan_left",
            },
            {
                "url": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=900&q=85",
                "kicker": "03 • OFFER & VALUE PROOF",
                "headline": "SHOWCASE QUALITY",
                "highlight": "DRIVE INSTANT ORDERS",
                "caption": "Highlight pricing, combos & limited-time deals",
                "motion": "zoom_out",
            },
            {
                "url": "https://images.unsplash.com/photo-1556740758-90de374c12ad?w=900&q=85",
                "kicker": "04 • CONVERSION CTA",
                "headline": "TURN VIEWERS INTO",
                "highlight": "PAYING CUSTOMERS",
                "caption": "Post directly to Instagram Reels & Meta Ads",
                "motion": "zoom_in",
            },
        ],
    },
    {
        "id": "sample_pure_cinematic",
        "category_badge": "PURE CINEMATIC",
        "title": "Pure Cinematic Brand Ad",
        "subtitle": "Luxury commercial film aesthetics with pro narration",
        "offer": "Elevate Your Brand Above Every Competitor",
        "duration_seconds": 30,
        "aspect_ratio": "9:16",
        "voice": "en-US-AndrewNeural",
        "rate": "-2%",
        "accent_rgb": (245, 158, 11),
        "secondary_rgb": (236, 72, 153),
        "script": (
            "Some brands shout for attention. Iconic brands command it. "
            "Pure cinematic lighting, seamless visual drama, razor-sharp typography, "
            "and studio sound design — crafted to elevate your business above every competitor "
            "across Instagram Reels, Stories, and Meta Ads. "
            "From flagship launches to festive mega-sales, turn casual scrollers into loyal buyers effortlessly. "
            "Experience commercial-grade storytelling with AdCraft AI Studio today."
        ),
        "scenes": [
            {
                "url": "https://images.unsplash.com/photo-1519389950473-47ba0277781c?w=900&q=85",
                "kicker": "01 • PURE CINEMA",
                "headline": "ICONIC BRANDS",
                "highlight": "COMMAND ATTENTION",
                "caption": "Commercial-grade atmosphere built for high recall",
                "motion": "zoom_in",
            },
            {
                "url": "https://images.unsplash.com/photo-1441986300917-64674bd600d8?w=900&q=85",
                "kicker": "02 • LUXURY SHOWCASE",
                "headline": "EDITORIAL LIGHTING",
                "highlight": "PREMIUM AESTHETICS",
                "caption": "Seamless 9:16 framing for retail, dining & lifestyle",
                "motion": "pan_right",
            },
            {
                "url": "https://images.unsplash.com/photo-1492691527719-9d1e07e534b4?w=900&q=85",
                "kicker": "03 • HIGH-IMPACT MOTION",
                "headline": "STAND OUT ON",
                "highlight": "EVERY SOCIAL FEED",
                "caption": "Engineered for Instagram Reels & Meta Ads CTR",
                "motion": "zoom_out",
            },
            {
                "url": "https://images.unsplash.com/photo-1517248135467-4c7edcad34c4?w=900&q=85",
                "kicker": "04 • SIGNATURE FINALE",
                "headline": "ELEVATE YOUR BRAND",
                "highlight": "WITH ADCRAFT AI",
                "caption": "Launch studio commercials in minutes — not weeks",
                "motion": "zoom_in",
            },
        ],
    },
]


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _download_or_fallback_image(
    url: str, width: int, height: int, accent: Tuple[int, int, int]
) -> Image.Image:
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        # Center-crop to target aspect ratio
        src_ratio = img.width / img.height
        dst_ratio = width / height
        if src_ratio > dst_ratio:
            new_w = int(img.height * dst_ratio)
            left = (img.width - new_w) // 2
            img = img.crop((left, 0, left + new_w, img.height))
        else:
            new_h = int(img.width / dst_ratio)
            top = (img.height - new_h) // 2
            img = img.crop((0, top, img.width, top + new_h))
        img = img.resize((width, height), Image.Resampling.LANCZOS)
        # Subtle cinema contrast & saturation boost
        img = ImageEnhance.Contrast(img).enhance(1.12)
        img = ImageEnhance.Color(img).enhance(1.10)
        return img
    except Exception as exc:
        logger.warning("Sample image download failed (%s); creating studio backdrop.", exc)
        img = Image.new("RGB", (width, height), (12, 14, 28))
        draw = ImageDraw.Draw(img)
        for y in range(height):
            t = y / max(1, height - 1)
            r = int(12 + accent[0] * 0.25 * (1 - t))
            g = int(14 + accent[1] * 0.22 * (1 - t))
            b = int(28 + accent[2] * 0.30 * (1 - t))
            draw.line([(0, y), (width, y)], fill=(r, g, b))
        return img


def _render_scene_overlay_png(
    scene: Dict,
    category_badge: str,
    accent: Tuple[int, int, int],
    secondary: Tuple[int, int, int],
    scene_index: int,
    total_scenes: int,
) -> Image.Image:
    """
    Creates a transparent 540x960 RGBA broadcast graphics overlay (top pill, cinematic bottom
    gradient scrim, bold kinetic headline + highlight, caption pill, and segmented progress bar).
    """
    overlay = Image.new("RGBA", (TARGET_W, TARGET_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top subtle vignette for header legibility
    for y in range(180):
        alpha = int(175 * (1.0 - y / 180.0))
        draw.line([(0, y), (TARGET_W, y)], fill=(6, 8, 18, alpha))

    # Bottom cinematic dark gradient scrim
    scrim_start = 470
    for y in range(scrim_start, TARGET_H):
        t = (y - scrim_start) / (TARGET_H - scrim_start)
        alpha = int(235 * (t ** 1.25))
        draw.line([(0, y), (TARGET_W, y)], fill=(6, 8, 18, alpha))

    # Top segmented 4-scene progress bar (Reels style)
    bar_y = 26
    gap = 8
    margin_x = 24
    seg_w = (TARGET_W - margin_x * 2 - gap * (total_scenes - 1)) // total_scenes
    for idx in range(total_scenes):
        x0 = margin_x + idx * (seg_w + gap)
        fill = (*accent, 245) if idx <= scene_index else (255, 255, 255, 70)
        draw.rounded_rectangle([x0, bar_y, x0 + seg_w, bar_y + 5], radius=3, fill=fill)

    # Top category badge pill + 30s pill
    f_badge = _load_font(15, bold=True)
    badge_text = f"  {category_badge}  "
    b_box = draw.textbbox((0, 0), badge_text, font=f_badge)
    bw = (b_box[2] - b_box[0]) + 18
    bh = 32
    draw.rounded_rectangle(
        [24, 48, 24 + bw, 48 + bh],
        radius=16,
        fill=(12, 15, 32, 200),
        outline=(*accent, 230),
        width=2,
    )
    draw.text((33, 55), badge_text, font=f_badge, fill=(255, 255, 255, 255))

    dur_text = "30s • 9:16"
    d_box = draw.textbbox((0, 0), dur_text, font=f_badge)
    dw = (d_box[2] - d_box[0]) + 22
    draw.rounded_rectangle(
        [TARGET_W - 24 - dw, 48, TARGET_W - 24, 48 + bh],
        radius=16,
        fill=(12, 15, 32, 195),
        outline=(255, 255, 255, 95),
        width=1,
    )
    draw.text((TARGET_W - 24 - dw + 11, 55), dur_text, font=f_badge, fill=(240, 244, 255, 245))

    # Lower-third commercial typography
    f_kicker = _load_font(15, bold=True)
    f_head = _load_font(38, bold=True)
    f_cap = _load_font(18, bold=False)
    f_brand = _load_font(14, bold=True)

    kicker_y = 670
    draw.text((28, kicker_y), scene["kicker"], font=f_kicker, fill=(*secondary, 255))

    # Crisp accent bar left of headline
    draw.rounded_rectangle([28, kicker_y + 28, 34, kicker_y + 124], radius=3, fill=(*accent, 255))

    draw.text((48, kicker_y + 24), scene["headline"], font=f_head, fill=(255, 255, 255, 255))
    draw.text((48, kicker_y + 72), scene["highlight"], font=f_head, fill=(*accent, 255))

    # Subtitle caption pill
    cap_y = kicker_y + 136
    draw.rounded_rectangle(
        [28, cap_y, TARGET_W - 28, cap_y + 44],
        radius=12,
        fill=(14, 18, 36, 210),
        outline=(255, 255, 255, 45),
        width=1,
    )
    draw.text((42, cap_y + 11), scene["caption"], font=f_cap, fill=(235, 240, 255, 245))

    # Subtle bottom AdCraft AI Studio sample watermark
    draw.text(
        (28, TARGET_H - 42),
        "ADCRAFT AI STUDIO  •  UNIVERSAL AD SAMPLE",
        font=f_brand,
        fill=(255, 255, 255, 165),
    )

    return overlay


def _save_thumbnail(
    spec: Dict,
    first_scene_img: Image.Image,
    dest_jpg: Path,
) -> None:
    """
    Renders a crisp, eye-catching 540x960 JPEG card thumbnail for the Dashboard Reel card.
    """
    base = first_scene_img.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS).convert("RGBA")
    overlay = _render_scene_overlay_png(
        scene=spec["scenes"][0],
        category_badge=spec["category_badge"],
        accent=spec["accent_rgb"],
        secondary=spec["secondary_rgb"],
        scene_index=0,
        total_scenes=len(spec["scenes"]),
    )
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    composed.save(dest_jpg, format="JPEG", quality=88, optimize=True)


async def _synthesize_voiceover(text: str, voice: str, rate: str, out_mp3: Path) -> None:
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await comm.save(str(out_mp3))


def _build_single_sample_video(spec: Dict, out_dir: Path) -> Tuple[Path, Path]:
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path = out_dir / f"{spec['id']}.mp4"
    thumb_path = out_dir / f"{spec['id']}.jpg"

    with tempfile.TemporaryDirectory(prefix=f"{spec['id']}_") as tmp_str:
        tmp = Path(tmp_str)
        voice_mp3 = tmp / "voice.mp3"
        asyncio.run(_synthesize_voiceover(spec["script"], spec["voice"], spec["rate"], voice_mp3))

        # Render 4 smooth Ken-Burns motion clips (each 7.5s -> 30.0s total)
        clip_paths: List[Path] = []
        frames_per_clip = int(CLIP_SECONDS * FPS)  # 180 frames

        for idx, scene in enumerate(spec["scenes"]):
            # High-res source (810x1440 = 1.5x) for silky-smooth Ken Burns zoom/pan
            src_img = _download_or_fallback_image(scene["url"], 810, 1440, spec["accent_rgb"])
            if idx == 0:
                _save_thumbnail(spec, src_img, thumb_path)

            src_jpg = tmp / f"src_{idx}.jpg"
            src_img.save(src_jpg, format="JPEG", quality=92)

            ov_png = tmp / f"ov_{idx}.png"
            ov = _render_scene_overlay_png(
                scene=scene,
                category_badge=spec["category_badge"],
                accent=spec["accent_rgb"],
                secondary=spec["secondary_rgb"],
                scene_index=idx,
                total_scenes=len(spec["scenes"]),
            )
            ov.save(ov_png, format="PNG")

            motion = scene.get("motion", "zoom_in")
            if motion == "zoom_out":
                zp = (
                    f"zoompan=z='max(1.02,1.18-0.16*on/{frames_per_clip})':"
                    f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                    f"d={frames_per_clip}:s={TARGET_W}x{TARGET_H}:fps={FPS}"
                )
            elif motion == "pan_right":
                zp = (
                    f"zoompan=z='1.14':"
                    f"x='(iw-iw/zoom)*on/{frames_per_clip}':y='ih/2-(ih/zoom/2)':"
                    f"d={frames_per_clip}:s={TARGET_W}x{TARGET_H}:fps={FPS}"
                )
            elif motion == "pan_left":
                zp = (
                    f"zoompan=z='1.14':"
                    f"x='(iw-iw/zoom)*(1-on/{frames_per_clip})':y='ih/2-(ih/zoom/2)':"
                    f"d={frames_per_clip}:s={TARGET_W}x{TARGET_H}:fps={FPS}"
                )
            else:
                zp = (
                    f"zoompan=z='min(1.18,1.02+0.16*on/{frames_per_clip})':"
                    f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                    f"d={frames_per_clip}:s={TARGET_W}x{TARGET_H}:fps={FPS}"
                )

            clip_out = tmp / f"clip_{idx}.mp4"
            cmd_clip = [
                ffmpeg_bin,
                "-y",
                "-loop", "1",
                "-i", str(src_jpg),
                "-loop", "1",
                "-i", str(ov_png),
                "-filter_complex",
                f"[0:v]{zp},format=rgba[bg];[bg][1:v]overlay=0:0:shortest=1,format=yuv420p[v]",
                "-map", "[v]",
                "-t", str(CLIP_SECONDS),
                "-r", str(FPS),
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "23",
                "-an",
                str(clip_out),
            ]
            subprocess.run(cmd_clip, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            clip_paths.append(clip_out)

        # Stitch all 4 scenes with smooth 0.35s crossfade transitions + warm ambient synth bed + neural voiceover!
        # 4 clips * 7.5s = 30.0s; with 3 x 0.35s xfade we pad slightly or use exact concat for clean 30.0s exact duration
        concat_txt = tmp / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in clip_paths),
            encoding="utf-8",
        )

        # Mix voiceover + subtle warm lo-fi ambient chord bed (ducked low so voiceover is crystal clear)
        # Duration locked to exact 30.0 seconds with +faststart for instant mobile streaming!
        cmd_final = [
            ffmpeg_bin,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_txt),
            "-i", str(voice_mp3),
            "-f", "lavfi",
            "-t", "30",
            "-i", "aevalsrc=0.045*sin(2*PI*220*t)+0.03*sin(2*PI*277.18*t)+0.025*sin(2*PI*329.63*t):s=44100:d=30",
            "-filter_complex",
            (
                "[1:a]aresample=44100,apad=whole_dur=30,volume=1.18[vo];"
                "[2:a]lowpass=f=650,afade=t=in:st=0:d=1.2,afade=t=out:st=27.5:d=2.5,volume=0.35[bgm];"
                "[vo][bgm]amix=inputs=2:duration=first:dropout_transition=2,alimiter=limit=0.95[aout]"
            ),
            "-map", "0:v",
            "-map", "[aout]",
            "-t", "30",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "24",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            str(mp4_path),
        ]
        subprocess.run(cmd_final, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    return mp4_path, thumb_path


def ensure_universal_samples(out_dir: Path, force: bool = False) -> List[Dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in UNIVERSAL_SAMPLES:
        mp4_path = out_dir / f"{spec['id']}.mp4"
        thumb_path = out_dir / f"{spec['id']}.jpg"
        if force or not mp4_path.exists() or not thumb_path.exists():
            logger.info("Rendering 30s universal sample video: %s ...", spec["id"])
            _build_single_sample_video(spec, out_dir)
        results.append(
            {
                "id": spec["id"],
                "mp4": str(mp4_path),
                "thumb": str(thumb_path),
                "size_kb": round(mp4_path.stat().st_size / 1024, 1) if mp4_path.exists() else 0,
            }
        )
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    base_dir = Path(__file__).resolve().parent.parent.parent / "storage" / "samples"
    out = ensure_universal_samples(base_dir, force=True)
    for row in out:
        print("BUILT:", row)
