"""
Generates 3 REAL 30-second (2x15s stitched) 9:16 sample video ads using Google Gemini Omni
(`gemini-omni-1.2-flash`, the exact model our app uses for AI Video Ads) + real video-frame
thumbnails + 3 REAL AI sample posters/banners via Google Gemini Image (`gemini-3.1-flash-image`).
"""

import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import imageio_ffmpeg

from app.config import get_settings
from app.services.gemini_service import (
    generate_banner_bytes,
    poll_omni_video_job,
    save_omni_video_to_temp,
    start_omni_video_job,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
settings = get_settings()
SAMPLES_DIR = settings.STORAGE_DIR / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


VIDEO_SPECS: List[Dict[str, Any]] = [
    {
        "id": "sample_ugc_voiceover",
        "clips": [
            (
                "Vertical 9:16 ultra-realistic 15-second commercial UGC Reel shot on cinema camera. "
                "A charismatic, warm 27-year-old Indian female creator in a crisp olive blazer over a white tee "
                "stands inside a bright, sunlit modern boutique studio with warm plants and soft violet-cyan bokeh lights. "
                "She looks straight into the lens with expressive hand gestures, genuine smile, and lively natural eye contact. "
                "She begins speaking immediately at 0.2s and speaks continuously through 14.5s with crisp studio audio, natural lip-sync, "
                "and subtle upbeat modern music bed: "
                "\"Stop scrolling for just five seconds! Whether you run a cafe, fashion boutique, salon, clinic, or online brand, "
                "customers always buy from real faces they trust. Look how effortless it is to turn one simple business offer into a "
                "high-converting viral Reel without hiring an expensive shoot crew!\""
            ),
            (
                "Vertical 9:16 ultra-realistic 15-second continuation shot matching the exact same 27-year-old Indian female creator "
                "in the exact same olive blazer and white tee inside the same sunlit studio with soft violet-cyan bokeh. "
                "Smooth dynamic push-in as she holds up a glowing smartphone displaying vibrant brand ads, then smiles warmly at the camera. "
                "She speaks continuously from 0.2s through 14.5s with energetic natural lip-sync, clear studio vocal audio, and uplifting beat: "
                "\"With studio-grade AI voiceover, razor-sharp captions, and your own brand colors, every single post looks like a "
                "flagship agency commercial. Post directly to Instagram in one tap, attract three times more daily inquiries, and "
                "watch your business grow faster starting today!\""
            ),
        ],
    },
    {
        "id": "sample_presenter_product",
        "clips": [
            (
                "Vertical 9:16 high-end 15-second hybrid commercial Reel combining a real human host AND cinematic macro product shots. "
                "Opening shot (0-6s): A confident, sharply dressed 30-year-old Indian male brand host in a tailored navy jacket stands in "
                "a sleek luxury showroom with warm emerald and cyan studio rim lighting, smiling directly into camera. "
                "Cut (6-15s): Seamless whip-pan into a jaw-dropping slow-motion 360-degree studio macro hero shot of a sleek luxury "
                "minimalist smartwatch and artisan perfume bottle rotating on a dark reflective obsidian pedestal with golden rim light and subtle mist. "
                "The host speaks continuously from 0.2s through 14.5s with authoritative warm commercial voiceover, natural lip-sync while on screen, "
                "and crisp cinematic sound design: "
                "\"Great products deserve cinema quality! Open with a confident human host who earns instant trust, then cut straight into "
                "razor-sharp macro studio views that make every detail of your product look utterly irresistible.\""
            ),
            (
                "Vertical 9:16 high-end 15-second commercial continuation matching the exact same sleek luxury showroom and emerald-gold studio lighting. "
                "Opening (0-8s): Macro close-up lifestyle shots of hands unboxing a premium matte product box with soft light rays and crisp golden highlights. "
                "Cut (8-15s): Returns to the exact same confident Indian male host in the navy jacket smiling warmly with an inviting gesture toward camera. "
                "Continuous engaging commercial voiceover from 0.2s through 14.5s with upbeat bass groove and signature chime finale: "
                "\"Showcase real craftsmanship, highlight your limited-time launch offer, and turn casual scrollers into instant WhatsApp "
                "and store buyers. Give your brand a million-dollar presence — create your product cinema Reel right now!\""
            ),
        ],
    },
    {
        "id": "sample_pure_cinematic",
        "clips": [
            (
                "Vertical 9:16 pure luxury 15-second Apple-and-Nike-tier commercial film ad with ZERO talking presenter — purely breathtaking cinematography. "
                "Shot 1 (0-5s): Dramatic slow-motion dolly through a sleek dark-gold architectural studio as luminous amber and rose light beams sweep across glass and marble. "
                "Shot 2 (5-10s): Ultra-sharp macro slow-motion shot of artisan espresso pouring in rich golden crema alongside shimmering luxury retail textures. "
                "Shot 3 (10-15s): Dynamic aerial glide over an illuminated luxury storefront showcase glowing at twilight with cinematic lens flare. "
                "Deep, resonant, authoritative English commercial narrator speaks continuously from 0.2s to 14.5s over lush cinematic orchestral-electronic music and crisp whoosh SFX: "
                "\"Some brands shout for attention. Iconic brands command it. Pure cinematic lighting, seamless visual drama, and studio sound design "
                "crafted to lift your business far above every competitor.\""
            ),
            (
                "Vertical 9:16 pure luxury 15-second commercial film finale matching the exact same dark-gold and rose cinematic color grade, ZERO presenter. "
                "Shot 1 (0-7s): High-speed stylized match-cut montage of glowing luxury packaging, sleek modern tech surfaces, and warm festive golden bokeh particles floating in slow motion. "
                "Shot 2 (7-15s): Dramatic slow pull-back revealing a radiant, minimalist luxury neon-lit studio stage bathed in warm gold and deep obsidian light. "
                "Deep authoritative commercial narrator speaks continuously from 0.2s through 14.5s with swelling cinematic percussion resolving on a crisp resonant chord: "
                "\"From flagship product launches to festive mega-sales across Instagram Reels and Meta Ads, turn everyday viewers into loyal buyers "
                "effortlessly. Elevate your brand with pure cinema today.\""
            ),
        ],
    },
]

POSTER_SPECS: List[Dict[str, str]] = [
    {
        "filename": "sample_poster_1.png",
        "aspect_ratio": "9:16",
        "prompt": (
            "Ultra-premium 9:16 luxury commercial promotional poster design for an upscale modern lifestyle brand. "
            "Headline at top in crisp bold editorial typography: 'GRAND SEASON SALE'. "
            "Sub-badge: 'FLAT 40% OFF • LIMITED WEEKEND'. "
            "Centerpiece: photorealistic studio flat-lay of luxury watch, designer sunglasses, leather bag, and artisan coffee cup "
            "arranged on dark obsidian marble with warm golden and subtle violet rim lighting. "
            "Clean bottom CTA pill: 'SHOP NOW • EXCLUSIVE OFFER'. "
            "Zero hex codes, zero garbled text, agency art-director grade layout."
        ),
    },
    {
        "filename": "sample_poster_2.png",
        "aspect_ratio": "16:9",
        "prompt": (
            "Ultra-premium 16:9 widescreen commercial website hero banner for a modern premium brand launch. "
            "Split editorial composition: left side features bold clean white typography 'NEW COLLECTION LAUNCH' with crisp subtitle "
            "'UP TO 30% OFF LAUNCH OFFER' and a sleek glowing button 'EXPLORE NOW'. "
            "Right side features a dramatic studio macro shot of sleek luxury minimalist headphones and matte black packaging illuminated by "
            "soft cyan and warm amber rim lights on a deep navy-obsidian studio backdrop. "
            "Zero hex codes, crystal-clear crisp lettering, Apple/Stripe-tier commercial design."
        ),
    },
    {
        "filename": "sample_poster_3.png",
        "aspect_ratio": "1:1",
        "prompt": (
            "Ultra-premium 1:1 square Instagram feed commercial ad poster for a luxury artisan cafe & gourmet brand. "
            "Top clean editorial headline: 'SIGNATURE CRAFT COMBO'. "
            "Prominent warm gold offer tag: 'BUY 1 GET 1 FREE'. "
            "Centerpiece: mouth-watering photorealistic close-up of freshly poured iced latte with swirling cream and flaky golden croissant "
            "on warm dark walnut wood with soft atmospheric steam and sunlit bokeh. "
            "Clean bottom pill: 'ORDER TODAY'. Zero hex codes, magazine-grade food advertising."
        ),
    },
]


def stitch_and_extract_thumb(clip_paths: List[Path], out_mp4: Path, out_jpg: Path) -> None:
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="stitch_gem_") as tmp_str:
        tmp = Path(tmp_str)
        norm_clips: List[Path] = []
        for idx, cp in enumerate(clip_paths):
            norm = tmp / f"norm_{idx}.mp4"
            # Normalize every clip to exact 540x960 (crisp 9:16 HD, fast mobile streaming), 30fps, yuv420p, 44.1kHz stereo AAC
            cmd_norm = [
                ffmpeg_bin,
                "-y",
                "-i", str(cp),
                "-vf", "scale=540:960:force_original_aspect_ratio=increase,crop=540:960,fps=30,format=yuv420p",
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "23",
                "-c:a", "aac",
                "-ar", "44100",
                "-ac", "2",
                "-b:a", "128k",
                str(norm),
            ]
            subprocess.run(cmd_norm, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            norm_clips.append(norm)

        concat_txt = tmp / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in norm_clips),
            encoding="utf-8",
        )

        cmd_concat = [
            ffmpeg_bin,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_txt),
            "-c", "copy",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd_concat, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        # Extract authentic crisp JPEG thumbnail frame from the REAL Gemini AI video at t=2.0s!
        cmd_thumb = [
            ffmpeg_bin,
            "-y",
            "-ss", "2.0",
            "-i", str(out_mp4),
            "-vframes", "1",
            "-q:v", "2",
            str(out_jpg),
        ]
        subprocess.run(cmd_thumb, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main() -> None:
    # 1. Generate 3 REAL Gemini AI Sample Posters & Banners first (fast, ~10-15s total)
    for pspec in POSTER_SPECS:
        dest = SAMPLES_DIR / pspec["filename"]
        logger.info("Generating AI sample image: %s (%s)...", pspec["filename"], pspec["aspect_ratio"])
        img_bytes, mdl = generate_banner_bytes(
            prompt=pspec["prompt"],
            aspect_ratio=pspec["aspect_ratio"],
        )
        dest.write_bytes(img_bytes)
        logger.info("Saved %s (%d KB) via %s", dest.name, len(img_bytes) // 1024, mdl)

    # 2. Launch all 6 Gemini Omni 15s 9:16 720p video clips in parallel (2x15s = 30s per sample!)
    jobs: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="gem_samples_") as work_str:
        work = Path(work_str)
        for vspec in VIDEO_SPECS:
            for c_idx, prompt in enumerate(vspec["clips"]):
                logger.info("Starting Gemini Omni 15s clip: %s [part %d/2]...", vspec["id"], c_idx + 1)
                inter_id, mdl = start_omni_video_job(
                    visual_prompt=prompt,
                    aspect_ratio="9:16",
                    duration_seconds=15,
                    resolution="720p",
                )
                jobs.append(
                    {
                        "video_id": vspec["id"],
                        "part": c_idx,
                        "inter_id": inter_id,
                        "model": mdl,
                        "done": False,
                        "path": work / f"{vspec['id']}_p{c_idx}.mp4",
                    }
                )
                time.sleep(0.8)

        # Poll all 6 jobs until complete
        deadline = time.time() + 600
        while not all(j["done"] for j in jobs):
            if time.time() > deadline:
                raise TimeoutError("Timed out waiting for Gemini Omni sample clips.")
            time.sleep(8)
            for j in jobs:
                if j["done"]:
                    continue
                inter = poll_omni_video_job(j["inter_id"])
                st = getattr(inter, "status", "in_progress")
                logger.info("Poll %s part %d -> %s", j["video_id"], j["part"] + 1, st)
                if st == "completed":
                    save_omni_video_to_temp(inter, str(j["path"]))
                    j["done"] = True
                    logger.info("Downloaded %s (%d KB)", j["path"].name, j["path"].stat().st_size // 1024)
                elif st not in ("in_progress", "requires_action"):
                    errs = getattr(inter, "errors", None)
                    raise RuntimeError(f"Gemini Omni failed for {j['video_id']} part {j['part']+1}: {st} {errs}")

        # Stitch each pair of 15s clips -> 30s HD MP4 + extract real video frame thumbnail!
        for vspec in VIDEO_SPECS:
            vid = vspec["id"]
            parts = sorted([j for j in jobs if j["video_id"] == vid], key=lambda x: x["part"])
            clip_paths = [p["path"] for p in parts]
            out_mp4 = SAMPLES_DIR / f"{vid}.mp4"
            out_jpg = SAMPLES_DIR / f"{vid}.jpg"
            stitch_and_extract_thumb(clip_paths, out_mp4, out_jpg)
            logger.info(
                "FINAL GEMINI SAMPLE READY: %s (%.1f KB) + thumb %s (%.1f KB)",
                out_mp4.name,
                out_mp4.stat().st_size / 1024,
                out_jpg.name,
                out_jpg.stat().st_size / 1024,
            )


if __name__ == "__main__":
    main()
