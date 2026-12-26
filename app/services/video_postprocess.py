from pathlib import Path
from typing import List, Optional
import logging
import shutil
import subprocess

logger = logging.getLogger(__name__)


def _resolve_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise RuntimeError("FFmpeg executable not found (install imageio-ffmpeg or ffmpeg).")


def _clip_has_audio(ffmpeg_exe: str, clip_path: Path) -> bool:
    """Quickly checks whether an MP4 clip contains an audio stream."""
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-i", str(clip_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
        return "Audio:" in (proc.stderr or "")
    except Exception:
        return True


def postprocess_reel_with_ffmpeg(
    clip_paths: List[Path],
    output_path: Path,
    logo_path: Optional[Path] = None,
    headline_text: Optional[str] = None,
    cta_text: Optional[str] = None,
    voiceover_audio_path: Optional[Path] = None,
    aspect_ratio: str = "9:16",
) -> Path:
    """
    Production FFmpeg Post-Processor & Multi-Scene 8s Clip Stitcher:
    - For a single clip: fast zero-reencode pass-through.
    - For 2+ 8-second storyboard clips: normalizes resolution/FPS/SAR and stitches
      all clips seamlessly into ONE continuous H.264/AAC MP4 with `+faststart`
      so Instagram Reels, WhatsApp, and mobile players play it cleanly.
    """
    if not clip_paths:
        raise ValueError("At least one video clip path is required for post-processing.")

    valid_clips = [p for p in clip_paths if p.exists() and p.stat().st_size > 0]
    if not valid_clips:
        raise RuntimeError("No valid video clips found on disk for stitching.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Single-clip fast path
    if len(valid_clips) == 1:
        primary_clip = valid_clips[0]
        if primary_clip != output_path:
            output_path.write_bytes(primary_clip.read_bytes())
        logger.info("Single-clip reel ready: %s", output_path.name)
        return output_path

    ffmpeg_exe = _resolve_ffmpeg_exe()
    if aspect_ratio == "16:9":
        w, h = 1280, 720
    elif aspect_ratio == "1:1":
        w, h = 720, 720
    else:
        w, h = 720, 1280

    # Check if all clips have audio; if mixed or missing, synthesize silence for silent clips
    audio_flags = [_clip_has_audio(ffmpeg_exe, p) for p in valid_clips]
    any_audio = any(audio_flags)

    cmd: List[str] = [ffmpeg_exe, "-y"]
    for clip in valid_clips:
        cmd.extend(["-i", str(clip)])

    filter_parts: List[str] = []
    concat_inputs: List[str] = []
    n = len(valid_clips)

    for idx in range(n):
        filter_parts.append(
            f"[{idx}:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},fps=30,format=yuv420p,setsar=1[v{idx}]"
        )
        if any_audio:
            if audio_flags[idx]:
                filter_parts.append(
                    f"[{idx}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[a{idx}]"
                )
            else:
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:8[a{idx}]"
                )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        else:
            concat_inputs.append(f"[v{idx}]")

    if any_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vout][aout]")
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[vout]")

    stitched_tmp = output_path.with_suffix(".stitched.mp4")
    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]"])
    if any_audio:
        cmd.extend(["-map", "[aout]", "-c:a", "aac", "-b:a", "128k"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(stitched_tmp),
        ]
    )

    logger.info("Stitching %d 8s clips via FFmpeg into %s", n, output_path.name)
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0 or not stitched_tmp.exists() or stitched_tmp.stat().st_size == 0:
        err_tail = (proc.stderr or "")[-400:]
        stitched_tmp.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg multi-clip stitch failed: {err_tail}")

    stitched_tmp.replace(output_path)
    logger.info("Successfully stitched %d clips -> %s (%d bytes)", n, output_path.name, output_path.stat().st_size)
    return output_path
