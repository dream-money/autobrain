import asyncio
import json
import os
import random
import re
import subprocess
import textwrap
from datetime import datetime, timezone

import edge_tts
import requests
from google import genai
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from groq import Groq
from PIL import Image, ImageDraw, ImageFont

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/drive.file",
]

os.makedirs("brain", exist_ok=True)
os.makedirs("out", exist_ok=True)

SCENE_PALETTES = [
    {"top": (12, 16, 30), "bot": (28, 42, 74), "accent": (255, 204, 64)},
    {"top": (18, 12, 32), "bot": (54, 24, 72), "accent": (255, 110, 140)},
    {"top": (10, 26, 28), "bot": (18, 62, 66), "accent": (72, 235, 195)},
    {"top": (26, 16, 14), "bot": (68, 36, 24), "accent": (255, 165, 65)},
    {"top": (14, 20, 36), "bot": (32, 54, 92), "accent": (110, 190, 255)},
    {"top": (16, 16, 22), "bot": (38, 34, 56), "accent": (245, 210, 90)},
]


def send_telegram(message: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Telegram secrets missing; skipping.")
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message[:4000], "parse_mode": "HTML"},
            timeout=20,
        ).raise_for_status()
    except Exception as e:
        print(f"Telegram error: {e}")


def load_text(path: str, limit: int = 3500) -> str:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()[-limit:]
    return ""


def load_json(path: str, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_google_creds() -> Credentials:
    creds = Credentials(
        token=None,
        refresh_token=os.environ["GOOGLE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["GOOGLE_CLIENT_ID"],
        client_secret=os.environ["GOOGLE_CLIENT_SECRET"],
        scopes=SCOPES,
    )
    creds.refresh(Request())
    return creds


def call_llm(prompt: str) -> str:
    gemini_key = os.environ.get("GEMINI_API_KEY")
    groq_key = os.environ.get("GROQ_API_KEY")

    if gemini_key:
        try:
            client = genai.Client(api_key=gemini_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            if resp.text:
                return resp.text
        except Exception as e:
            print(f"Gemini fallback to Groq: {e}")

    if groq_key:
        client = Groq(api_key=groq_key)
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.85,
        )
        return resp.choices[0].message.content

    raise RuntimeError("Neither GEMINI_API_KEY nor GROQ_API_KEY worked.")


def extract_json(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"LLM did not return JSON:\n{raw[:300]}")
    return json.loads(cleaned[start : end + 1])


def generate_script(history: list, learnings: str, rules: str, daily_knowledge: str, visual_qa: str) -> dict:
    past_titles = [h.get("title", "") for h in history[-25:]]
    prompt = f"""You are AutoBrain v3, an autonomous YouTube Shorts director for the channel "Dream ideal".

Monetization & safety rules (follow strictly):
{rules}

Past learnings:
{learnings}

Today's autonomous web research (use these insights & ideas when relevant):
{daily_knowledge}

Recent Visual QA feedback from our own previous videos (avoid repeating these mistakes):
{visual_qa}

Recently used titles (DO NOT repeat these topics or phrasing):
{json.dumps(past_titles)}

Task:
Pick ONE fresh, fascinating, high-retention topic about human psychology, weird science, clever historical tricks, or everyday hidden mysteries.
Write a natural, conversational 38–50 second narration (~100–125 words) with a strong curiosity hook in the first 2 seconds and natural pauses ("..." or "—").
Make the final sentence loop cleanly back into the first sentence for higher replay retention.
Also split the story into EXACTLY 6 short visual scenes (each with a punchy 2-4 word title and a 1-sentence visual caption card) so the screen changes every few seconds.

Return ONLY valid JSON with these exact keys:
{{
  "title": "Catchy curiosity title under 58 chars",
  "description": "2-sentence YouTube description + 3 hashtags including #shorts",
  "tags": ["shorts", "psychology", "science", "facts"],
  "learning_note": "One sentence explaining why this angle should keep viewers watching",
  "narration": "Full spoken script with natural pauses",
  "scenes": [
    {{"label": "HOOK", "headline": "2-4 WORD PUNCH", "subtext": "Short supporting line (max 7 words)"}},
    {{"label": "THE TRAP", "headline": "2-4 WORD PUNCH", "subtext": "Short supporting line"}},
    {{"label": "WHY IT HAPPENS", "headline": "2-4 WORD PUNCH", "subtext": "Short supporting line"}},
    {{"label": "THE TWIST", "headline": "2-4 WORD PUNCH", "subtext": "Short supporting line"}},
    {{"label": "PROOF", "headline": "2-4 WORD PUNCH", "subtext": "Short supporting line"}},
    {{"label": "TAKEAWAY", "headline": "2-4 WORD PUNCH", "subtext": "Short supporting line"}}
  ]
}}"""
    raw = call_llm(prompt)
    return extract_json(raw)


async def make_voiceover(text: str, voice: str, mp3_path: str, srt_path: str):
    comm = edge_tts.Communicate(text=text, voice=voice, rate="+2%", pitch="+0Hz")
    submaker = edge_tts.SubMaker()
    with open(mp3_path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                submaker.feed(chunk)
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(submaker.get_srt())


def get_audio_duration(mp3_path: str) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            mp3_path,
        ],
        text=True,
    ).strip()
    return float(out)


def load_font(size: int, bold: bool = True):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_scene_image(scene: dict, idx: int, total: int, out_png: str):
    w, h = 1080, 1920
    pal = SCENE_PALETTES[idx % len(SCENE_PALETTES)]
    top, bot, accent = pal["top"], pal["bot"], pal["accent"]

    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)

    for y in range(h):
        t = y / (h - 1)
        r = int(top[0] + (bot[0] - top[0]) * t)
        g = int(top[1] + (bot[1] - top[1]) * t)
        b = int(top[2] + (bot[2] - top[2]) * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for gx in range(0, w, 120):
        od.line([(gx, 0), (gx, h)], fill=(255, 255, 255, 10), width=1)
    for gy in range(0, h, 120):
        od.line([(0, gy), (w, gy)], fill=(255, 255, 255, 10), width=1)

    ox = -150 + (idx * 180) % 700
    oy = 220 + (idx * 210) % 900
    od.ellipse((ox, oy, ox + 780, oy + 780), fill=(accent[0], accent[1], accent[2], 38))
    od.ellipse((w - ox - 500, h - oy - 400, w - ox + 220, h - oy + 320), fill=(255, 255, 255, 18))

    rng = random.Random(1000 + idx * 77 + hash(scene.get("headline", "")) & 0xFFFF)
    for _ in range(55):
        px = rng.randint(40, w - 40)
        py = rng.randint(80, h - 80)
        pr = rng.randint(2, 6)
        alpha = rng.randint(70, 210)
        od.ellipse((px - pr, py - pr, px + pr, py + pr), fill=(255, 255, 255, alpha))

    od.rounded_rectangle((78, 520, w - 78, 1140), radius=42, fill=(10, 14, 26, 155), outline=(accent[0], accent[1], accent[2], 140), width=4)
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    bar_margin = 80
    bar_w = w - 2 * bar_margin
    draw.rounded_rectangle((bar_margin, 110, bar_margin + bar_w, 126), radius=8, fill=(50, 58, 78))
    fill_w = int(bar_w * ((idx + 1) / total))
    draw.rounded_rectangle((bar_margin, 110, bar_margin + fill_w, 126), radius=8, fill=accent)

    font_meta = load_font(34, bold=True)
    draw.text((bar_margin, 155), f"SCENE 0{idx + 1} / 0{total}", font=font_meta, fill=accent)
    brand = "DREAM IDEAL"
    bb_b = draw.textbbox((0, 0), brand, font=font_meta)
    draw.text((w - bar_margin - (bb_b[2] - bb_b[0]), 155), brand, font=font_meta, fill=(210, 220, 240))

    font_pill = load_font(34, bold=True)
    label = scene.get("label", f"PART {idx + 1}").upper()[:18]
    bb_p = draw.textbbox((0, 0), label, font=font_pill)
    pw = (bb_p[2] - bb_p[0]) + 64
    draw.rounded_rectangle((w // 2 - pw // 2, 575, w // 2 + pw // 2, 645), radius=35, fill=accent)
    draw.text((w // 2 - (bb_p[2] - bb_p[0]) // 2, 591), label, font=font_pill, fill=(14, 18, 28))

    font_head = load_font(78, bold=True)
    headline = scene.get("headline", "").upper()
    wrapped = textwrap.wrap(headline, width=14)
    y_cur = 700
    for line in wrapped[:3]:
        bb = draw.textbbox((0, 0), line, font=font_head)
        draw.text((w // 2 - (bb[2] - bb[0]) // 2, y_cur), line, font=font_head, fill=(248, 250, 255))
        y_cur += 94

    font_sub = load_font(42, bold=False)
    sub = scene.get("subtext", "")
    wrapped_sub = textwrap.wrap(sub, width=28)
    y_sub = max(y_cur + 24, 965)
    for line in wrapped_sub[:2]:
        bb = draw.textbbox((0, 0), line, font=font_sub)
        draw.text((w // 2 - (bb[2] - bb[0]) // 2, y_sub), line, font=font_sub, fill=(190, 204, 228))
        y_sub += 54

    img.save(out_png)


def render_multi_scene_video(scenes: list, mp3_path: str, srt_path: str, out_mp4: str, duration: float):
    num = len(scenes)
    seg_dur = max((duration + 0.4) / num, 2.0)
    clip_paths = []

    for i, sc in enumerate(scenes):
        png = f"out/scene_{i}.png"
        clip = f"out/clip_{i}.mp4"
        render_scene_image(sc, i, num, png)

        if i % 2 == 0:
            z_expr = "min(zoom+0.0012,1.10)"
        else:
            z_expr = "if(lte(zoom,1.0),1.10,max(1.001,zoom-0.0012))"

        frames = int(seg_dur * 30)
        vf = (
            f"scale=1080:1920,"
            f"zoompan=z='{z_expr}':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,"
            f"fade=t=in:st=0:d=0.25,fade=t=out:st={max(seg_dur - 0.25, 0.1):.2f}:d=0.25"
        )
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-loop", "1", "-i", png,
                "-t", f"{seg_dur:.2f}",
                "-vf", vf,
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                "-an",
                clip,
            ],
            check=True,
        )
        clip_paths.append(clip)

    concat_txt = "out/concat.txt"
    with open(concat_txt, "w", encoding="utf-8") as f:
        for cp in clip_paths:
            f.write(f"file '{os.path.abspath(cp)}'\n")

    raw_video = "out/raw_video.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", raw_video],
        check=True,
    )

    safe_srt = srt_path.replace("\\", "/").replace(":", "\\:")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", raw_video,
            "-i", mp3_path,
            "-vf", f"subtitles='{safe_srt}':force_style='Alignment=2,MarginV=240,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=3,Bold=1'",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            out_mp4,
        ],
        check=True,
    )


def inspect_rendered_video(video_path: str, duration: float, title: str) -> str:
    """Extract 3 frames from the rendered Short and have Gemini critique the visuals."""
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_key:
        return "Visual QA skipped (no GEMINI_API_KEY)."

    timestamps = [1.0, max(duration * 0.45, 2.0), max(duration * 0.85, 3.0)]
    images = []
    for i, ts in enumerate(timestamps):
        frame_path = f"out/qa_frame_{i}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", video_path, "-vframes", "1", "-q:v", "4", frame_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.path.exists(frame_path):
            images.append(Image.open(frame_path))

    if not images:
        return "Visual QA skipped (could not extract frames)."

    try:
        client = genai.Client(api_key=gemini_key)
        prompt = (
            f"You are a strict YouTube Shorts visual QA reviewer inspecting 3 frames "
            f"(start, middle, end) from the video '{title}'. In 3 short bullet points, report: "
            "1) Any caption overlap, clipping, misalignment, or readability issues. "
            "2) Whether the visuals look too static/plain to stop a scroll. "
            "3) One specific fix for the next render."
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt, *images],
        )
        critique = resp.text.strip()
    except Exception as e:
        critique = f"Visual QA failed: {e}"

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with open("brain/visual_qa_log.md", "a", encoding="utf-8") as f:
        f.write(f"\n## Visual QA: {title} ({now})\n{critique}\n")
    return critique


def upload_to_youtube(creds: Credentials, video_path: str, script: dict) -> str:
    yt = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": script["title"][:95],
            "description": script["description"],
            "tags": script.get("tags", ["shorts"]),
            "categoryId": "27",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(video_path, mimetype="video/mp4", resumable=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    return resp["id"]


def check_channel(creds: Credentials) -> dict:
    yt = build("youtube", "v3", credentials=creds)
    res = yt.channels().list(part="snippet,statistics", mine=True).execute()
    ch = res["items"][0]
    return {
        "title": ch["snippet"]["title"],
        "subs": int(ch["statistics"].get("subscriberCount", 0)),
        "views": int(ch["statistics"].get("viewCount", 0)),
    }


def main():
    try:
        creds = get_google_creds()
        ch = check_channel(creds)
        history = load_json("brain/history.json", [])
        learnings = load_text("brain/learnings.md")
        rules = load_text("brain/monetization_rules.md")
        daily_knowledge = load_text("brain/daily_knowledge.md")
        visual_qa = load_text("brain/visual_qa_log.md", limit=1500)
        style = load_json("brain/visual_style.json", {})

        script = generate_script(history, learnings, rules, daily_knowledge, visual_qa)
        scenes = script.get("scenes", [])
        if len(scenes) < 4:
            scenes = [
                {"label": "HOOK", "headline": script["title"][:28], "subtext": "Here is what actually happens."},
                {"label": "INSIGHT", "headline": "THE HIDDEN PATTERN", "subtext": "Your brain follows a loop."},
                {"label": "PROOF", "headline": "WHY IT WORKS", "subtext": "Notice it in daily life."},
                {"label": "TAKEAWAY", "headline": "USE THIS TODAY", "subtext": "Small shifts beat force."},
            ]

        voice = random.choice(style.get("voice_pool", ["en-US-AndrewMultilingualNeural"]))
        mp3_path = "out/voice.mp3"
        srt_path = "out/subs.srt"
        out_mp4 = "out/short.mp4"

        asyncio.run(make_voiceover(script["narration"], voice, mp3_path, srt_path))
        duration = get_audio_duration(mp3_path)
        render_multi_scene_video(scenes, mp3_path, srt_path, out_mp4, duration)
        qa_notes = inspect_rendered_video(out_mp4, duration, script["title"])

        video_id = upload_to_youtube(creds, out_mp4, script)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        history.append(
            {
                "date": now,
                "video_id": video_id,
                "title": script["title"],
                "voice": voice,
                "scenes": len(scenes),
                "duration": round(duration, 1),
                "learning_note": script.get("learning_note", ""),
            }
        )
        save_json("brain/history.json", history)

        with open("brain/research_log.md", "a", encoding="utf-8") as f:
            f.write(
                f"\n## Upload (v3): {now}\n"
                f"- **Title:** {script['title']}\n"
                f"- **Video:** https://youtube.com/shorts/{video_id}\n"
                f"- **Voice:** `{voice}` | **Scenes:** {len(scenes)} | **Duration:** {duration:.1f}s\n"
                f"- **Self-Learning Note:** {script.get('learning_note', '')}\n"
            )

        safe_qa = qa_notes.replace("<", "&lt;").replace(">", "&gt;")[:900]
        msg = (
            "<b>AutoBrain v3 Published!</b>\n\n"
            f"<b>Channel:</b> {ch['title']} ({ch['subs']} subs | {ch['views']} views)\n"
            f"<b>Title:</b> {script['title']}\n"
            f"<b>Scenes:</b> {len(scenes)} animated cards | <b>Voice:</b> {voice}\n"
            f"<b>Duration:</b> {duration:.1f}s\n"
            f"<b>Link:</b> https://youtube.com/shorts/{video_id}\n\n"
            f"<b>Visual QA Critique:</b>\n{safe_qa}"
        )
        send_telegram(msg)
        print("AutoBrain v3 completed:", video_id)
    except Exception as e:
        send_telegram(f"<b>AutoBrain v3 Error</b>\n<code>{e}</code>")
        raise


if __name__ == "__main__":
    main()
    
