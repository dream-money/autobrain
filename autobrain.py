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


def send_telegram(message: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Telegram secrets missing; skipping.")
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"},
            timeout=20,
        ).raise_for_status()
    except Exception as e:
        print(f"Telegram error: {e}")


def load_text(path: str, default: str = "") -> str:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return default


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


def generate_script(history: list, learnings: str, rules: str) -> dict:
    past_titles = [h.get("title", "") for h in history[-20:]]
    prompt = f"""You are AutoBrain, an autonomous YouTube Shorts director for the channel "Dream ideal".
Follow these monetization & safety rules strictly:
{rules}

Past learnings:
{learnings}

Recently used titles (DO NOT repeat these topics or phrasing):
{json.dumps(past_titles)}

Task:
Pick ONE fresh, fascinating, high-retention topic about human psychology, weird science, clever historical tricks, or everyday hidden mysteries.
Write a natural, conversational 40–52 second narration (~105–130 words).
Use human storytelling touches: curiosity hook in the first 2 seconds, short punchy sentences, occasional "..." or "—" for natural breathing pauses.

Return ONLY valid JSON with these exact keys:
{{
  "title": "Catchy curiosity title under 58 chars",
  "hook": "Short 4-6 word headline for the video frame",
  "narration": "Full spoken script with natural pauses",
  "description": "2-sentence YouTube description + 3 hashtags including #shorts",
  "tags": ["shorts", "psychology", "science", "facts"],
  "learning_note": "One sentence explaining why this angle should keep viewers watching"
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


def build_background(style: dict, hook: str, out_png: str):
    w, h = style["resolution"]
    top = style["palette"]["bg_top"]
    bot = style["palette"]["bg_bottom"]
    accent = tuple(style["palette"]["accent"])
    text_col = tuple(style["palette"]["text"])

    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)

    # Smooth vertical gradient (color grading base)
    for y in range(h):
        t = y / (h - 1)
        r = int(top[0] + (bot[0] - top[0]) * t)
        g = int(top[1] + (bot[1] - top[1]) * t)
        b = int(top[2] + (bot[2] - top[2]) * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    # Subtle ambient glow orbs (soft depth)
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((-180, 120, 620, 920), fill=(accent[0], accent[1], accent[2], 32))
    gd.ellipse((460, 1100, 1280, 1920), fill=(70, 140, 255, 38))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Minimal floating particles
    rng = random.Random(hash(hook) & 0xFFFFFFFF)
    for _ in range(45):
        px = rng.randint(40, w - 40)
        py = rng.randint(60, h - 60)
        pr = rng.randint(2, 5)
        draw.ellipse((px - pr, py - pr, px + pr, py + pr), fill=(255, 255, 255))

    # Top hook badge
    font_small = load_font(38, bold=True)
    badge_text = "DREAM IDEAL"
    draw.rounded_rectangle((w // 2 - 170, 150, w // 2 + 170, 218), radius=34, fill=(accent[0], accent[1], accent[2]))
    bbox = draw.textbbox((0, 0), badge_text, font=font_small)
    draw.text((w // 2 - (bbox[2] - bbox[0]) // 2, 163), badge_text, font=font_small, fill=(15, 20, 32))

    # Main hook headline
    font_hook = load_font(74, bold=True)
    wrapped = textwrap.wrap(hook.upper(), width=18)
    y_cursor = 340
    for line in wrapped[:3]:
        bb = draw.textbbox((0, 0), line, font=font_hook)
        draw.text((w // 2 - (bb[2] - bb[0]) // 2, y_cursor), line, font=font_hook, fill=text_col)
        y_cursor += 92

    img.save(out_png)


def render_video(bg_png: str, mp3_path: str, srt_path: str, out_mp4: str, duration: float):
    safe_srt = srt_path.replace("\\", "/").replace(":", "\\:")
    vf = (
        f"scale=1080:1920,"
        f"zoompan=z='min(zoom+0.0005,1.08)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,"
        f"subtitles='{safe_srt}':force_style='Alignment=2,MarginV=240,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=3,Bold=1'"
    )
    cmd = [
        "ffmpeg", "-y",
        "-loop", "1", "-i", bg_png,
        "-i", mp3_path,
        "-t", f"{duration + 0.4:.2f}",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        out_mp4,
    ]
    subprocess.run(cmd, check=True)


def upload_to_youtube(creds: Credentials, video_path: str, script: dict) -> str:
    yt = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": script["title"][:95],
            "description": script["description"],
            "tags": script.get("tags", ["shorts"]),
            "categoryId": "27",  # Education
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
        style = load_json("brain/visual_style.json", {})

        script = generate_script(history, learnings, rules)
        voice = random.choice(style.get("voice_pool", ["en-US-AndrewMultilingualNeural"]))

        mp3_path = "out/voice.mp3"
        srt_path = "out/subs.srt"
        bg_png = "out/bg.png"
        out_mp4 = "out/short.mp4"

        asyncio.run(make_voiceover(script["narration"], voice, mp3_path, srt_path))
        duration = get_audio_duration(mp3_path)
        build_background(style, script["hook"], bg_png)
        render_video(bg_png, mp3_path, srt_path, out_mp4, duration)

        video_id = upload_to_youtube(creds, out_mp4, script)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        history.append(
            {
                "date": now,
                "video_id": video_id,
                "title": script["title"],
                "voice": voice,
                "duration": round(duration, 1),
                "learning_note": script.get("learning_note", ""),
            }
        )
        save_json("brain/history.json", history)

        with open("brain/research_log.md", "a", encoding="utf-8") as f:
            f.write(
                f"\n## Upload: {now}\n"
                f"- **Title:** {script['title']}\n"
                f"- **Video:** https://youtube.com/shorts/{video_id}\n"
                f"- **Voice:** `{voice}` | **Duration:** {duration:.1f}s\n"
                f"- **Self-Learning Note:** {script.get('learning_note', '')}\n"
            )

        msg = (
            "<b>AutoBrain v2 Published!</b>\n\n"
            f"<b>Channel:</b> {ch['title']} ({ch['subs']} subs | {ch['views']} views)\n"
            f"<b>Title:</b> {script['title']}\n"
            f"<b>Voice:</b> {voice}\n"
            f"<b>Duration:</b> {duration:.1f}s\n"
            f"<b>Link:</b> https://youtube.com/shorts/{video_id}\n\n"
            f"<i>Learning:</i> {script.get('learning_note', '')}"
        )
        send_telegram(msg)
        print("AutoBrain v2 completed:", video_id)
    except Exception as e:
        send_telegram(f"<b>AutoBrain v2 Error</b>\n<code>{e}</code>")
        raise


if __name__ == "__main__":
    main()
    
