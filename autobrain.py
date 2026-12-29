import asyncio
import json
import math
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


def generate_plan_and_script(
    history: list,
    learnings: str,
    rules: str,
    daily_knowledge: str,
    visual_qa: str,
    directives: dict,
) -> dict:
    past_titles = [h.get("title", "") for h in history[-25:]]
    prompt = f"""You are AutoBrain, a fully autonomous YouTube Shorts director & art director for "Dream ideal".
YOU decide the topic, hook, script, AND the entire visual direction (colors, layout variety, motion, and subtitle settings). Do NOT repeat past mistakes.

Monetization & safety rules:
{rules}

Past learnings:
{learnings}

Today's autonomous research:
{daily_knowledge}

SELF-CRITIQUE FROM OUR PREVIOUS VIDEOS (FIX EVERY SINGLE ISSUE):
{visual_qa}

CURRENT ACTIVE VISUAL DIRECTIVES (YOU MUST OBEY/UPDATE THESE):
{json.dumps(directives, indent=2)}

Recently used titles (DO NOT repeat):
{json.dumps(past_titles)}

Available programmatic layout types you can mix across the 6 scenes:
- "kinetic_bold": huge full-width typographic punch centered in frame, strong accent bar
- "progress_ring": glowing circular percentage/gauge graphic with headline below
- "split_bars": vertical animated-style comparison bars with bold takeaway text
- "minimal_quote": clean editorial layout with oversized quotation marks & sharp contrast
- "spotlight_card": tilted/elevated glowing accent panel positioned dynamically
- "timeline_steps": 3-step visual flow indicator showing progression

Task:
1. Pick ONE fresh, high-retention topic in psychology, behavioral science, weird science, or hidden everyday mysteries.
2. Write a 35-48 second conversational narration (~95-120 words) with an instant contradiction hook in the first 2 seconds and a final sentence that loops cleanly into the first line. Spell out dates/numbers naturally as spoken words.
3. Decide your own visual direction: choose `use_subtitles` (false is strongly recommended if headlines already cover the narration, to avoid duplicate/overlapping text!), `bg_style` ("gradient", "grid", "radial", or "bands"), and a distinct `layout`, `bg_top` [R,G,B], `bg_bot` [R,G,B], `accent` [R,G,B], and `metric_value` (0-100) for EACH of the 6 scenes.

Return ONLY valid JSON:
{{
  "title": "Catchy curiosity title under 58 chars",
  "description": "2-sentence description + 3 hashtags including #shorts",
  "tags": ["shorts", "psychology", "science", "facts"],
  "learning_note": "One sentence explaining what you changed this time based on past critiques",
  "visual_plan": {{
    "style_name": "Short name for this video's chosen look",
    "use_subtitles": false,
    "subtitle_margin_v": 180,
    "bg_style": "radial"
  }},
  "narration": "Full spoken script with natural pauses",
  "scenes": [
    {{
      "label": "HOOK",
      "layout": "kinetic_bold",
      "headline": "2-4 WORD PUNCH",
      "subtext": "Short supporting line (max 7 words)",
      "bg_top": [14, 18, 34],
      "bg_bot": [32, 48, 88],
      "accent": [255, 204, 64],
      "metric_value": 85
    }}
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


def safe_rgb(val, fallback):
    if isinstance(val, list) and len(val) == 3:
        return tuple(max(0, min(255, int(c))) for c in val)
    return fallback


def draw_background(w: int, h: int, top: tuple, bot: tuple, accent: tuple, bg_style: str, idx: int) -> Image.Image:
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

    if bg_style == "grid":
        for gx in range(0, w, 90):
            od.line([(gx, 0), (gx, h)], fill=(255, 255, 255, 16), width=2)
        for gy in range(0, h, 90):
            od.line([(0, gy), (w, gy)], fill=(255, 255, 255, 16), width=2)
    elif bg_style == "bands":
        for b_i in range(0, 6):
            by = int((b_i * 360 + idx * 90) % h)
            od.polygon([(0, by), (w, by - 180), (w, by - 60), (0, by + 120)], fill=(accent[0], accent[1], accent[2], 18))
    elif bg_style == "radial":
        cx = w // 2 + int(math.sin(idx * 1.4) * 200)
        cy = h // 2 + int(math.cos(idx * 1.1) * 220)
        for rad, alpha in [(680, 18), (480, 26), (300, 36)]:
            od.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(accent[0], accent[1], accent[2], alpha))

    rng = random.Random(2026 + idx * 131)
    for _ in range(40):
        px, py = rng.randint(30, w - 30), rng.randint(50, h - 50)
        pr = rng.randint(2, 6)
        od.ellipse((px - pr, py - pr, px + pr, py + pr), fill=(255, 255, 255, rng.randint(45, 160)))

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def render_scene_image(scene: dict, idx: int, total: int, bg_style: str, out_png: str):
    w, h = 1080, 1920
    top = safe_rgb(scene.get("bg_top"), (14, 18, 34))
    bot = safe_rgb(scene.get("bg_bot"), (32, 48, 84))
    accent = safe_rgb(scene.get("accent"), (255, 204, 64))
    layout = scene.get("layout", "kinetic_bold")
    metric = max(5, min(100, int(scene.get("metric_value", 70))))

    img = draw_background(w, h, top, bot, accent, bg_style, idx)
    draw = ImageDraw.Draw(img)

    margin = 84
    bar_w = w - 2 * margin
    draw.rounded_rectangle((margin, 150, margin + bar_w, 166), radius=8, fill=(55, 65, 88))
    draw.rounded_rectangle((margin, 150, margin + int(bar_w * ((idx + 1) / total)), 166), radius=8, fill=accent)

    font_meta = load_font(32, bold=True)
    draw.text((margin, 195), f"0{idx + 1} / 0{total}", font=font_meta, fill=accent)
    brand = "DREAM IDEAL"
    bb = draw.textbbox((0, 0), brand, font=font_meta)
    draw.text((w - margin - (bb[2] - bb[0]), 195), brand, font=font_meta, fill=(215, 224, 240))

    label = scene.get("label", f"PART {idx + 1}").upper()[:20]
    headline = scene.get("headline", "").upper()
    subtext = scene.get("subtext", "")

    font_pill = load_font(34, bold=True)
    font_head = load_font(88 if layout == "kinetic_bold" else 74, bold=True)
    font_sub = load_font(44, bold=False)

    if layout == "progress_ring":
        cx, cy, r = w // 2, 760, 210
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(55, 68, 92), width=32)
        end_angle = -90 + int(360 * (metric / 100.0))
        draw.arc((cx - r, cy - r, cx + r, cy + r), start=-90, end=end_angle, fill=accent, width=32)
        f_num = load_font(96, bold=True)
        txt = f"{metric}%"
        nb = draw.textbbox((0, 0), txt, font=f_num)
        draw.text((cx - (nb[2] - nb[0]) // 2, cy - 52), txt, font=f_num, fill=(250, 252, 255))
        head_y = 1060

    elif layout == "split_bars":
        base_y = 980
        heights = [int(metric * 3.0), int((100 - metric * 0.6) * 2.6), int(metric * 2.2), int((metric * 0.8 + 20) * 2.8)]
        bar_xs = [190, 390, 590, 790]
        for bi, (bx, bh) in enumerate(zip(bar_xs, heights)):
            col = accent if bi == 3 else (95, 118, 155)
            draw.rounded_rectangle((bx, base_y - bh, bx + 110, base_y), radius=18, fill=col)
        draw.line([(140, base_y + 10), (w - 140, base_y + 10)], fill=(180, 195, 220), width=4)
        head_y = 1060

    elif layout == "timeline_steps":
        ys = [640, 780, 920]
        for si, sy in enumerate(ys):
            active = si == (idx % 3)
            c = accent if active else (70, 82, 108)
            draw.ellipse((150, sy, 220, sy + 70), fill=c)
            draw.rounded_rectangle((260, sy + 14, w - 140, sy + 56), radius=16, fill=c if active else (45, 56, 78))
            if si < 2:
                draw.line([(185, sy + 70), (185, ys[si + 1])], fill=(90, 104, 130), width=6)
        head_y = 1060

    elif layout == "minimal_quote":
        f_q = load_font(220, bold=True)
        draw.text((110, 520), '"', font=f_q, fill=accent)
        draw.line([(120, 730), (w - 120, 730)], fill=accent, width=6)
        head_y = 800

    else:
        draw.rounded_rectangle((84, 620, w - 84, 1280), radius=48, fill=(10, 14, 24), outline=accent, width=5)
        draw.rectangle((w // 2 - 90, 675, w // 2 + 90, 687), fill=accent)
        head_y = 800

    pb = draw.textbbox((0, 0), label, font=font_pill)
    pw = (pb[2] - pb[0]) + 64
    pill_y = 430 if layout in ("progress_ring", "split_bars", "timeline_steps") else (head_y - 110)
    draw.rounded_rectangle((w // 2 - pw // 2, pill_y, w // 2 + pw // 2, pill_y + 68), radius=34, fill=accent)
    draw.text((w // 2 - (pb[2] - pb[0]) // 2, pill_y + 14), label, font=font_pill, fill=(12, 16, 26))

    wrapped = textwrap.wrap(headline, width=13 if layout == "kinetic_bold" else 15)
    y_cur = head_y
    for line in wrapped[:3]:
        hb = draw.textbbox((0, 0), line, font=font_head)
        draw.text((w // 2 - (hb[2] - hb[0]) // 2, y_cur), line, font=font_head, fill=(248, 250, 255))
        y_cur += 104 if layout == "kinetic_bold" else 92

    wrapped_sub = textwrap.wrap(subtext, width=26)
    y_sub = y_cur + 36
    for line in wrapped_sub[:2]:
        sb = draw.textbbox((0, 0), line, font=font_sub)
        draw.text((w // 2 - (sb[2] - sb[0]) // 2, y_sub), line, font=font_sub, fill=(196, 210, 232))
        y_sub += 56

    img.save(out_png)


def render_multi_scene_video(scenes: list, visual_plan: dict, mp3_path: str, srt_path: str, out_mp4: str, duration: float):
    num = len(scenes)
    seg_dur = max((duration + 0.4) / num, 2.0)
    bg_style = visual_plan.get("bg_style", "radial")
    use_subtitles = bool(visual_plan.get("use_subtitles", False))
    margin_v = int(visual_plan.get("subtitle_margin_v", 180))
    clip_paths = []

    for i, sc in enumerate(scenes):
        png = f"out/scene_{i}.png"
        clip = f"out/clip_{i}.mp4"
        render_scene_image(sc, i, num, bg_style, png)

        z_expr = "min(zoom+0.0014,1.12)" if i % 2 == 0 else "if(lte(zoom,1.0),1.12,max(1.001,zoom-0.0014))"
        frames = int(seg_dur * 30)
        vf = (
            f"scale=1080:1920,"
            f"zoompan=z='{z_expr}':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,"
            f"fade=t=in:st=0:d=0.22,fade=t=out:st={max(seg_dur - 0.22, 0.1):.2f}:d=0.22"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loop", "1", "-i", png, "-t", f"{seg_dur:.2f}",
                "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", clip,
            ],
            check=True,
        )
        clip_paths.append(clip)

    concat_txt = "out/concat.txt"
    with open(concat_txt, "w", encoding="utf-8") as f:
        for cp in clip_paths:
            f.write(f"file '{os.path.abspath(cp)}'\n")

    raw_video = "out/raw_video.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", raw_video], check=True)

    cmd = ["ffmpeg", "-y", "-i", raw_video, "-i", mp3_path]
    if use_subtitles and os.path.exists(srt_path):
        safe_srt = srt_path.replace("\\", "/").replace(":", "\\:")
        cmd += [
            "-vf",
            f"subtitles='{safe_srt}':force_style='Alignment=2,MarginV={margin_v},FontSize=14,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=2,Bold=1'",
        ]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4]
    subprocess.run(cmd, check=True)


def inspect_and_self_correct(video_path: str, duration: float, title: str, visual_plan: dict) -> str:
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
            f"You are the strict QA & self-improvement reviewer for '{title}'. "
            f"Current visual plan was: {json.dumps(visual_plan)}. "
            "Inspect these 3 frames (start, middle, end). "
            "Return ONLY valid JSON with these keys:\n"
            "{\n"
            '  "score": 5,\n'
            '  "critique": "2-3 concise sentences listing exact layout, clipping, overlap, empty-space, or monotony flaws",\n'
            '  "use_subtitles": false,\n'
            '  "avoid_next_time": ["specific mistake 1", "specific mistake 2"],\n'
            '  "next_bg_style": "grid"\n'
            "}"
        )
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=[prompt, *images])
        data = extract_json(resp.text)
        score = data.get("score", "?")
        critique = f"Score: {score}/10 — {data.get('critique', resp.text.strip())}"
        save_json("brain/visual_directives.json", data)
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
        "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False},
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
        visual_qa = load_text("brain/visual_qa_log.md", limit=1800)
        directives = load_json("brain/visual_directives.json", {"use_subtitles": False, "avoid_next_time": []})
        style = load_json("brain/visual_style.json", {})

                script = generate_plan_and_script(history, learnings, rules, daily_knowledge, visual_qa, directives)
        visual_plan = script.get("visual_plan", {"use_subtitles": False, "bg_style": "radial"})
        scenes = script.get("scenes", [])
        if len(scenes) < 4:
            scenes = [
                {"label": "HOOK", "layout": "kinetic_bold", "headline": script["title"][:26], "subtext": "Look closer."},
                {"label": "DATA", "layout": "progress_ring", "headline": "THE REAL DROP", "subtext": "Where attention goes.", "metric_value": 78},
                {"label": "PATTERN", "layout": "split_bars", "headline": "WHY IT REPEATS", "subtext": "Short loops win.", "metric_value": 85},
                {"label": "SHIFT", "layout": "minimal_quote", "headline": "BREAK THE LOOP", "subtext": "One deliberate pause."},
            ]

        voice = random.choice(style.get("voice_pool", ["en-US-AndrewMultilingualNeural"]))
        mp3_path, srt_path, out_mp4 = "out/voice.mp3", "out/subs.srt", "out/short.mp4"

        asyncio.run(make_voiceover(script["narration"], voice, mp3_path, srt_path))
        duration = get_audio_duration(mp3_path)
        render_multi_scene_video(scenes, visual_plan, mp3_path, srt_path, out_mp4, duration)
        qa_notes = inspect_and_self_correct(out_mp4, duration, script["title"], visual_plan)

        video_id = upload_to_youtube(creds, out_mp4, script)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        history.append(
            {
                "date": now,
                "video_id": video_id,
                "title": script["title"],
                "voice": voice,
                "style_name": visual_plan.get("style_name", "autonomous"),
                "scenes": len(scenes),
                "duration": round(duration, 1),
                "learning_note": script.get("learning_note", ""),
            }
        )
        save_json("brain/history.json", history)

        safe_qa = qa_notes.replace("<", "&lt;").replace(">", "&gt;")[:900]
        msg = (
            "<b>AutoBrain v4 Published!</b>\n\n"
            f"<b>Channel:</b> {ch['title']} ({ch['subs']} subs | {ch['views']} views)\n"
            f"<b>Title:</b> {script['title']}\n"
            f"<b>Style:</b> {visual_plan.get('style_name', 'dynamic')} | Subtitles: {visual_plan.get('use_subtitles', False)}\n"
            f"<b>Voice:</b> {voice} | <b>Duration:</b> {duration:.1f}s\n"
            f"<b>Link:</b> https://youtube.com/shorts/{video_id}\n\n"
            f"<b>QA:</b> {safe_qa}"
        )
        send_telegram(msg)
        print("AutoBrain v4 completed:", video_id)
    except Exception as e:
        send_telegram(f"<b>AutoBrain v4 Error</b>\n<code>{e}</code>")
        raise


if __name__ == "__main__":
    main()
    
