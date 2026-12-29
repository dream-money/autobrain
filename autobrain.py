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
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message[:4000], "parse_mode": "HTML"},
            timeout=20,
        ).raise_for_status()
    except Exception as e:
        print(f"Telegram error: {e}")


def load_text(path: str, limit: int = 3000) -> str:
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
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            if resp.text:
                return resp.text
        except Exception as e:
            print(f"Gemini fallback to Groq: {e}")
    if groq_key:
        client = Groq(api_key=groq_key)
        for m in ("llama-3.1-8b-instant", "meta-llama/llama-4-scout-17b-16e-instruct", "qwen/qwen3-32b"):
            try:
                resp = client.chat.completions.create(
                    model=m, messages=[{"role": "user", "content": prompt}], temperature=0.8
                )
                return resp.choices[0].message.content
            except Exception as e:
                print(f"Groq {m} failed: {e}")
    raise RuntimeError("No LLM API succeeded.")


def extract_json(raw: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if s == -1 or e == -1:
        raise ValueError(f"Invalid JSON:\n{raw[:250]}")
    return json.loads(cleaned[s : e + 1])


def generate_plan_and_script(history, learnings, rules, daily_knowledge, visual_qa, directives) -> dict:
    past_titles = [h.get("title", "") for h in history[-25:]]
    prompt = f"""You are AutoBrain, autonomous director for YouTube Shorts channel "Dream ideal".
Rules: {rules}
Learnings: {learnings}
Research: {daily_knowledge}
Previous QA Flaws (FIX ALL): {visual_qa}
Directives: {json.dumps(directives)}
Used titles (DO NOT repeat): {json.dumps(past_titles)}

Layouts: "kinetic_bold", "progress_ring", "split_bars", "minimal_quote", "spotlight_card", "timeline_steps".

Tasks:
1. Pick ONE fresh topic in psychology, science, history, or everyday mysteries.
2. Write 35-46s narration (~95-115 words) with an instant contradiction hook and seamless ending loop. Spell numbers/dates naturally as spoken words.
3. Choose ONE cohesive palette (same bg_top/bg_bot/accent mood across all 6 scenes) and a 2-3 word `broll_query` for Pixabay stock video per scene.

Return ONLY valid JSON:
{{
  "title": "Curiosity title under 58 chars",
  "description": "2-sentence description + 3 hashtags #shorts",
  "tags": ["shorts", "psychology", "science"],
  "learning_note": "1 sentence on what changed",
  "visual_plan": {{"style_name": "Short name", "use_subtitles": false, "bg_style": "radial"}},
  "narration": "Full spoken script",
  "scenes": [
    {{
      "label": "HOOK",
      "layout": "kinetic_bold",
      "headline": "2-4 WORD PUNCH",
      "subtext": "Max 7 words",
      "broll_query": "neon brain abstract",
      "bg_top": [14, 18, 34],
      "bg_bot": [32, 48, 88],
      "accent": [255, 204, 64],
      "metric_value": 85
    }}
  ]
}}"""
    return extract_json(call_llm(prompt))


async def make_voiceover(text: str, voice: str, mp3_path: str):
    comm = edge_tts.Communicate(text=text, voice=voice, rate="+2%", pitch="+0Hz")
    with open(mp3_path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])


def get_audio_duration(mp3_path: str) -> float:
    return float(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", mp3_path],
            text=True,
        ).strip()
    )


def fetch_pixabay_broll(query: str, out_mp4: str, used_urls: set) -> bool:
    key = os.environ.get("PIXABAY_API_KEY")
    if not key or not query:
        return False
    try:
        r = requests.get(
            "https://pixabay.com/api/videos/",
            params={"key": key, "q": query, "per_page": 6, "safesearch": "true"},
            timeout=15,
        )
        if r.status_code != 200:
            return False
        for hit in r.json().get("hits", []):
            vids = hit.get("videos", {})
            url = (vids.get("medium") or vids.get("small") or {}).get("url")
            if url and url not in used_urls:
                used_urls.add(url)
                vid_data = requests.get(url, timeout=25)
                if vid_data.status_code == 200 and len(vid_data.content) > 20000:
                    with open(out_mp4, "wb") as f:
                        f.write(vid_data.content)
                    return True
    except Exception as e:
        print(f"Pixabay fetch skipped for '{query}': {e}")
    return False


def load_font(size: int, bold: bool = True):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def safe_rgb(val, fallback):
    if isinstance(val, list) and len(val) == 3:
        return tuple(max(0, min(255, int(c))) for c in val)
    return fallback


def render_overlay_png(scene: dict, idx: int, total: int, transparent_bg: bool, out_png: str):
    w, h = 1080, 1920
    top = safe_rgb(scene.get("bg_top"), (14, 18, 34))
    bot = safe_rgb(scene.get("bg_bot"), (32, 48, 84))
    accent = safe_rgb(scene.get("accent"), (255, 204, 64))
    layout = scene.get("layout", "kinetic_bold")
    metric = max(5, min(100, int(scene.get("metric_value", 75))))

    if transparent_bg:
        img = Image.new("RGBA", (w, h), (8, 12, 22, 130))
    else:
        base = Image.new("RGB", (w, h))
        bd = ImageDraw.Draw(base)
        for y in range(h):
            t = y / (h - 1)
            bd.line([(0, y), (w, y)], fill=(int(top[0] + (bot[0] - top[0]) * t), int(top[1] + (bot[1] - top[1]) * t), int(top[2] + (bot[2] - top[2]) * t)))
        img = base.convert("RGBA")

    draw = ImageDraw.Draw(img)
    margin, bar_w = 84, w - 168
    draw.rounded_rectangle((margin, 150, margin + bar_w, 166), radius=8, fill=(255, 255, 255, 70))
    draw.rounded_rectangle((margin, 150, margin + int(bar_w * ((idx + 1) / total)), 166), radius=8, fill=accent + (255,))

    f_meta = load_font(32, True)
    draw.text((margin, 195), f"0{idx + 1} / 0{total}", font=f_meta, fill=accent + (255,))
    bb = draw.textbbox((0, 0), "DREAM IDEAL", font=f_meta)
    draw.text((w - margin - (bb[2] - bb[0]), 195), "DREAM IDEAL", font=f_meta, fill=(240, 244, 255, 255))

    label = scene.get("label", f"PART {idx + 1}").upper()[:20]
    headline = scene.get("headline", "").upper()
    subtext = scene.get("subtext", "")
    f_pill, f_head, f_sub = load_font(34, True), load_font(84 if layout == "kinetic_bold" else 74, True), load_font(44, False)

    if layout == "progress_ring":
        cx, cy, r = w // 2, 760, 210
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 255, 255, 55), width=32)
        draw.arc((cx - r, cy - r, cx + r, cy + r), start=-90, end=-90 + int(360 * (metric / 100.0)), fill=accent + (255,), width=32)
        fn = load_font(96, True)
        txt = f"{metric}%"
        nb = draw.textbbox((0, 0), txt, font=fn)
        draw.text((cx - (nb[2] - nb[0]) // 2, cy - 52), txt, font=fn, fill=(255, 255, 255, 255))
        head_y = 1060
    elif layout == "split_bars":
        base_y = 980
        for bi, (bx, bh) in enumerate(zip([190, 390, 590, 790], [int(metric * 2.8), int((100 - metric * 0.5) * 2.4), int(metric * 2.1), int((metric * 0.8 + 20) * 2.7)])):
            col = accent + (255,) if bi == 3 else (220, 230, 245, 160)
            draw.rounded_rectangle((bx, base_y - bh, bx + 110, base_y), radius=18, fill=col)
        head_y = 1060
    elif layout == "timeline_steps":
        ys = [640, 780, 920]
        for si, sy in enumerate(ys):
            c = accent + (255,) if si == (idx % 3) else (255, 255, 255, 90)
            draw.ellipse((150, sy, 220, sy + 70), fill=c)
            draw.rounded_rectangle((260, sy + 14, w - 140, sy + 56), radius=16, fill=c)
        head_y = 1060
    elif layout == "minimal_quote":
        draw.text((110, 520), '"', font=load_font(220, True), fill=accent + (255,))
        draw.line([(120, 730), (w - 120, 730)], fill=accent + (255,), width=6)
        head_y = 800
    else:
        draw.rounded_rectangle((84, 620, w - 84, 1280), radius=48, fill=(10, 14, 24, 200), outline=accent + (255,), width=5)
        draw.rectangle((w // 2 - 90, 675, w // 2 + 90, 687), fill=accent + (255,))
        head_y = 800

    pb = draw.textbbox((0, 0), label, font=f_pill)
    pw = (pb[2] - pb[0]) + 64
    pill_y = 430 if layout in ("progress_ring", "split_bars", "timeline_steps") else (head_y - 110)
    draw.rounded_rectangle((w // 2 - pw // 2, pill_y, w // 2 + pw // 2, pill_y + 68), radius=34, fill=accent + (255,))
    draw.text((w // 2 - (pb[2] - pb[0]) // 2, pill_y + 14), label, font=f_pill, fill=(12, 16, 26, 255))

    y_cur = head_y
    for line in textwrap.wrap(headline, width=14)[:3]:
        hb = draw.textbbox((0, 0), line, font=f_head)
        draw.text((w // 2 - (hb[2] - hb[0]) // 2, y_cur), line, font=f_head, fill=(252, 253, 255, 255))
        y_cur += 98

    y_sub = y_cur + 34
    for line in textwrap.wrap(subtext, width=26)[:2]:
        sb = draw.textbbox((0, 0), line, font=f_sub)
        draw.text((w // 2 - (sb[2] - sb[0]) // 2, y_sub), line, font=f_sub, fill=(225, 232, 246, 255))
        y_sub += 56

    img.save(out_png)


def render_video(scenes: list, mp3_path: str, out_mp4: str, duration: float) -> int:
    num = len(scenes)
    seg_dur = max((duration + 0.35) / num, 2.0)
    used_urls, clips, broll_hits = set(), [], 0

    for i, sc in enumerate(scenes):
        png, bg_vid, clip = f"out/ov_{i}.png", f"out/bg_{i}.mp4", f"out/clip_{i}.mp4"
        has_broll = fetch_pixabay_broll(sc.get("broll_query", ""), bg_vid, used_urls)
        render_overlay_png(sc, i, num, has_broll, png)

        if has_broll:
            broll_hits += 1
            vf = f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1,fps=30[bg];[bg][1:v]overlay=0:0,fade=t=in:st=0:d=0.2,fade=t=out:st={max(seg_dur-0.2,0.1):.2f}:d=0.2[v]"
            subprocess.run(
                ["ffmpeg", "-y", "-stream_loop", "-1", "-i", bg_vid, "-loop", "1", "-i", png, "-t", f"{seg_dur:.2f}",
                 "-filter_complex", vf, "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", clip],
                check=True,
            )
        else:
            z_expr = "min(zoom+0.0014,1.12)" if i % 2 == 0 else "if(lte(zoom,1.0),1.12,max(1.001,zoom-0.0014))"
            vf = f"scale=1080:1920,zoompan=z='{z_expr}':d={int(seg_dur*30)}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,fade=t=in:st=0:d=0.2,fade=t=out:st={max(seg_dur-0.2,0.1):.2f}:d=0.2"
            subprocess.run(
                ["ffmpeg", "-y", "-loop", "1", "-i", png, "-t", f"{seg_dur:.2f}", "-vf", vf,
                 "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", clip],
                check=True,
            )
        clips.append(clip)

    with open("out/concat.txt", "w", encoding="utf-8") as f:
        for cp in clips:
            f.write(f"file '{os.path.abspath(cp)}'\n")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "out/concat.txt", "-c", "copy", "out/raw.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-i", "out/raw.mp4", "-i", mp3_path, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4], check=True)
    return broll_hits


def inspect_and_self_correct(video_path: str, duration: float, title: str, broll_hits: int) -> str:
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_key:
        return "Visual QA skipped."
    benchmark = load_json("brain/visual_benchmark.json", {"target_score": 8, "strict_baseline_rule": "Score static slide-like layouts 3-5/10 against top creators."})
    imgs = []
    for i, ts in enumerate([1.0, max(duration * 0.45, 2.0), max(duration * 0.85, 3.0)]):
        fp = f"out/qa_{i}.jpg"
        subprocess.run(["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", video_path, "-vframes", "1", "-q:v", "4", fp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(fp):
            imgs.append(Image.open(fp))
    if not imgs:
        return "Visual QA skipped (no frames)."
    try:
        client = genai.Client(api_key=gemini_key)
        prompt = (
            f"Harshly grade '{title}' ({broll_hits}/6 scenes used real stock B-roll) against top YouTube Shorts.\n"
            f"Benchmark: {json.dumps(benchmark)}\n"
            'Return ONLY JSON: {"score": 5, "critique": "2 crisp sentences on palette, contrast, and motion vs top creators", "avoid_next_time": ["fix1", "fix2"]}'
        )
        data = extract_json(client.models.generate_content(model="gemini-2.5-flash", contents=[prompt, *imgs]).text)
        critique = f"Score: {data.get('score', '?')}/10 — {data.get('critique', '')}"
        save_json("brain/visual_directives.json", data)
    except Exception as e:
        critique = f"Visual QA failed: {e}"
    with open("brain/visual_qa_log.md", "a", encoding="utf-8") as f:
        f.write(f"\n## Visual QA: {title} ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})\n{critique}\n")
    return critique


def upload_to_youtube(creds: Credentials, video_path: str, script: dict) -> str:
    yt = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {"title": script["title"][:95], "description": script["description"], "tags": script.get("tags", ["shorts"]), "categoryId": "27"},
        "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False},
    }
    req = yt.videos().insert(part="snippet,status", body=body, media_body=MediaFileUpload(video_path, mimetype="video/mp4", resumable=True))
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    return resp["id"]


def main():
    try:
        creds = get_google_creds()
        yt = build("youtube", "v3", credentials=creds)
        ch = yt.channels().list(part="snippet,statistics", mine=True).execute()["items"][0]
        history = load_json("brain/history.json", [])
        script = generate_plan_and_script(
            history, load_text("brain/learnings.md"), load_text("brain/monetization_rules.md"),
            load_text("brain/daily_knowledge.md"), load_text("brain/visual_qa_log.md", 1500),
            load_json("brain/visual_directives.json", {}),
        )
        scenes = script.get("scenes", [])
        if len(scenes) < 4:
            scenes = [{"label": "HOOK", "layout": "kinetic_bold", "headline": script["title"][:24], "subtext": "Look closer.", "broll_query": "abstract dark"}] * 4
        voice = random.choice(load_json("brain/visual_style.json", {}).get("voice_pool", ["en-US-AndrewMultilingualNeural"]))
        mp3_path, out_mp4 = "out/voice.mp3", "out/short.mp4"
        asyncio.run(make_voiceover(script["narration"], voice, mp3_path))
        duration = get_audio_duration(mp3_path)
        broll_hits = render_video(scenes, mp3_path, out_mp4, duration)
        qa_notes = inspect_and_self_correct(out_mp4, duration, script["title"], broll_hits)
        video_id = upload_to_youtube(creds, out_mp4, script)
        history.append({"date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "video_id": video_id, "title": script["title"], "broll_scenes": broll_hits, "duration": round(duration, 1)})
        save_json("brain/history.json", history)
        send_telegram(
            f"<b>AutoBrain v4.1 Published!</b>\n"
            f"• <b>Title:</b> {script['title']} ({duration:.1f}s)\n"
            f"• <b>Pixabay B-Roll:</b> {broll_hits}/{len(scenes)} scenes\n"
            f"• <b>Link:</b> https://youtube.com/shorts/{video_id}\n"
            f"• <b>QA:</b> {qa_notes.replace('<', '&lt;').replace('>', '&gt;')[:500]}"
        )
        print("AutoBrain v4.1 completed:", video_id)
    except Exception as e:
        send_telegram(f"<b>AutoBrain v4.1 Error</b>\n<code>{e}</code>")
        raise


if __name__ == "__main__":
    main()
    
