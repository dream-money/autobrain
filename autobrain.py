import asyncio
import json
import os
import random
import re
import subprocess
import time
from datetime import datetime, timezone

import edge_tts
import requests
from google import genai
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from groq import Groq
from PIL import Image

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

Tasks:
1. Pick ONE fresh, viral-worthy topic in psychology, science, history, or everyday mysteries.
2. Write 30-42s narration (~85-105 words) with an instant contradiction hook in the first 2 seconds and a seamless ending loop. Spell numbers and dates naturally as spoken words.
3. Provide 10 short visual scenes (each ~3s) with a concrete 2-3 word `broll_query` for Pixabay stock video matching what is being said.

Return ONLY valid JSON:
{{
  "title": "Curiosity title under 58 chars",
  "description": "2-sentence description + 3 hashtags #shorts",
  "tags": ["shorts", "psychology", "science"],
  "scenes": [
    {{"broll_query": "neon brain abstract"}},
    {{"broll_query": "person phone dark"}}
  ],
  "narration": "Full spoken script"
}}"""
    return extract_json(call_llm(prompt))


def fmt_ass_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def build_kinetic_ass(words: list, out_ass: str):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Kinetic,DejaVu Sans,94,&H00FFFFFF,&H0040CCFF,&H00080C18,&H80000000,-1,0,0,0,100,100,2,0,1,9,4,5,60,60,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    chunk_size = 3
    for i in range(0, len(words), chunk_size):
        chunk = words[i : i + chunk_size]
        for active_idx, cur in enumerate(chunk):
            st = fmt_ass_time(cur["start"])
            en = fmt_ass_time(cur["end"])
            parts = []
            for j, w in enumerate(chunk):
                txt = w["text"].upper().replace("{", "").replace("}", "")
                if j == active_idx:
                    parts.append(
                        r"{\c&H0040CCFF&\fscx115\fscy115\t(0,95,\fscx100\fscy100)}"
                        + txt
                        + r"{\c&H00FFFFFF&\fscx100\fscy100}"
                    )
                else:
                    parts.append(txt)
            events.append(f"Dialogue: 0,{st},{en},Kinetic,,0,0,0,,{' '.join(parts)}")
    with open(out_ass, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events) + "\n")


async def make_voiceover(text: str, voice: str, mp3_path: str, ass_path: str = "out/kinetic.ass") -> str:
    voices = [voice, "en-US-AndrewMultilingualNeural", "en-US-AvaMultilingualNeural"]
    last_err = None
    for v in voices:
        try:
            comm = edge_tts.Communicate(text=text, voice=v, rate="+5%", pitch="+0Hz", boundary="WordBoundary")
            words = []
            with open(mp3_path, "wb") as f:
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        f.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        st = chunk["offset"] / 10_000_000.0
                        dur = chunk["duration"] / 10_000_000.0
                        words.append({"text": chunk["text"], "start": st, "end": st + max(dur, 0.12)})
            if words:
                build_kinetic_ass(words, ass_path)
            return v
        except Exception as e:
            last_err = e
            print(f"edge-tts retry ({v}): {e}")
            await asyncio.sleep(2)
    raise RuntimeError(f"All edge-tts retries failed: {last_err}")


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


def render_video(scenes: list, mp3_path: str, out_mp4: str, duration: float, ass_path: str = "out/kinetic.ass") -> int:
    num = len(scenes)
    seg_dur = max((duration + 0.35) / num, 2.2)
    used_urls, clips, broll_hits = set(), [], 0

    for i, sc in enumerate(scenes):
        bg_vid, clip = f"out/bg_{i}.mp4", f"out/clip_{i}.mp4"
        has_broll = fetch_pixabay_broll(sc.get("broll_query", ""), bg_vid, used_urls)

        if has_broll:
            broll_hits += 1
            vf = (
                f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
                f"eq=brightness=-0.16:contrast=1.12:saturation=1.15,setsar=1,fps=30,"
                f"scale=w='iw*(1+0.09*t/{seg_dur:.2f})':h='ih*(1+0.09*t/{seg_dur:.2f})':eval=frame,"
                f"crop=1080:1920,fade=t=in:st=0:d=0.14,fade=t=out:st={max(seg_dur-0.14,0.1):.2f}:d=0.14"
            )
            subprocess.run(
                ["ffmpeg", "-y", "-stream_loop", "-1", "-i", bg_vid, "-t", f"{seg_dur:.2f}",
                 "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", clip],
                check=True,
            )
        else:
            vf = (
                f"color=c=#0e1628:s=1080x1920:d={seg_dur:.2f}:r=30,"
                f"fade=t=in:st=0:d=0.14,fade=t=out:st={max(seg_dur-0.14,0.1):.2f}:d=0.14"
            )
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", vf, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", clip],
                check=True,
            )
        clips.append(clip)

    with open("out/concat.txt", "w", encoding="utf-8") as f:
        for cp in clips:
            f.write(f"file '{os.path.abspath(cp)}'\n")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "out/concat.txt", "-c", "copy", "out/raw.mp4"], check=True)

    ass_escaped = os.path.abspath(ass_path).replace(":", "\\:")
    if os.path.exists(ass_path):
        subprocess.run(
            ["ffmpeg", "-y", "-i", "out/raw.mp4", "-i", mp3_path,
             "-vf", f"ass='{ass_escaped}'",
             "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4],
            check=True,
        )
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-i", "out/raw.mp4", "-i", mp3_path, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4],
            check=True,
        )
    return broll_hits


def inspect_and_self_correct(video_path: str, duration: float, title: str, broll_hits: int, total_scenes: int) -> str:
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_key:
        return "Visual QA skipped."
    benchmark = load_json(
        "brain/visual_benchmark.json",
        {"target_score": 8, "strict_baseline_rule": "Score static slide-like layouts 3-5/10 against top creators."},
    )
    imgs = []
    for i, ts in enumerate([1.0, max(duration * 0.45, 2.0), max(duration * 0.85, 3.0)]):
        fp = f"out/qa_{i}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", video_path, "-vframes", "1", "-q:v", "4", fp],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.path.exists(fp):
            imgs.append(Image.open(fp))
    if not imgs:
        return "Visual QA skipped (no frames)."

    prompt = (
        f"Harshly grade '{title}' ({broll_hits}/{total_scenes} scenes used real stock B-roll, word-by-word kinetic subtitles burned in) against top YouTube Shorts.\n"
        f"Benchmark: {json.dumps(benchmark)}\n"
        'Return ONLY JSON: {"score": 6, "critique": "2 crisp sentences on kinetic text legibility, pacing, B-roll relevance, and visual energy vs top creators", "avoid_next_time": ["fix1", "fix2"]}'
    )
    critique = "Visual QA failed after retries."
    client = genai.Client(api_key=gemini_key)
    for attempt in range(2):
        try:
            data = extract_json(client.models.generate_content(model="gemini-2.5-flash", contents=[prompt, *imgs]).text)
            critique = f"Score: {data.get('score', '?')}/10 — {data.get('critique', '')}"
            save_json("brain/visual_directives.json", data)
            break
        except Exception as e:
            critique = f"Visual QA failed: {e}"
            if attempt == 0:
                time.sleep(3)

    with open("brain/visual_qa_log.md", "a", encoding="utf-8") as f:
        f.write(f"\n## Visual QA: {title} ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})\n{critique}\n")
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
    req = yt.videos().insert(
        part="snippet,status", body=body, media_body=MediaFileUpload(video_path, mimetype="video/mp4", resumable=True)
    )
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    return resp["id"]


def main():
    try:
        creds = get_google_creds()
        history = load_json("brain/history.json", [])
        script = generate_plan_and_script(
            history,
            load_text("brain/learnings.md"),
            load_text("brain/monetization_rules.md"),
            load_text("brain/daily_knowledge.md"),
            load_text("brain/visual_qa_log.md", 1500),
            load_json("brain/visual_directives.json", {}),
        )
        scenes = script.get("scenes", [])
        if len(scenes) < 6:
            scenes = [{"broll_query": q} for q in ["abstract dark", "city night", "brain light", "clock ticking", "space stars", "tunnel light"]]

        voice = random.choice(load_json("brain/visual_style.json", {}).get("voice_pool", ["en-US-AndrewMultilingualNeural"]))
        mp3_path, ass_path, out_mp4 = "out/voice.mp3", "out/kinetic.ass", "out/short.mp4"
        used_voice = asyncio.run(make_voiceover(script["narration"], voice, mp3_path, ass_path))
        duration = get_audio_duration(mp3_path)
        broll_hits = render_video(scenes, mp3_path, out_mp4, duration, ass_path)
        qa_notes = inspect_and_self_correct(out_mp4, duration, script["title"], broll_hits, len(scenes))
        video_id = upload_to_youtube(creds, out_mp4, script)

        history.append(
            {
                "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "video_id": video_id,
                "title": script["title"],
                "voice": used_voice,
                "broll_scenes": broll_hits,
                "duration": round(duration, 1),
            }
        )
        save_json("brain/history.json", history)
        send_telegram(
            f"<b>AutoBrain v4.2 Published!</b>\n"
            f"• <b>Title:</b> {script['title']} ({duration:.1f}s)\n"
            f"• <b>Pixabay B-Roll:</b> {broll_hits}/{len(scenes)} scenes\n"
            f"• <b>Voice:</b> {used_voice}\n"
            f"• <b>Link:</b> https://youtube.com/shorts/{video_id}\n"
            f"• <b>QA:</b> {qa_notes.replace('<', '&lt;').replace('>', '&gt;')[:500]}"
        )
        print("AutoBrain v4.2 completed:", video_id)
    except Exception as e:
        send_telegram(f"<b>AutoBrain v4.2 Error</b>\n<code>{e}</code>")
        raise


if __name__ == "__main__":
    main()
    
