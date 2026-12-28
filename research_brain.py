import json
import os
from datetime import datetime, timedelta, timezone

import requests
from ddgs import DDGS
from google import genai
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from groq import Groq

os.makedirs("brain", exist_ok=True)

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/drive.file",
]

TARGET_STAYED = 75.0
TARGET_RETENTION = 80.0
STREAK_GOAL = 5

GROQ_FALLBACK_MODELS = [
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "llama-3.3-70b-versatile",
]


def load_text(path: str, limit: int = 3500) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()[-limit:]


def load_json(path: str, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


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


def get_google_creds():
    if not os.environ.get("GOOGLE_REFRESH_TOKEN"):
        return None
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


def fetch_analytics_metrics(creds, video_id: str) -> dict:
    try:
        yta = build("youtubeAnalytics", "v2", credentials=creds)
        end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        start_date = (datetime.now(timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%d")
        res = (
            yta.reports()
            .query(
                ids="channel==MINE",
                startDate=start_date,
                endDate=end_date,
                metrics="views,engagedViews,averageViewPercentage,averageViewDuration",
                filters=f"video=={video_id}",
            )
            .execute()
        )
        rows = res.get("rows", [])
        if not rows:
            return {}
        views, engaged, avg_pct, avg_dur = rows[0]
        stayed_proxy = (float(engaged) / float(views) * 100.0) if views and float(views) > 0 else 0.0
        return {
            "analytics_views": int(views),
            "engaged_views": int(engaged),
            "stayed_to_watch": round(stayed_proxy, 1),
            "retention": round(float(avg_pct), 1),
            "avg_view_duration": round(float(avg_dur), 1),
        }
    except Exception as e:
        print(f"Analytics API skipped for {video_id}: {e}")
        return {}


def fetch_uploaded_feedback(history: list) -> tuple[str, dict]:
    state = load_json(
        "brain/performance_state.json",
        {"mode": "SPRINT_IMPROVE", "streak": 0},
    )
    recent_ids = [h["video_id"] for h in history[-5:] if h.get("video_id")]
    if not recent_ids:
        return "No uploaded videos in history yet.", state

    creds = get_google_creds()
    if not creds:
        return "Google creds unavailable; skipping YouTube feedback.", state

    yt = build("youtube", "v3", credentials=creds)
    resp = yt.videos().list(part="snippet,statistics", id=",".join(recent_ids)).execute()

    by_id = {h["video_id"]: h for h in history if h.get("video_id")}
    lines = []

    for item in resp.get("items", []):
        vid = item["id"]
        title = item["snippet"]["title"]
        stats = item.get("statistics", {})
        views = int(stats.get("viewCount", 0))
        likes = int(stats.get("likeCount", 0))
        comments_cnt = int(stats.get("commentCount", 0))
        like_rate = (likes / views * 100) if views > 0 else 0.0

        analytics = fetch_analytics_metrics(creds, vid)
        if analytics and vid in by_id:
            by_id[vid].update(analytics)

        ret_str = f"{analytics['retention']}%" if analytics.get("retention") is not None else "pending"
        stayed_str = f"{analytics['stayed_to_watch']}%" if analytics.get("stayed_to_watch") is not None else "pending"
        dur_str = f"{analytics['avg_view_duration']}s" if analytics.get("avg_view_duration") is not None else "n/a"

        sample_comments = []
        try:
            c_res = yt.commentThreads().list(
                part="snippet", videoId=vid, maxResults=3, textFormat="plainText"
            ).execute()
            for c in c_res.get("items", []):
                txt = c["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
                sample_comments.append(txt[:120].replace("\n", " "))
        except Exception:
            pass

        lines.append(
            f"- {title} ({vid}): {views} views | {likes} likes ({like_rate:.1f}%) | "
            f"{comments_cnt} comments | Stayed (proxy): {stayed_str} | Retention: {ret_str} (avg {dur_str})"
        )
        if sample_comments:
            lines.append("  Audience reactions: " + " || ".join(sample_comments))

    save_json("brain/history.json", history)

    recent_5 = history[-STREAK_GOAL:]
    passed_count = sum(
        1
        for v in recent_5
        if float(v.get("stayed_to_watch", 0)) >= TARGET_STAYED
        and float(v.get("retention", 0)) >= TARGET_RETENTION
    )

    state["mode"] = "STEADY_SCALE" if (len(recent_5) == STREAK_GOAL and passed_count == STREAK_GOAL) else "SPRINT_IMPROVE"
    state["streak"] = passed_count
    state["last_checked"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    save_json("brain/performance_state.json", state)
    return "\n".join(lines), state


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
                return resp.text.strip()
        except Exception as e:
            print(f"Gemini failed, falling back to Groq: {e}")

    if groq_key:
        client = Groq(api_key=groq_key)
        last_err = None
        for model_name in GROQ_FALLBACK_MODELS:
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                last_err = e
                print(f"Groq model {model_name} failed: {e}")
        raise RuntimeError(f"All Groq fallback models failed: {last_err}")

    raise RuntimeError("Neither Gemini nor Groq succeeded.")


def gather_live_web_results(queries: list[str]) -> str:
    notes = []
    with DDGS() as ddgs:
        for q in queries[:4]:
            try:
                results = list(ddgs.text(q, max_results=4))
                notes.append(f"\nQuery: {q}")
                for r in results:
                    title = r.get("title", "")
                    body = r.get("body", "")[:220]
                    notes.append(f"- {title}: {body}")
            except Exception as e:
                print(f"Search error for '{q}': {e}")
    return "\n".join(notes) if notes else "No live search snippets returned."


def update_visual_benchmark(web_snippets: str, current_qa: str):
    prompt = f"""You are the autonomous art director and QA strategist for a faceless YouTube Shorts channel.
You have NO restrictions on niche or visual style—your only goal is to beat top-performing Shorts and reach high retention/earnings.

Current web research snippets:
{web_snippets[:2200]}

Recent self-critiques of our rendered videos:
{current_qa[:1200]}

Compare what top-performing faceless Shorts do visually against our own recent outputs.
A video that only has a good voiceover over static colored backgrounds, dots, or repeated cards MUST be scored 1/10 to 2/10.

Return ONLY valid JSON:
{{
  "target_score": 8,
  "strict_baseline_rule": "One harsh sentence stating why static cards/slides get 1-2/10.",
  "top_performing_traits": [
    "Specific visual trait top Shorts use right now",
    "Another concrete trait",
    "Another concrete trait"
  ],
  "recommended_renderer_shift": "What free CPU-friendly engine or visual technique we should move toward next"
}}"""
    try:
        raw = call_llm(prompt)
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end != -1:
            data = json.loads(cleaned[start : end + 1])
            data["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            save_json("brain/visual_benchmark.json", data)
    except Exception as e:
        print(f"Benchmark update skipped: {e}")


def run_open_research() -> tuple[str, str, str]:
    history = load_json("brain/history.json", [])
    learnings = load_text("brain/learnings.md")
    visual_qa = load_text("brain/visual_qa_log.md", limit=1800)
    yt_feedback, state = fetch_uploaded_feedback(history)
    mode = state["mode"]
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    goal_text = (
        "Goal NOT YET HIT (need 5 Shorts in a row with >75% stayed-to-watch and >80% retention). "
        "Search aggressively for anything that improves hooks, pacing, procedural 2D/3D visuals, "
        "TTS realism, niches, and monetization earnings."
        if mode == "SPRINT_IMPROVE"
        else "Goal HIT! Focus on studying top-performing videos, sustaining high RPM, and scaling."
    )

    q_prompt = f"""Today is {today}. Mode: {mode}.
{goal_text}

Recent channel uploads, Analytics retention & audience reaction:
{yt_feedback}

Recent Visual QA critiques of our rendered frames:
{visual_qa}

Existing learnings:
{learnings[:800]}

Decide 4 smart, diverse web search queries to run right now to reach the earning goal faster.
Return ONLY 4 plain lines (one search query per line, no bullets or numbers)."""

    raw_queries = call_llm(q_prompt)
    queries = [
        line.strip("- *1234567890. ")
        for line in raw_queries.splitlines()
        if line.strip()
    ][:4]
    web_snippets = gather_live_web_results(queries)

    update_visual_benchmark(web_snippets, visual_qa)

    synth_prompt = f"""Today is {today}. Mode: {mode} (Streak: {state['streak']}/{STREAK_GOAL}).
Synthesize a concise, actionable Markdown briefing for the "Dream ideal" YouTube Shorts repo (dream-money/autobrain).

RECENT CHANNEL PERFORMANCE, ANALYTICS RETENTION & AUDIENCE COMMENTS:
{yt_feedback}

VISUAL QA CRITIQUE OF OUR OWN RENDERED VIDEOS:
{visual_qa}

LIVE WEB RESULTS:
{web_snippets}

Use these exact sections:
### 1. Channel Reaction & Retention Diagnosis
(2-3 bullets analyzing what our uploaded videos, visual QA critiques, retention %, and comments indicate)
### 2. New Discoveries & Earning Methods
(3-5 crisp bullets from the live search results)
### 3. Next Upgrades for AutoBrain
(2-3 concrete changes to raise stayed-to-watch above 75% and retention above 80%)
### 4. Fresh Video Ideas (No Repeats)
(3 ideas with hook angle and High/Medium viral potential)
### 5. One Core Rule to Lock In
(1 single sentence)"""

    full_report = call_llm(synth_prompt)

    short_prompt = f"""Convert this report into EXACTLY 4-5 ultra-short bullet points for a busy founder reading Telegram in 5 seconds.
Format each line starting with "• " and keep each line under 12 words.
Cover: (1) Latest video status, (2) Top flaw/fix, (3) Best new finding, (4) Top video idea.
No intro, no headers, no markdown bolding.

REPORT:
{full_report[:2500]}"""

    short_tg = call_llm(short_prompt)
    return full_report, short_tg, mode


def save_knowledge(report: str, mode: str):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with open("brain/daily_knowledge.md", "w", encoding="utf-8") as f:
        f.write(f"# Daily AutoBrain Knowledge ({now} | Mode: {mode})\n\n{report}\n")

    with open("brain/research_log.md", "a", encoding="utf-8") as f:
        f.write(f"\n---\n## Auto-Research ({mode}): {now}\n{report}\n")


def main():
    try:
        full_report, short_tg, mode = run_open_research()
        save_knowledge(full_report, mode)
        preview = short_tg.replace("<", "&lt;").replace(">", "&gt;")
        send_telegram(f"<b>AutoBrain 3h ({mode})</b>\n{preview[:800]}")
        print(f"Research completed in {mode} mode.")
    except Exception as e:
        send_telegram(f"<b>AutoBrain Research Error</b>\n<code>{e}</code>")
        raise


if __name__ == "__main__":
    main()
