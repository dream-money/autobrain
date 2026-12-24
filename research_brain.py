import os
from datetime import datetime, timezone
import requests
from google import genai
from google.genai import types

os.makedirs("brain", exist_ok=True)


def load_text(path: str, limit: int = 3500) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()[-limit:]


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


def run_open_research() -> str:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    learnings = load_text("brain/learnings.md")
    history = load_text("brain/history.json")
    prev_knowledge = load_text("brain/daily_knowledge.md")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    prompt = f"""Today is {today}. You are the autonomous research brain for the YouTube Shorts channel "Dream ideal" (repo: dream-money/autobrain).
Your job is to learn freely and continuously so our automated pipeline improves every day.

Here is what we already know:
--- LEARNINGS ---
{learnings}
--- RECENT UPLOADS ---
{history}
--- PREVIOUS DAILY KNOWLEDGE ---
{prev_knowledge}

You have live Google Search enabled. DO NOT stick to fixed keywords—decide for yourself what is most important to search right now across:
- New or updated free rendering / 2D / 2.5D / 3D / motion graphics workflows that run on GitHub Actions CPU
- YouTube Shorts algorithm, retention, hook, and monetization / inauthentic-content safety updates
- Better free natural/expressive TTS voices or audio tricks
- Fresh, rising, high-retention video topics/ideas with strong hook potential

Search freely, verify facts, and output a clean Markdown briefing with these exact sections:
### 1. New Discoveries & Trends
(3-5 crisp bullet points with real details you found)
### 2. Actionable Upgrades for AutoBrain
(2-3 specific changes worth adding to autobrain.py or visual rendering)
### 3. Fresh High-Potential Video Ideas
(3 unique ideas not in our history, each with a hook angle and estimated potential: High / Medium)
### 4. One Core Learning Rule to Remember
(1 single sentence we should keep following)
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.6,
        ),
    )
    return response.text.strip()


def save_knowledge(report: str):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with open("brain/daily_knowledge.md", "w", encoding="utf-8") as f:
        f.write(f"# Daily AutoBrain Knowledge ({now})\n\n{report}\n")

    with open("brain/research_log.md", "a", encoding="utf-8") as f:
        f.write(f"\n---\n## Auto-Research: {now}\n{report}\n")


def main():
    try:
        report = run_open_research()
        save_knowledge(report)
        preview = report.replace("<", "&lt;").replace(">", "&gt;")
        send_telegram(f"<b>AutoBrain Self-Research Complete</b>\n\n{preview[:3500]}")
        print("Research completed and saved to /brain.")
    except Exception as e:
        send_telegram(f"<b>AutoBrain Research Error</b>\n<code>{e}</code>")
        raise


if __name__ == "__main__":
    main()
    
