import os
from datetime import datetime, timezone
import requests
from ddgs import DDGS
from google import genai
from groq import Groq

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
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6,
        )
        return resp.choices[0].message.content.strip()

    raise RuntimeError("Both Gemini and Groq failed.")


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


def run_open_research() -> str:
    learnings = load_text("brain/learnings.md")
    history = load_text("brain/history.json")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # Step 1: Let the LLM freely choose its own search queries
    q_prompt = f"""Today is {today}. You are the autonomous research brain for YouTube Shorts channel "Dream ideal" (dream-money/autobrain).
Past uploads: {history[:1000]}
Existing learnings: {learnings[:1000]}

Decide 4 smart, diverse web search queries to run right now covering:
- Free YouTube Shorts rendering/motion graphics tools for Python/FFmpeg/CPU
- YouTube monetization or Shorts algorithm updates
- Free expressive TTS voice updates
- Trending psychology, science, or mystery topics

Return ONLY 4 plain lines (one search query per line, no bullets or numbers)."""

    raw_queries = call_llm(q_prompt)
    queries = [line.strip("- *1234567890. ") for line in raw_queries.splitlines() if line.strip()][:4]
    print("Auto-generated queries:", queries)

    # Step 2: Run free web search via ddgs (zero API key / no 429 quota)
    web_snippets = gather_live_web_results(queries)

    # Step 3: Synthesize into /brain/daily_knowledge.md
    synth_prompt = f"""Today is {today}. Summarize these live search findings into a clean Markdown briefing for the "Dream ideal" YouTube Shorts repo (dream-money/autobrain).

LIVE WEB RESULTS:
{web_snippets}

Use these exact sections:
### 1. New Discoveries & Trends
(3-5 crisp bullet points based on the search results above)
### 2. Actionable Upgrades for AutoBrain
(2-3 specific improvements worth considering for autobrain.py or visuals)
### 3. Fresh High-Potential Video Ideas
(3 unique ideas NOT in our history, each with a hook angle and High/Medium potential)
### 4. One Core Learning Rule to Remember
(1 single sentence to keep following)"""

    return call_llm(synth_prompt)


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
    
