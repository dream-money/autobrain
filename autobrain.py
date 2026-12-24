import json
import os
from datetime import datetime, timezone
import requests
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/drive.file",
]

def send_telegram(message: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Telegram secrets missing; skipping notification.")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"},
            timeout=15,
        )
        resp.raise_for_status()
        print("Telegram alert sent.")
    except Exception as e:
        print(f"Telegram send error: {e}")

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

def check_youtube(creds: Credentials) -> dict:
    yt = build("youtube", "v3", credentials=creds)
    res = yt.channels().list(part="snippet,statistics", mine=True).execute()
    items = res.get("items", [])
    if not items:
        return {"connected": True, "title": "No channel found", "subs": 0, "views": 0}
    ch = items[0]
    return {
        "connected": True,
        "title": ch["snippet"]["title"],
        "subs": int(ch["statistics"].get("subscriberCount", 0)),
        "views": int(ch["statistics"].get("viewCount", 0)),
    }

def scan_gmail_earning_leads(creds: Credentials) -> list:
    gmail = build("gmail", "v1", credentials=creds)
    res = gmail.users().messages().list(
        userId="me",
        q="youtube OR monetization OR sponsor OR payout OR earnings OR alert",
        maxResults=5,
    ).execute()
    messages = res.get("messages", [])
    subjects = []
    for msg in messages:
        detail = gmail.users().messages().get(
            userId="me", id=msg["id"], format="metadata", metadataHeaders=["Subject"]
        ).execute()
        headers = detail.get("payload", {}).get("headers", [])
        subj = next((h["value"] for h in headers if h["name"] == "Subject"), "(No subject)")
        subjects.append(subj)
    return subjects

def update_brain_log(yt_info: dict, subjects: list):
    os.makedirs("brain", exist_ok=True)
    log_path = "brain/research_log.md"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    entry = [
        f"\n## Run: {now}",
        f"- **YouTube Channel:** {yt_info['title']} | Subs: {yt_info['subs']} | Views: {yt_info['views']}",
        f"- **Gmail Signals Found:** {len(subjects)}",
    ]
    for s in subjects:
        entry.append(f"  - {s}")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n".join(entry) + "\n")

def main():
    try:
        creds = get_google_creds()
        yt_info = check_youtube(creds)
        subjects = scan_gmail_earning_leads(creds)
        update_brain_log(yt_info, subjects)

        report = (
            "<b>AutoBrain v1 Online</b>\n\n"
            f"<b>YouTube:</b> {yt_info['title']}\n"
            f"<b>Subs:</b> {yt_info['subs']} | <b>Views:</b> {yt_info['views']}\n"
            f"<b>Gmail Signals:</b> {len(subjects)} recent emails scanned\n\n"
            "Brain folder updated & committed."
        )
        send_telegram(report)
        print("AutoBrain run completed successfully.")
    except Exception as e:
        send_telegram(f"<b>AutoBrain Error</b>\n<code>{e}</code>")
        raise

if __name__ == "__main__":
    main()
    
