# Telegram AI + YT/FB Bot

Features:
- /ai <question> — Ask the bot (uses OpenAI).
- /itt (reply to image) — Extract text from an image (OCR via Tesseract).
- /ytdw <url> — Download video from YouTube.
- /fbdw <url> — Download video from Facebook.
- /ytinfo <url> — Show metadata for YouTube links.
- /fbinfo <url> — Show metadata for Facebook links.

Setup:

1. Install Python 3.10+ and Tesseract OCR (if using `/itt`).
2. Create a virtual environment and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

3. Set environment variables (recommended):

- `TELEGRAM_TOKEN` — your Telegram bot token
- `OPENAI_API_KEY` — (optional) for `/ai`
- `TESSERACT_CMD` — (optional) path to `tesseract` executable on Windows

You can create a `.env` file and load it before running, or set env vars in your system.

Run:

```bash
python bot.py
```

Notes:
- Downloads rely on `yt-dlp` and may fail for private content or due to site restrictions.
- Telegram file size limits apply; very large videos may not send via the bot.
- Keep `TELEGRAM_TOKEN` and `OPENAI_API_KEY` private.
