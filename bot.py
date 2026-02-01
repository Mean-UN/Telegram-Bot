import os
import logging
import tempfile
import shutil
import re
import asyncio
from pathlib import Path
import aiohttp
from dotenv import load_dotenv

import yt_dlp
from openai import OpenAI
from PIL import Image
import pytesseract

from telegram import Update, InputFile
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TESSERACT_CMD = os.getenv("TESSERACT_CMD")

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

client = (
    OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    if GROQ_API_KEY
    else (OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None)
)


async def ai_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = " ".join(context.args).strip()
    if not query:
        await update.message.reply_text("Usage: /ai <question>")
        return
    if not (GROQ_API_KEY or OPENAI_API_KEY):
        await update.message.reply_text(
            "AI not configured. Set GROQ_API_KEY (or OPENAI_API_KEY) in env."
        )
        return

    await update.message.chat.send_action(action="typing")

    def call_openai(q):
        if not client:
            raise RuntimeError("OpenAI client not configured")
        resp = client.chat.completions.create(
            model=GROQ_MODEL if GROQ_API_KEY else "gpt-3.5-turbo",
            messages=[{"role": "user", "content": q}],
            max_tokens=800,
        )
        return resp

    try:
        resp = await asyncio.to_thread(call_openai, query)
        text = resp.choices[0].message.content.strip()
        await update.message.reply_text(text)
    except Exception as e:
        logger.exception("OpenAI call failed")
        await update.message.reply_text(f"AI error: {e}")


async def itt_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    if not msg.reply_to_message:
        await msg.reply_text("Reply to an image with /itt to extract text.")
        return
    replied = msg.reply_to_message
    photo = None
    if replied.photo:
        photo = replied.photo[-1]
    elif replied.document and replied.document.mime_type and replied.document.mime_type.startswith("image"):
        photo = replied.document

    if not photo:
        await msg.reply_text("No image found in the replied message.")
        return

    file = await photo.get_file()
    tmp = Path(tempfile.gettempdir()) / f"ocr_{file.file_id}"
    await file.download_to_drive(custom_path=str(tmp))

    try:
        text = pytesseract.image_to_string(Image.open(tmp))
        await msg.reply_text(text or "(no text found)")
    except Exception as e:
        logger.exception("OCR failed")
        await msg.reply_text(f"OCR error: {e}")
    finally:
        try:
            tmp.unlink()
        except Exception:
            pass


def ytdl_extract_info(url: str):
    with yt_dlp.YoutubeDL({}) as ydl:
        return ydl.extract_info(url, download=False)


def ytdl_download(url: str, download_dir: str):
    opts = {"outtmpl": str(Path(download_dir) / "%(title)s.%(ext)s"), "format": "best"}
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.download([url])


def is_url(value: str) -> bool:
    return bool(re.match(r"^https?://", value, re.IGNORECASE))


def to_ytsearch(query: str) -> str:
    return f"ytsearch1:{query}"


async def download_direct(url: str, download_dir: str) -> Path:
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            resp.raise_for_status()
            name = Path(url.split("?")[0]).name or "download"
            path = Path(download_dir) / name
            with path.open("wb") as f:
                f.write(await resp.read())
            return path


async def ytinfo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /ytinfo <url or id>")
        return
    query = " ".join(context.args).strip()
    url = query if is_url(query) else to_ytsearch(query)
    await update.message.chat.send_action(action="typing")
    try:
        info = await asyncio.to_thread(ytdl_extract_info, url)
        text = (
            f"Title: {info.get('title')}\n"
            f"Uploader: {info.get('uploader')}\n"
            f"Duration: {info.get('duration')}s\n"
            f"Views: {info.get('view_count')}\n"
            f"Webpage: {info.get('webpage_url')}\n"
        )
        await update.message.reply_text(text)
    except Exception as e:
        logger.exception("ytinfo failed")
        await update.message.reply_text(f"Error getting info: {e}")


async def ytdw_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /ytdw <video url>")
        return
    query = " ".join(context.args).strip()
    url = query if is_url(query) else to_ytsearch(query)
    tmpdir = tempfile.mkdtemp(prefix="ytdl_")
    await update.message.reply_text("Downloading, please wait...")
    try:
        if is_url(query) and re.search(r"\.(png|jpe?g|gif|webp)$", query, re.IGNORECASE):
            path = await download_direct(query, tmpdir)
        else:
            await asyncio.to_thread(ytdl_download, url, tmpdir)
            files = list(Path(tmpdir).glob("**/*"))
            files = [f for f in files if f.is_file()]
            if not files:
                await update.message.reply_text("Download finished but no file found.")
                return
            path = files[0]
        await update.message.reply_document(document=InputFile(path), filename=path.name)
    except Exception as e:
        logger.exception("ytdw failed")
        await update.message.reply_text(f"Download error: {e}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


async def fbinfo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /fbinfo <url or name>")
        return
    query = " ".join(context.args).strip()
    if not is_url(query):
        await update.message.reply_text("Facebook info needs a URL.")
        return
    url = query
    await update.message.chat.send_action(action="typing")
    try:
        info = await asyncio.to_thread(ytdl_extract_info, url)
        text = (
            f"Title: {info.get('title')}\n"
            f"Uploader: {info.get('uploader')}\n"
            f"Duration: {info.get('duration')}s\n"
            f"Webpage: {info.get('webpage_url')}\n"
        )
        await update.message.reply_text(text)
    except Exception as e:
        logger.exception("fbinfo failed")
        await update.message.reply_text(f"Error getting info: {e}")


async def fbdw_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /fbdw <facebook url>")
        return
    query = " ".join(context.args).strip()
    if not is_url(query):
        await update.message.reply_text("Facebook download needs a URL.")
        return
    url = query
    tmpdir = tempfile.mkdtemp(prefix="fbdl_")
    await update.message.reply_text("Downloading from Facebook, please wait...")
    try:
        if re.search(r"\.(png|jpe?g|gif|webp)$", url, re.IGNORECASE):
            path = await download_direct(url, tmpdir)
        else:
            await asyncio.to_thread(ytdl_download, url, tmpdir)
            files = list(Path(tmpdir).glob("**/*"))
            files = [f for f in files if f.is_file()]
            if not files:
                await update.message.reply_text("Download finished but no file found.")
                return
            path = files[0]
        await update.message.reply_document(document=InputFile(path), filename=path.name)
    except Exception as e:
        logger.exception("fbdw failed")
        await update.message.reply_text(f"Download error: {e}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def main():
    if not TELEGRAM_TOKEN:
        logger.error("TELEGRAM_TOKEN not set. Exiting.")
        print("Set TELEGRAM_TOKEN in environment or .env file.")
        return

    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("ai", ai_handler))
    app.add_handler(CommandHandler("itt", itt_handler))
    app.add_handler(CommandHandler("ytdw", ytdw_handler))
    app.add_handler(CommandHandler("fbdw", fbdw_handler))
    app.add_handler(CommandHandler("ytinfo", ytinfo_handler))
    app.add_handler(CommandHandler("fbinfo", fbinfo_handler))

    logger.info("Starting bot...")
    app.run_polling()


if __name__ == "__main__":
    main()
