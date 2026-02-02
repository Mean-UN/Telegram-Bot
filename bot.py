import os
import logging
import tempfile
import hashlib
import shutil
import re
import asyncio
import json
from urllib.parse import urlparse, parse_qs, unquote, urlunparse
from urllib.parse import quote_plus
from datetime import datetime
import pathlib
from pathlib import Path
import aiohttp
import sys
from dotenv import load_dotenv

import yt_dlp
from openai import OpenAI
from PIL import Image
import pytesseract

from telegram import Update, InputFile, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters
from telegram.request import HTTPXRequest
from telegram.error import Conflict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TESSERACT_CMD = os.getenv("TESSERACT_CMD")
FFMPEG_LOCATION = os.getenv("FFMPEG_LOCATION")
MAX_PART_MB = int(os.getenv("MAX_PART_MB", "95"))
YTDLP_COOKIES = os.getenv("YTDLP_COOKIES")
MIN_VALID_BYTES = 1 * 1024 * 1024
YTINFO_TIMEOUT = int(os.getenv("YTINFO_TIMEOUT", "25"))
YTINFO_SCAN = int(os.getenv("YTINFO_SCAN", "30"))
AUTO_AI = os.getenv("AUTO_AI", "0") == "1"
FB_GRAPH_TOKEN = os.getenv("FB_GRAPH_TOKEN")
FB_GRAPH_VERSION = os.getenv("FB_GRAPH_VERSION", "v19.0")
FB_GRAPH_FIELDS_URL = os.getenv("FB_GRAPH_FIELDS_URL", "engagement,og_object")
FB_GRAPH_FIELDS_PAGE = os.getenv(
    "FB_GRAPH_FIELDS_PAGE",
    "name,about,fan_count,followers_count,link",
)
FB_GRAPH_FIELDS_VIDEO = os.getenv(
    "FB_GRAPH_FIELDS_VIDEO",
    "title,description,permalink_url,created_time,length",
)
ALBUMS_LIMIT = int(os.getenv("ALBUMS_LIMIT", "8"))
ALBUM_POSTS_LIMIT = int(os.getenv("ALBUM_POSTS_LIMIT", "5"))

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
        await update.message.reply_text("Usage: /ai <your question>")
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


async def text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return
    text = update.message.text.strip()
    if not text or text.startswith("/"):
        return
    if AUTO_AI and (GROQ_API_KEY or OPENAI_API_KEY):
        context.args = text.split()
        await ai_handler(update, context)
        return
    return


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


def ytdl_extract_info(url: str, extra_opts: dict | None = None):
    opts = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "fragment_retries": 3,
        "extractor_retries": 3,
        "socket_timeout": 15,
        "merge_output_format": "mp4",
        "ignoreconfig": True,
        "skip_download": True,
        "geo_bypass": True,
        "http_headers": {"User-Agent": "Mozilla/5.0"},
        "extractor_args": {
            "youtube": {"player_client": ["android", "web"]}
        },
    }
    if extra_opts:
        opts.update(extra_opts)
    if YTDLP_COOKIES:
        cookie_path = str(pathlib.Path(YTDLP_COOKIES))
        opts["cookiefile"] = cookie_path
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def ytdl_download(url: str, download_dir: str):
    base_opts = {
        "outtmpl": str(Path(download_dir) / "%(title)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "fragment_retries": 3,
        "extractor_retries": 3,
        "socket_timeout": 15,
        "merge_output_format": "mp4",
        "geo_bypass": True,
        "http_headers": {"User-Agent": "Mozilla/5.0"},
        "ignoreconfig": True,
        "allow_unplayable_formats": True,
        "extractor_args": {
            "youtube": {"player_client": ["android", "web"]}
        },
    }
    if FFMPEG_LOCATION:
        base_opts["ffmpeg_location"] = FFMPEG_LOCATION
    if YTDLP_COOKIES:
        cookie_path = str(pathlib.Path(YTDLP_COOKIES))
        base_opts["cookiefile"] = cookie_path

    format_fallbacks = [
        "bestvideo*+bestaudio/best",
        "bv*+ba/best",
        "best",
        "bestaudio/best",
    ]

    last_err = None
    for fmt in format_fallbacks:
        opts = dict(base_opts)
        opts["format"] = fmt
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                return ydl.download([url])
        except Exception as e:
            last_err = e
            continue
    if last_err:
        raise last_err


def is_url(value: str) -> bool:
    return bool(re.match(r"^https?://", value, re.IGNORECASE))


def to_ytsearch(query: str) -> str:
    return f"ytsearch1:{query}"


def is_youtube_channel_url(url: str) -> bool:
    return bool(
        re.search(r"youtube\.com/(?:@|channel/|c/|user/)", url, re.IGNORECASE)
    )


def to_channel_videos_url(url: str) -> str:
    if not url:
        return url
    if re.search(r"/(videos)(\\?|/|$)", url, re.IGNORECASE):
        return url
    return url.rstrip("/") + "/videos"


def parse_number_from_text(text: str):
    if not text:
        return None
    t = text.replace(",", "").strip()
    m = re.search(r"([0-9]+(?:\\.[0-9]+)?)\\s*([KMB])", t, re.IGNORECASE)
    if m:
        num = float(m.group(1))
        suffix = m.group(2).upper()
        mult = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}[suffix]
        return int(num * mult)
    digits = re.sub(r"[^0-9]", "", t)
    return int(digits) if digits else None


def extract_text(obj):
    if not obj:
        return None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        if "simpleText" in obj and isinstance(obj["simpleText"], str):
            return obj["simpleText"]
        if "runs" in obj and isinstance(obj["runs"], list):
            parts = [r.get("text") for r in obj["runs"] if isinstance(r, dict)]
            return "".join([p for p in parts if p])
    return None


def find_key_recursively(obj, keys):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in keys:
                yield v
            yield from find_key_recursively(v, keys)
    elif isinstance(obj, list):
        for item in obj:
            yield from find_key_recursively(item, keys)


def normalize_video_url(value: str):
    if not value:
        return None
    if value.startswith("http"):
        return value
    if re.match(r"^[A-Za-z0-9_-]{11}$", value):
        return f"https://www.youtube.com/watch?v={value}"
    return "https://www.youtube.com/" + value.lstrip("/")


async def fetch_video_detail(url: str):
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(ytdl_extract_info, url),
            timeout=YTINFO_TIMEOUT,
        )
    except Exception:
        return None


def extract_json_object(text: str, marker: str):
    idx = text.find(marker)
    if idx == -1:
        return None
    start = text.find("{", idx)
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == "\"":
                in_str = False
        else:
            if ch == "\"":
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except Exception:
                        return None
    return None


async def fetch_channel_stats(channel_url: str):
    if not channel_url:
        return None, None
    urls = [channel_url.rstrip("/") + "/about", channel_url.rstrip("/") + "/videos"]
    headers = {"User-Agent": "Mozilla/5.0"}
    view_count = None
    video_count = None
    async with aiohttp.ClientSession() as session:
        for u in urls:
            try:
                async with session.get(u, headers=headers, timeout=15) as resp:
                    if resp.status != 200:
                        continue
                    html = await resp.text()
            except Exception:
                continue

            data = extract_json_object(html, "ytInitialData")
            if data:
                for renderer in find_key_recursively(
                    data, {"channelAboutFullMetadataRenderer", "channelAboutMetadataRenderer"}
                ):
                    if not isinstance(renderer, dict):
                        continue
                    if view_count is None:
                        t = extract_text(renderer.get("viewCountText"))
                        view_count = parse_number_from_text(t)
                    if video_count is None:
                        t = extract_text(renderer.get("videoCountText") or renderer.get("videosCountText"))
                        video_count = parse_number_from_text(t)
                    if view_count is not None and video_count is not None:
                        break

                if view_count is None:
                    for v in find_key_recursively(data, {"viewCountText"}):
                        t = extract_text(v)
                        view_count = parse_number_from_text(t)
                        if view_count is not None:
                            break
                if video_count is None:
                    for v in find_key_recursively(data, {"videosCountText", "videoCountText"}):
                        t = extract_text(v)
                        video_count = parse_number_from_text(t)
                        if video_count is not None:
                            break

            if view_count is None:
                m = re.search(r'"viewCountText"\\s*:\\s*\\{[^}]*"simpleText"\\s*:\\s*"([^"]+)"', html)
                if not m:
                    m = re.search(r'"viewCountText"\\s*:\\s*\\{[^}]*"text"\\s*:\\s*"([^"]+)"', html)
                if m:
                    view_count = parse_number_from_text(m.group(1))

            if video_count is None:
                m = re.search(r'"videosCountText"\\s*:\\s*\\{[^}]*"text"\\s*:\\s*"([^"]+)"', html)
                if not m:
                    m = re.search(r'"videoCountText"\\s*:\\s*\\{[^}]*"simpleText"\\s*:\\s*"([^"]+)"', html)
                if m:
                    video_count = parse_number_from_text(m.group(1))

            if view_count is not None and video_count is not None:
                break
    return view_count, video_count


async def search_channel_url(query: str):
    if not query:
        return None
    url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=headers, timeout=15) as resp:
                if resp.status != 200:
                    return None
                html = await resp.text()
    except Exception:
        return None

    data = extract_json_object(html, "ytInitialData")
    if not data:
        return None
    for renderer in find_key_recursively(data, {"channelRenderer"}):
        if not isinstance(renderer, dict):
            continue
        channel_id = renderer.get("channelId")
        if channel_id:
            return f"https://www.youtube.com/channel/{channel_id}"
    return None


def fmt_int(value):
    if value is None:
        return "N/A"
    try:
        return f"{int(value):,}"
    except Exception:
        return "N/A"


def parse_yt_date(value):
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y%m%d")
    except Exception:
        return None


def fmt_date(dt):
    if not dt:
        return "N/A"
    return dt.strftime("%d %b %Y")


def fmt_duration(seconds):
    if seconds is None:
        return "N/A"
    try:
        seconds = int(seconds)
    except Exception:
        return "N/A"
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def normalize_facebook_url(raw_url: str) -> str:
    if not raw_url:
        return raw_url
    try:
        parsed = urlparse(raw_url)
    except Exception:
        return raw_url
    qs = parse_qs(parsed.query)
    # If share_url is provided, prefer it.
    for key in ("share_url", "u"):
        if key in qs and qs[key]:
            return normalize_facebook_url(unquote(qs[key][0]))
    # Strip query/fragment for cleaner URL
    cleaned = parsed._replace(query="", fragment="")
    return urlunparse(cleaned)


def cookie_header_for_domain(domain: str):
    if not YTDLP_COOKIES:
        return None
    try:
        path = Path(YTDLP_COOKIES)
        if not path.exists():
            return None
        cookies = []
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 7:
                    continue
                c_domain, _, _, _, _, name, value = parts[:7]
                if c_domain.lstrip(".").endswith(domain):
                    cookies.append(f"{name}={value}")
        return "; ".join(cookies) if cookies else None
    except Exception:
        return None


def normalize_fb_watch_url(url: str) -> str:
    if not url:
        return url
    try:
        parsed = urlparse(url)
    except Exception:
        return url
    qs = parse_qs(parsed.query)
    if "v" in qs and qs["v"]:
        vid = qs["v"][0]
        return f"https://www.facebook.com/watch/?v={vid}"
    return url


def is_facebook_video_url(url: str) -> bool:
    if not url:
        return False
    u = url.lower()
    return any(
        token in u
        for token in (
            "/watch",
            "story.php",
            "/videos/",
            "/reel/",
            "/posts/",
        )
    )


def extract_fb_ids(url: str):
    if not url:
        return None, None
    try:
        parsed = urlparse(url)
    except Exception:
        return None, None
    qs = parse_qs(parsed.query)
    story_fbid = None
    page_id = None
    if "story_fbid" in qs:
        story_fbid = qs["story_fbid"][0]
    if "id" in qs:
        page_id = qs["id"][0]
    return story_fbid, page_id


def extract_canonical_url(html: str):
    if not html:
        return None
    m = re.search(r'<meta property="og:url" content="([^"]+)"', html, re.IGNORECASE)
    if m:
        return m.group(1)
    m = re.search(r'<link rel="canonical" href="([^"]+)"', html, re.IGNORECASE)
    if m:
        return m.group(1)
    return None


def extract_facebook_albums(html: str, limit: int = 8):
    if not html:
        return []
    albums = []
    # Try to catch album links like /media/set/?set=... or /album/...
    patterns = [
        r'href="([^"]+media/set/[^"]+)"[^>]*>([^<]+)<',
        r'href="([^"]+/album/[^"]+)"[^>]*>([^<]+)<',
        r'href="([^"]+photos/[^"]*set=[^"]+)"[^>]*>([^<]+)<',
        r'href="([^"]+photos/[^"]*album[^"]+)"[^>]*>([^<]+)<',
    ]
    for pat in patterns:
        for m in re.finditer(pat, html, re.IGNORECASE):
            url = m.group(1)
            name = m.group(2).strip()
            if not name or name.lower() == "album":
                continue
            if url.startswith("/"):
                url = "https://www.facebook.com" + url
            if "facebook.com" not in url:
                continue
            albums.append((name, url))
            if len(albums) >= limit:
                return albums
    return albums


def extract_fb_album_post_links(html: str, limit: int = 5):
    if not html:
        return []
    links = []
    # Match photo posts and photo.php links
    patterns = [
        r'href="([^"]+/photo\.php\?[^"]+)"',
        r'href="([^"]+/photos/[^"]+)"',
    ]
    for pat in patterns:
        for m in re.finditer(pat, html, re.IGNORECASE):
            url = m.group(1)
            if url.startswith("/"):
                url = "https://www.facebook.com" + url
            if url not in links:
                links.append(url)
            if len(links) >= limit:
                return links
    return links


async def fb_graph_get(path: str, params: dict):
    if not FB_GRAPH_TOKEN:
        return None
    base = "https://graph.facebook.com"
    version = FB_GRAPH_VERSION.strip("/")
    if version:
        base = f"{base}/{version}"
    url = f"{base}/{path.lstrip('/')}" if path else f"{base}/"
    params = dict(params)
    params["access_token"] = FB_GRAPH_TOKEN
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params, timeout=15) as resp:
                try:
                    data = await resp.json()
                except Exception:
                    data = None
                if resp.status != 200:
                    return {"_error": data, "_status": resp.status}
                return data
    except Exception:
        return None


async def fb_graph_url_lookup(url: str):
    if not FB_GRAPH_TOKEN:
        return None
    return await fb_graph_get("", {"id": url, "fields": FB_GRAPH_FIELDS_URL})


async def fb_graph_object_get(obj_id: str, fields: str):
    if not FB_GRAPH_TOKEN or not obj_id:
        return None
    return await fb_graph_get(obj_id, {"fields": fields})


async def resolve_facebook_url(url: str) -> str:
    if not url:
        return url
    headers = {"User-Agent": "Mozilla/5.0"}
    cookie_header = cookie_header_for_domain("facebook.com")
    if cookie_header:
        headers["Cookie"] = cookie_header
    try:
        async with aiohttp.ClientSession() as session:
            try:
                async with session.head(url, headers=headers, allow_redirects=True, timeout=15) as resp:
                    final_url = str(resp.url)
            except Exception:
                async with session.get(url, headers=headers, allow_redirects=True, timeout=15) as resp:
                    final_url = str(resp.url)
                    if final_url:
                        try:
                            html = await resp.text()
                            canonical = extract_canonical_url(html)
                            if canonical:
                                final_url = canonical
                        except Exception:
                            pass
    except Exception:
        return url
    if "facebook.com/login" in final_url:
        return final_url
    # Normalize to www.facebook.com
    try:
        parsed = urlparse(final_url)
        if parsed.netloc.endswith("facebook.com") and parsed.netloc != "www.facebook.com":
            parsed = parsed._replace(netloc="www.facebook.com")
            return urlunparse(parsed)
    except Exception:
        pass
    return final_url


async def fetch_fb_video_stats(url: str):
    if not url:
        return None, None, None, None, None
    url = normalize_fb_watch_url(url)
    # Prefer web.facebook.com for richer metadata
    try:
        parsed = urlparse(url)
        if parsed.netloc.endswith("facebook.com") and parsed.netloc != "web.facebook.com":
            parsed = parsed._replace(netloc="web.facebook.com")
            url = urlunparse(parsed)
    except Exception:
        pass
    headers = {"User-Agent": "Mozilla/5.0"}
    cookie_header = cookie_header_for_domain("facebook.com")
    if cookie_header:
        headers["Cookie"] = cookie_header
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=headers, timeout=15) as resp:
                if resp.status != 200:
                    return None, None, None, None, None
                html = await resp.text()
    except Exception:
        return None, None, None, None, None

    title = None
    description = None
    view_count = None
    like_count = None
    comment_count = None

    m = re.search(r'<meta property="og:title" content="([^"]+)"', html, re.IGNORECASE)
    if m:
        title = m.group(1)
    m = re.search(r'<meta property="og:description" content="([^"]+)"', html, re.IGNORECASE)
    if m:
        description = m.group(1)
    if not title:
        m = re.search(r"<title>([^<]+)</title>", html, re.IGNORECASE)
        if m:
            title = m.group(1).replace(" | Facebook", "").strip()
    if (not title) or title.strip().lower() == "facebook":
        if description:
            title = description

    # Try JSON counts if present (multiple possible keys)
    m = re.search(r'"view_count"\s*:\s*([0-9]+)', html)
    if m:
        view_count = int(m.group(1))
    if view_count is None:
        m = re.search(r'"video_view_count"\s*:\s*([0-9]+)', html)
        if m:
            view_count = int(m.group(1))
    if view_count is None:
        m = re.search(r'"total_view_count"\s*:\s*([0-9]+)', html)
        if m:
            view_count = int(m.group(1))
    m = re.search(r'"reaction_count"\s*:\s*([0-9]+)', html)
    if m:
        like_count = int(m.group(1))
    if like_count is None:
        m = re.search(r'"total_reaction_count"\s*:\s*([0-9]+)', html)
        if m:
            like_count = int(m.group(1))
    m = re.search(r'"comment_count"\s*:\s*([0-9]+)', html)
    if m:
        comment_count = int(m.group(1))
    if comment_count is None:
        m = re.search(r'"total_comment_count"\s*:\s*([0-9]+)', html)
        if m:
            comment_count = int(m.group(1))

    return title, description, view_count, like_count, comment_count


async def download_direct(url: str, download_dir: str) -> Path:
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            resp.raise_for_status()
            name = Path(url.split("?")[0]).name or "download"
            path = Path(download_dir) / name
            with path.open("wb") as f:
                f.write(await resp.read())
            return path


def pick_largest_file(tmpdir: str):
    files = [f for f in Path(tmpdir).rglob("*") if f.is_file()]
    if not files:
        return None, 0
    # drop temp/metadata files that are tiny or not media
    banned_ext = {".part", ".ytdl", ".json", ".txt"}
    media_ext = {".mp4", ".mkv", ".webm", ".mov", ".m4a", ".mp3"}
    candidates = [f for f in files if f.suffix.lower() not in banned_ext]
    if not candidates:
        candidates = files
    # prefer media extensions
    media = [f for f in candidates if f.suffix.lower() in media_ext]
    pool = media if media else candidates
    pool.sort(key=lambda p: p.stat().st_size, reverse=True)
    largest = pool[0]
    return largest, largest.stat().st_size

def is_playable_video(path: Path) -> bool:
    if not FFMPEG_LOCATION:
        return True  # cannot validate without ffmpeg
    import subprocess
    ffmpeg = FFMPEG_LOCATION
    # If a directory is provided, append ffmpeg.exe
    if pathlib.Path(ffmpeg).is_dir():
        ffmpeg = str(pathlib.Path(ffmpeg) / "ffmpeg.exe")
    try:
        result = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        return result.returncode == 0
    except Exception:
        return False

def get_ffmpeg_cmd():
    if not FFMPEG_LOCATION:
        return None
    p = pathlib.Path(FFMPEG_LOCATION)
    if p.is_dir():
        return str(p / "ffmpeg.exe")
    return str(p)


def get_ffprobe_cmd():
    if not FFMPEG_LOCATION:
        return None
    p = pathlib.Path(FFMPEG_LOCATION)
    if p.is_dir():
        return str(p / "ffprobe.exe")
    # if ffmpeg.exe given, replace with ffprobe.exe
    if p.name.lower() == "ffmpeg.exe":
        return str(p.with_name("ffprobe.exe"))
    return str(p)


def get_duration_seconds(path: Path):
    ffprobe = get_ffprobe_cmd()
    if not ffprobe:
        return None
    import subprocess, json
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        data = json.loads(result.stdout or "{}")
        dur = data.get("format", {}).get("duration")
        return float(dur) if dur else None
    except Exception:
        return None


def split_video(path: Path, tmpdir: str, max_part_mb: int):
    ffmpeg = get_ffmpeg_cmd()
    if not ffmpeg:
        return None
    import subprocess
    size_bytes = path.stat().st_size
    target_bytes = max_part_mb * 1024 * 1024
    if size_bytes <= target_bytes:
        return [path]
    duration = get_duration_seconds(path)
    if not duration or duration <= 0:
        return None
    segment_time = max(1, int(duration * (target_bytes / size_bytes)))
    out_template = str(pathlib.Path(tmpdir) / (path.stem + "_part%03d" + path.suffix))
    cmd = [
        ffmpeg, "-y", "-i", str(path), "-c", "copy", "-map", "0",
        "-f", "segment", "-segment_time", str(segment_time), "-reset_timestamps", "1", out_template
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    except Exception:
        return None
    parts = [p for p in pathlib.Path(tmpdir).glob(path.stem + "_part*" + path.suffix) if p.is_file()]
    parts.sort()
    return parts if parts else None

def merge_av_parts(tmpdir: str):
    ffmpeg = get_ffmpeg_cmd()
    if not ffmpeg:
        return None
    files = [f for f in Path(tmpdir).rglob('*') if f.is_file()]
    if not files:
        return None
    banned_ext = {'.part', '.ytdl', '.json', '.txt'}
    video_ext = {'.mp4', '.mkv', '.webm', '.mov'}
    audio_ext = {'.m4a', '.mp3', '.aac', '.opus', '.ogg', '.wav'}
    candidates = [f for f in files if f.suffix.lower() not in banned_ext]
    if not candidates:
        return None
    videos = [f for f in candidates if f.suffix.lower() in video_ext]
    audios = [f for f in candidates if f.suffix.lower() in audio_ext]
    if not videos or not audios:
        return None
    videos.sort(key=lambda p: p.stat().st_size, reverse=True)
    audios.sort(key=lambda p: p.stat().st_size, reverse=True)
    video = videos[0]
    audio = audios[0]
    merged = Path(tmpdir) / (video.stem + '_merged.mp4')
    import subprocess
    try:
        subprocess.run([ffmpeg, '-y', '-i', str(video), '-i', str(audio), '-c', 'copy', str(merged)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        if merged.exists() and merged.stat().st_size > 0:
            return merged
    except Exception:
        return None
    return None

def remux_to_mp4(src: Path, tmpdir: str):
    ffmpeg = get_ffmpeg_cmd()
    if not ffmpeg:
        return src
    if src.suffix.lower() == '.mp4':
        return src
    out = Path(tmpdir) / (src.stem + '_remux.mp4')
    import subprocess
    try:
        subprocess.run([ffmpeg, '-y', '-i', str(src), '-c', 'copy', str(out)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        if out.exists() and out.stat().st_size > 0:
            return out
    except Exception:
        return src
    return src










async def ytlformats_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /ytformats <url>")
        return
    url = " ".join(context.args).strip()
    await update.message.chat.send_action(action="typing")
    try:
        info = await asyncio.wait_for(
            asyncio.to_thread(ytdl_extract_info, url),
            timeout=YTINFO_TIMEOUT,
        )
        formats = info.get("formats") or []
        if not formats:
            await update.message.reply_text("No formats found. The video may be restricted/unavailable.")
            return
        lines = []
        for f in formats:
            fid = f.get("format_id")
            ext = f.get("ext")
            res = f.get("resolution") or f.get("format_note")
            vcodec = f.get("vcodec")
            acodec = f.get("acodec")
            size = f.get("filesize") or f.get("filesize_approx")
            size_mb = f"{size/1024/1024:.1f}MB" if size else "?"
            lines.append(f"{fid} | {ext} | {res} | v:{vcodec} a:{acodec} | {size_mb}")
        # Telegram message limit ~4096; keep first 30 lines
        msg = "Available formats:\n" + "\n".join(lines[:30])
        await update.message.reply_text(msg)
    except asyncio.TimeoutError:
        await loading.edit_text("Timed out while fetching info. Try again or use a direct URL.")
    except Exception as e:
        await update.message.reply_text(f"Error listing formats: {e}")


async def send_media_safe(update: Update, path: Path, tmpdir: str):
    size = path.stat().st_size if path.exists() else 0
    if size < MIN_VALID_BYTES:
        await update.message.reply_text("Download failed or blocked. Try another link or update cookies.")
        return
    if not FFMPEG_LOCATION:
        await update.message.reply_text("FFmpeg not configured. Set FFMPEG_LOCATION to send playable video.")
        return
    # remux to mp4 for better Telegram playback
    path = remux_to_mp4(path, tmpdir)
    if path.stat().st_size < MIN_VALID_BYTES:
        await update.message.reply_text("Download failed or blocked. Try another link or update cookies.")
        return
    if not is_playable_video(path):
        await update.message.reply_text("Downloaded file is not playable. Try another link or update cookies.")
        return
    duration = get_duration_seconds(path)
    if duration is None or duration < 1:
        await update.message.reply_text("Downloaded file is too short or invalid. Try another link or update cookies.")
        return
    parts = split_video(path, tmpdir, MAX_PART_MB) if path.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"} else [path]
    if not parts:
        parts = [path]
    sent_any = False
    for idx, part in enumerate(parts, start=1):
        if part.stat().st_size < MIN_VALID_BYTES:
            continue
        name = part.name if len(parts) == 1 else f"{part.stem}_of_{len(parts):03d}{part.suffix}"
        try:
            await update.message.reply_video(video=InputFile(str(part)), filename=name)
            sent_any = True
        except Exception:
            await update.message.reply_document(document=InputFile(str(part)), filename=name)
            sent_any = True
    if not sent_any:
        await update.message.reply_text("No valid media parts to send.")


async def ytinfo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /ytinfo < url | @username | name >")
        return
    query = " ".join(context.args).strip()

    if query.startswith("@"):
        handle = query[1:]
        url = f"https://www.youtube.com/@{handle}"
    else:
        url = query if is_url(query) else to_ytsearch(query)

    loading = await update.message.reply_text("Loading...")
    await update.message.chat.send_action(action="typing")

    try:
        is_channel_query = query.startswith("@") or is_youtube_channel_url(url)
        # If user provided a name (search), resolve to a channel URL first.
        if not is_channel_query and not is_url(query):
            try:
                search_url = f"ytsearch5:{query}"
                search_info = await asyncio.wait_for(
                    asyncio.to_thread(ytdl_extract_info, search_url),
                    timeout=min(YTINFO_TIMEOUT, 12),
                )
                entry = None
                if isinstance(search_info, dict):
                    entries = search_info.get("entries") or []
                    # Prefer entries that have channel metadata
                    for e in entries:
                        if isinstance(e, dict) and (e.get("channel_url") or e.get("uploader_url")):
                            entry = e
                            break
                    if not entry and entries:
                        entry = entries[0]
                if entry:
                    url = entry.get("channel_url") or entry.get("uploader_url") or entry.get("webpage_url") or url
                    is_channel_query = is_youtube_channel_url(url)
            except asyncio.TimeoutError:
                pass

            if not is_channel_query:
                found = await search_channel_url(query)
                if found:
                    url = found
                    is_channel_query = True
                else:
                    await loading.edit_text("Search failed. Try a direct channel URL or @handle.")
                    return
        meta_opts = None
        if is_channel_query:
            # Fast metadata fetch for channels.
            meta_opts = {
                "noplaylist": False,
                "extract_flat": True,
                "playlist_items": "1",
                "playlistend": 1,
            }
        info = await asyncio.wait_for(
            asyncio.to_thread(ytdl_extract_info, url, meta_opts),
            timeout=YTINFO_TIMEOUT,
        )
        info_type = info.get("_type")

        if info_type in {"playlist", "multi_video", "channel"} or info.get("channel_id") or is_channel_query:
            channel_name = info.get("channel") or info.get("uploader") or info.get("title")
            channel_id = info.get("channel_id") or info.get("uploader_id")
            channel_url = info.get("channel_url") or info.get("uploader_url") or info.get("webpage_url")
            subs = info.get("subscriber_count") or info.get("channel_follower_count")
            views = info.get("view_count")
            video_total = info.get("playlist_count") or info.get("video_count")
            description = info.get("description") or info.get("channel_description")

            scan_opts = {
                "noplaylist": False,
                "extract_flat": True,
                "playlistend": YTINFO_SCAN,
            }
            if not channel_url:
                channel_url = url
            channel_videos_url = to_channel_videos_url(channel_url)
            entries = []
            scanned = 0
            try:
                scan_info = await asyncio.wait_for(
                    asyncio.to_thread(ytdl_extract_info, channel_videos_url, scan_opts),
                    timeout=YTINFO_TIMEOUT,
                )
                entries = scan_info.get("entries") or []
                entries = [e for e in entries if isinstance(e, dict)]
                scanned = len(entries)
            except asyncio.TimeoutError:
                # Fall back to basic channel info if scan is slow.
                entries = []
                scanned = 0

            if views is None or video_total is None or (scanned and video_total and video_total < scanned):
                fetched_views, fetched_videos = await fetch_channel_stats(channel_url)
                if views is None:
                    views = fetched_views
                if video_total is None or (scanned and video_total and video_total < scanned):
                    video_total = fetched_videos or video_total

            def entry_date(e):
                return parse_yt_date(e.get("upload_date"))

            def entry_views(e):
                return e.get("view_count") or 0

            latest = max(entries, key=lambda e: entry_date(e) or datetime.min, default=None)
            oldest = min(entries, key=lambda e: entry_date(e) or datetime.max, default=None)
            most_viewed = max(entries, key=lambda e: entry_views(e), default=None)

            # Enrich top candidates to get view counts and publish dates.
            async def ensure_enriched(entry):
                if not entry:
                    return None
                if entry.get("upload_date") and entry.get("view_count") is not None:
                    return entry
                e_url = normalize_video_url(entry.get("url") or entry.get("webpage_url"))
                if not e_url:
                    return entry
                detail = await fetch_video_detail(e_url)
                return detail or entry

            latest = await ensure_enriched(latest)
            oldest = await ensure_enriched(oldest)
            most_viewed = await ensure_enriched(most_viewed)

            # If all entries lack view counts, enrich a sample to compute most viewed.
            if entries and all(e.get("view_count") is None for e in entries):
                sample = entries[: min(10, len(entries))]
                enriched = []
                for e in sample:
                    e_url = normalize_video_url(e.get("url") or e.get("webpage_url"))
                    if not e_url:
                        continue
                    detail = await fetch_video_detail(e_url)
                    if detail:
                        enriched.append(detail)
                if enriched:
                    latest = max(enriched, key=lambda e: entry_date(e) or datetime.min, default=latest)
                    oldest = min(enriched, key=lambda e: entry_date(e) or datetime.max, default=oldest)
                    most_viewed = max(enriched, key=lambda e: entry_views(e), default=most_viewed)

            requester = update.effective_user.full_name if update.effective_user else "Unknown"
            fetched_at = datetime.now().strftime("%d %b %Y %H:%M:%S")

            lines = [
                "📺 YouTube Channel Information",
                "━━━━━━━━━━━━━━━━━━━━━━",
                "",
                "👤 Channel Details",
                f"📛 Name: {channel_name or 'N/A'}",
                f"🆔 ID: {channel_id or 'N/A'}",
                f"👥 Subscribers: {fmt_int(subs)}",
                f"👁️ Total Views: {fmt_int(views)}",
                f"🎬 Videos: {fmt_int(video_total)} (Scanned: {fmt_int(scanned)})",
            ]
            if description:
                lines.extend(["", description.strip()])

            lines.extend([
                "",
                "━━━━━━━━━━━━━━━━━━━━━━",
                "",
                "🎥 Video Statistics",
            ])

            def render_video_block(label, entry):
                if not entry:
                    return [
                        "",
                        label,
                        "📌 Title: N/A",
                        "👁️ Views: N/A",
                        "📅 Published: N/A",
                    ]
                return [
                    "",
                    label,
                    f"📌 Title: {entry.get('title') or 'N/A'}",
                    f"👁️ Views: {fmt_int(entry.get('view_count'))}",
                    f"📅 Published: {fmt_date(entry_date(entry))}",
                ]

            lines.extend(render_video_block("🆕 Latest Video", latest))
            lines.extend(render_video_block("🔥 Most Viewed Video", most_viewed))
            lines.extend(render_video_block("📜 Oldest Video", oldest))

            lines.extend([
                "",
                "━━━━━━━━━━━━━━━━━━━━━━",
                f"🔍 Requested by: {requester}",
                f"🕒 Fetched at: {fetched_at}",
            ])
            buttons = []
            if channel_url:
                buttons.append([InlineKeyboardButton("🌐 Go To Channel", url=channel_url)])
            row = []
            if latest and (latest.get("webpage_url") or latest.get("url")):
                row.append(InlineKeyboardButton("🆕 Latest Video", url=normalize_video_url(latest.get("webpage_url") or latest.get("url"))))
            if most_viewed and (most_viewed.get("webpage_url") or most_viewed.get("url")):
                row.append(InlineKeyboardButton("🔥 Most Viewed", url=normalize_video_url(most_viewed.get("webpage_url") or most_viewed.get("url"))))
            if row:
                buttons.append(row)
            if oldest and (oldest.get("webpage_url") or oldest.get("url")):
                buttons.append([InlineKeyboardButton("📜 Oldest Video", url=normalize_video_url(oldest.get("webpage_url") or oldest.get("url")))])
            reply_markup = InlineKeyboardMarkup(buttons) if buttons else None

            await loading.edit_text("\n".join(lines), reply_markup=reply_markup)
            return

        text = (
            f"Title: {info.get('title')}\n"
            f"Uploader: {info.get('uploader')}\n"
            f"Duration: {info.get('duration')}s\n"
            f"Views: {info.get('view_count')}\n"
            f"Webpage: {info.get('webpage_url')}\n"
        )
        await loading.edit_text(text)
    except asyncio.TimeoutError:
        await loading.edit_text("Timed out while fetching info. Try again or use a direct URL.")
    except Exception as e:
        logger.exception("ytinfo failed")
        await loading.edit_text(f"Error getting info: {e}")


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
            merged = merge_av_parts(tmpdir)
            if merged:
                path = merged
            else:
                path, size = pick_largest_file(tmpdir)
                if not path:
                    await update.message.reply_text("Download finished but no file found.")
                    return
                if size < MIN_VALID_BYTES:
                    await update.message.reply_text("Download failed or blocked. Try another link or update cookies.")
                    return
        try:
            await send_media_safe(update, path, tmpdir)
        except Exception as e:
            logger.exception("send_media_safe failed")
            await update.message.reply_text("Failed to send a playable video. Try another link or update cookies.")
    except Exception as e:
        logger.exception("ytdw failed")
        msg = "Download error. Some links are restricted/private or require login."
        if os.getenv("YTDLP_DEBUG") == "1":
            details = f"{type(e).__name__}: {e}"
            msg += "\nDetails: " + details[:300]
        await update.message.reply_text(msg)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


async def fbinfo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /fbinfo <facebook url>")
        return
    query = " ".join(context.args).strip()
    if not is_url(query):
        await update.message.reply_text("Facebook info needs a URL.")
        return
    url = await resolve_facebook_url(normalize_facebook_url(query))
    loading = await update.message.reply_text("Loading...")
    await update.message.chat.send_action(action="typing")
    if "facebook.com/login" in url:
        await loading.edit_text(
            "This Facebook link requires login. Provide a public link or set YTDLP_COOKIES to a logged-in cookie file."
        )
        return
    # If it's a profile/page (not a video), skip yt-dlp and return basic page info.
    graph_url_info = await fb_graph_url_lookup(url) if FB_GRAPH_TOKEN else None
    if not is_facebook_video_url(url):
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            cookie_header = cookie_header_for_domain("facebook.com")
            if cookie_header:
                headers["Cookie"] = cookie_header
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, timeout=15) as resp:
                    if resp.status != 200:
                        raise RuntimeError("Page not accessible")
                    html = await resp.text()
            canonical = extract_canonical_url(html)
            if canonical:
                url = canonical
            data = extract_json_object(html, "ytInitialData")
            name = None
            if data:
                for renderer in find_key_recursively(data, {"profileHeaderRenderer", "pageHeaderRenderer"}):
                    if isinstance(renderer, dict):
                        name = extract_text(renderer.get("title"))
                        if name:
                            break
            if not name:
                m = re.search(r'<meta property="og:title" content="([^"]+)"', html, re.IGNORECASE)
                if m:
                    name = m.group(1)
            description = None
            m = re.search(r'<meta property="og:description" content="([^"]+)"', html, re.IGNORECASE)
            if m:
                description = m.group(1)
            followers = None
            following = None
            # Try to extract follower/following counts from description or raw HTML
            search_text = description or ""
            if not search_text:
                search_text = html
            m = re.search(r"([0-9][0-9,\\.]*\\s*[KMB]?)\\s+followers", search_text, re.IGNORECASE)
            if m:
                followers = parse_number_from_text(m.group(1))
            m = re.search(r"([0-9][0-9,\\.]*\\s*[KMB]?)\\s+following", search_text, re.IGNORECASE)
            if m:
                following = parse_number_from_text(m.group(1))
            image = None
            m = re.search(r'<meta property="og:image" content="([^"]+)"', html, re.IGNORECASE)
            if m:
                image = m.group(1)
            if not name:
                m = re.search(r"<title>([^<]+)</title>", html, re.IGNORECASE)
                if m:
                    name = m.group(1).replace(" | Facebook", "").strip()
            if not name or name.strip().lower() == "facebook":
                try:
                    path = urlparse(url).path.strip("/").split("/")[0]
                    if path:
                        name = path
                except Exception:
                    pass
            # Graph API page fallback
            if graph_url_info and isinstance(graph_url_info, dict):
                og = graph_url_info.get("og_object") or {}
                og_id = og.get("id")
                page_info = await fb_graph_object_get(og_id, FB_GRAPH_FIELDS_PAGE) if og_id else None
                if page_info:
                    name = page_info.get("name") or name
                    description = page_info.get("about") or description
                    followers = page_info.get("followers_count") or page_info.get("fan_count") or followers
            if FB_GRAPH_TOKEN and name:
                page_info = await fb_graph_object_get(name, FB_GRAPH_FIELDS_PAGE)
                if page_info:
                    name = page_info.get("name") or name
                    description = page_info.get("about") or description
                    followers = page_info.get("followers_count") or page_info.get("fan_count") or followers
            # Try to fetch albums page for public albums
            albums = []
            album_details = []
            try:
                albums_url = url.rstrip("/") + "/photos_albums"
                async with aiohttp.ClientSession() as session:
                    async with session.get(albums_url, headers=headers, timeout=15) as resp:
                        if resp.status == 200:
                            albums_html = await resp.text()
                            albums = extract_facebook_albums(albums_html, limit=ALBUMS_LIMIT)
                    for aname, aurl in albums:
                        try:
                            async with session.get(aurl, headers=headers, timeout=15) as aresp:
                                if aresp.status != 200:
                                    album_details.append((aname, aurl, []))
                                    continue
                                ahtml = await aresp.text()
                                links = extract_fb_album_post_links(ahtml, limit=ALBUM_POSTS_LIMIT)
                                album_details.append((aname, aurl, links))
                        except Exception:
                            album_details.append((aname, aurl, []))
            except Exception:
                albums = []
                album_details = []
            requester = update.effective_user.full_name if update.effective_user else "Unknown"
            fetched_at = datetime.now().strftime("%d %b %Y %H:%M:%S")
            lines = [
                "📘 Facebook Page Information",
                "━━━━━━━━━━━━━━━━━━━━━━",
                "",
                "📝 Details",
                f"📌 Name: {name or 'N/A'}",
                f"🔗 URL: {url}",
            ]
            if followers is not None:
                lines.append(f"👥 Followers: {fmt_int(followers)}")
            if following is not None:
                lines.append(f"👣 Following: {fmt_int(following)}")
            if image:
                lines.append(f"🖼️ Image: {image}")
            if description:
                lines.extend(["", "📄 About", description.strip()])
            if albums:
                lines.extend(["", "📷 Albums"])
                for idx, (aname, aurl) in enumerate(albums, start=1):
                    lines.append(f"{idx}. {aname} — {aurl}")
                    for dname, daurl, dlinks in album_details:
                        if daurl == aurl and dlinks:
                            for lidx, link in enumerate(dlinks, start=1):
                                lines.append(f"   {idx}.{lidx} {link}")
            lines.extend([
                "",
                "━━━━━━━━━━━━━━━━━━━━━━",
                f"🔍 Requested by: {requester}",
                f"🕒 Fetched at: {fetched_at}",
            ])
            reply_markup = InlineKeyboardMarkup([[InlineKeyboardButton("🌐 Open Page", url=url)]])
            await loading.edit_text("\n".join(lines), reply_markup=reply_markup)
            return
        except Exception:
            logger.exception("fbinfo page fallback failed")
            # Try Graph API page lookup if available, otherwise send a minimal response.
            name = None
            description = None
            followers = None
            if graph_url_info and isinstance(graph_url_info, dict):
                og = graph_url_info.get("og_object") or {}
                og_id = og.get("id")
                page_info = await fb_graph_object_get(og_id, FB_GRAPH_FIELDS_PAGE) if og_id else None
                if page_info:
                    name = page_info.get("name")
                    description = page_info.get("about")
                    followers = page_info.get("followers_count") or page_info.get("fan_count")
            requester = update.effective_user.full_name if update.effective_user else "Unknown"
            fetched_at = datetime.now().strftime("%d %b %Y %H:%M:%S")
            lines = [
                "📘 Facebook Page Information",
                "━━━━━━━━━━━━━━━━━━━━━━",
                "",
                "📝 Details",
                f"📌 Name: {name or 'N/A'}",
                f"👥 Followers: {fmt_int(followers)}",
                f"🔗 URL: {url}",
            ]
            if description:
                lines.extend(["", "📄 About", description.strip()])
            lines.extend([
                "",
                "━━━━━━━━━━━━━━━━━━━━━━",
                f"🔍 Requested by: {requester}",
                f"🕒 Fetched at: {fetched_at}",
            ])
            reply_markup = InlineKeyboardMarkup([[InlineKeyboardButton("🌐 Open Page", url=url)]])
            await loading.edit_text("\n".join(lines), reply_markup=reply_markup)
            return
    try:
        info = await asyncio.wait_for(
            asyncio.to_thread(ytdl_extract_info, url),
            timeout=YTINFO_TIMEOUT,
        )
        title = info.get("fulltitle") or info.get("title")
        if title and title.strip().lower() == "facebook":
            title = info.get("description") or title
        uploader = info.get("uploader") or info.get("channel")
        duration = fmt_duration(info.get("duration"))
        views = fmt_int(info.get("view_count"))
        likes = fmt_int(info.get("like_count"))
        comments = fmt_int(info.get("comment_count"))
        webpage = info.get("webpage_url") or url
        uploader_url = info.get("uploader_url")
        info_type = info.get("_type")
        shares = None

        if (views == "N/A" or likes == "N/A" or comments == "N/A") and "facebook.com" in webpage:
            t2, desc2, v2, l2, c2 = await fetch_fb_video_stats(webpage)
            if (title is None or title.strip().lower() == "facebook") and (t2 or desc2):
                title = t2 or desc2
            if views == "N/A" and v2 is not None:
                views = fmt_int(v2)
            if likes == "N/A" and l2 is not None:
                likes = fmt_int(l2)
            if comments == "N/A" and c2 is not None:
                comments = fmt_int(c2)
        # Graph API URL lookup for engagement/title
        if graph_url_info and isinstance(graph_url_info, dict):
            og = graph_url_info.get("og_object") or {}
            if (not title) or title.strip().lower() == "facebook":
                title = og.get("title") or og.get("description") or title
            engagement = graph_url_info.get("engagement") or {}
            if likes == "N/A" and engagement.get("reaction_count") is not None:
                likes = fmt_int(engagement.get("reaction_count"))
            if comments == "N/A" and engagement.get("comment_count") is not None:
                comments = fmt_int(engagement.get("comment_count"))
            if engagement.get("share_count") is not None:
                shares = fmt_int(engagement.get("share_count"))
            og_id = og.get("id")
            if og_id:
                video_info = await fb_graph_object_get(og_id, FB_GRAPH_FIELDS_VIDEO)
                if video_info:
                    title = video_info.get("title") or title
                    # Some APIs may include views under different keys
                    for key in ("views", "view_count", "video_view_count"):
                        if views == "N/A" and video_info.get(key) is not None:
                            views = fmt_int(video_info.get(key))
        # Graph API object lookup using story_fbid if present
        if FB_GRAPH_TOKEN and ("N/A" in {likes, comments}):
            story_fbid, _ = extract_fb_ids(webpage)
            if story_fbid:
                obj = await fb_graph_object_get(
                    story_fbid,
                    "reactions.summary(true),comments.summary(true),permalink_url",
                )
                if obj:
                    reactions = obj.get("reactions", {}).get("summary", {})
                    comms = obj.get("comments", {}).get("summary", {})
                    if likes == "N/A" and reactions.get("total_count") is not None:
                        likes = fmt_int(reactions.get("total_count"))
                    if comments == "N/A" and comms.get("total_count") is not None:
                        comments = fmt_int(comms.get("total_count"))

        requester = update.effective_user.full_name if update.effective_user else "Unknown"
        fetched_at = datetime.now().strftime("%d %b %Y %H:%M:%S")

        header = "📘 Facebook Information"
        if info_type and info_type in {"playlist", "multi_video", "channel"}:
            header = "📘 Facebook Page Information"
        elif duration != "N/A":
            header = "📘 Facebook Video Information"

        lines = [
            header,
            "━━━━━━━━━━━━━━━━━━━━━━",
            "",
            "📝 Details",
            f"📌 Title: {title or 'N/A'}",
            f"👤 Uploader/Page: {uploader or 'N/A'}",
            f"⏱️ Duration: {duration}",
        ]
        if views != "N/A":
            lines.append(f"👁️ Views: {views}")
        if likes != "N/A":
            lines.append(f"👍 Likes: {likes}")
        if comments != "N/A":
            lines.append(f"💬 Comments: {comments}")
        if shares:
            lines.append(f"🔁 Shares: {shares}")
        lines.extend([
            f"🔗 URL: {webpage}",
            "",
            "━━━━━━━━━━━━━━━━━━━━━━",
            f"🔍 Requested by: {requester}",
            f"🕒 Fetched at: {fetched_at}",
        ])

        buttons = []
        if webpage:
            label = "▶️ Open Video" if duration != "N/A" else "🌐 Open Page"
            buttons.append([InlineKeyboardButton(label, url=webpage)])
        if uploader_url and uploader_url != webpage:
            buttons.append([InlineKeyboardButton("👤 Open Page", url=uploader_url)])
        reply_markup = InlineKeyboardMarkup(buttons) if buttons else None

        await loading.edit_text("\n".join(lines), reply_markup=reply_markup)
    except asyncio.TimeoutError:
        await loading.edit_text("Timed out while fetching info. Try again or use a direct Facebook video URL.")
    except Exception as e:
        # Fallback for unsupported profile/page URLs
        msg = str(e)
        if "Unsupported URL" in msg:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15) as resp:
                        if resp.status != 200:
                            raise RuntimeError("Page not accessible")
                        html = await resp.text()
                data = extract_json_object(html, "ytInitialData")
                name = None
                if data:
                    for renderer in find_key_recursively(data, {"profileHeaderRenderer", "pageHeaderRenderer"}):
                        if isinstance(renderer, dict):
                            name = extract_text(renderer.get("title"))
                            if name:
                                break
                if not name:
                    m = re.search(r"<title>([^<]+)</title>", html, re.IGNORECASE)
                    if m:
                        name = m.group(1).replace(" | Facebook", "").strip()
                if not name:
                    # Derive from URL path if needed
                    try:
                        path = urlparse(url).path.strip("/").split("/")[0]
                        name = path if path else None
                    except Exception:
                        name = None
                requester = update.effective_user.full_name if update.effective_user else "Unknown"
                fetched_at = datetime.now().strftime("%d %b %Y %H:%M:%S")
                lines = [
                    "📘 Facebook Page Information",
                    "━━━━━━━━━━━━━━━━━━━━━━",
                    "",
                    "📝 Details",
                    f"📌 Name: {name or 'N/A'}",
                    f"🔗 URL: {url}",
                    "",
                    "━━━━━━━━━━━━━━━━━━━━━━",
                    f"🔍 Requested by: {requester}",
                    f"🕒 Fetched at: {fetched_at}",
                ]
                reply_markup = InlineKeyboardMarkup([[InlineKeyboardButton("🌐 Open Page", url=url)]])
                await loading.edit_text("\n".join(lines), reply_markup=reply_markup)
                return
            except Exception:
                logger.exception("fbinfo fallback failed")
        logger.exception("fbinfo failed")
        await loading.edit_text(f"Error getting info: {e}")


async def fbdebug_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /fbdebug <facebook url>")
        return
    query = " ".join(context.args).strip()
    if not is_url(query):
        await update.message.reply_text("Facebook debug needs a URL.")
        return
    url = await resolve_facebook_url(normalize_facebook_url(query))
    loading = await update.message.reply_text("Debugging...")
    await update.message.chat.send_action(action="typing")
    try:
        info = await asyncio.wait_for(
            asyncio.to_thread(ytdl_extract_info, url),
            timeout=YTINFO_TIMEOUT,
        )
        keys = [
            "id",
            "title",
            "fulltitle",
            "description",
            "uploader",
            "uploader_id",
            "uploader_url",
            "view_count",
            "like_count",
            "comment_count",
            "webpage_url",
        ]
        lines = ["🧪 fbdebug (yt-dlp fields)"]
        for k in keys:
            v = info.get(k)
            lines.append(f"{k}: {v}")
        if FB_GRAPH_TOKEN:
            graph = await fb_graph_url_lookup(url)
            lines.append("")
            lines.append("🧪 fbdebug (graph url lookup)")
            lines.append(f"graph_ok: {bool(graph) and not (isinstance(graph, dict) and graph.get('_error'))}")
            if isinstance(graph, dict):
                if graph.get("_error"):
                    lines.append(f"graph_status: {graph.get('_status')}")
                    lines.append(f"graph_error: {graph.get('_error')}")
                    await loading.edit_text("\n".join(lines))
                    return
                og = graph.get("og_object") or {}
                engagement = graph.get("engagement") or {}
                lines.append(f"og_id: {og.get('id')}")
                lines.append(f"og_title: {og.get('title')}")
                lines.append(f"og_description: {og.get('description')}")
                lines.append(f"reaction_count: {engagement.get('reaction_count')}")
                lines.append(f"comment_count: {engagement.get('comment_count')}")
                lines.append(f"share_count: {engagement.get('share_count')}")
        await loading.edit_text("\n".join(lines))
    except Exception as e:
        await loading.edit_text(f"fbdebug error: {e}")


async def fbgraph_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /fbgraph <object_id>")
        return
    if not FB_GRAPH_TOKEN:
        await update.message.reply_text("FB_GRAPH_TOKEN not set in .env.")
        return
    obj_id = context.args[0].strip()
    loading = await update.message.reply_text("Querying Graph API...")
    await update.message.chat.send_action(action="typing")
    try:
        video_info = await fb_graph_object_get(obj_id, FB_GRAPH_FIELDS_VIDEO)
        if not video_info:
            await loading.edit_text("Graph API returned no data. Check permissions or object ID.")
            return
        title = video_info.get("title") or video_info.get("description")
        permalink = video_info.get("permalink_url")
        created = video_info.get("created_time")
        length = video_info.get("length")
        views = None
        for key in ("views", "view_count", "video_view_count"):
            if video_info.get(key) is not None:
                views = video_info.get(key)
                break
        lines = [
            "📘 Facebook Graph Info",
            "━━━━━━━━━━━━━━━━━━━━━━",
            "",
            f"🆔 ID: {obj_id}",
            f"📌 Title: {title or 'N/A'}",
            f"👁️ Views: {fmt_int(views) if views is not None else 'N/A'}",
            f"📅 Created: {created or 'N/A'}",
            f"⏱️ Length: {length or 'N/A'}",
            f"🔗 URL: {permalink or 'N/A'}",
        ]
        await loading.edit_text("\n".join(lines))
    except Exception as e:
        await loading.edit_text(f"fbgraph error: {e}")


async def fbgraphme_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not FB_GRAPH_TOKEN:
        await update.message.reply_text("FB_GRAPH_TOKEN not set in .env.")
        return
    loading = await update.message.reply_text("Checking Graph API token...")
    await update.message.chat.send_action(action="typing")
    try:
        me = await fb_graph_object_get("me", "id,name")
        perms = await fb_graph_get("me/permissions", {})
        lines = ["🧪 fbgraphme"]
        if me:
            lines.append(f"id: {me.get('id')}")
            lines.append(f"name: {me.get('name')}")
        if perms and isinstance(perms, dict):
            data = perms.get("data") or []
            if data:
                lines.append("permissions:")
                for p in data:
                    lines.append(f"- {p.get('permission')}: {p.get('status')}")
        await loading.edit_text("\n".join(lines))
    except Exception as e:
        await loading.edit_text(f"fbgraphme error: {e}")


async def fbalbums_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /fbalbums <facebook page url>")
        return
    query = " ".join(context.args).strip()
    if not is_url(query):
        await update.message.reply_text("Facebook albums needs a page URL.")
        return
    url = await resolve_facebook_url(normalize_facebook_url(query))
    loading = await update.message.reply_text("Fetching albums...")
    await update.message.chat.send_action(action="typing")
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        cookie_header = cookie_header_for_domain("facebook.com")
        if cookie_header:
            headers["Cookie"] = cookie_header
        async with aiohttp.ClientSession() as session:
            albums_html = None
            album_urls = [
                url.rstrip("/") + "/photos_albums",
                url.rstrip("/") + "/photos",
                url.rstrip("/") + "/photos?tab=albums",
                url.rstrip("/") + "/photos?tab=album",
                "https://mbasic.facebook.com" + urlparse(url).path.rstrip("/") + "/photos",
            ]
            for au in album_urls:
                try:
                    async with session.get(au, headers=headers, timeout=20) as resp:
                        if resp.status == 200:
                            albums_html = await resp.text()
                            if albums_html:
                                break
                except Exception:
                    continue
            if not albums_html:
                await loading.edit_text("No public albums found or page is not accessible.")
                return
            albums = extract_facebook_albums(albums_html, limit=ALBUMS_LIMIT)
            if not albums:
                await loading.edit_text("No public albums found.")
                return
            lines = ["📷 Facebook Albums", "━━━━━━━━━━━━━━━━━━━━━━", ""]
            for idx, (aname, aurl) in enumerate(albums, start=1):
                lines.append(f"{idx}. {aname} — {aurl}")
                try:
                    async with session.get(aurl, headers=headers, timeout=20) as aresp:
                        if aresp.status == 200:
                            ahtml = await aresp.text()
                            links = extract_fb_album_post_links(ahtml, limit=ALBUM_POSTS_LIMIT)
                            for lidx, link in enumerate(links, start=1):
                                lines.append(f"   {idx}.{lidx} {link}")
                except Exception:
                    continue
            await loading.edit_text("\n".join(lines))
    except Exception as e:
        await loading.edit_text(f"Albums error: {e}")


async def fbalbum_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /fbalbum <album url>")
        return
    query = " ".join(context.args).strip()
    if not is_url(query):
        await update.message.reply_text("Album needs a URL.")
        return
    url = await resolve_facebook_url(normalize_facebook_url(query))
    loading = await update.message.reply_text("Fetching album posts...")
    await update.message.chat.send_action(action="typing")
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        cookie_header = cookie_header_for_domain("facebook.com")
        if cookie_header:
            headers["Cookie"] = cookie_header
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=headers, timeout=20) as resp:
                if resp.status != 200:
                    await loading.edit_text("Album not accessible.")
                    return
                html = await resp.text()
        links = extract_fb_album_post_links(html, limit=200)
        if not links:
            await loading.edit_text("No posts found in this album (public access only).")
            return
        lines = [
            "📷 Facebook Album Posts",
            "━━━━━━━━━━━━━━━━━━━━━━",
            f"Total posts found: {len(links)}",
            "",
        ]
        for idx, link in enumerate(links, start=1):
            lines.append(f"{idx}. {link}")
        # Telegram message length limit, trim if needed
        msg = "\n".join(lines)
        if len(msg) > 3800:
            msg = msg[:3800] + "\n... (truncated)"
        await loading.edit_text(msg)
    except Exception as e:
        await loading.edit_text(f"Album error: {e}")


async def fbdw_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("Usage: /fbdw <facebook url>")
        return
    query = " ".join(context.args).strip()
    if not is_url(query):
        await update.message.reply_text("Facebook download needs a URL.")
        return
    url = await resolve_facebook_url(normalize_facebook_url(query))
    if "facebook.com/login" in url:
        await update.message.reply_text(
            "This Facebook link requires login. Provide a public link or set YTDLP_COOKIES to a logged-in cookie file."
        )
        return
    tmpdir = tempfile.mkdtemp(prefix="fbdl_")
    await update.message.reply_text("Downloading from Facebook, please wait...")
    try:
        if re.search(r"\.(png|jpe?g|gif|webp)$", url, re.IGNORECASE):
            path = await download_direct(url, tmpdir)
        else:
            await asyncio.to_thread(ytdl_download, url, tmpdir)
            merged = merge_av_parts(tmpdir)
            if merged:
                path = merged
            else:
                path, size = pick_largest_file(tmpdir)
                if not path:
                    await update.message.reply_text("Download finished but no file found.")
                    return
                if size < MIN_VALID_BYTES:
                    await update.message.reply_text("Download failed or blocked. Try another link or update cookies.")
                    return
        try:
            await send_media_safe(update, path, tmpdir)
        except Exception as e:
            logger.exception("send_media_safe failed")
            await update.message.reply_text("Failed to send a playable video. Try another link or update cookies.")
    except Exception as e:
        logger.exception("fbdw failed")
        msg = "Download error. Some links are restricted/private or require login."
        if os.getenv("YTDLP_DEBUG") == "1":
            details = f"{type(e).__name__}: {e}"
            msg += "\nDetails: " + details[:300]
        await update.message.reply_text(msg)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


_LOCK_FILE = None


async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    err = context.error
    if isinstance(err, Conflict):
        logger.error("Conflict: another bot instance is running. Stop it and restart.")
        try:
            await context.application.stop()
            await context.application.shutdown()
        except Exception:
            pass


def main():
    if not TELEGRAM_TOKEN:
        logger.error("TELEGRAM_TOKEN not set. Exiting.")
        print("Set TELEGRAM_TOKEN in environment or .env file.")
        return

    # Prevent multiple instances polling at the same time.
    token_hash = hashlib.sha256(TELEGRAM_TOKEN.encode("utf-8")).hexdigest()[:8]
    lock_path = Path(tempfile.gettempdir()) / f"telegram_bot_{token_hash}.lock"
    try:
        global _LOCK_FILE
        lock_file = lock_path.open("w")
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _LOCK_FILE = lock_file
    except Exception:
        print("Another bot instance is already running. Stop it before starting a new one.")
        return

    request = HTTPXRequest(connect_timeout=30, read_timeout=30, write_timeout=30, pool_timeout=30)
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).request(request).build()
    app.add_error_handler(error_handler)

    app.add_handler(CommandHandler("ai", ai_handler))
    app.add_handler(CommandHandler("itt", itt_handler))
    app.add_handler(CommandHandler("ytdw", ytdw_handler))
    app.add_handler(CommandHandler("fbdw", fbdw_handler))
    app.add_handler(CommandHandler("ytinfo", ytinfo_handler))
    app.add_handler(CommandHandler("ytformats", ytlformats_handler))
    app.add_handler(CommandHandler("fbinfo", fbinfo_handler))
    app.add_handler(CommandHandler("fbdebug", fbdebug_handler))
    app.add_handler(CommandHandler("fbgraph", fbgraph_handler))
    app.add_handler(CommandHandler("fbgraphme", fbgraphme_handler))
    app.add_handler(CommandHandler("fbalbums", fbalbums_handler))
    app.add_handler(CommandHandler("fbalbum", fbalbum_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_handler))

    logger.info("Starting bot...")
    app.run_polling()


if __name__ == "__main__":
    main()
