"""One-shot vascular research digest.

Fetches the latest articles of eight vascular journals, summarizes the advances with a
Mistral model, synthesizes a 1-2 minute podcast-style audio briefing with Voxtral TTS, and
emails the digest with the audio attached through the triggering user's Gmail connector.

Trigger manually (one-shot, no schedule): set ``dry_run`` to skip the email send.
"""

import base64
import html
import json
import re
from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree

import pydantic
import mistralai.workflows as workflows
from mistralai.workflows import Depends, WorkflowError
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    SystemMessage,
    UserMessage,
    chat_parse_to_model,
    get_mistral_client,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ToolCallClient,
    connector,
    uses_connectors,
)

gmail_connector = connector("gmail")

SUMMARY_MODEL = "mistral-medium-latest"
TTS_MODEL = "voxtral-mini-tts-3-0"
TTS_VOICE = "gb_jane_neutral"
CROSSREF_BASE = "https://api.crossref.org/journals"
PUBMED_RSS = "https://pubmed.ncbi.nlm.nih.gov/rss/search/"
GMAIL_ATTACHMENT_B64_LIMIT = 4_128_768

JOURNALS: list[dict[str, str | None]] = [
    {"name": "Journal of Vascular Surgery", "issn": "0741-5214", "rss": None},
    {
        "name": "European Journal of Vascular and Endovascular Surgery",
        "issn": "1078-5884",
        "rss": None,
    },
    {
        "name": "Vascular Medicine",
        "issn": "1358-863X",
        "rss": "https://journals.sagepub.com/action/showFeed?type=etoc&feed=rss&jc=vmj",
    },
    {"name": "Annals of Vascular Surgery", "issn": "0890-5096", "rss": None},
    {
        "name": "Journal of Endovascular Therapy",
        "issn": "1526-6028",
        "rss": "https://journals.sagepub.com/action/showFeed?type=etoc&feed=rss&jc=jet",
    },
    {
        "name": "Angiology",
        "issn": "0003-3197",
        "rss": "https://journals.sagepub.com/action/showFeed?type=etoc&feed=rss&jc=ang",
    },
    {"name": "International Angiology", "issn": "0392-9590", "rss": None},
    {"name": "Vasa", "issn": "0301-1526", "rss": None},
]


class Article(pydantic.BaseModel):
    title: str
    doi: str | None = None
    url: str | None = None
    published: str | None = None
    authors: str = ""
    abstract: str = ""


class JournalFeed(pydantic.BaseModel):
    journal: str
    source: str
    articles: list[Article]


class DigestItem(pydantic.BaseModel):
    title: str
    takeaway: str
    doi: str | None = None


class JournalDigest(pydantic.BaseModel):
    journal: str
    items: list[DigestItem]


class DigestReport(pydantic.BaseModel):
    intro: str
    sections: list[JournalDigest]
    podcast_script: str


class VascularDigestInput(pydantic.BaseModel):
    recipient: str = "gian.etienne@gmail.com"
    days: int = 14
    max_per_journal: int = 8
    dry_run: bool = False


class VascularDigestOutput(pydantic.BaseModel):
    dry_run: bool
    journals_covered: list[str]
    articles_found: int
    email_sent: bool
    message_id: str | None
    audio_filename: str
    audio_bytes: int
    podcast_script: str


def _strip_xml_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text or "")


def _crossref_article(item: dict) -> Article:
    published = item.get("published", {}).get("date-parts", [[None]])[0]
    published_str = (
        "-".join(str(p) for p in published if p is not None) if published else None
    )
    authors = ", ".join(
        f"{a.get('family', '')} {a.get('given', '')}".strip()
        for a in item.get("author", [])
        if a.get("family")
    )
    titles = item.get("title") or []
    return Article(
        title=titles[0] if titles else item.get("DOI", "Untitled"),
        doi=item.get("DOI"),
        url=item.get("URL"),
        published=published_str,
        authors=authors,
        abstract=_strip_xml_tags(item.get("abstract", "")),
    )


async def _fetch_crossref(
    issn: str, since: str, rows: int, journal: str
) -> JournalFeed:
    import httpx

    params = {
        "filter": f"type:journal-article,from-pub-date:{since}",
        "sort": "published",
        "order": "desc",
        "rows": str(rows),
        "select": "DOI,title,abstract,author,published,container-title,URL",
    }
    async with httpx.AsyncClient(
        timeout=45.0,
        headers={
            "User-Agent": "vascular-research-digest/1.0 (mailto:digest@localhost)"
        },
    ) as client:
        response = await client.get(f"{CROSSREF_BASE}/{issn}/works", params=params)
        response.raise_for_status()
        items = response.json()["message"]["items"]
    articles = [_crossref_article(i) for i in items if i.get("title")]
    if not articles:
        raise WorkflowError(f"Crossref returned no articles for {journal} ({issn})")
    return JournalFeed(journal=journal, source="crossref", articles=articles)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_rss(xml_text: str, journal: str, rows: int) -> JournalFeed:
    root = ElementTree.fromstring(xml_text)
    articles: list[Article] = []
    for elem in root.iter():
        if _local_name(elem.tag) != "item":
            continue
        fields: dict[str, str] = {}
        for child in elem:
            fields[_local_name(child.tag)] = (child.text or "").strip()
        if not fields.get("title"):
            continue
        articles.append(
            Article(
                title=fields.get("title", "Untitled"),
                url=fields.get("link"),
                published=fields.get("date"),
                abstract=_strip_xml_tags(fields.get("description", "")),
            )
        )
        if len(articles) >= rows:
            break
    if not articles:
        raise WorkflowError(f"RSS feed for {journal} contained no items")
    return JournalFeed(journal=journal, source="rss", articles=articles)


async def _fetch_rss(rss_url: str, journal: str, rows: int) -> JournalFeed:
    import httpx

    async with httpx.AsyncClient(
        timeout=45.0, headers={"User-Agent": "vascular-research-digest/1.0"}
    ) as client:
        response = await client.get(rss_url)
        response.raise_for_status()
    return _parse_rss(response.text, journal, rows)


async def _fetch_pubmed_rss(journal: str, rows: int) -> JournalFeed:
    from urllib.parse import quote

    import httpx

    url = f"{PUBMED_RSS}?term={quote(f'"{journal}"[jour]')}"
    async with httpx.AsyncClient(
        timeout=45.0, headers={"User-Agent": "vascular-research-digest/1.0"}
    ) as client:
        response = await client.get(url)
        response.raise_for_status()
    return _parse_rss(response.text, journal, rows)


@workflows.activity(
    name="fetch-journal-articles", start_to_close_timeout=timedelta(seconds=90)
)
async def fetch_journal_articles(
    journal: str, issn: str, rss_url: str | None, days: int, max_items: int
) -> JournalFeed:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()
    try:
        return await _fetch_crossref(issn, since, max_items, journal)
    except Exception:
        if rss_url:
            return await _fetch_rss(rss_url, journal, max_items)
        return await _fetch_pubmed_rss(journal, max_items)


_DIGEST_SYSTEM_PROMPT = """You are the editor of a weekly vascular research digest for a vascular surgeon.
You receive the latest articles (title, authors, abstract, DOI) of eight vascular journals.

Produce a JSON object with:
- intro: 2-3 sentences framing the week's most important advances across all journals.
- sections: one entry per journal that returned articles. Each entry lists the 3-5 most
  noteworthy papers as items with title, a one-sentence takeaway of the advance in plain
  clinical language, and the DOI when available. Skip journals with no articles.
- podcast_script: a spoken-style briefing of 140-220 words (roughly 1-2 minutes) presenting
  the headlines. Start with a greeting, name each journal and its top headline briefly, and
  close with a sign-off. Plain text only: no markdown, no bullet symbols, no URLs read out.
"""


@workflows.activity(name="build-digest", start_to_close_timeout=timedelta(seconds=240))
async def build_digest(feeds: list[JournalFeed]) -> DigestReport:
    payload = json.dumps(
        [feed.model_dump(mode="json") for feed in feeds], ensure_ascii=False, indent=1
    )
    request = ChatCompletionRequest(
        model=SUMMARY_MODEL,
        temperature=0.3,
        messages=[
            SystemMessage(content=_DIGEST_SYSTEM_PROMPT),
            UserMessage(content=f"Latest articles by journal:\n\n{payload}"),
        ],
    )
    return await chat_parse_to_model(DigestReport, request)


@workflows.activity(
    name="synthesize-podcast-audio", start_to_close_timeout=timedelta(seconds=240)
)
async def synthesize_podcast_audio(script: str) -> bytes:
    client = get_mistral_client()
    response = await client.audio.speech.complete_async(
        input=script, model=TTS_MODEL, voice_id=TTS_VOICE, response_format="mp3"
    )
    audio_data = response.audio_data
    if isinstance(audio_data, str):
        audio_data = base64.b64decode(audio_data)
    return bytes(audio_data)


@workflows.activity(
    name="send-digest-email", start_to_close_timeout=timedelta(seconds=120)
)
async def send_digest_email(
    to: str,
    subject: str,
    html_body: str,
    audio: bytes,
    filename: str,
    gmail: ToolCallClient = Depends(gmail_connector),
) -> dict[str, str | None]:
    audio_b64 = base64.b64encode(audio).decode("ascii")
    if len(audio_b64) > GMAIL_ATTACHMENT_B64_LIMIT:
        raise WorkflowError(
            f"Audio attachment too large for Gmail ({len(audio_b64)} base64 chars); "
            "shorten the podcast script"
        )
    result = await gmail.call_tool(
        "send_email",
        {
            "to": [to],
            "subject": subject,
            "htmlBody": html_body,
            "attachments": [
                {"filename": filename, "mimeType": "audio/mpeg", "content": audio_b64}
            ],
        },
    )
    message_id: str | None = None
    try:
        content = result.get("content", [])
        if content and content[0].get("type") == "text":
            message_id = json.loads(content[0]["text"]).get("id")
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        message_id = None
    return {"message_id": message_id}


def _render_html(report: DigestReport, generated_on: str) -> str:
    parts = [
        "<html><body style='font-family:Arial,sans-serif;line-height:1.5'>",
        f"<h2>Vascular Research Digest &mdash; {html.escape(generated_on)}</h2>",
        f"<p>{html.escape(report.intro)}</p>",
    ]
    for section in report.sections:
        parts.append(f"<h3>{html.escape(section.journal)}</h3><ul>")
        for item in section.items:
            link = (
                f' <a href="https://doi.org/{html.escape(item.doi)}">doi:{html.escape(item.doi)}</a>'
                if item.doi
                else ""
            )
            parts.append(
                f"<li><strong>{html.escape(item.title)}</strong>{link}<br>"
                f"{html.escape(item.takeaway)}</li>"
            )
        parts.append("</ul>")
    parts.append(
        "<p><em>A 1&ndash;2 minute audio briefing of these headlines is attached "
        "(MP3).</em></p></body></html>"
    )
    return "".join(parts)


@workflows.workflow.define(name="vascular-research-digest", on_behalf_of=True)
@uses_connectors(gmail_connector)
class VascularResearchDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, prompt: VascularDigestInput) -> VascularDigestOutput:
        feeds: list[JournalFeed] = []
        for journal in JOURNALS:
            feeds.append(
                await fetch_journal_articles(
                    journal["name"],
                    journal["issn"],
                    journal.get("rss"),
                    prompt.days,
                    prompt.max_per_journal,
                )
            )
        report = await build_digest(feeds)
        audio = await synthesize_podcast_audio(report.podcast_script)
        now = workflows.workflow.now()
        generated_on = now.strftime("%B %d, %Y")
        subject = f"Vascular research digest - {generated_on}"
        html_body = _render_html(report, generated_on)
        filename = f"vascular-digest-{now.strftime('%Y%m%d')}.mp3"
        message_id: str | None = None
        if not prompt.dry_run:
            sent = await send_digest_email(
                prompt.recipient, subject, html_body, audio, filename
            )
            message_id = sent.get("message_id")
        return VascularDigestOutput(
            dry_run=prompt.dry_run,
            journals_covered=[f.journal for f in feeds if f.articles],
            articles_found=sum(len(f.articles) for f in feeds),
            email_sent=not prompt.dry_run,
            message_id=message_id,
            audio_filename=filename,
            audio_bytes=len(audio),
            podcast_script=report.podcast_script,
        )
