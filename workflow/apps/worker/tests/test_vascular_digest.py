import asyncio
import base64
from datetime import timedelta

import mistralai.workflows as workflows
from mistralai.workflows.testing import create_test_worker

from worker.workflows import vascular_digest as vd

WORKFLOW_EXECUTION_TIMEOUT = timedelta(seconds=30)

SENT_EMAILS: list[dict] = []


@workflows.activity(name="fetch-journal-articles")
async def stub_fetch_journal_articles(
    journal: str, issn: str, rss_url: str | None, days: int, max_items: int
) -> vd.JournalFeed:
    return vd.JournalFeed(
        journal=journal,
        source="stub",
        articles=[
            vd.Article(
                title=f"Stub study from {journal}",
                doi="10.0000/stub",
                published="2026-12-01",
            )
        ],
    )


@workflows.activity(name="build-digest")
async def stub_build_digest(feeds: list[vd.JournalFeed]) -> vd.DigestReport:
    return vd.DigestReport(
        intro="A stub intro.",
        sections=[
            vd.JournalDigest(
                journal=f.journal,
                items=[
                    vd.DigestItem(title=a.title, takeaway="Stub takeaway.", doi=a.doi)
                    for a in f.articles
                ],
            )
            for f in feeds
        ],
        podcast_script="Welcome to the stub digest. This is a test briefing.",
    )


@workflows.activity(name="synthesize-podcast-audio")
async def stub_synthesize_podcast_audio(script: str) -> str:
    return base64.b64encode(b"ID3-stub-mp3-bytes").decode("ascii")


@workflows.activity(name="send-digest-email")
async def stub_send_digest_email(
    to: str, subject: str, html_body: str, audio_b64: str, filename: str
) -> dict[str, str | None]:
    SENT_EMAILS.append(
        {
            "to": to,
            "subject": subject,
            "html_body": html_body,
            "audio_b64": audio_b64,
            "filename": filename,
        }
    )
    return {"message_id": "stub-message-id"}


STUB_ACTIVITIES = [
    stub_fetch_journal_articles,
    stub_build_digest,
    stub_synthesize_podcast_audio,
    stub_send_digest_email,
]


async def _run(temporal_env, input_data: dict) -> dict:
    async with create_test_worker(
        temporal_env,
        workflows=[vd.VascularResearchDigestWorkflow],
        activities=STUB_ACTIVITIES,
    ):
        handle = await temporal_env.client.start_workflow(
            "vascular-research-digest",
            input_data,
            id=f"test-vascular-digest-{input_data.get('dry_run')}",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        result = await asyncio.wait_for(handle.result(), timeout=45)
        return result


async def test_dry_run_skips_email(temporal_env) -> None:
    SENT_EMAILS.clear()
    result = await _run(
        temporal_env, {"dry_run": True, "recipient": "gian.etienne@gmail.com"}
    )
    assert result["dry_run"] is True
    assert result["email_sent"] is False
    assert result["message_id"] is None
    assert len(result["journals_covered"]) == len(vd.JOURNALS)
    assert result["articles_found"] == len(vd.JOURNALS)
    assert result["audio_bytes"] == len(b"ID3-stub-mp3-bytes")
    assert SENT_EMAILS == []


async def test_real_run_sends_email(temporal_env) -> None:
    SENT_EMAILS.clear()
    result = await _run(
        temporal_env, {"dry_run": False, "recipient": "gian.etienne@gmail.com"}
    )
    assert result["dry_run"] is False
    assert result["email_sent"] is True
    assert result["message_id"] == "stub-message-id"
    assert len(SENT_EMAILS) == 1
    sent = SENT_EMAILS[0]
    assert sent["to"] == "gian.etienne@gmail.com"
    assert sent["filename"].endswith(".mp3")
    assert base64.b64decode(sent["audio_b64"]) == b"ID3-stub-mp3-bytes"
    assert "Vascular Research Digest" in sent["html_body"]
