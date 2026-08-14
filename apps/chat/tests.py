"""Integration tests for the chat endpoint + UI helpers.

These exercise the real request path against a fresh Postgres test database (pgvector enabled by
migration 0001), proving views + templates + schema work end-to-end. Providers are forced to the
offline stubs (autouse fixture) so no API is hit: with an empty test corpus the pipeline retrieves
nothing and the synthesizer abstains — which is exactly the message-plumbing we want to assert here
(retrieval fidelity is covered in apps/retrieval/tests.py).
"""
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

from apps.chat.models import Conversation, Message
from apps.chat.templatetags.chat_extras import parse_table, render_markdown, table_chart

# A minimal valid 1x1 PNG so uploads exercise a real image path.
_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
    b"\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00"
    b"\x00\x00IEND\xaeB`\x82"
)


@pytest.fixture(autouse=True)
def _stub_providers(settings):
    settings.LLM_PROVIDER = "stub"
    settings.EMBEDDING_PROVIDER = "stub"


# ----------------------------------------------------------------- markdown filter (pure, no DB)
def test_render_markdown_renders_and_sanitizes():
    out = str(render_markdown("**Buy** at $175\n\n- one\n- two"))
    assert "<strong>Buy</strong>" in out and "<li>one</li>" in out
    assert "<script>" not in str(render_markdown("hi <script>alert(1)</script>"))


# ------------------------------------------------- flattened table → grid (real serialization)
def test_parse_table_reconstructs_grid_and_keeps_period_labels():
    # Real Docling serialization shape. The hard case: 'Adj. EPS' has a period IN the row label —
    # a naive split would break it; anchoring on the known columns must keep it intact.
    s = ("Revenue, FY25A = 130,497. Revenue, FY26E = 206,829. Revenue, FY27E = 281,411. "
         "Adj. EPS, FY25A = 2.99. Adj. EPS, FY26E = 4.53. Adj. EPS, FY27E = 6.63")
    grid = parse_table(s)
    assert grid["columns"] == ["FY25A", "FY26E", "FY27E"]
    labels = {r["label"]: r["cells"] for r in grid["rows"]}
    assert labels["Revenue"] == ["130,497", "206,829", "281,411"]
    assert labels["Adj. EPS"] == ["2.99", "4.53", "6.63"]  # period-in-label survived


def test_parse_table_marks_all_empty_row_as_subheader():
    s = ("Financial Estimates, FY25A = . Financial Estimates, FY26E = . "
         "Revenue, FY25A = 130,497. Revenue, FY26E = 206,829")
    rows = {r["label"]: r for r in parse_table(s)["rows"]}
    assert rows["Financial Estimates"]["is_header"] is True   # section divider, no values
    assert rows["Revenue"]["is_header"] is False


def test_parse_table_returns_none_for_prose():
    # A refusal / prose string is not a grid → None, so the template falls back to raw text.
    assert parse_table("NVIDIA reported strong revenue growth this quarter.") is None
    assert parse_table("") is None


def test_table_chart_plots_magnitudes_and_excludes_percentages():
    # NVIDIA-shape: the lead row mixes $ magnitudes and % ratios; the chart must plot only the
    # magnitude columns (charting $ and % on one axis would mislead).
    s = ("Data Center, Q2 FY26 = $41,096. Data Center, Q1 FY26 = $39,112. "
         "Data Center, Q2 FY25 = $26,272. Data Center, Q/Q = 5 %. Data Center, Y/Y = 56 %")
    svg = str(table_chart(s))
    assert svg.startswith("<figure") and "<svg" in svg and "<rect" in svg
    assert svg.count("<rect") == 3          # three $ bars; the two % columns are dropped
    assert "Data Center" in svg             # titled by the row it charts


def test_table_chart_empty_when_no_numeric_series():
    assert table_chart("NVIDIA reported strong growth this quarter.") == ""


# ------------------------------------------------------------------------- page + auth rendering
@pytest.mark.django_db
def test_chat_page_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Asset Management RAG System" in resp.content


@pytest.mark.django_db
def test_metrics_page_renders(client):
    assert client.get("/metrics/").status_code == 200


@pytest.mark.django_db
def test_admin_redirects_to_login_when_anonymous(client):
    assert client.get("/admin/").status_code == 302


# ---------------------------------------------------------------------------- posting behaviour
@pytest.mark.django_db
def test_posting_a_message_stores_turns_and_links_a_trace(client):
    resp = client.post("/", {"message": "What is UBS's NVDA price target?"}, follow=True)
    assert resp.status_code == 200
    assert Conversation.objects.count() == 1
    assert Message.objects.filter(role=Message.Role.USER).count() == 1
    assistant = Message.objects.get(role=Message.Role.ASSISTANT)
    assert assistant.trace is not None  # the audit trace is linked to the answer


@pytest.mark.django_db
def test_plain_post_redirects(client):
    resp = client.post("/", {"message": "hello"})
    assert resp.status_code == 302  # full-page fallback for the no-JS path


@pytest.mark.django_db
def test_async_post_returns_rendered_partial(client):
    resp = client.post("/", {"message": "hello"}, HTTP_X_CHAT_ASYNC="1")
    assert resp.status_code == 200 and resp["Content-Type"] == "application/json"
    data = resp.json()
    assert data["conversation_id"]
    assert 'class="msg assistant' in data["html"]  # the rendered assistant card, ready to swap in


@pytest.mark.django_db
def test_upload_is_saved_and_displayed(client, settings, tmp_path):
    settings.MEDIA_ROOT = str(tmp_path)  # don't pollute the real media dir
    img = SimpleUploadedFile("chart.png", _PNG, content_type="image/png")
    client.post("/", {"message": "look at this", "attachment": img})
    user_msg = Message.objects.get(role=Message.Role.USER)
    assert user_msg.attachment  # stored
    assert user_msg.is_image and user_msg.attachment_name.endswith(".png")
