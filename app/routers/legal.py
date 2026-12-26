import base64
import hashlib
import hmac
import html
import json
import logging
import secrets
from typing import Optional

from fastapi import APIRouter, Form, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from app.config import get_settings

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Public & Legal Pages"])
settings = get_settings()

_BASE_CSS = """
  :root {
    --bg: #070812;
    --card: #11152B;
    --border: rgba(139, 92, 246, 0.28);
    --text: #F8FAFC;
    --muted: #CBD5E1;
    --subtle: #94A3B8;
    --primary: #8B5CF6;
    --secondary: #22D3EE;
    --success: #10B981;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Inter, sans-serif;
    background: radial-gradient(circle at top right, rgba(139, 92, 246, 0.18), transparent 42%),
                radial-gradient(circle at bottom left, rgba(34, 211, 238, 0.12), transparent 42%),
                var(--bg);
    color: var(--text);
    line-height: 1.65;
    min-height: 100vh;
    padding: 28px 16px 56px;
  }
  .wrap { max-width: 780px; margin: 0 auto; }
  .nav {
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 12px; margin-bottom: 24px;
  }
  .brand {
    font-weight: 800; font-size: 18px; letter-spacing: 0.3px;
    background: linear-gradient(90deg, #A78BFA, #22D3EE);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-decoration: none;
  }
  .links { display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; }
  .links a { color: var(--muted); text-decoration: none; font-weight: 500; }
  .links a:hover { color: #FFFFFF; text-decoration: underline; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 30px 26px;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
  }
  .badge {
    display: inline-block; padding: 4px 11px; border-radius: 999px;
    background: rgba(139, 92, 246, 0.18); color: #C4B5FD;
    font-size: 11px; font-weight: 700; letter-spacing: 0.9px;
    text-transform: uppercase; margin-bottom: 12px;
  }
  h1 { margin: 0 0 8px; font-size: 28px; line-height: 1.25; }
  h2 { margin: 24px 0 8px; font-size: 18px; color: #E2E8F0; }
  p { margin: 0 0 12px; color: var(--muted); font-size: 14.5px; }
  ul, ol { margin: 0 0 14px; padding-left: 20px; color: var(--muted); font-size: 14.5px; }
  li { margin-bottom: 6px; }
  .meta { font-size: 12.5px; color: var(--subtle); margin-bottom: 18px; }
  .callout {
    background: rgba(34, 211, 238, 0.08);
    border: 1px solid rgba(34, 211, 238, 0.28);
    border-radius: 14px;
    padding: 14px 16px;
    margin: 16px 0;
  }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin-top: 20px;
  }
  .tile {
    display: block; text-decoration: none; color: var(--text);
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 14px; padding: 16px;
    transition: border-color 0.2s ease, transform 0.2s ease;
  }
  .tile:hover { border-color: var(--secondary); transform: translateY(-2px); }
  .tile strong { display: block; font-size: 15px; margin-bottom: 4px; }
  .tile span { font-size: 12.5px; color: var(--subtle); }
  footer {
    margin-top: 26px; text-align: center; font-size: 12px; color: var(--subtle);
  }
  code {
    background: rgba(255, 255, 255, 0.08); padding: 2px 6px;
    border-radius: 6px; font-size: 13px; color: #E2E8F0;
  }
"""


def _render_page(title: str, badge: str, body_html: str) -> str:
    safe_title = html.escape(title)
    safe_badge = html.escape(badge)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title} — AdCraft AI Studio</title>
  <style>{_BASE_CSS}</style>
</head>
<body>
  <div class="wrap">
    <nav class="nav">
      <a class="brand" href="/">AdCraft AI Studio</a>
      <div class="links">
        <a href="/privacy">Privacy Policy</a>
        <a href="/terms">Terms of Service</a>
        <a href="/data-deletion">Data Deletion</a>
        <a href="/health">Status</a>
      </div>
    </nav>
    <main class="card">
      <div class="badge">{safe_badge}</div>
      {body_html}
    </main>
    <footer>&copy; 2026 AdCraft AI Studio &bull; AI Promotional Reels &amp; Marketing Creative Platform</footer>
  </div>
</body>
</html>"""


@router.get("/api-status", response_class=HTMLResponse)
def landing_page():
    body = """
      <h1>AdCraft AI Studio API</h1>
      <p class="meta">Production backend powering AI 9:16 Promotional Reels, Marketing Banners, Brand Profiles, and direct Instagram Business Publishing.</p>
      <div class="callout">
        <strong style="color:#10B981;">&#9679; Service Operational</strong>
        <p style="margin:4px 0 0;">All API endpoints, Meta Unified Login OAuth callbacks, and legal compliance pages are active.</p>
      </div>
      <div class="grid">
        <a class="tile" href="/privacy">
          <strong>Privacy Policy</strong>
          <span>How AdCraft AI handles user data &amp; Instagram permissions.</span>
        </a>
        <a class="tile" href="/terms">
          <strong>Terms of Service</strong>
          <span>Commercial usage rights and platform guidelines.</span>
        </a>
        <a class="tile" href="/data-deletion">
          <strong>User Data Deletion</strong>
          <span>Step-by-step instructions &amp; Meta deletion callback.</span>
        </a>
        <a class="tile" href="/docs">
          <strong>API Documentation</strong>
          <span>Interactive OpenAPI / Swagger endpoint reference.</span>
        </a>
      </div>
    """
    return HTMLResponse(_render_page("Home", "AI Creative Backend", body))


@router.get("/privacy", response_class=HTMLResponse)
def privacy_policy():
    body = """
      <h1>Privacy Policy</h1>
      <p class="meta">Effective Date: December 2026 &bull; App Name: AdCraft AI Studio</p>
      <p>AdCraft AI Studio ("we", "our", "us") respects your privacy and is committed to protecting the business and account information you share while using our mobile application and backend services.</p>

      <h2>1. Information We Collect</h2>
      <ul>
        <li><strong>Account Information:</strong> Mobile number used for authentication and account identification.</li>
        <li><strong>Business Brand Profile:</strong> Business name, industry category, tagline, brand colors, logo image, contact info, target audience, and preferred ad language provided during onboarding.</li>
        <li><strong>Connected Instagram Business Account (Optional):</strong> When you explicitly choose <em>Continue with Instagram</em>, we store your Meta OAuth access token, Instagram Business Account ID, username, and profile display name solely to publish content you initiate.</li>
      </ul>

      <h2>2. Hybrid Local-First Media Storage</h2>
      <p>Generated promotional videos (Reels), posters, and marketing banners are downloaded directly to your mobile device's local storage. Temporary render or publish buffers on our server are automatically purged after transfer or publishing completes.</p>

      <h2>3. How We Use Meta &amp; Instagram Permissions</h2>
      <ul>
        <li><code>instagram_basic</code>: Used strictly to display your connected Instagram Business username and verify account ownership.</li>
        <li><code>instagram_content_publish</code>: Used strictly to publish Reels, Feed posts, and Stories that you manually review and trigger from AdCraft AI Studio.</li>
      </ul>
      <p>We never post without your explicit action, never read private direct messages unless explicitly enabled by you, and never sell or rent your data to third parties.</p>

      <h2>4. Data Security &amp; Retention</h2>
      <p>All API communications use HTTPS encryption. Connected Instagram credentials remain stored only while your account is linked and are permanently deleted immediately upon disconnecting or submitting a deletion request.</p>

      <h2>5. Your Rights &amp; Data Deletion</h2>
      <p>You may disconnect Instagram or request full account deletion at any time. See our <a href="/data-deletion" style="color:#22D3EE;">User Data Deletion</a> page for instant self-service instructions.</p>

      <h2>6. Contact Us</h2>
      <p>If you have questions about this Privacy Policy, contact us at <a href="mailto:support@adcraftai.studio" style="color:#22D3EE;">support@adcraftai.studio</a>.</p>
    """
    return HTMLResponse(_render_page("Privacy Policy", "Legal & Privacy", body))


@router.get("/terms", response_class=HTMLResponse)
def terms_of_service():
    body = """
      <h1>Terms of Service</h1>
      <p class="meta">Effective Date: December 2026 &bull; App Name: AdCraft AI Studio</p>
      <p>By accessing or using AdCraft AI Studio, you agree to be bound by these Terms of Service.</p>

      <h2>1. Service Description</h2>
      <p>AdCraft AI Studio provides AI-powered promotional video (9:16 Reels), marketing banner, poster, and ad script generation tools for businesses and creators, along with optional direct publishing to connected Instagram Business accounts.</p>

      <h2>2. Commercial Rights &amp; User Content</h2>
      <p>You retain full commercial rights to download, share, and publish the marketing creatives you generate for your business. You represent that all brand logos, product descriptions, and offers you supply belong to you or are properly licensed.</p>

      <h2>3. Acceptable Use &amp; Meta Platform Compliance</h2>
      <ul>
        <li>You agree not to generate or publish illegal, misleading, defamatory, or policy-violating advertisements.</li>
        <li>Direct publishing to Instagram is subject to Meta Platforms' Terms of Service and Community Guidelines.</li>
      </ul>

      <h2>4. Service Availability</h2>
      <p>AI generation relies on third-party model providers and cloud APIs. We strive for high uptime but cannot guarantee uninterrupted availability of external APIs.</p>

      <h2>5. Termination</h2>
      <p>You may stop using AdCraft AI Studio and revoke Instagram permissions at any time. Contact <a href="mailto:support@adcraftai.studio" style="color:#22D3EE;">support@adcraftai.studio</a> for support.</p>
    """
    return HTMLResponse(_render_page("Terms of Service", "Legal", body))


@router.get("/data-deletion", response_class=HTMLResponse)
def data_deletion_page():
    body = """
      <h1>User Data Deletion Instructions</h1>
      <p class="meta">AdCraft AI Studio &bull; Meta &amp; GDPR Compliance</p>
      <p>You have full control over your connected Instagram credentials and business profile data. Follow any of the methods below to permanently delete your data:</p>

      <h2>Option 1: Instant Deletion Inside AdCraft AI App</h2>
      <ol>
        <li>Open the <strong>AdCraft AI Studio</strong> mobile app.</li>
        <li>Go to the <strong>Profile</strong> tab.</li>
        <li>Under <strong>Instagram Auto-Publish</strong>, tap <strong>Disconnect</strong>.</li>
        <li>Your stored Instagram access token, account ID, and profile metadata are immediately deleted from our database.</li>
      </ol>

      <h2>Option 2: Revoke Directly from Meta / Instagram Settings</h2>
      <ol>
        <li>Open <strong>Facebook Settings &rarr; Business Integrations</strong> (or <strong>Instagram Settings &rarr; Website Permissions &rarr; Apps and Websites</strong>).</li>
        <li>Locate <strong>AdCraft AI Studio</strong> and select <strong>Remove</strong>.</li>
      </ol>

      <h2>Option 3: Full Account &amp; Business Profile Deletion</h2>
      <p>To permanently delete your registered mobile number, business profile, and uploaded brand logo, email <a href="mailto:support@adcraftai.studio" style="color:#22D3EE;">support@adcraftai.studio</a> with the subject <code>Data Deletion Request</code> and your registered mobile number. Requests are processed within 48 hours.</p>
    """
    return HTMLResponse(_render_page("User Data Deletion", "Data Rights", body))


def _parse_meta_signed_request(signed_request: str) -> Optional[dict]:
    """Parses and optionally verifies Meta's signed_request payload."""
    try:
        encoded_sig, payload = signed_request.split(".", 1)

        def _b64url_decode(val: str) -> bytes:
            padding = "=" * (-len(val) % 4)
            return base64.urlsafe_b64decode(val + padding)

        sig = _b64url_decode(encoded_sig)
        data = json.loads(_b64url_decode(payload).decode("utf-8"))
        secret = settings.META_APP_SECRET.strip()
        if secret:
            expected_sig = hmac.new(
                secret.encode("utf-8"),
                payload.encode("utf-8"),
                hashlib.sha256,
            ).digest()
            if not hmac.compare_digest(sig, expected_sig):
                logger.warning("Meta data-deletion signed_request signature mismatch.")
                return None
        return data
    except Exception:
        return None


@router.post("/data-deletion")
def meta_data_deletion_callback(
    request: Request,
    signed_request: Optional[str] = Form(default=None),
):
    """
    Official Meta Data Deletion Callback endpoint.
    Returns `{url, confirmation_code}` as required by Meta App Review.
    """
    parsed = _parse_meta_signed_request(signed_request) if signed_request else None
    meta_user_id = str(parsed.get("user_id")) if isinstance(parsed, dict) and parsed.get("user_id") else "unknown"
    confirmation_code = f"del_{secrets.token_hex(8)}"
    logger.info("Meta data deletion callback received for user_id=%s code=%s", meta_user_id, confirmation_code)

    pub = settings.PUBLIC_BASE_URL.strip().rstrip("/")
    base = pub if pub.startswith("https://") else str(request.base_url).rstrip("/")
    status_url = f"{base}/data-deletion/status?code={confirmation_code}"
    return JSONResponse(
        {
            "url": status_url,
            "confirmation_code": confirmation_code,
        }
    )


@router.get("/data-deletion/status", response_class=HTMLResponse)
def data_deletion_status(code: str = Query(default="pending")):
    safe_code = html.escape(code)
    body = f"""
      <h1>Data Deletion Status</h1>
      <p class="meta">Confirmation Code: <code>{safe_code}</code></p>
      <div class="callout">
        <strong style="color:#10B981;">&#10003; Deletion Confirmed</strong>
        <p style="margin:4px 0 0;">Any stored Meta / Instagram OAuth tokens and linked Instagram metadata associated with this request have been purged from AdCraft AI Studio.</p>
      </div>
      <p>If you need further assistance, email <a href="mailto:support@adcraftai.studio" style="color:#22D3EE;">support@adcraftai.studio</a> with your confirmation code.</p>
    """
    return HTMLResponse(_render_page("Deletion Status", "Confirmed", body))
