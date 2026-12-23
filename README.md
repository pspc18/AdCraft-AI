# AdCraft AI Studio — Backend API

FastAPI backend powering **AdCraft AI Studio** (AI 9:16 Promotional Reels, Marketing Banners, Ad Scripts, Business Branding, and direct Instagram Business Publishing via Meta Unified Login).

## Public & Meta Compliance URLs

Once deployed to your HTTPS domain (e.g. `https://your-app.onrender.com`), the following pages are live automatically:

- **Landing Page:** `/`
- **Health Check:** `/health`
- **Privacy Policy:** `/privacy`
- **Terms of Service:** `/terms`
- **User Data Deletion (HTML + Meta Callback POST):** `/data-deletion`
- **Instagram OAuth Callback:** `/api/instagram/oauth/callback`
- **Interactive API Docs:** `/docs`

## Quick Deploy on Render (Free HTTPS)

1. Connect this repository (`pspc18/AdCraft-AI`) on [Render](https://render.com) as a **Web Service** (or Blueprint using `render.yaml`).
2. **Build Command:** `pip install -r requirements.txt`
3. **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Add environment variables from `.env.example` (including `GEMINI_API_KEY`, `JWT_SECRET`, `META_APP_ID`, `META_APP_SECRET`, `META_LOGIN_CONFIG_ID`, `PUBLIC_BASE_URL`, and `META_REDIRECT_URI`).
5. Copy your live HTTPS URL into **Meta Developer Dashboard**:
   - **Privacy Policy URL:** `https://<your-domain>/privacy`
   - **Terms of Service URL:** `https://<your-domain>/terms`
   - **User Data Deletion URL:** `https://<your-domain>/data-deletion`
   - **Valid OAuth Redirect URIs:** `https://<your-domain>/api/instagram/oauth/callback`

## Run Locally

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
