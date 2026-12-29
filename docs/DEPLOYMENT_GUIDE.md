# Sentinel Deployment Guide (Stage 9)

Sentinel is packaged and ready for CPU-based cloud deployment on **Streamlit Community Cloud**, **Hugging Face Spaces (Docker/Streamlit)**, or any container host.

## Status Note

No external GitHub/Streamlit Cloud credentials are configured in this environment, so **no public URL has been claimed or fabricated**. Follow the steps below to publish the live URL in ~2 minutes.

## Option 1 — Streamlit Community Cloud (Recommended)

1. Initialize a clean Git repository inside `C:\Users\ASUS\Desktop\FlytBase` (do **not** commit `.env`, private videos, or temporary caches; `.gitignore` already excludes them):
   ```powershell
   git init
   git add .
   git commit -m "Sentinel Stage 1-10 complete"
   ```
2. Push to a new GitHub repository.
3. Visit `https://share.streamlit.io`, sign in, and click **New app**:
   - **Repository:** `<your-org>/<your-repo>`
   - **Branch:** `main`
   - **Main file path:** `sentinel/app/dashboard/main.py`
4. Streamlit Cloud automatically installs:
   - Python dependencies from `requirements.txt`
   - System libraries for OpenCV from `packages.txt` (`libgl1`, `libglib2.0-0`)
   - Dark SOC theme & 50 MB upload cap from `.streamlit/config.toml`

## Option 2 — Local / Cloud Docker Container (Non-Root)

```bash
docker build -t sentinel-soc .
docker run -p 8501:8501 sentinel-soc streamlit run sentinel/app/dashboard/main.py --server.address 0.0.0.0
```

## Security & Operational Notes

- Zero hardcoded secrets or API keys required.
- Upload size capped at `50 MB` (`maxUploadSize = 50` in `.streamlit/config.toml` and enforced in `video_intelligence.py`).
- Safe generated `VID-<SHA12>` filenames prevent path traversal or overwrites.
- Do not redistribute sample videos with unclear licensing in public deployments; users can upload their own permitted MP4/AVI clips directly in **Video Intelligence**.
- On ephemeral free-tier filesystems, SQLite changes persist only for the container lifetime; pre-built sample databases or startup regeneration should be used for stable demos.
