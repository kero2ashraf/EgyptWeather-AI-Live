# EgyptWeather AI V7 — multi-provider Agentic RAG

All application code remains in app.py. This release adds Groq and Gemini to the V6 OpenRouter pipeline. Use Python 3.11. Existing .env and .venv311 must be preserved.

## Upgrade on macOS
Stop the existing launcher with Ctrl+C. Extract this ZIP in Downloads, then:

```bash
cd ~/Downloads/EgyptWeather-AI
cp app.py app_before_v7.py
cp ~/Downloads/EgyptWeatherV7/{app.py,test_app.py,test_rag.py,test_release.py,test_providers.py,start.sh,requirements.txt,Dockerfile,compose.yaml,README.md,RELEASE_NOTES.md,.env.example,.gitignore,.dockerignore} .
mkdir -p .streamlit
cp ~/Downloads/EgyptWeatherV7/.streamlit/config.toml .streamlit/config.toml
source .venv311/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_app test_rag test_release test_providers
python -u app.py --live-acceptance 2>&1 | tee acceptance.log
```

Keep your original .env. The three keys are OPENROUTER_API_KEY, GROQ_API_KEY, GEMINI_API_KEY. Never send their values or commit .env. Groq and Gemini must be configured on free-tier accounts/projects without paid billing if zero cost is required: their APIs cannot enforce zero cost per request as OpenRouter can. Check provider dashboards before using live acceptance. Optional local limits are GROQ_DAILY_LIMIT=100, GEMINI_DAILY_LIMIT=50, AI_DAILY_LIMIT=40 (OpenRouter); these are application rolling 24-hour caps, not provider quotas. No need to change the existing keys. Do not delete runtime quota state to bypass limits.

The live test fetches weather/archive data and runs planner, expert and critic; it prints the actual report, trace and verdict, and exits nonzero if the full cycle is not approved. It consumes quota and is not a scientific accuracy or security test. Offline tests do not call external services.

```bash
bash start.sh
```

Open http://localhost:8502. One launcher starts collector and dashboard. Ctrl+C stops both. Keep auto refresh enabled. Clock is client-side; chart sync every 15 seconds (5 during AI jobs); background collector defaults to 900 seconds and respects WEATHER_POLL_SECONDS (minimum 300). Data age and validity are displayed. ML/NWP engine is unchanged. ERA5 is reanalysis; the 80/20 blend is experimental.

## Routing and limits
Groq is the primary provider, Gemini is preferred for the critic when the expert used Groq, and OpenRouter named zero-priced :free endpoints are additional candidates. Direct providers use explicit model allowlists (Groq GPT-OSS 20B/120B and Qwen 3.8 27B; Gemini 3.1 Flash-Lite/2.5 Flash-Lite). Exact availability depends on your account. Provider-specific failures fall back to another candidate within the existing seven-call budget and 100-second soft deadline. Provider cooldowns are persisted in runtime/providers.sqlite3; the OpenRouter daily limit does not block Groq or Gemini. Direct-provider quotas are separate; OpenRouter preserves the existing quota database. Authentication/billing errors cool that provider for five minutes. HTTP 429 uses the available reset/retry header or a conservative default. Network timeouts are not a strict wall-clock deadline. A cross-provider review is preferred, not required if only one provider works. The trace shows actual provider/model and errors. Reviewed identical questions for the same city/date/training scope and snapshot may reuse the latest saved session answer. Failed or provisional answers are not cached as approved. The UI status reports eligibility only, not a live health probe. External providers can all be unavailable; the numerical fallback is never represented as an approved RAG response.

## Docker (optional staging alternative)
Set WEATHER_APP_PASSWORD to a strong unique value in .env, then run `bash start.sh docker`. The collector and dashboard share runtime storage, including quota/cooldown databases. Use `docker compose ps`, `docker compose logs -f collector weather` and `docker compose down`. Do not simultaneously launch locally. Docker binds port 8502 to localhost. Do not expose it publicly without HTTPS, production authentication, load testing and security review. Open-Meteo free access is noncommercial; review licensing for commercial deployment. Provider terms, billing settings, and data handling should be reviewed for public use. Browser, live API and Docker runtime have not been tested here; no production SLA or forecast calibration is claimed.

References: https://console.groq.com/docs/models ; https://console.groq.com/docs/rate-limits ; https://console.groq.com/docs/reasoning ; https://ai.google.dev/gemini-api/docs/openai ; https://ai.google.dev/gemini-api/docs/pricing ; https://openrouter.ai/docs ; https://open-meteo.com/en/terms
