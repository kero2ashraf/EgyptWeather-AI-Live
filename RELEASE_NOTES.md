# V7 release candidate
- V6 weather, ML, styling, background worker and adaptive RAG retained.
- Independent provider credentials, request adapters, allowlists, persistent cooldowns and local rolling quotas.
- Groq-first routing, Gemini-preferred cross-provider review, OpenRouter named free fallback.
- Account-wide OpenRouter 429 no longer blocks other providers. Discovery failures isolated.
- Provider status, provider-labelled trace, exact snapshot session cache for approved answers, and report included in live acceptance output.
- Direct providers require free-tier accounts to avoid charges; per-request zero cost is not guaranteed by those APIs.
- Offline tests use mocked responses and synthetic data. Live acceptance, browser, Docker, production security and load tests pending.
