# BriefReady

**Turn messy English and Hinglish client messages into scope-locked, evidence-checked project briefs.**

BriefReady converts WhatsApp threads, discovery emails (`.txt`, `.md`, `.eml`), and guided intake forms into structured Project Briefs with 7-dimension readiness scoring, verbatim source evidence checks, safe client reply merging with scope-creep detection, version history, tabular PDF/CSV/Markdown/JSON exports, and client approval links.

## What's New (Round 3 Upgrades)

1. **Hinglish & Strict-Priority Negation Engine (`src/lib/hinglish.ts`, `src/lib/extractor.ts`)**:
   - Strips WhatsApp timestamp/sender prefixes while keeping exact character offsets.
   - Prioritizes double negations (`"UPI ke bina launch nahi ho sakta"` → included), deferred/unclear phrases (`"baad mein batayenge"`, `"budget fix nahi"` → unclear), exclusions (`"blog nahi chahiye"`, `"mobile app mat daalo"`), and exceptions (`"sirf WhatsApp"`).
   - Flags vague timelines (`jaldi`, `agle mahine`, `Diwali ke baad`, `ek do hafte`) and distinguishes page counts (`"5 pages"`) from real money (`₹50,000`, `80 hazaar`, `1.5 lakh`).
2. **Code-Verified Source Evidence (`src/lib/evidence.ts`, `src/components/EvidenceBadge.tsx`, `src/components/SourceDrawer.tsx`)**:
   - Every key claim carries a verified status (`Confirmed`, `Unclear`, `Missing`, `Added by you`, or `Not checked`).
   - Exact normalized substring matching computes real `[start, end]` character spans — safe for Devanagari, smart quotes, CRLF, emoji, and repeated phrases. AI quotes never bypass code checks; near matches are never marked `Confirmed`.
   - Clicking any evidence badge opens the Source Drawer, switches between the original note and merged client reply, and highlights/scrolls to the exact quote.
   - Includes a `"Check evidence"` button for older briefs and an evidence filter bar in the editor.
3. **Client Reply Merger with Scope-Creep Guard & Undo (`src/lib/replyMerger.ts`, `src/components/ReplyMergerPanel.tsx`, `POST /api/merge-reply`)**:
   - Paste a follow-up message (2–15,000 chars) to review structured proposals (`Gap Answer`, `Field Update`, `Scope Addition`, `Scope Removal`, `Conflict`) with verbatim quotes and `Scope Creep` flags.
   - Nothing modifies the brief until you explicitly click **Accept** or **Move to Out of Scope** and then **Apply accepted changes**.
   - Blocks duplicate replies, guards bare `"yes"`/`"ok"` replies when multiple open questions exist, never downgrades `shared`/`approved` status, sets a **Changed since last shared / approved** republish banner, saves a history snapshot before applying, and provides one-click **Undo**.

## Setup & Commands

```bash
npm install
npm run lint
npm test
npm run build
```

For production Express serving (Cloud Run / Node 22+):

```bash
NODE_ENV=production PORT=3000 npm start
```

Health check endpoint: `GET /api/health` returns `{ ok: true, aiConfigured, storage }`.

### Deployment Note (Cloud Run vs. Vercel)
- **Cloud Run / Node.js container**: Runs `node server.ts` directly (Node 22 native TypeScript ESM), serving both `/api/*` routes and the built Vite frontend from `dist/`.
- **Vercel / static hosts**: Because `server.ts` starts an Express listener (`app.listen`), deploying to Vercel requires moving `/api/extract`, `/api/merge-reply`, and `/api/health` into serverless functions under `/api/*.ts` (or hosting the Express server separately on Cloud Run/Render/Railway).

### Environment Variables
Copy `.env.example` to `.env` for local development (never commit real keys):
- `GEMINI_API_KEY` — optional server-side key for AI extraction/reply merging. If omitted, BriefReady automatically runs its deterministic offline engines.
- `PORT` — server port (defaults to `3000`).
- `APP_URL` — optional hosted URL.

## Key Safeguards
- **No client-side secrets**: Gemini API calls run exclusively through Express server routes with IP rate limiting (20 req/min), Zod validation, and a 20s timeout.
- **Prompt-injection isolation**: Untrusted notes and replies are wrapped in `<untrusted_client_note>` / `<untrusted_client_reply>` delimiters and validated post-response.
- **Upload & export hardening**: 100 kB file limit, empty/binary file rejection, RFC-2822 `.eml` header stripping, CSV formula escaping (`=`, `+`, `-`, `@`, `\t`, `\r`), and client-safe JSON/Markdown exports that strip `rawInput`, `replyHistory`, `evidence`, and internal `risks`.

## Known Limits & Next Steps
- **Guest Mode share links**: Stored locally in `localStorage` as browser previews; cross-device client approval links require signing in to Cloud (Firebase Firestore) mode.
- **Repository cleanup**: Before publishing to a public repo, remove any internal prompt/audit attachments placed under `public/assets/aistudio/` and `.aistudio/`.
- **Next steps**: Serverless `/api` adapters if deploying to Vercel, real multi-device Playwright E2E tests in CI, and audio/transcript ingestion.
