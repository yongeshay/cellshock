# Autonomous loop report: branch `autoloop-2026-12-11`

11 Dec 2026. Branch based on `p2b-matching` (PR #2, unmerged), so this PR targets `p2b-matching`.

## PASS summary

| Target | Result |
|---|---|
| 20+ teardowns across 3 platforms, at least 2 working | **Met.** 21 complete teardowns: Instagram 12, TikTok 9. YouTube is blocked. |
| 25 briefs | **Not met.** 19 briefs. 12 teardowns were lost to a parsing bug (fixed in `f8ba32a`, after the run). |
| 10+ reels end to end with zero human input | **Not met.** 9 reels were scripted and approved autonomously and dispatched to render. **0 rendered**: GitHub refused to start the assembly jobs because of account billing (see 2). |
| Cost under $2 | **Met.** About $1.21 of Claude spend (loop $1.11 + scripts $0.10). Apify used about $1.10 of the $5 free monthly credit across all runs today. |

## 1. Niches chosen and why

No `niches.txt`, so niches were derived. Sources were the Play Store scan (8 categories), TikTok and Instagram hashtag pages via Apify, and the YouTube Shorts listing (metadata only). One Haiku call grouped the collected hashtags into 5 niches. Ranking used the median of views per hour divided by max(followers, 1000).

| Rank | Niche | Score | Hashtags |
|---|---|---|---|
| 1 | Korean skincare routines | 0.041 | skincare, koreanskincare, glassskin, kbeauty, oliveyoung |
| 2 | Speaking English practice | 0.007 | speakenglish, shadowingtechnique, englishpodcast, beginnerenglish, learnenglish |
| 3 | Bedwetting and potty training | 0.002 | bedwettingsolutions, drynights, pottytraining, bedwettingalarm, gentleparenting |
| 4 | High-protein meal prep | 0.001 | mealprep, highprotein, chickenrecipes, recipe, plantbased |
| 5 | Budgeting for beginners | 0.001 | budgetingforbeginners, budgeting, savingmoney, moneytips, personalfinanceforwomen |

The top 3 were used. Skincare leads by a wide margin: small creators get far more views per hour there. Each niche report (`data/autoloop/niches/<slug>.json`) holds audience, posting velocity, competition and 10 sample reels.

## 2. Platform coverage and failures

| Platform | Listing | Fetched | Status | Why |
|---|---|---|---|---|
| TikTok | Apify `clockworks~tiktok-scraper` | 14 of 15 tried (9 skipped as over 90 s) | working | yt-dlp's TikTok tag reader fails on GitHub ("No working app info"), so listing goes through Apify. Single videos download fine with yt-dlp. |
| Instagram | Apify `apify~instagram-hashtag-scraper` | 12 of 15 (21 non-video rows dropped) | working | The public endpoint is a login wall. |
| YouTube | yt-dlp listing works | 0 of 24 | blocked | Video details and downloads need sign-in cookies ("confirm you're not a bot"). I did not try to get around it (no cookies, client switching or proxies). |

Fetches used: 34 of 120 (Instagram 19, TikTok 15). Coverage per platform is in `data/autoloop/coverage.json`.

**Render failure.** All 9 render workflows ran their beat jobs, then GitHub refused to start the assembly job: *"recent account payments have failed or your spending limit needs to be increased"*. The repo is private, so Actions minutes are metered, and today's many parallel jobs most likely used up the free monthly minutes. Nothing in the code can fix this.

## 3. Teardowns completed

34 videos were torn down: 21 complete (Instagram 12, TikTok 9) and 13 errored.
- 12 errors: Sonnet put each scene's line under `"voice"` and the parser only read `text`. It is fixed now, but those 12 were not re-run, because that would cost about $0.25 more against the $2 cap.
- 1 error: a reply that was not valid JSON.

Each teardown is stored permanently at `data/autoloop/teardowns/<url hash>.json`. It holds:
- transcript (subtitles, Whisper tiny.en, or none)
- cut count and pacing
- hook (first 2 s, visual, on-screen text)
- structure and CTA
- comment clusters
- audio-trending flag
- velocity and velocity ratio
- niche fit
- why_viral
- a reusable brief in the generator's scene schema

## 4. Reels generated

None rendered (see 2). These 9 runs are scripted, auto-approved with the recommended hook, and ready to render. Each is one `render` dispatch away once Actions can run again.

| Run | Niche |
|---|---|
| run-019 | Speaking English practice |
| run-020 to run-024 | Korean skincare routines |
| run-025 | Speaking English practice |
| run-026 | Bedwetting and potty training |
| run-027 | Speaking English practice |

The 10 left of the 19 briefs were not scripted: the loop stopped because the remaining model budget ($0.07) was below its $0.08 per-reel reserve.

## 5. Cost and call count

| Item | Calls | Cost (estimate) |
|---|---|---|
| Teardown briefs (Sonnet) | 57 (12 failed twice) | $1.094 |
| Hook visuals (Haiku) | 33 | $0.013 |
| Niche grouping (Haiku) | 4 | $0.002 |
| Scripts for 9 reels (Sonnet + Haiku) | 18 | $0.102 |
| **Total Claude** | **112** | **about $1.21** |

- **Providers:** every call went to Claude. The trace is in `data/autoloop/usage.jsonl` and `runs/run-0NN/usage.jsonl`.
- **Ledger:** it shows $1.93 because it also holds $0.08 reserved per dispatched reel for rendering, which was never spent.
- **Apify:** $0.61 in the last loop (220 results, 42 calls). Earlier runs and probes add about $0.5, so roughly $1.10 of the $5 monthly credit has been used.

## 6. Decisions and reasoning

- **Branch base.** Branched from `p2b-matching`, because PR #2 is unmerged and holds the Claude-only engine and the parallel render. The previous REPORT.md is kept as `REPORT-2026-12-10.md`.
- **Task 0.** The baseline was green: 326 Python and 15 Node tests.
- **Fetch counting.** Listings are metadata only and do not count as video fetches. A fetch is one video's media plus its comments, and it is charged only after the 90 s length check.
- **New dependency.** The only one is `google-play-scraper==1.4.0` (MIT), for the Play Store category scan.
- **Niche derivation:**
  - TikTok and Instagram are seeded directly from category hashtags, not from YouTube results.
  - If the classifier fails, the top Play Store categories become the niches, so there are always 5.
  - This was added after the first live loop found 0 niches.
- **Model split.**
  - Haiku handles hook visuals, comment clusters and niche grouping.
  - Sonnet writes teardown briefs and scripts.
  - No Opus.
- **No evasion.** A blocked platform is recorded and the loop continues. One subagent request that included switching YouTube clients was refused, and I dropped that approach.
- **Apify.** The brief allowed Apify for Instagram. I extended it to TikTok because yt-dlp's TikTok tag reader fails from GitHub. The user signed up and set the token.
  - Caps: $1 per loop run (stage jobs $0.10), at most 80 results for niche picking, and 8 per niche per platform for ingest (12 rows for Instagram, because non-video rows are dropped).
  - Each call sends `maxItems`, plus a `maxTotalChargeUsd` ceiling equal to the remaining cap (at least $0.50, because Apify rejects lower ceilings).
- **Render.** The reels are scripted in the loop job (`autoscript`), and each render is dispatched separately, so it fans out one job per beat. The loop also has an `autorun` path that renders inside a single job, but it is too slow for 10+ reels.
- **Budget per reel.** $0.08 per reel, set in the run settings: 60% shared by the beat jobs, 40% for assembly. There is also a per-process spend cap (`MODEL_BUDGET_USD`) on every Claude call.
- **Reel count.** 12 reels were requested. The loop stopped at 9 when the reserve no longer fit under the $2 cap.
- **How the loop runs.** Through `stage.yml` with `stage=autoloop`, because `autoloop.yml` cannot be dispatched until it is on main.
- **Test assertions changed, each because behaviour changed on purpose:**
  - the workflow job list now includes `autoloop`
  - the flat-entry fallback item in the niches tests
  - two Apify charge and row-limit values

**Process slips, both fixed:**
- **Red commit.** One commit (`958fdd5`) was pushed with a red test: a pipe hid the test exit status. It was fixed in the next commit (`83e79e2`), and after that every commit waited on the test exit codes.
- **Save failure.** The first Apify loop could not save after briefs, because new niche profiles were left unstaged. `save.sh` now commits `profiles/` and pulls with `--autostash`.

## 7. Fragile or unproven

- **Rendering.** Derived reels have never been rendered end to end on this branch; the assembly step never ran.
- **Third-party dependencies:**
  - TikTok listing depends on a third-party Apify actor and its pricing.
  - Instagram's "reels only" input field is unverified; non-video rows are filtered out instead.
  - YouTube is fully blocked from GitHub's servers.
- **Teardown quality:**
  - A free-form Sonnet JSON reply is parsed leniently, with one retry. A malformed reply still costs a teardown.
  - Velocity is crude: Instagram gives no follower counts (1000 is assumed), and some TikTok items lack upload times.
- **Budget and minutes:**
  - The $2 cap is shared across every loop run through `data/autoloop/ledger.json`. It is now nearly used up, so a new run needs the ledger reset.
  - GitHub Actions minutes: one loop plus 10 reels with per-beat jobs uses a lot of minutes on a private repo.

- **Known flaw: the per-run model cap checks worst case, not real cost** (logged 2026-12-11, not fixed this pass).
  - `usage.check_budget` blocks a call when spend so far plus the call's *maximum* cost (full `max_tokens`) would cross the job's share of `settings.model_budget_usd`.
  - Example: the QA fact check is estimated at ~$0.068 before the call but really costs ~$0.007. A reel really spends about $0.02 in total.
  - So a $0.02 cap per run blocks the vision checks (each beat job gets $0.0012) and QA (the assembly job gets $0.008) before they run.
  - Workaround used: run-019..run-027 have a $0.25 cap, a ceiling, not the expected spend.
  - Fix later: size the gate on typical cost, or lower `max_tokens` for fact check and package, or move unspent beat budget to assembly.

## 8. Is it safe to run unattended again?

**Not yet.**
- **Budget.** The loop holds its caps: the $2 model cap, the $1 Apify cap per run, and 120 fetches. It never aborted on a blocked platform.
- **Billing.** GitHub billing now blocks jobs. Re-running would fail again until Actions minutes are available (a new month, a spending limit, or a public repo, which gets free minutes).
- **Ledger.** It must be reset for a new budget period.
- **Recommendation.**
  - First re-run the 9 scripted reels: one render each, no new model spend beyond rendering.
  - Then re-run teardown on the 13 errored videos (about $0.25 with the parser fix). That should produce 25+ briefs.
