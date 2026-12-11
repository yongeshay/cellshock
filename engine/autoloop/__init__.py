"""The autonomous loop: pick a niche, pull niche data, scrape short-form video, tear it down, derive reel ideas, generate reels.
  platforms  metadata listings for YouTube Shorts, TikTok and Instagram + the Play Store scan + the shared per-platform rate limiter
  niches     niches.txt or derived candidates -> ranked niche reports in data/autoloop/
  budget     the loop ledger: model spend, video fetches and generated reels capped across processes
  loop       one full run: niches -> ingest -> teardown -> briefs -> autoscript -> dispatch render (python -m engine.autoloop.loop), and the autoloop_report stage
Listings (metadata only, no media download) are not video fetches and do not count against the fetch caps."""
