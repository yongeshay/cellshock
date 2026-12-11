# Studio

AI agents that find real biotech news and turn it into short vertical videos, with you approving every script.

- **Studio** (the web app on Vercel): start videos, follow each stage, approve scripts, rate scenes, compare versions, and switch models.
- **Engine** (GitHub Actions): research → ideas → script → *your approval* → voice → word sync → art → render → QA → upload package.
- **GPU work** (Kaggle, free): AI images and video clips.

See `ARCHITECTURE.md` for how the parts fit, and `studio.yaml` for every setting.

## Swap a model
Every model is one file in `engine/providers/<kind>/`. Copy one, change the name and code, then run `python -m engine.providers`. It appears in Studio's dropdowns.

## Run locally
```
pip install -r requirements.txt
export ANTHROPIC_API_KEY=... NO_UPLOAD=1
python -m engine.pipeline research --run run-900 --params '{"topic": "gene therapy"}'
python -m engine.pipeline approve  --run run-900 --params '{"choice": "A"}'
```
Output lands in `work/<run>/`.

## Costs
GitHub Actions: free minutes on private repos (2,000 a month; one video is about 5-10). Kaggle GPUs: free (about 30 h a week). Claude API: a few cents per video.
