# World Model Lab website

The site source lives in `site/` and is dependency-free: no bundler, runtime API, third-party font, chart CDN, or external JavaScript dependency.

It presents the repository's committed inverted-pendulum animation, six runnable lessons, the reported Lorenz horizon quantiles (333 / 590 / 853), the saved TD-MPC2 diagnosis chart and animation, and the DCE-MRI result with its stated limits. Interactive controls select only values already reported in the repository; the page does not run inference or invent live measurements.

## Local preview

From the repository root:

```bash
mkdir -p site/assets/figures site/assets/tdmpc2
cp figures/imagination-invertedpendulum.gif figures/rollout-error.png site/assets/figures/
cp integrations/tdmpc2/tdmpc2-diagnosis.png integrations/tdmpc2/tdmpc2-trust.gif site/assets/tdmpc2/
cp .github/assets/social-preview.png site/assets/social-preview.png
python -m http.server 8000 --directory site
```

## Publishing

`.github/workflows/pages.yml` validates and deploys `site/` on pushes to `main`. It asks GitHub Pages to enable itself using the workflow token. If repository policy prevents automatic enablement, select **Settings → Pages → Build and deployment → GitHub Actions** once, then rerun the workflow. The workflow copies existing experiment assets into the deploy artifact; image binaries are not duplicated in Git history.
