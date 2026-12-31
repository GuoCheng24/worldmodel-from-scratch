# World Model Lab website

The interactive site in `site/` presents the repository's eight-task TD-MPC2 diagnostic and return comparison, the Lorenz usable-horizon quantiles (333 / 590 / 853 steps), committed rollout and TD-MPC2 figures, and the DCE-MRI finding with its limitations.

All displayed metrics are historical results already recorded in the repository. Browser controls select existing measurements; they do not generate inference results, interpolate missing data, or claim live performance. The site explicitly separates model-diagnostic metrics from task reward and includes the limits of each external integration.

## Local preview

```bash
mkdir -p site/assets/figures site/assets/tdmpc2
cp figures/imagination-invertedpendulum.gif figures/rollout-error.png site/assets/figures/
cp integrations/tdmpc2/tdmpc2-trust.gif integrations/tdmpc2/tdmpc2-diagnosis.png site/assets/tdmpc2/
cp integrations/dce-mri/dce-baselines.png site/assets/tdmpc2/
cp .github/assets/social-preview.png site/assets/social-preview.png
python -m http.server 8000 --directory site
```

## Publishing

`.github/workflows/site.yml` validates the static source and assembles the evidence assets for GitHub Pages. The Pages deploy job runs only on pushes to main. Before merging or immediately after, enable GitHub Pages manually once: **Settings → Pages → Build and deployment → Source → GitHub Actions**. The current GitHub connection cannot create the Pages site through repository administration APIs. After that one-time setting, pushes to main deploy the site.
