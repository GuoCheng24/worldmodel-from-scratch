# Central Kaggle runner — migration and validation result

**Central dispatch validation passed (2027-01-01).**

- Central run: [#53141545148](https://github.com/GuoCheng24/vllm/actions/runs/53141545148).
- Kaggle kernel: [worldmodel-runner-smoke](https://www.kaggle.com/code/chengoogolx/worldmodel-runner-smoke), version 2.
- The central dispatcher cloned this public repository, staged `kaggle/runner-smoke`, validated metadata, pushed the kernel, and received `KernelWorkerStatus.COMPLETE`.
- Source commit: `2d35c9bd1d63a40ae4831f1e456a3d3ad87bca44`.
- Dispatch ID: `53141545148-1-0e26f3edaa774a4a8964db92da6f3a7b`.
- CPU-only; output collection disabled.
- Structured evidence: [central evidence JSON](https://github.com/GuoCheng24/vllm/blob/infra/kaggle-gpu-runner/docs/research/evidence/kaggle-central-dispatch-2027-01-01-run-53141545148-worldmodel-public-source.json).

## Architecture migration

The legacy `.github/workflows/kaggle-runner-smoke.yml` project-level reusable-workflow caller has been removed. It forwarded `secrets.KAGGLE_API_TOKEN` from this project to the central reusable workflow, which conflicts with the approved central-only credential model.

All Kaggle execution must now be initiated from `GuoCheng24/vllm`. This repository must not store or forward a project-level `KAGGLE_API_TOKEN`, and must not restore a project-scoped Kaggle workflow.

## Scope

This is a source synchronization and minimal notebook execution check. It does not validate model training, World Model research results, GPU performance, or production readiness.
