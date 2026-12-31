# Kaggle runner cross-repository smoke

CPU-only validation of the shared reusable workflow from this separate public repository. The caller now pins the hardened reusable workflow at immutable commit `5c6a0deabf0ebea39125efd6b58751496f68c992` in `GuoCheng24/vllm`.

Expected Kaggle kernel: `chengoogolx/worldmodel-runner-smoke`. Its metadata title is deliberately identical to the slug so Kaggle does not silently derive a different URL slug.

## Execution outcome — 2027-01-01

- Earlier run [#53020858191](https://github.com/GuoCheng24/worldmodel-from-scratch/actions/runs/53020858191) reached the reusable workflow and stopped at credential validation because the caller's `KAGGLE_API_TOKEN` environment value was empty.
- Latest corrected caller run [#53023829729](https://github.com/GuoCheng24/worldmodel-from-scratch/actions/runs/53023829729) confirms the same: GitHub allocated a runner and ran the validation step, but the secret is still not available to the workflow. The Kaggle push was skipped. No token value was logged.
- The reusable workflow now validates the title-to-slug mapping before any Kaggle push and fails fast on authentication or `kernels.get` permission errors.

This confirms cross-repository workflow resolution and GitHub runner execution, but **does not** prove Kaggle authentication or kernel execution from this caller. The repository needs a repository-level Actions secret named exactly `KAGGLE_API_TOKEN`. An Environment secret will not be available unless the reusable job explicitly targets that environment; a repository secret is the intended setup.

The private AIDrama and EdgeDesk smoke jobs failed before runner allocation (runner ID 0, no steps). Their Kaggle secrets were therefore not evaluated. These failures are consistent with a GitHub private-repository Actions runner/usage availability constraint, but the exact account-side cause has not been verified.
