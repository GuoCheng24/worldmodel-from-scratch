# Kaggle runner cross-repository smoke

CPU-only validation of the shared reusable workflow from this separate public
repository. The reusable workflow is pinned to immutable commit
f1933fa7b27be922eede9cccfbbff6c55961094c in GuoCheng24/vllm.

Expected Kaggle kernel: chengoogolx/worldmodel-runner-smoke.
This validates cross-repository workflow invocation and this repository's
KAGGLE_API_TOKEN secret if the job reaches its validation steps. It does not
validate GPU execution or a global account-wide queue.

## Execution outcome — 2027-01-01

[Run #53020858191](https://github.com/GuoCheng24/worldmodel-from-scratch/actions/runs/53020858191) successfully resolved and executed the reusable workflow from this separate repository: checkout, Python setup and Kaggle CLI installation all completed. It then stopped at the explicit credential-presence check because this caller repository's KAGGLE_API_TOKEN environment value was empty. No Kaggle kernel was pushed and no token value was logged.

This proves the cross-repository reusable-workflow reference and runner setup work from a different public repository. It does not prove the secret is configured here or that Kaggle execution succeeded. Add this repository's own Actions secret named KAGGLE_API_TOKEN before using its Kaggle workflow.

The private AIDrama caller attempt [#53020685048](https://github.com/GuoCheng24/AIDrama/actions/runs/53020685048) failed before runner allocation (runner ID 0, no steps); its secret was therefore not evaluated. That is a separate GitHub Actions runner/billing availability issue, not a Kaggle API result.
