# Kaggle runner cross-repository smoke

CPU-only validation of the shared reusable workflow from this separate public
repository. The reusable workflow is pinned to immutable commit
f1933fa7b27be922eede9cccfbbff6c55961094c in GuoCheng24/vllm.

Expected Kaggle kernel: chengoogolx/worldmodel-runner-smoke.
This validates cross-repository workflow invocation and this repository's
KAGGLE_API_TOKEN secret if the job reaches its validation steps. It does not
validate GPU execution or a global account-wide queue.
