# CLA checks

The [Contributor License Agreement](../CLA.md) and [signature ledger](cla-signatures.json)
live on the default branch. The version in the ledger identifies the active agreement.

## On a pull request

[CLA Check](workflows/cla-check.yml) runs as the required `license/cla` job. It has
read-only access to repository contents and reads the default branch's ledger
through the GitHub API. It does not check out the PR, use a signing token or
accept a signature added in the proposed changes. Bot accounts remain exempt.

When a signature is missing, the check displays instructions. After reading the
agreement, the PR author can sign by posting this exact comment on their own open PR.

> I have read the CLA and I agree

## When someone signs

[Record CLA signature](workflows/cla-sign.yml) runs on the default branch for
new PR comments. It verifies the complete comment and the author's GitHub ID.
Only the ledger update uses the existing `CLA_TOKEN` secret. That token must
be authorized to update the ledger on the default branch. Neither workflow
executes contributor code.

The bot records each user once per agreement version. It asks GitHub Actions
to rerun the failed verification for that PR and head commit. Only the read-only
job determines the check result. If no matching run is available, a maintainer
can rerun **CLA Check** from Actions or the author can update the branch.

## Maintenance

Keep `license/cla` required alongside `test`, `lint`, `format`, `build-x86`
and `build-aarch64`. Do not add a separate commit status with the same name.
When the agreement requires new signatures, update the version in the agreement
and the ledger together. Older entries remain in the history.
