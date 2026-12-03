# Public GitHub publication checklist — ACTION REQUIRED BY AUTHORS

This ZIP is **a public-release candidate, not a completed public repository**.

- [ ] Check that you own or have permission to publish the original model/training source, history files, manifests and result tables. Review any institutional and co-author permissions.
- [ ] Choose and add a **source-code license** intentionally (no MIT/GPL/Apache license has been assigned here).
- [ ] Ensure your co-authors agree on the public version and attribution; add a verified citation.
- [ ] Inspect all configuration files/manifests for local paths, identifiers and information you do not wish to publish.
- [ ] Confirm distribution rights for checkpoints. If permitted, use `scripts/build_checkpoint_release.py` on your local computer and attach the resulting ZIP to **GitHub Releases**, not the committed source tree. Never publish dataset ZIPs without permission.
- [ ] Confirm the exact six original checkpoint hashes (see `checksums/expected_local_checkpoint_sha256.json`).
- [ ] Run `python scripts/verify_results.py` and record the PASS output.
- [ ] Run portable evaluator against original validation crops with six checkpoints; compare results before publishing a full reproduction claim.
- [ ] Review package completeness: the later frequency/normalization training scripts and full CNN checkpoint training source are not all included.
- [ ] Confirm the GitHub link is public and actually accessible in a logged-out browser before inserting it into the journal response.
- [ ] In the response letter, distinguish **open evidence/code** from **public checkpoints** if weights remain restricted.
- [ ] Check the final editorial-system PDF after upload.

Suggested publishing flow:
1. Create a **new public GitHub repository** (e.g., `wave-mamba-crack-reproducibility`) and upload/extract this folder, preserving the structure.
2. Publish only after licensing/privacy/data-rights review.
3. If permitted, create a release such as `r2-evidence-v1` and attach a separate six-checkpoint weights ZIP.
4. Revisit README links and data/code availability wording after actual publication.
