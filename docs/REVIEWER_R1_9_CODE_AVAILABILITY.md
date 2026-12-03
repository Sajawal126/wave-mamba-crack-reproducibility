# Code/data availability wording for reviewer R1.9

**Use only after the public repository is actually online and its permissions have been checked.**

Template, if source/results are public but weights are not authorized:

> The source code for the original Wave-Mamba B0–B3 model and the frozen CRACK500 validation/test evaluation, six B1/B2 configurations, image-level results, audit scripts, and preserved training histories are publicly available in the author-maintained repository [INSERT VERIFIED URL]. The CRACK500 source images/masks must be obtained from the authorized dataset provider. The six frozen model weights are not included in the repository; their SHA-256 values are provided, and checkpoint access is [STATE REAL ACCESS METHOD OR LIMITATION]. Original source-photo identities and fully independent end-to-end retraining remain unverified.

Template, if weights have also been lawfully released:

> ... The frozen B1/B2 checkpoint files for seeds 42–44 are available as verified release assets at [INSERT VERIFIED RELEASE URL]. Their SHA-256 digests are provided in the repository and can be checked by the public reproduction script.

Do **not** state any URL or checkpoint availability that has not been independently checked in a logged-out browser. If the code is not yet accessible, use an accurate statement of its present availability and revision plan rather than promising an already completed public release.
