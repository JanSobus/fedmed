# Secure aggregation is documented, not implemented

Secure aggregation hides each **Hospital update** from the **Server**, which complements **Patient-level DP**. We still build on Flower's current Message API and do not implement it. As of Flower 1.45 (December 2026), SecAgg+ only works with the legacy `NumPyClient`/`LegacyContext` stack. The only port attempt, draft PR #4615, has been stalled since December 2024, and a newer draft PR (#8542) moves the SecAgg pieces into `flwr.compat` rather than porting them. The implementation also has open security issues: a non-cryptographic PRG for masks (#7522) and unmasking bugs (#8576, #8596). By design, dataset sizes and metrics are sent unmasked, which Flower's documentation now states (#8601, closed as a docs change). Rebuilding on the legacy API would make per-Hospital state, which the **Privacy accountant** needs, clumsier. The README explains the threat model instead, and names homomorphic encryption as the alternative.

## Considered Options

- **Build everything on the legacy API** so SecAgg+ is a switch: rejected for the reasons above.
- **Write our own pairwise-masking strategy**: rejected, because homemade crypto in a portfolio piece is a liability.
- **Switch to NVFlare (HE filters) or OpenFL (SecAgg)**: rejected, because it gives up Flower's simulation and research adoption for one feature.
- **Stretch goal:** a separate legacy-API script that measures SecAgg+ overhead (bytes and time) on one configuration, only if the core is done early.
