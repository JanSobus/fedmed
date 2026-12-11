# Patient-level DP only; no Hospital-level DP

The privacy guarantee this project claims is **Patient-level DP**: each **Hospital** trains with DP-SGD (Opacus), and each Hospital's **Privacy accountant** tracks its ε across all **Rounds** against a fixed **Privacy budget**. Flower's built-in DP wrappers (central or local, fixed or adaptive clipping) are deliberately not used. They provide **Hospital-level DP**, which hides whether a whole Hospital took part. That guarantee is designed for cross-device federations with thousands of participants. With 4 Hospitals, the noise needed to hide one Hospital's update is about as large as the signal, so the model learns little. Hospitals in a medical federation also know who the other members are; the party that needs protecting is the patient.

## Consequences

- ε is reported per Hospital, not per Federation.
- DP-SGD clips and noises per image. BloodMNIST has no patient IDs, so each image stands for one Patient; a person with k images gets about k·ε. With patient IDs, per-patient sampling and clipping (user-level DP-SGD) would give the guarantee directly.
- Training is split across Rounds, so the noise multiplier is fixed up front for the total number of local steps, and the accountant state must persist between Rounds.
