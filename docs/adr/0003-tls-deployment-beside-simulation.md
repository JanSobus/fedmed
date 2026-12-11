# A TLS Deployment beside the Simulation, with registered Hospital keys

Every experiment runs as a **Simulation**: one program, no network, so runs are fast and cheap to repeat. A **Deployment** shows that the same `ServerApp` and `ClientApp` run as separate programs: the **Server** as Flower's SuperLink and each **Hospital** as a SuperNode, all on one machine. All traffic uses TLS against a project certificate authority, so **Hospital updates** are encrypted in transit and each Hospital verifies it is talking to the real Server. Each Hospital also signs in with its own **Hospital key**, and the Server admits only keys registered in advance: in a medical federation the members are known, and nobody else should be able to join and receive the shared model. A Deployment runs one configuration (FedAvg, Non-IID, ε = 4) to compare with the Simulation; the experiment grid is not repeated.

TLS protects updates on the wire only. The Server still sees each Hospital update in the clear; hiding it from the Server is the job of secure aggregation or homomorphic encryption (ADR 0002).

## Considered Options

- **Rerun the whole experiment grid as a Deployment**: rejected. On one machine it changes the transport, not the results, and it would cost hours.
- **Mutual TLS (client certificates)**: not used. Flower authenticates SuperNodes with signed requests from registered keys instead, which gives the same "known members only" guarantee with Flower's own tooling.
- **Certificates from a public CA**: not possible for `localhost`, and a project CA is what a private federation would run anyway. The CA's private key is discarded after signing, so no further certificates can be issued from it.

## Consequences

- Credentials are demo credentials: valid for 30 days, for `localhost` and `127.0.0.1`, and never committed.
- Payload bytes stay the measure of Communication volume; TLS and HTTP framing are not counted.
