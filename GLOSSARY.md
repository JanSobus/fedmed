# FedMed

A demonstration of federated learning across hospitals on medical images, measuring the trade-offs between model utility, patient privacy, communication volume and energy use.

## Language

### Federation

**Federation**:
The set of **Hospitals** and the **Server** that together train one shared model without pooling patient data.
_Avoid_: Network, consortium

**Hospital**:
A participant in the **Federation** that holds its own patient images and never shares them.
_Avoid_: Client, node, site, silo, party

**Server**:
The coordinator that sends the shared model to **Hospitals** and combines their **Hospital updates**. It never sees patient data.
_Avoid_: Aggregator, coordinator, SuperLink

**Round**:
One cycle in which the **Server** sends the shared model out, every participating **Hospital** trains locally, and the **Server** combines the resulting **Hospital updates**.
_Avoid_: Iteration, epoch

**Hospital update**:
The model weights a **Hospital** sends back to the **Server** after local training in one **Round**.
_Avoid_: Gradient, contribution, delta

**Hospital split**:
The assignment of the dataset's images to **Hospitals**, either **Non-IID** or **IID**.
_Avoid_: Partition, sharding

**Non-IID**:
A **Hospital split** where **Hospitals** differ in which classes they see and how many images they hold, as real hospitals do.
_Avoid_: Heterogeneous, skewed (alone), unbalanced

**IID**:
A **Hospital split** where every **Hospital** gets a statistically similar mix of the data. Used only as a control.
_Avoid_: Uniform, balanced, homogeneous

**Global accuracy**:
The shared model's accuracy on the dataset's official test set.
_Avoid_: Test accuracy (alone), overall accuracy

**Hospital accuracy**:
A model's accuracy on one **Hospital**'s own held-out images.
_Avoid_: Local accuracy, client accuracy

### How a Federation runs

**Simulation**:
A run of the **Federation** with the **Server** and every **Hospital** inside one program, with no network between them. Every experiment result comes from a Simulation.
_Avoid_: Emulation, local run

**Deployment**:
A run of the **Federation** with the **Server** and each **Hospital** as separate programs that talk over an encrypted connection, as they would across a network.
_Avoid_: Production, real run, distributed run

**Hospital key**:
The credential a **Hospital** signs in to the **Server** with. The **Server** admits only **Hospitals** whose key it has registered.
_Avoid_: Client key, node key, certificate

### Costs

**Communication volume**:
The total payload bytes exchanged between the **Server** and the **Hospitals**, counted separately as **Downlink** and **Uplink**.
_Avoid_: Bandwidth, traffic, network usage

**Downlink**:
The payload the **Server** sends to a **Hospital**: the current shared model.
_Avoid_: Broadcast, download

**Uplink**:
The payload a **Hospital** sends to the **Server**: its **Hospital update** plus metrics.
_Avoid_: Upload

**Update compression**:
Reducing the size of a **Hospital update** before it goes on the **Uplink**, e.g. by lowering numeric precision.
_Avoid_: Quantization (alone), sparsification (unless that is what is meant)

### Baselines

**Centralized baseline**:
A model trained as if all **Hospitals** had pooled their images in one place. The upper bound that the **Federation** tries to approach.
_Avoid_: Pooled model, oracle, upper bound (as a name)

**Local-only baseline**:
A model each **Hospital** trains on its own images alone, without the **Federation**. The lower bound that the **Federation** must beat to be worthwhile.
_Avoid_: Isolated training, silo model, lower bound (as a name)

### Privacy

**Patient**:
The individual whose data **Patient-level DP** protects. BloodMNIST has no patient IDs, so this project treats each image as one Patient's record; a person with k images is protected at about k·ε.
_Avoid_: Sample, record, example (when talking about privacy)

**Patient-level DP**:
A differential privacy guarantee that the trained model is almost unaffected by whether any one **Patient**'s record was included at a given **Hospital**.
_Avoid_: Sample-level DP, record-level DP

**Hospital-level DP**:
A differential privacy guarantee that hides whether a whole **Hospital** took part. Out of scope for this project.
_Avoid_: Client-level DP, user-level DP

**Privacy budget**:
The ε (with a fixed δ) a **Hospital** may spend in total across all **Rounds** under **Patient-level DP**. Smaller means stronger privacy.
_Avoid_: Epsilon (alone), privacy level

**Privacy accountant**:
The per-**Hospital** running tally of how much of its **Privacy budget** has been spent so far.
_Avoid_: Privacy tracker, budget meter
