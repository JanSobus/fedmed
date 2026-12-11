# FedMed: federated learning across hospitals, with patient-level privacy

Four simulated **Hospitals** train one blood-cell classifier together without any patient image leaving its Hospital. The project measures what that costs and what it buys, along the four axes a production platform has to weigh: **model utility, patient privacy, communication volume and energy use**. The experiments use [Flower](https://flower.ai) 1.45 ([Beutel et al. 2020](#ref-beutel2020)) for the federation, [Opacus](https://opacus.ai) ([Yousefpour et al. 2021](#ref-yousefpour2021)) for training with differential privacy (DP) through DP-SGD (differentially private stochastic gradient descent) and [CodeCarbon](https://codecarbon.io) for energy. The data is [BloodMNIST](https://medmnist.com) (17,092 microscope images, 8 cell types) split unevenly across the Hospitals, as real hospitals' case mixes are. Everything runs on a laptop CPU, and one command per step reproduces every number below. The same code also runs as a **Deployment**: the Server and each Hospital as separate processes, talking over TLS, with only registered Hospitals admitted.

The terms used throughout (Hospital, Server, Round, Patient-level DP, Privacy budget, …) are defined in [GLOSSARY.md](GLOSSARY.md).

## Results at a glance

**FedAvg** (Federated Averaging) and **FedProx** (Federated Proximal, with strength μ) are the two ways the Server combines the Hospitals' updates. **Non-IID** (not independent and identically distributed) means the Hospitals hold different class mixes and amounts of data; **IID** is an even split, the control. **ε** is each Hospital's Privacy budget under DP: smaller means stronger privacy.

| Configuration | Split | Global accuracy | Monocyte recall | MB sent | Wh |
|---|---|---|---|---|---|
| Centralized baseline | Non-IID | 0.909 ± 0.004 | 0.82 | n/a | 0.34 |
| Local-only baseline (4 Hospitals' own models; Wh for all 4) | Non-IID | 0.674 ± 0.112 | 0.23 | n/a | 0.47 |
| FedAvg | Non-IID | 0.837 ± 0.009 | 0.03 | 46.5 | 0.67 |
| FedProx (μ = 0.01) | Non-IID | 0.834 ± 0.004 | 0.01 | 46.5 | 0.68 |
| FedAvg, float16 updates | Non-IID | 0.840 ± 0.012 | 0.05 | 35.0 | 0.67 |
| FedAvg, DP ε = 8 | Non-IID | 0.774 ± 0.006 | 0.01 | 46.5 | 1.00 |
| FedAvg, DP ε = 4 | Non-IID | 0.758 ± 0.006 | 0.01 | 46.5 | 0.98 |
| FedAvg, DP ε = 2 | Non-IID | 0.735 ± 0.010 | 0.01 | 46.5 | 0.96 |
| FedAvg, DP ε = 1 | Non-IID | 0.653 ± 0.013 | 0.02 | 46.5 | 0.95 |
| Centralized baseline | IID | 0.901 ± 0.001 | 0.84 | n/a | 0.31 |
| Local-only baseline (4 Hospitals' own models; Wh for all 4) | IID | 0.836 ± 0.018 | 0.60 | n/a | 0.44 |
| FedAvg | IID | 0.875 ± 0.005 | 0.60 | 46.5 | 0.65 |
| FedProx (μ = 0.01) | IID | 0.871 ± 0.005 | 0.57 | 46.5 | 0.65 |
| FedAvg, float16 updates | IID | 0.875 ± 0.009 | 0.55 | 35.0 | 0.64 |

Mean ± standard deviation over 3 training seeds; for the Local-only baseline, over all 12 of its models (4 Hospitals × 3 seeds), so its spread also reflects how different the Hospitals are. Global accuracy and monocyte recall are measured on the official BloodMNIST test set after 20 Rounds (or 20 epochs for the baselines). Monocyte recall is the share of monocyte images the model classifies correctly. MB (megabytes) is Downlink + Uplink payload for all Hospitals and Rounds. Wh (watt-hours) is CPU (measured) + RAM (estimated) energy per run. The numbers come from [docs/figures/summary.md](docs/figures/summary.md), which `fedmed plots` generates; this copy only reorders the rows and labels the baselines.

**What the numbers say:**

1. **Federation is worth it on average.** On the realistic Non-IID split, FedAvg closes **69%** of the gap between training alone (0.674) and pooling all the data (0.909), and no image leaves its Hospital.
2. **Averaging can erase what only one Hospital knows.** Hospital C holds nearly all the monocytes. The Federation's model recognises **3%** of monocytes (Centralized: 82%), and Hospital C gets **0.42** accuracy from the Federation against **0.83** from its own model. FedProx does not fix this. On average the Federation helps; for one member it is a bad deal.
3. **Privacy has a break-even point.** With Patient-level DP, Global accuracy falls from 0.837 (no DP) to 0.774 at ε = 8 and 0.735 at ε = 2. At **ε = 1 the Federation (0.653) falls below the Local-only baseline (0.674)**, so a Hospital would do better alone.
4. **Halving the Uplink is free.** Sending Hospital updates as float16 cuts Communication volume by **25%** (46.5 → 35.0 MB) at the same accuracy and the same energy.
5. **DP costs energy, but not more for stronger privacy.** DP-SGD uses about **45% more energy** per run (0.95–1.00 Wh against 0.67 Wh), and the cost is flat across ε: ε changes the noise added, not the work done. The same FedAvg run would emit **0.03 g CO₂-eq** (grams of CO₂-equivalent) **on Switzerland's grid and 0.19 g on Italy's**.

## The experiment

- **Data:** BloodMNIST at 28×28 ([Acevedo et al. 2020](#ref-acevedo2020), via MedMNIST v2): 11,959 training, 1,712 validation and 3,421 test images in 8 classes. It downloads automatically on first run.
- **Federation:** 4 Hospitals and a Server, simulated with Flower's simulation engine. Every Hospital takes part in every Round: 20 Rounds, 1 local epoch per Round. The Server averages the Hospital updates with FedAvg ([McMahan et al. 2017](#ref-mcmahan2017)), or with FedProx in one comparison.
- **Hospital split:** the training images are divided with a Dirichlet label split (α = 0.5, [Hsu et al. 2019](#ref-hsu2019)), which gives each Hospital a different class mix *and* a different size (1,387 to 6,338 images). An IID split of about 2,990 images per Hospital is the control. The split is fixed (`split-seed = 0`) so Hospitals A–D are the same in every run; the 3 training seeds vary only initial weights, batch order and DP noise, each from its own random stream. Each Hospital keeps 20% of its share as its own held-out test images.
- **Model:** a 71,688-parameter convolutional neural network (CNN) adapted from the DP-SGD architecture of [Papernot et al. (2021)](#ref-papernot2021), the same small CNN [Tramèr & Boneh (2021)](#ref-tramer2021) use as their from-scratch baseline: two strided conv blocks with tanh activations and GroupNorm, then a two-layer classifier. Small models suit DP-SGD (the noise grows with the parameter count) and keep each message under 300 KB.
- **Training:** SGD, learning rate 0.05, momentum 0.9, batch size 64, identical for every configuration.
- **Two measures of accuracy:** **Global accuracy** on the official test set (the headline), and **Hospital accuracy** on each Hospital's own held-out images (who gains and who loses).
- **Baselines:** the **Centralized baseline** trains the same model on all Hospitals' images pooled; the **Local-only baseline** trains one model per Hospital on its own images. Both run for 20 epochs with the same training code as the Federation.

For reference, the MedMNIST v2 benchmark reports **0.958** accuracy on BloodMNIST for ResNet-18 at 28×28 ([Yang et al. 2023](#ref-yang2023), Table 3), with about 11M parameters. The Centralized baseline here reaches 0.909 with 150× fewer parameters, a deliberate trade for DP-SGD and communication.

### How a run works

![Architecture: four Hospitals train with DP-SGD on their own images; the Server aggregates, meters and evaluates; each run writes one results file](docs/diagrams/architecture.png)

Each Hospital is a Flower ClientApp. Its images never leave it; it trains the shared model with DP-SGD and keeps its Privacy accountant in its own state, so the ε it has spent carries over from Round to Round. The Server, a Flower ServerApp, aggregates the Hospital updates with FedAvg or FedProx, counts the bytes of every message and measures Global accuracy on the official test set. CodeCarbon measures the energy of the whole run, and everything lands in one results file that `fedmed plots` turns into the figures below.

![One Round: Downlink of the shared model, a DP-SGD epoch per Hospital, Uplink of the Hospital update, weighted average, then evaluation](docs/diagrams/round-sequence.png)

A Round, as above, runs in all 4 Hospitals in parallel. Each message carries the whole model: 291 KB on the Downlink, and 291 KB on the Uplink (146 KB with float16 updates). Without DP, the Hospital skips the Privacy accountant and trains with plain SGD.

## Results in detail

### How the data is split

![Training images per Hospital and class, Non-IID vs IID](docs/figures/hospital-split.png)

Under the Non-IID split, Hospital A is a large general hospital with every class, B sees mostly neutrophils, C mostly monocytes and eosinophils, and D mostly eosinophils. This label and quantity skew is the central difficulty of federated learning, and the IID panel shows what the same data looks like without it.

### Convergence: FedAvg vs FedProx

![Global accuracy per Round, FedAvg vs FedProx, Non-IID and IID](docs/figures/convergence.png)

Without DP both strategies level off by Round 20. On IID data the Federation lands between the two baselines (0.871–0.875 against 0.836 and 0.901); on Non-IID data it ends 0.07 below the Centralized baseline. FedProx ([Li et al. 2020](#ref-li2020)) adds a penalty that keeps each Hospital's local training close to the shared model, which targets what the literature calls *client drift*: Hospitals pulling the model towards their own class mix between averagings. Here it makes no measurable difference (−0.003 Non-IID, −0.004 IID against FedAvg, within one standard deviation). μ = 0.01 was chosen from {0.01, 0.1, 1} in an earlier single-seed comparison; larger values held the Hospitals back too much (0.67 at μ = 1).

### Who gains from joining

![Hospital accuracy per Hospital: Local-only, Centralized, FedAvg and FedAvg with DP](docs/figures/hospital-accuracy.png)

The gains are uneven. Hospital D gains from the Federation (0.920 alone, 0.936 federated), A gains a little (0.880 → 0.888), and B ends about where it started (0.928 → 0.931). Hospital C loses badly: **0.828 alone, 0.418 federated**, even though the Centralized model handles C's images well (0.873). The next figure shows why.

![Recall per class on the official test set: Centralized, Local-only, FedAvg and FedProx](docs/figures/class-accuracy.png)

Monocytes are held almost only by Hospital C: 735 of the 783 monocyte images the Hospitals train on, while C contributes about 14% of all training images. In every Round, the other three Hospitals' updates teach the model *not* to predict monocytes, and the weighted average follows the majority. The class disappears: recall drops from 0.82 (Centralized) to 0.03 (FedAvg) and 0.01 (FedProx), below even the average of the Local-only models (0.23). FedProx limits how far each Hospital drifts, but it cannot restore a class that only one Hospital holds. Fixing that needs a different tool, such as class-balanced aggregation, per-Hospital personalisation or a shared public reference set (see *Next steps*). For a medical federation this is the most important finding: an average accuracy can hide a model that is useless to one member.

A caveat on reading the Local-only points: a Hospital's own held-out images mirror its own skew, which flatters a model trained only on them. On the official test set the same Local-only models score 0.57–0.83.

### Privacy vs accuracy

![Global accuracy against the Privacy budget ε](docs/figures/privacy-accuracy.png)

Each Hospital trains with DP-SGD and gets its own **Privacy budget** ε, with δ = 10⁻⁵ (the small probability that the ε bound does not hold). Before the first Round, a Hospital fixes the noise level so that *all* its local steps across the 20 Rounds spend exactly ε, and its **Privacy accountant** carries the spent budget from Round to Round. Each Hospital ends just under its target (e.g. 0.991–0.996 at ε = 1).

- **The curve is steep below ε = 2.** Going from no DP to ε = 8 costs 0.06 accuracy; going from ε = 2 to ε = 1 costs another 0.08, and the Federation falls below the Local-only line.
- **Smaller Hospitals pay more for the same ε.** Each patient is a larger share of a small Hospital's data, so it needs more noise: at ε = 1 the noise multiplier is 4.45 for Hospital B (1,110 training images after its hold-out) against 2.20 for Hospital A (5,070). Hospital B loses the most accuracy at ε = 8, 4 and 2 (−0.078, −0.104, −0.113), consistent with DP's known disparate impact ([Bagdasaryan et al. 2019](#ref-bagdasaryan2019)). At ε = 1, A, B and D lose about the same (−0.17 to −0.18), so the effect shows at moderate budgets, not at every one.
- **ε here is per Hospital.** Each guarantee covers the patients of the Hospital that holds them; there is no single Federation-wide ε.

### Communication volume

![Global accuracy against cumulative MB sent, float32 vs float16 updates](docs/figures/communication.png)

The chart shows one training seed (seed 0), so each curve is a single run; the averages below are over all 3 seeds.

Every Round, the Server sends the model to each Hospital (Downlink, 290,812 bytes) and each Hospital sends back its update (Uplink). The x-axis turns Rounds into megabytes, which is the cost that matters on a real network. **Update compression** to float16 halves the Uplink (290,846 → 146,318 bytes per Hospital per Round) and leaves the Downlink in float32, so every Round costs 25% less. Accuracy is unchanged (0.840 vs 0.837 Non-IID, 0.875 for both on IID data).

Measured as megabytes needed to reach a target accuracy, averaged over the 3 seeds, the saving is 16.3 → 11.1 MB to reach 0.80 on Non-IID data and 25.6 → 20.4 MB to reach 0.85 on IID data. Those are 32% and 20%, not exactly 25%, because the Round in which a run first crosses the target varies by one or two between runs (float16 got there a Round earlier in two Non-IID seeds and later in one IID seed). The 25% per Round is the dependable number; the rest is run-to-run noise.

### Energy and CO₂

![Energy per run, CPU measured and RAM estimated](docs/figures/energy.png)

CodeCarbon measured each run's CPU energy through the Windows energy meter. RAM energy is CodeCarbon's estimate and is shown separately in grey. Federation costs about **2×** the energy of Centralized training (0.67 vs 0.34 Wh) for the same amount of training: the Centralized baseline is one process using all 16 threads, while the Federation splits the work across four Hospital processes of 4 threads each, plus the Server, the messages and every Hospital's evaluation in each Round. DP-SGD adds about 45% more, because it computes and clips a gradient per image, and that cost does not depend on ε. float16 updates reduce Communication volume, not compute, so energy is unchanged.

The same energy produces very different emissions depending on the grid. Switzerland is CERN's host country; Spain, Italy and Belgium are countries of CAFEIN® partner projects:

| Configuration | Wh | g CO₂-eq, Switzerland | Spain | Italy | Belgium |
|---|---|---|---|---|---|
| Centralized baseline | 0.34 | 0.01 | 0.05 | 0.10 | 0.05 |
| FedAvg | 0.67 | 0.03 | 0.10 | 0.19 | 0.10 |
| FedAvg, DP ε = 4 | 0.98 | 0.04 | 0.15 | 0.28 | 0.15 |

Grid intensities from CodeCarbon's country table (g CO₂-eq/kWh): Switzerland 39, Spain 154, Italy 285, Belgium 150. The full table is in [docs/figures/energy-co2.md](docs/figures/energy-co2.md). The absolute numbers are tiny because this is a laptop-scale experiment; the ratios are the point.

## Deployment: separate processes, TLS and Hospital keys

Every result above comes from a **Simulation**: one program, no network. A **Deployment** runs the same `ServerApp` and `ClientApp` the way a real federation would: the Server as Flower's SuperLink and each Hospital as its own SuperNode process, here all on one machine.

- **Encrypted connections.** All traffic uses TLS. `fedmed certs` creates a certificate authority (CA) and a Server certificate signed by it; each Hospital checks the Server's certificate against the CA, so it only sends its updates to the real Server.
- **Only known Hospitals join.** Each Hospital signs in with its own **Hospital key** (an elliptic-curve key pair). The Server admits only keys registered in advance, so an outsider can neither contribute updates nor receive the shared model. CI checks this: a Hospital with an unregistered key is refused, and the registered ones still train.
- **The same code.** Nothing in the `ServerApp` or `ClientApp` changes; a run setting only records which engine ran it. [ADR 0003](docs/adr/0003-tls-deployment-beside-simulation.md) records the design.

`uv run fedmed deploy` does it all in one command: it creates the credentials on first use, starts the Server and four Hospitals, registers the Hospital keys, runs one Federation and stops every process. It runs FedAvg at ε = 4 by default; `--run-config` takes any other run setting in `flwr run` syntax, e.g. `--run-config 'strategy="fedprox" epsilon=inf'`. Underneath, each party runs one Flower command, which is what separate machines would run:

```bash
# The Server: TLS on, and only registered Hospital keys admitted
flower-superlink --ssl-ca-certfile certs/ca.crt --ssl-certfile certs/server.crt \
    --ssl-keyfile certs/server.key --enable-supernode-auth --port 9443
# Register each Hospital's public key with the Server ("fedmed" is a connection in
# Flower's config.toml: the Server's address and the CA; `fedmed deploy` writes it)
flwr supernode register certs/hospital-a.pub fedmed
# Each Hospital: verify the Server against the CA, sign in with its own key
flower-supernode --superlink 127.0.0.1:9443 --root-certificates certs/ca.crt \
    --auth-supernode-private-key certs/hospital-a --node-config "partition-id=0 num-partitions=4" \
    --port 9500   # a local port of its own; on one machine each Hospital needs a different one
# Start the run on the Federation
flwr run . fedmed --stream
```

Here one command creates every key for convenience. Across real hospitals, each Hospital would generate its own key pair and send only the public half to the Server.

The same configuration (FedAvg, Non-IID, ε = 4, seed 0, 20 Rounds) in both engines:

| | Simulation | Deployment |
|---|---|---|
| Global accuracy | 0.764 | 0.763 |
| ε spent per Hospital (target 4) | 3.990–4.000 | 3.990–4.000 |
| Communication volume | 46.5 MB | 46.5 MB |
| Wall-clock | 69 s | 471 s |
| Energy | 0.99 Wh | 6.50 Wh |

The model, the privacy spent and the payload are the same; the 0.001 accuracy difference is run-to-run noise (see *Limitations*). The cost is not. The deployment engine starts a fresh Hospital process for every message, 40 per Hospital in this run, and each one loads PyTorch and the Hospital's images again, while the simulation keeps its Hospitals running. How much of the extra time is TLS itself would need the same Deployment without TLS, which this project does not run.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+. Tested natively on Windows 11 (Intel Core Ultra 7, 16 threads, CPU only); CI runs the fast tests on Linux.

```bash
uv sync
uv run fedmed baselines   # Centralized and Local-only, both splits, 3 seeds (~6 min)
uv run fedmed sweep       # every Federation configuration, 3 seeds (~39 min)
uv run fedmed plots       # all figures and tables in docs/figures/ from runs/*.json
uv run fedmed deploy      # one Federation as a TLS Deployment (~8 min), results in runs-deploy/
```

`uv run fedmed <command> --help` lists each command's options; repeat an option for several values, e.g. `fedmed sweep --seed 0 --seed 1`. Each run writes one validated JSON results file to `runs/`. `fedmed sweep` skips runs whose results file already exists, so an interrupted sweep resumes where it stopped. Close other programs first if the energy numbers matter: the CPU meter counts the whole machine.

A single Federation run with Flower directly (any setting in `[tool.flwr.app.config]` in `pyproject.toml` can be overridden):

```bash
export PYTHONUTF8=1 FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
uv run flwr run . --stream --run-config 'epsilon=4.0 split="iid"' \
    --federation-config "num-supernodes=4 client-resources-num-cpus=4"
```

`PYTHONUTF8` stops Flower's CLI from crashing on the Windows console, and the second variable stops Flower from reinstalling dependencies before every run (about 100 s each). `fedmed sweep` sets both itself.

**Code quality:** ruff, basedpyright (its strictest mode, with two rules switched off because matplotlib and PyTorch type many values as `Any`; see `pyproject.toml`) and the fast tests run as git hooks with [prek](https://prek.j178.dev): `uv tool install prek`, then `prek install` once, or `prek run --all-files` any time. `uv run pytest` runs every test, including the slow ones. The tests cover the parts that fail silently rather than loudly: the Hospital split (no image in two Hospitals), noise calibration hitting the target ε, the Privacy accountant never resetting between Rounds, byte counting, the float16 round trip, the results-file format, and the certificates and Hospital keys. Three end-to-end tests are marked `slow`: a two-Hospital Federation with DP in Simulation (~30 s), the same as a TLS Deployment, and a Deployment that refuses a Hospital with an unregistered key (about a minute each). CI runs the hooks in one job and the two Deployment tests on Linux in a second.

## Design choices

### Patient-level DP, not Hospital-level DP

There are two kinds of DP in federated learning. **Hospital-level DP** (Flower's built-in DP wrappers) hides whether a whole Hospital took part; it was designed for cross-device federations of thousands of participants or more, where the noise is averaged away. With 4 Hospitals the noise needed is about as large as the signal. It also protects the wrong party: in a medical federation the members know each other, and the person to protect is the patient. This project therefore uses **Patient-level DP**: DP-SGD ([Abadi et al. 2016](#ref-abadi2016)) inside each Hospital, with Poisson sampling, per-image clipping (C = 1.0) and a Rényi DP (RDP) Privacy accountant persisted across Rounds. DP-SGD bounds the influence of each training record, here one image, so the guarantee is per patient when each patient contributes one image. BloodMNIST comes from blood smears and has no patient IDs, so one person can contribute several cell images; by group privacy, a patient with k images is protected at about k·ε. A deployment with patient IDs would sample and clip per patient instead (user-level DP-SGD), which makes the guarantee per patient directly. See the architecture decision record [ADR 0001](docs/adr/0001-patient-level-dp-only.md).

### Threat model: TLS, DP, secure aggregation and homomorphic encryption

Keeping images inside the Hospital is necessary but not enough: model updates can leak training data (gradient inversion, [Zhu et al. 2019](#ref-zhu2019)), and a trained model can reveal whether a patient was in its training set (membership inference). Each defence covers different threats:

| Threat | Plain FedAvg | TLS + Hospital keys | Patient-level DP | Secure aggregation | Homomorphic encryption |
|---|---|---|---|---|---|
| Raw images leave the Hospital | protected | protected | protected | protected | protected |
| Someone on the network reads a Hospital's update | exposed | **hidden** (encrypted in transit) | per-patient bound only | **hidden** (masked) | **hidden** (ciphertexts) |
| An outsider joins as a Hospital and receives the model | exposed | **refused** (unregistered key) | exposed | exposed | exposed |
| Server inspects one Hospital's update (e.g. its case mix) | exposed | exposed (TLS ends at the Server) | per-patient bound only | **hidden** (Server sees only the sum) | **hidden** (Server aggregates ciphertexts) |
| Anyone with the final model infers a patient's membership | exposed | exposed | **bounded by ε** | exposed | exposed |
| Extra cost | none | certificates and key registration | accuracy and ~45% energy | extra message rounds | heavy compute and message size |

TLS and Hospital keys are the baseline any real federation needs, and the *Deployment* section above runs them. They protect the connection, not the content: the Server still sees every update. DP and secure aggregation are complementary to them and to each other, and a production system would use all three.

Secure aggregation is **documented here, not implemented**. As of Flower 1.45, SecAgg+ ([Bell et al. 2020](#ref-bell2020), building on [Bonawitz et al. 2017](#ref-bonawitz2017)) works only with Flower's legacy API, while this project uses the current Message API, which it needs for clean per-Hospital state. Flower's implementation also has open issues worth knowing: masks from a non-cryptographic random generator ([#7522](https://github.com/flwrlabs/flower/issues/7522)) and unmasking bugs ([#8576](https://github.com/flwrlabs/flower/issues/8576), [#8596](https://github.com/flwrlabs/flower/issues/8596)). And by design, as Flower's documentation now states ([#8601](https://github.com/flwrlabs/flower/issues/8601)), each Hospital's dataset size and metrics stay visible to the Server, so the Server still learns each Hospital's size. See [ADR 0002](docs/adr/0002-no-secure-aggregation.md).

### FedProx for Non-IID data

FedAvg's known weakness is Non-IID data: each Hospital's local steps pull the shared model towards its own class mix, and the average of models that drifted apart can be worse than any of them. FedProx ([Li et al. 2020](#ref-li2020)) is the standard first answer and a small change: every Hospital adds (μ/2)·‖w − w_shared‖² to its loss, so local training stays near the model it received. It was compared with FedAvg on both splits without DP. It was not combined with DP: Opacus builds each step from the clipped and noised per-image gradients only, so the gradient of a proximal term would be silently dropped. The run settings reject FedProx with DP rather than run something that isn't FedProx. FedProx addresses drift, not missing classes, which is why it could not bring back the monocytes (see *Who gains from joining*).

### Local epochs vs Rounds

1 local epoch × 20 Rounds was fixed up front. More local epochs per Round would reach the same accuracy in fewer Rounds and so less Communication volume, but on Non-IID data each Hospital drifts further towards its own classes between averagings. Under DP the total number of local steps is what the Privacy budget pays for, so the split between epochs and Rounds changes communication cost, not the privacy cost.

### Why Flower

Flower's simulation engine runs a whole Federation on one machine, and its deployment engine runs the same `ServerApp`/`ClientApp` code as separate processes with TLS and authenticated Hospitals (see *Deployment*). It ships FedAvg and FedProx, and it is widely used in FL research. Its simulation runs on Ray, whose Windows support Flower describes as experimental; it worked natively here.

## Limitations

- **One machine.** Every experiment runs as a Simulation. The Deployment runs the Server and Hospitals as separate processes over TLS (transport encryption), but on one machine: there is no network latency and no Hospital dropping out mid-Round, and the certificates are valid for `localhost` only.
- **Payload bytes, not wire bytes.** Communication volume counts the message payload (weights plus metrics) that Flower reports; HTTP and TLS framing would add a few percent. Evaluation messages that exist only to measure this experiment are excluded.
- **Energy is machine-level and per run.** The CPU meter measures the whole package, including other programs, and cannot be split between Hospitals running in parallel. RAM energy is CodeCarbon's estimate (a fixed 20 W), 29–42% of each total.
- **Fixed hyperparameters across ε.** Learning rate, batch size and clipping norm are the same at every ε to avoid tuning on private data, which DP's ε would not account for. Tuned per ε, the DP curve would likely sit higher. FedProx's μ was picked on Global accuracy, i.e. on the test set, a mild selection.
- **ε = 1 had not converged.** Under DP at ε = 1, Global accuracy was still rising at Round 20 (0.602, 0.612, 0.653 at Rounds 10, 15, 20). The number of Rounds is fixed in advance because the noise is calibrated to it.
- **Only label and quantity skew.** Real hospitals also differ in scanners and staining (feature skew), which the Dirichlet split does not model.
- **One image counts as one patient.** BloodMNIST has no patient IDs, so ε bounds each image, and a patient with k images is protected at about k·ε (see *Patient-level DP*).
- **What DP does not cover.** The metrics each Hospital reports (number of images, loss, accuracy on its held-out images) are sent without noise, and the Server evaluates on the official test set, which a real Server would not hold. Opacus's cryptographically secure random generator was off, which is standard for research but not for production.
- **Runs are not bit-for-bit reproducible.** Hospital replies arrive in a different order each run, which changes floating-point sums. Single-run differences of about 0.01 are noise, which is why every number is a 3-seed mean.

## Next steps

- **Pretrained features, private fine-tuning.** Freeze a feature extractor pretrained on public images and train only the final layers with DP-SGD. [Tramèr & Boneh (2021)](#ref-tramer2021) show this beats training from scratch by a wide margin at low ε, and in a federation it also shrinks every message to the size of the trained layers.
- **Fairness to the minority Hospital.** Try aggregation that protects rare classes, per-Hospital personalisation (a shared backbone with local heads), or a small shared public reference set, and measure Hospital C and monocyte recall directly.
- **Secure aggregation.** Measure SecAgg+ overhead on Flower's legacy API, or adopt it in the Message API once Flower ports it.
- **Across machines.** Run the Deployment with the Hospitals on separate machines (a certificate for the Server's real address, Hospital keys generated on each Hospital and only the public half sent to the Server), and measure wire bytes and per-Hospital energy.

## Project layout

```
src/fedmed/
  data.py           BloodMNIST loading, Hospital split (Dirichlet / IID), per-Hospital hold-out
  model.py          the CNN
  training.py       one epoch of (DP-)SGD, FedProx term, evaluation incl. per-class recall
  privacy.py        noise calibration, DP-SGD wrapping, Privacy accountant persistence
  federation/       Flower ServerApp and ClientApp, validated run settings, Communication volume
                    metering and float16 updates, the `flwr run` launcher, the TLS Deployment
                    (deploy.py) and its certificates and Hospital keys (certs.py)
  baselines.py      Centralized and Local-only baselines
  energy.py         CodeCarbon measurement and CO2 per country
  results.py        the validated results-file format (Pydantic) and run selection
  sweep.py          the experiment grid
  plots.py          figures
  tables.py         the README's markdown tables
  logs.py           logging setup (CLI to stderr; the Server through Flower's log stream)
  cli.py            fedmed baselines | sweep | plots | certs | deploy
docs/adr/           architecture decision records
docs/figures/       generated figures and tables
docs/diagrams/      architecture and Round diagrams (HTML source + PNG)
tests/              pytest suite
```

## Data and citations

BloodMNIST is licensed CC BY 4.0. The dataset is downloaded at runtime and never committed. If you use these results, please cite the data:

- Yang<a id="ref-yang2023"></a>, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., Ni, B. [*MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification.*](https://doi.org/10.1038/s41597-022-01721-8) Scientific Data (2023).
- Acevedo<a id="ref-acevedo2020"></a>, A., Merino, A., Alférez, S., Molina, Á., Boldú, L., Rodellar, J. [*A dataset of microscopic peripheral blood cell images for development of automatic recognition systems.*](https://doi.org/10.1016/j.dib.2020.105474) Data in Brief 30, 105474 (2020).

Methods and tools:

- McMahan<a id="ref-mcmahan2017"></a>, B. et al. [*Communication-Efficient Learning of Deep Networks from Decentralized Data.*](https://arxiv.org/abs/1602.05629) AISTATS 2017. (FedAvg)
- Li<a id="ref-li2020"></a>, T. et al. [*Federated Optimization in Heterogeneous Networks.*](https://arxiv.org/abs/1812.06127) MLSys 2020. (FedProx)
- Hsu<a id="ref-hsu2019"></a>, T.-M. H., Qi, H., Brown, M. [*Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification.*](https://arxiv.org/abs/1909.06335) arXiv (2019). (Dirichlet split)
- Abadi<a id="ref-abadi2016"></a>, M. et al. [*Deep Learning with Differential Privacy.*](https://arxiv.org/abs/1607.00133) CCS 2016. (DP-SGD)
- Papernot<a id="ref-papernot2021"></a>, N., Thakurta, A., Song, S., Chien, S., Erlingsson, Ú. [*Tempered Sigmoid Activations for Deep Learning with Differential Privacy.*](https://arxiv.org/abs/2007.14191) AAAI 2021. (model architecture)
- Tramèr<a id="ref-tramer2021"></a>, F., Boneh, D. [*Differentially Private Learning Needs Better Features (or Much More Data).*](https://arxiv.org/abs/2011.11660) ICLR 2021.
- Bagdasaryan<a id="ref-bagdasaryan2019"></a>, E., Poursaeed, O., Shmatikov, V. [*Differential Privacy Has Disparate Impact on Model Accuracy.*](https://arxiv.org/abs/1905.12101) NeurIPS 2019.
- Zhu<a id="ref-zhu2019"></a>, L., Liu, Z., Han, S. [*Deep Leakage from Gradients.*](https://arxiv.org/abs/1906.08935) NeurIPS 2019.
- Bonawitz<a id="ref-bonawitz2017"></a>, K. et al. [*Practical Secure Aggregation for Privacy-Preserving Machine Learning.*](https://eprint.iacr.org/2017/281) CCS 2017.
- Bell<a id="ref-bell2020"></a>, J. H. et al. [*Secure Single-Server Aggregation with (Poly)Logarithmic Overhead.*](https://eprint.iacr.org/2020/704) CCS 2020. (SecAgg+)
- Beutel<a id="ref-beutel2020"></a>, D. J. et al. [*Flower: A Friendly Federated Learning Research Framework.*](https://arxiv.org/abs/2007.14390) arXiv (2020).
- Yousefpour<a id="ref-yousefpour2021"></a>, A. et al. [*Opacus: User-Friendly Differential Privacy Library in PyTorch.*](https://arxiv.org/abs/2109.12298) arXiv (2021).
- CodeCarbon, [github.com/mlco2/codecarbon](https://github.com/mlco2/codecarbon) (version 3.3).

## Licence

The code is released under the [MIT licence](LICENSE). The data keeps its own CC BY 4.0 licence.
