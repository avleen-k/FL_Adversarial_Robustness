# Adversarial Robustness in Federated Learning (PyTorch)
An empirical PyTorch benchmark evaluating **untargeted poisoning** and **targeted backdoor attacks** against **norm-based Byzantine-resilient defenses** in Federated Learning (FL) using Non-IID data distributions on CIFAR-10.

## Threat Model & Experimental Setup

* **System Architecture:** Cross-silo / cross-device Federated Learning with N = 10 clients collaboratively training a 2-layer CNN (`Conv2d` + `BatchNorm` + `Dropout` + `Linear`) on CIFAR-10 under tunable data heterogeneity (`iid_rate` \(\in [0, 1]\)).
* **Adversary Capabilities:**
  * Controls f = 2 out of 10 clients (20% malicious ratio) with full white-box access to local training data, local gradients, and the received global model state.
  * **Untargeted Attacks:** Random Label Flipping (data-level corruption) and Sign-Flipping (gradient/weight-level perturbation).
  * **Targeted Backdoor Attacks:** Pixel-pattern patch trigger (5 × 5 red corner square at Poisoning Data Rate PDR = 0.5) combined with **Model Replacement Scaling** (γ = 5.0, Bagdasaryan et al.) to amplify poisoned updates during `FedAvg` aggregation.
* **Defender Assumptions:** The central server inspects client model updates (\(\Delta w_i = w_i^{(t)} - w^{(t)}\)) without accessing raw client datasets, applying **Dynamic Median L₂-Norm Clipping** to bound anomalous update magnitudes prior to averaging.


