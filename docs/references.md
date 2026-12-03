# References

Grouped by what each one is used for in this project. The section
"Project anchors" is the original list from the README; the rest are the
sources for specific design decisions in the code, and each entry names the
file that depends on it.

## Project anchors

1. Wang, Li, Xie et al. (2025). *Federated Learning for Large-Scale Cloud
   Robotic Manipulation: Opportunities and Challenges.* arXiv:2507.17903.
   The problem statement: names the IoT trade-offs this project measures.
2. Shukor et al. (2025). *SmolVLA: A vision-language-action model for
   affordable and efficient robotics.* arXiv:2506.01844. The VLA policy
   (`src/policy/smolvla_wrapper.py`, `smolvla_client.py`).
3. Atreya et al. (2026). *COHORT: Hybrid RL for Collaborative Large DNN
   Inference on Multi-Robot Systems Under Real-Time Constraints.*
   arXiv:2603.10436. Closest prior work; M4 extends its split inference.
4. Doshi, Gao, Chen, Finn, Bohg (2026). *CHORUS: Decentralized
   Multi-Embodiment Collaboration with One VLA Policy.* arXiv:2606.12352.
   Comparison arm for M4.
5. Wang, Li, Xie et al. (2026). *Learning While Deploying: Fleet-Scale
   Reinforcement Learning for Generalist Robot Policies.* arXiv:2605.00416.
   Industrial-scale analogue.

## Federated learning

6. McMahan, Moore, Ramage, Hampson, Agüera y Arcas (2017).
   *Communication-Efficient Learning of Deep Networks from Decentralized
   Data.* AISTATS. arXiv:1602.05629. FedAvg (`src/federated/fedavg.py`).
7. Li, Sahu, Zaheer, Sanjabi, Talwalkar, Smith (2020). *Federated
   Optimization in Heterogeneous Networks.* MLSys. arXiv:1812.06127.
   FedProx (`src/federated/client.py`, `prox_mu`).
8. Hsu, Qi, Brown (2019). *Measuring the Effects of Non-Identical Data
   Distribution for Federated Visual Classification.* arXiv:1909.06335.
   Dirichlet(α) non-IID partitions (`src/fleet/heterogeneity.py`).
9. Kairouz, McMahan et al. (2021). *Advances and Open Problems in Federated
   Learning.* Foundations and Trends in ML. arXiv:1912.04977. Background,
   terminology, client drift.
10. Karimireddy, Kale, Mohri, Reddi, Stich, Suresh (2020). *SCAFFOLD:
    Stochastic Controlled Averaging for Federated Learning.* ICML.
    arXiv:1910.06378. Client-drift analysis behind the non-IID discussion.
11. Bonawitz et al. (2019). *Towards Federated Learning at Scale: System
    Design.* MLSys. arXiv:1902.01046. Real-world dropout and participation
    bias (`src/federated/dropout.py`).
12. Xie, Koyejo, Gupta (2019). *Asynchronous Federated Optimization.*
    arXiv:1903.03934. Polynomial staleness discount (1+τ)^−β
    (`src/federated/stale.py`).

## Communication compression

13. Lin, Han, Mao, Wang, Dally (2018). *Deep Gradient Compression.* ICLR.
    arXiv:1712.01887. Top-k sparsification with local accumulation
    (`src/federated/compress.py`).
14. Stich, Cordonnier, Jaggi (2018). *Sparsified SGD with Memory.* NeurIPS.
    arXiv:1809.07599. Why error feedback makes top-k converge.
15. Karimireddy, Rebjock, Stich, Jaggi (2019). *Error Feedback Fixes SignSGD
    and other Gradient Compression Schemes.* ICML. arXiv:1901.09847.
16. Alistarh, Grubic, Li, Tomioka, Vojnovic (2017). *QSGD:
    Communication-Efficient SGD via Gradient Quantization and Encoding.*
    NeurIPS. arXiv:1610.02132. Quantisation (`value_bits`).

## Imitation learning and policies

17. Ross, Gordon, Bagnell (2011). *A Reduction of Imitation Learning and
    Structured Prediction to No-Regret Online Learning.* AISTATS.
    arXiv:1011.0686. Compounding error in behaviour cloning.
18. Laskey, Lee, Fox, Dragan, Goldberg (2017). *DART: Noise Injection for
    Robust Imitation Learning.* CoRL. arXiv:1703.09327. Noisy execution,
    clean labels (`src/fleet/demos.py`).
19. Zhao, Kumar, Levine, Finn (2023). *Learning Fine-Grained Bimanual
    Manipulation with Low-Cost Hardware* (ACT). RSS. arXiv:2304.13705.
    Action chunking (`src/policy/mlp_policy.py`).
20. Mandlekar et al. (2021). *What Matters in Learning from Offline Human
    Demonstrations for Robot Manipulation* (robomimic). CoRL.
    arXiv:2108.03298. The "low_dim" observation convention
    (`src/policy/lowdim.py`).
21. Black et al. (2024). *π0: A Vision-Language-Action Flow Model for
    General Robot Control.* arXiv:2410.24164. The action-expert design
    SmolVLA follows.
22. Lipman, Chen, Ben-Hamu, Nickel, Le (2023). *Flow Matching for Generative
    Modeling.* ICLR. arXiv:2210.02747. SmolVLA's training objective.

## Simulation

23. Todorov, Erez, Tassa (2012). *MuJoCo: A physics engine for model-based
    control.* IROS.
24. Zhu et al. (2020). *robosuite: A Modular Simulation Framework and
    Benchmark for Robot Learning.* arXiv:2009.12293.

## Optimisation and networks

25. Kingma, Ba (2015). *Adam: A Method for Stochastic Optimization.* ICLR.
    arXiv:1412.6980.
26. Hendrycks, Gimpel (2016). *Gaussian Error Linear Units (GELUs).*
    arXiv:1606.08415.

## Statistics

27. Wilson (1927). *Probable inference, the law of succession, and
    statistical inference.* Journal of the American Statistical Association
    22(158):209–212. Wilson interval (`src/evaluate/stats.py`).
28. Agresti, Coull (1998). *Approximate is better than "exact" for interval
    estimation of binomial proportions.* The American Statistician
    52(2):119–126. Why Wilson over the normal approximation.
29. Efron (1979). *Bootstrap methods: another look at the jackknife.* Annals
    of Statistics 7(1):1–26. Bootstrap intervals over seeds.
