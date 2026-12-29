# Learning Machines — Series Plan

A thirteen-volume, self-study library of machine learning, from the first vector
to frontier-scale language models. Each volume is short (6–8 chapters, roughly
120–170 pages), self-contained enough to finish in a few weeks, and explicitly
built on the volumes before it. Chapters are the unit of progress: each ends
with a "What you now know" checklist and exercises with solutions.

```
            ┌──────────── FOUNDATIONS ────────────┐
            1 Linear Algebra   2 Calculus & Opt.   3 Probability & Info
                   └──────────────┬──────────────────┘
                         4 Learning from Data
                                  │
                         5 Neural Networks
                 ┌────────────────┼─────────────────┬───────────────┐
            6 Vision        7 Sequences &      9 Reinforcement   12 Systems
                              Attention           Learning         & Scale
                                  │                  │          (after 5; best after 8)
                         8 Large Language Models     │
                       ┌──────────┴──────────┐       │
              10 Generative Models   11 Post-training & Alignment
```

Directory per volume: `volNN-slug/` with `main.tex`, `PLAN.md`,
`chapters/chNN.tex`, `figures/` (+ `figures/src/*.py`).
Status of each volume lives in `README.md`.

Accent colours (the `\volaccent` hex in each `main.tex`):
1 `1A5276` · 2 `6C3483` · 3 `1E8449` · 4 `A93226` · 5 `283593` · 6 `AF601A` ·
7 `7B241C` · 8 `4A235A` · 9 `0E6251` · 10 `C2185B` · 11 `2E86C1` · 12 `424949`

---

## Volume 1 — Vectors, Matrices, and the Shape of Data
*Linear algebra as the language ML is written in. Geometry first, algebra second.*
Prerequisites: high-school algebra. Accent `1A5276`.

1. **Data Is Geometry** — why an image, a sentence, a customer are all points
   in a high-dimensional space; vectors as arrows and as lists; the "embedding"
   idea previewed (word vectors, king − man + woman). Curse/blessing of dimension
   teaser. Descartes, Grassmann, Gibbs/Heaviside.
2. **The Dot Product and Its Friends** — dot product as projection and
   similarity; norms (L1, L2, L∞) and their unit balls; cosine similarity;
   angles, orthogonality; Cauchy–Schwarz with intuition; distances. Why
   nearest-neighbour search and attention are both dot products.
3. **Matrices Are Machines** — matrix as linear map; columns as images of basis
   vectors; matrix–vector and matrix–matrix products four ways (row, column,
   outer-product, block); composition; rotations, shears, projections, scaling
   visualised on a grid; a neural-net layer as a matrix. Cayley, Sylvester.
4. **Solving, Inverting, and Least Squares** — linear systems, Gaussian
   elimination, rank, column space / null space (the four fundamental subspaces,
   Strang's picture); inverses and when they fail; determinants as volume
   scaling; least squares as projection onto the column space; normal equations
   derived geometrically. Gauss and Ceres (1801).
5. **Eigenvectors: The Directions That Survive** — eigen-equation with
   pictures; diagonalisation; repeated application (power iteration, PageRank
   story, Markov chains); symmetric matrices and the spectral theorem;
   positive-definite matrices and quadratic forms (ellipses); covariance matrices.
6. **The Singular Value Decomposition** — every matrix is rotate–stretch–rotate;
   derivation from eigen-decomposition of AᵀA; low-rank approximation
   (Eckart–Young) with image-compression visuals; pseudoinverse; condition number
   and numerical stability. Netflix Prize story.
7. **Finding Structure: PCA and Low-Rank Thinking** — PCA derived two ways
   (max variance, min reconstruction error); eigenfaces; choosing k (explained
   variance); whitening; limits of linear methods (manifolds teaser, t-SNE/UMAP
   mention); low rank in modern ML (LoRA, embeddings). Pearson 1901, Hotelling 1933.
8. **Tensors, Shapes, and Computing in Bulk** — tensors as n-d arrays (not the
   physicist's tensor, but say how they relate); batching; broadcasting rules;
   einsum notation; memory layout & why shapes matter; matrix calculus preview
   (gradients of xᵀAx, Ax) as a bridge to Vol 2; FLOP counting for matmul.

## Volume 2 — Change and Descent: Calculus and Optimization for Learning
*How things change, and how to roll downhill in a million dimensions.*
Prerequisites: Vol 1. Accent `6C3483`.

1. **The Derivative as a Local Linear Map** — limits only as much as needed;
   derivative as best linear approximation (zoom-in pictures); rules; Newton
   vs. Leibniz; numerical derivatives and their error.
2. **Many Variables: Partial Derivatives and the Gradient** — surfaces and
   contour plots; partial derivatives; gradient as steepest-ascent direction,
   perpendicular to contours (proof via directional derivative); Jacobian as the
   multivariable derivative; linearisation.
3. **The Chain Rule and Computational Graphs** — chain rule in 1D, then
   vector form as Jacobian products; computational graphs; forward vs.
   reverse-mode accumulation and why reverse mode wins for scalar losses (sets
   up backprop); matrix calculus identities with shape-checking discipline.
4. **Curvature: Taylor, Hessians, and Convexity** — second-order Taylor;
   Hessian; saddle points, minima, maxima in pictures; eigenvalues of the
   Hessian as curvature along directions; convex sets and functions; why convex
   = no bad local minima; Jensen's inequality.
5. **Gradient Descent and Its Dynamics** — the algorithm; learning-rate choice
   on a quadratic (exact analysis: convergence iff η < 2/λ_max); condition
   number and zig-zagging; momentum (heavy ball) and Nesterov with pictures;
   Newton's method and why it's rarely used at scale; line search. Cauchy 1847.
6. **Constraints and Lagrange Multipliers** — geometry of tangent level sets;
   Lagrangian; inequality constraints & KKT (intuitively); duality as lower
   bounds; examples (max entropy, projection onto a simplex) — sets up SVMs.
7. **Noisy Descent: Stochastic Optimization** — empirical risk as an average;
   minibatch gradients as unbiased noisy estimates; variance and batch size;
   Robbins–Monro 1951; learning-rate schedules; adaptive methods intro
   (AdaGrad, RMSProp, Adam) with the "per-parameter learning rate" intuition;
   implicit regularisation of noise (teaser). Loss-landscape visualisations.

## Volume 3 — Uncertainty: Probability, Statistics, and Information
*The mathematics of not knowing, and why every loss function is secretly a probability.*
Prerequisites: Vols 1–2. Accent `1E8449`.

1. **Probability as Bookkeeping for Belief** — sample spaces, events, axioms
   (Kolmogorov); frequentist vs. Bayesian readings; conditional probability;
   independence; the Monty Hall and base-rate traps; Pascal & Fermat.
2. **Random Variables and Their Summaries** — discrete/continuous, PMF/PDF/CDF;
   expectation (linearity!), variance, covariance, correlation; joint, marginal,
   conditional distributions; change of variables (Jacobian!); law of large
   numbers.
3. **A Zoo of Distributions** — Bernoulli, binomial, categorical, multinomial,
   Poisson, uniform, exponential, Beta, Dirichlet; exponential family as the
   unifying idea; conjugacy.
4. **The Gaussian, Everywhere** — 1D and multivariate; covariance ellipses;
   marginals and conditionals of Gaussians (derived, with pictures); central
   limit theorem (simulated); why Gaussians dominate; Gauss, de Moivre, Laplace.
5. **Bayes' Theorem and Inference** — prior, likelihood, posterior; sequential
   updating (coin-flip Beta posterior animation-as-strips); Bayesian vs.
   point estimates; predictive distributions; Bayes, Price, Laplace.
6. **Estimation: Maximum Likelihood and MAP** — likelihood principle; MLE for
   Bernoulli/Gaussian; log-likelihood; MLE ⇔ least squares under Gaussian noise;
   MAP ⇔ regularisation; bias & variance of estimators; Fisher (1922).
7. **Information Theory for Learning** — surprise, entropy (Shannon 1948);
   cross-entropy and why it's *the* classification loss; KL divergence (asymmetry
   pictured: mode-seeking vs mass-covering); mutual information; bits ↔ nats;
   compression = prediction (language-model perplexity preview).
8. **Sampling and Monte Carlo** — why we sample; inverse-CDF, rejection,
   importance sampling; Markov chain Monte Carlo (Metropolis 1953, Gibbs) with
   intuition; Monte Carlo estimates of expectations and their variance; the
   reparameterisation idea (preview of VAEs).

## Volume 4 — Learning from Data: The Classical Toolkit
*What it means to learn, and the methods that ruled before deep learning — still essential.*
Prerequisites: Vols 1–3. Accent `A93226`.

1. **What Does It Mean to Learn?** — supervised/unsupervised/RL; hypothesis
   class, loss, risk vs. empirical risk; train/validation/test; the i.i.d.
   assumption; nearest-neighbour as the simplest learner; inductive bias; Samuel
   (1959) and Mitchell's definition.
2. **Linear Regression, Three Ways** — geometric (projection), probabilistic
   (MLE), Bayesian (posterior over weights, predictive uncertainty bands);
   basis functions (polynomial fits); Galton and "regression to the mean".
3. **Overfitting, Bias–Variance, and Regularisation** — polynomial overfitting
   pictures; bias–variance decomposition derived; ridge & lasso (geometry of L1
   corners → sparsity); early stopping; cross-validation; double descent and
   benign overfitting (modern view).
4. **Classification: Drawing Boundaries** — decision theory; generative vs.
   discriminative; logistic regression from log-odds; softmax regression; cross-
   entropy loss derived; decision boundaries pictured; naive Bayes; calibration.
5. **Kernels, SVMs, and Gaussian Processes** — max-margin idea; hinge loss;
   dual & support vectors; kernel trick (feature maps you never compute);
   RBF kernel pictures; Gaussian processes as distributions over functions;
   Vapnik, Cortes; the 1990s–2000s kernel era.
6. **Trees, Forests, and Boosting** — decision trees (Gini/entropy splits);
   bagging & random forests (Breiman 2001); boosting & gradient boosting as
   functional gradient descent; XGBoost and why it still wins on tabular data.
7. **Finding Groups: Clustering, Mixtures, and EM** — k-means (Lloyd); Gaussian
   mixture models; the EM algorithm derived with the ELBO picture (sets up VAEs);
   latent-variable thinking; hierarchical clustering mention.
8. **Learning Theory and Honest Evaluation** — generalisation bounds intuition
   (VC dimension, PAC: Valiant 1984); no free lunch; metrics (precision/recall,
   ROC/AUC, calibration); data leakage, distribution shift; experimental hygiene.

## Volume 5 — Neural Networks: From Perceptrons to Deep Learning
*Building, training, and debugging the universal function approximator.*
Prerequisites: Vols 1–4. Accent `283593`.

1. **A Brief, Dramatic History of Artificial Neurons** — McCulloch & Pitts
   (1943), Hebb, Rosenblatt's Perceptron (1958) & the NYT hype, Minsky & Papert
   (1969) and XOR, AI winters, backprop's rediscovery (Rumelhart, Hinton,
   Williams 1986), LeCun's LeNet, the 2012 moment. Perceptron learning rule.
2. **Multilayer Networks and What They Can Represent** — layers, activations,
   forward pass in matrix form; XOR solved; universal approximation (Cybenko
   1989) with the "bumps" picture; depth vs. width; networks as learned feature
   extractors (space-folding visual).
3. **Backpropagation, Carefully** — backprop derived by hand on a tiny network,
   then in matrix form with shape checks; the four equations; gradient checking;
   computational cost (≈ 2× forward).
4. **Automatic Differentiation: Build Your Own** — reverse-mode autodiff from
   scratch (a ~100-line micrograd-style engine walk-through); tapes; how
   PyTorch's autograd works; vector–Jacobian products.
5. **Activations, Initialisation, and Signal Propagation** — sigmoid/tanh
   saturation; vanishing/exploding gradients; ReLU and friends (GELU, SiLU);
   Xavier/Glorot & He initialisation derived from variance preservation.
6. **Optimisers That Actually Train Networks** — SGD+momentum, RMSProp, Adam
   derived and visualised; bias correction; AdamW and decoupled weight decay;
   warmup and cosine schedules; batch size & learning-rate scaling.
7. **Normalisation and Regularisation** — batch norm (and the debate over why
   it works), layer norm, RMSNorm; dropout as ensemble; weight decay; data
   augmentation; residual connections preview; the loss landscape view.
8. **The Craft of Training** — a recipe (Karpathy's): overfit one batch,
   loss-curve diagnosis gallery, LR range test, debugging NaNs, monitoring
   gradient norms, reproducibility; a full worked MNIST training run narrated.

## Volume 6 — Seeing: Convolutional Networks and Computer Vision
*How machines learned to see, and what they see.*
Prerequisites: Vol 5. Accent `AF601A`.

1. **Images, Filters, and Convolution** — images as tensors; convolution and
   cross-correlation; hand-designed filters (edges, blur); Hubel & Wiesel's cat
   experiments; Fukushima's Neocognitron; translation equivariance.
2. **Anatomy of a Convolutional Network** — channels, stride, padding, pooling;
   receptive fields grow with depth (pictured); parameter counting; 1×1
   convolutions; output-size arithmetic drilled.
3. **The ImageNet Moment** — Fei-Fei Li and ImageNet; LeNet → AlexNet (2012:
   GPUs, ReLU, dropout) → VGG → GoogLeNet; what changed and why it mattered.
4. **Going Deeper: Residual Networks** — the degradation problem; ResNets
   (He et al. 2015) and the gradient highway; bottlenecks; batch norm in CNNs;
   EfficientNet scaling; ConvNeXt.
5. **What Do Networks See?** — feature visualisation, saliency, class activation
   maps, deep dream; adversarial examples (Szegedy 2013, FGSM); shortcut
   learning; texture vs. shape bias.
6. **Beyond Labels: Detection and Segmentation** — sliding windows → R-CNN →
   YOLO; anchors & non-max suppression; IoU; semantic segmentation with U-Net;
   transposed convolutions; Segment Anything.
7. **Vision Meets Transformers and Language** — transfer learning &
   fine-tuning; self-supervised learning (contrastive, SimCLR); Vision
   Transformers (patches as tokens); CLIP and the shared image–text space;
   preview of diffusion (Vol 10).

## Volume 7 — Sequences and Attention: From Word Vectors to the Transformer
*How machines learned to read, culminating in the architecture behind modern AI.*
Prerequisites: Vol 5. Accent `7B241C`.

1. **Words as Vectors** — one-hot's failure; distributional hypothesis (Firth
   1957: "you shall know a word by the company it keeps"); word2vec skip-gram
   & negative sampling derived; GloVe; analogies & bias in embeddings.
2. **Language Modelling Before Deep Learning** — Shannon's guessing game;
   n-gram models, smoothing; perplexity defined and interpreted; Bengio's neural
   LM (2003).
3. **Recurrent Neural Networks** — state as memory; unrolling; backprop through
   time; vanishing gradients in time (Hochreiter 1991); char-RNN generation
   examples; teacher forcing.
4. **Gated Memory: LSTMs and GRUs** — the LSTM cell (Hochreiter & Schmidhuber
   1997) drawn gate by gate; why the additive cell state helps gradients; GRU;
   bidirectional & stacked RNNs.
5. **Sequence to Sequence and the Birth of Attention** — encoder–decoder
   (Sutskever 2014); the bottleneck problem; Bahdanau attention (2014) as soft
   alignment, with alignment heatmaps; beam search.
6. **Attention Is All You Need** — self-attention as soft dictionary lookup;
   queries/keys/values derived from first principles; scaled dot-product
   (why √d); multi-head attention; the Transformer block; Vaswani et al. 2017.
7. **Inside the Transformer** — positional encodings (sinusoidal, learned,
   RoPE); causal masks; residual stream view; layer norm placement (pre/post);
   FFN as key–value memory; parameter & FLOP counts; complexity O(n²).
8. **Three Families: Encoders, Decoders, and Both** — BERT and masked LM; GPT
   and causal LM; T5 encoder–decoder; pretrain-then-finetune paradigm; why
   decoder-only won for generation.

## Volume 8 — Large Language Models: Pretraining at Scale
*What happens when you train a Transformer on the internet — and how it works inside.*
Prerequisites: Vols 3, 5, 7. Accent `4A235A`.

1. **Tokens: How Text Becomes Numbers** — characters vs. words vs. subwords;
   BPE algorithm walk-through; WordPiece, SentencePiece/unigram; tokenizer
   quirks (spelling, arithmetic, multilingual cost).
2. **The Pretraining Recipe** — next-token prediction as compression; data
   (Common Crawl, filtering, deduplication, mixtures, quality classifiers);
   the GPT lineage (GPT-1→2→3→4) and open models (LLaMA etc.).
3. **Scaling Laws** — power laws in loss vs. compute/data/params (Kaplan 2020);
   Chinchilla (Hoffmann 2022) and compute-optimal training; the C ≈ 6ND rule
   derived; over-training for inference; data constraints.
4. **Training a Giant Without It Falling Over** — mixed precision; LR warmup &
   schedules; loss spikes and their fixes; μP/hyperparameter transfer;
   checkpointing; what a training run looks like day to day.
5. **In-Context Learning and Emergence** — few-shot prompting (GPT-3); chain-
   of-thought; emergent abilities debate; ICL as implicit inference.
6. **Generating Text: Decoding and Inference** — greedy, beam, temperature,
   top-k, top-p; repetition; KV cache derived; speculative decoding; latency vs.
   throughput.
7. **Architecture Upgrades of the Modern Era** — RoPE & long context; GQA/MQA;
   SwiGLU; mixture of experts (routing, load balancing); state-space models &
   alternatives (Mamba) briefly.
8. **Looking Inside: Mechanistic Interpretability** — the residual stream as
   communication channel; induction heads; superposition and polysemantic
   neurons; sparse autoencoders and features; probing; circuits.

## Volume 9 — Reinforcement Learning: Learning by Doing
*Agents, rewards, and the road from tic-tac-toe to AlphaGo.*
Prerequisites: Vols 3, 5. Accent `0E6251`.

1. **Agents, Environments, and Rewards** — the RL loop; MDPs; returns &
   discounting; policies; Sutton & Barto; RL vs. supervised; reward hypothesis.
2. **Bandits and the Exploration Dilemma** — multi-armed bandits; ε-greedy,
   UCB, Thompson sampling; regret; A/B testing connection.
3. **Planning with Bellman** — value functions; Bellman equations derived;
   policy evaluation, policy iteration, value iteration (gridworld pictures);
   Bellman (1957) and the origin of "dynamic programming".
4. **Learning from Experience: TD and Q-Learning** — Monte Carlo vs. temporal
   difference; TD(0); SARSA vs. Q-learning (cliff-walking); Watkins 1989;
   TD-Gammon (Tesauro 1992).
5. **Deep Q-Networks** — function approximation; the deadly triad; DQN (Atari,
   2013/2015): replay buffers, target networks; double DQN, dueling, Rainbow.
6. **Policy Gradients and Actor–Critic** — REINFORCE derived (log-derivative
   trick); baselines & variance; advantage; actor–critic; trust regions; PPO's
   clipped objective (sets up RLHF in Vol 11).
7. **Search and Self-Play: AlphaGo to AlphaZero** — game trees, minimax; Monte
   Carlo tree search & UCT; AlphaGo (2016) and Move 37; AlphaZero & MuZero.
8. **Models of the World** — model-based RL; Dyna; world models; planning in
   latent space; offline RL; RL in the real world (robotics, sim-to-real).

## Volume 10 — Making Things: Generative Models
*How machines learned to imagine: from autoencoders to diffusion.*
Prerequisites: Vols 3, 5, 6 (7 helpful). Accent `C2185B`.

1. **The Generative Modelling Problem** — density estimation vs. sampling;
   latent variables; manifold hypothesis; the families at a glance (map figure);
   how to judge samples.
2. **Autoencoders and Variational Autoencoders** — autoencoders; latent spaces;
   VAE derived via the ELBO (Kingma & Welling 2013); reparameterisation trick;
   blurry samples explained; β-VAE; VQ-VAE.
3. **Generative Adversarial Networks** — the minimax game (Goodfellow 2014, the
   bar story); optimal discriminator & JS divergence; mode collapse; DCGAN,
   WGAN, StyleGAN; why GANs faded.
4. **Exact Likelihoods: Autoregressive Models and Flows** — PixelRNN/CNN,
   WaveNet; normalising flows and the change-of-variables formula (from Vol 3);
   coupling layers; trade-offs.
5. **Diffusion Models** — forward noising; reverse denoising; DDPM (Ho et al.
   2020) derived; the simple ε-prediction loss; sampling; Sohl-Dickstein 2015.
6. **Scores, SDEs, and Flow Matching** — score functions; Langevin dynamics;
   score matching; Song's SDE unification; probability-flow ODEs; DDIM; flow
   matching / rectified flow.
7. **Steering Generation: Conditioning and Guidance** — classifier and
   classifier-free guidance; latent diffusion (Stable Diffusion); text
   conditioning with cross-attention; ControlNet; video and audio.
8. **Judging Generators and the Road Ahead** — FID, IS, precision/recall for
   generators, human eval; memorisation; unifying view (VAEs ↔ diffusion ↔ AR).

## Volume 11 — From Predictor to Assistant: Post-Training and Alignment
*How a raw language model becomes a helpful, honest, reasoning assistant.*
Prerequisites: Vols 8, 9 (ch. 6). Accent `2E86C1`.

1. **The Base Model Problem** — what a base model does (continue documents);
   the InstructGPT story (2022); the three-stage pipeline; alignment goals
   (helpful, honest, harmless).
2. **Supervised Fine-Tuning** — instruction data; chat templates; loss masking;
   data quality over quantity (LIMA); parameter-efficient fine-tuning (LoRA
   derived, QLoRA).
3. **Learning from Preferences: Reward Models** — pairwise comparisons;
   Bradley–Terry model derived; reward-model training; reward hacking &
   Goodhart's law; Christiano et al. 2017.
4. **RLHF with PPO** — the KL-regularised objective and why the KL; PPO in the
   LLM setting (token-level MDP, value head); practical instabilities.
5. **Direct Preference Optimisation and Friends** — DPO derived from the
   KL-regularised optimum (Rafailov 2023); IPO, KTO; online vs. offline.
6. **AI Feedback and Constitutions** — RLAIF; Constitutional AI (2022);
   self-critique; scalable oversight ideas (debate, weak-to-strong).
7. **Reasoning Models** — chain-of-thought; RL with verifiable rewards; GRPO;
   test-time compute scaling; process vs. outcome reward models; o1/R1-era story.
8. **Measuring and Securing Behaviour** — benchmarks and contamination;
   LLM-as-judge; red-teaming, jailbreaks, refusals; evaluations for dangerous
   capabilities; interpretability for safety; open problems.

## Volume 12 — Machines That Learn at Scale: Systems and Efficiency
*The hardware and software that make modern ML possible.*
Prerequisites: Vols 1, 5, 7 (8 helpful). Accent `424949`.

1. **Why GPUs?** — CPUs vs GPUs; SIMT, warps, streaming multiprocessors; memory
   hierarchy (HBM, SRAM, registers); tensor cores; a short history (gaming →
   CUDA 2007 → AlexNet).
2. **The Roofline: Compute vs. Memory** — arithmetic intensity; roofline model;
   why matmuls are fast and elementwise ops are slow; kernel fusion.
3. **Numbers in Few Bits** — floating point formats (fp32, fp16, bf16, fp8);
   rounding & loss scaling; mixed precision training.
4. **Fitting the Model: Memory Arithmetic** — params, grads, optimizer states
   (the 16-bytes-per-parameter rule), activations; gradient checkpointing;
   offloading.
5. **Parallelism** — data parallel & all-reduce (ring); ZeRO / FSDP; tensor
   parallel (Megatron); pipeline parallel & bubbles; 3D parallelism; expert
   parallel; network topology.
6. **Fast Attention** — IO-aware attention; FlashAttention tiling and online
   softmax derived; paged attention; sequence parallelism.
7. **Serving Models** — inference economics; prefill vs. decode; continuous
   batching; KV-cache memory; quantisation (INT8/INT4, GPTQ, AWQ); speculative
   decoding revisited.
8. **Smaller, Cheaper, Faster** — distillation (Hinton 2015); pruning & the
   lottery ticket hypothesis; low-rank adapters; efficient architectures; the
   energy and cost of AI.
9. **ML Systems in Production: Architecture Patterns** — how industry actually
   runs models: the layers of a serving stack (gateway/router → orchestrator →
   inference server → engine → GPU); managed endpoints (SageMaker, Vertex AI,
   Azure ML), model-API platforms (Baseten, Modal, Replicate, Together,
   Fireworks, Bedrock), self-hosted engines (vLLM, SGLang, TensorRT-LLM, TGI,
   Triton, Ray Serve, KServe); a pattern catalogue — autoscaling and cold
   starts, queueing (Little's law), prefix/KV caching and cache-aware routing,
   semantic and exact response caches, multi-LoRA serving, model cascades and
   routers, disaggregated prefill/decode, batch vs online inference, RAG and
   vector stores, feature stores and the recommender two-tower funnel,
   shadow/canary/A-B rollout, observability and evals; cost-per-token
   arithmetic and build-vs-buy.

## Volume 13 — The Dark Arts: Deep Learning by Experiment
*Strange phenomena, folk wisdom, and how to predict what training will do.*
Prerequisites: Vols 2, 5, 7, 8 (Vol 9 for Ch 8; Vol 4 Ch 3 for Ch 7). Accent `9A6B12`.

A different kind of volume. The other books explain *why* things work; this one
is about what training actually *does*, much of which nobody fully understands.
It takes heavy inspiration from Stanford's CS 312 "Deep Learning Alchemy"
(Hashimoto & Kotha): knowledge of the maths is not enough, you build intuition
by running many small experiments, and **prediction is understanding**. Every
chapter is built around PREDICT FIRST boxes: a concrete experiment on the
volume's model organism (a tiny character-level GPT, `lab/organism.py`, trained
on this series' own text), a question with options, and a later WHAT ACTUALLY
HAPPENED box with a real plot from a run the author performed. Earlier volumes
told the clean story; this one revisits it and shows where it breaks (e.g. the
classical bias–variance picture vs the scaling era). Go deeper and weirder than
Vols 5 and 8, and forward/back-reference them rather than repeating them.

1. **Prediction Is Understanding** — the empiricist's stance; the model
   organism (meet it, its loss curve, what 2.4 nats/char means, samples);
   noise: seed-to-seed variance, how many seeds, data order vs init seed;
   sweeps on log grids, never trust an edge optimum; "is A better than B?"
   (tune each variant, confounds, compute-matched comparisons); a debugging
   ritual (initial loss = ln V, overfit one batch, gradient norms, the silent
   bugs); reading loss curves; how to write your own prediction question.
2. **The Learning Rate Is (Almost) Everything** — LR sweeps and the U (and
   the cliff on the right); sensitivity of each hyperparameter; batch size,
   gradient noise and the critical batch size; the noisy quadratic model
   (Zhang et al. 2019) as a toy that predicts all of this; warmup and why it
   helps; schedules: cosine, linear, constant, warmup–stable–decay and the
   cooldown plunge; scaling laws in miniature (fit loss vs params and vs
   data on the organism; Kaplan 2020, Chinchilla) and how optimal LR / batch
   shift with scale.
3. **Inside the Optimizer** — Adam's anatomy (β1, β2, ε and when each
   bites); Adam as sign descent with a dimmer; update RMS vs gradient norm;
   weight decay as a norm thermostat (equilibrium weight norm, effective
   rotation rate, decoupled vs L2); scale invariance from normalisation;
   width scaling and why the best LR drifts; µP and hyperparameter transfer
   (Tensor Programs V); orthogonalised updates (Muon) and what "the right
   norm for a weight matrix" means.
4. **Strange Landscapes** — linear interpolation from init to solution;
   mode connectivity and permutation symmetry; the river valley picture and
   why loss drops when the LR decays; saddle points (Dauphin 2014);
   sharpness, the 2/η limit and the edge of stability (Cohen 2021),
   self-stabilisation and central flows; catapults; flat vs sharp minima and
   SAM — and why the flatness story is contested.
5. **Keeping the Signal Alive** — signal propagation at initialisation
   (Schoenholz 2016), residual streams and why their norm grows; pre-norm vs
   post-norm (ResNet v2, Xiong 2020); residual scaling and depth;
   loss spikes and their causes (attention logit growth, entropy collapse,
   output logit drift, Adam ε/β2); fixes (QK-norm, z-loss, clipping,
   warmup); attention sinks and massive activations; widening the residual
   stream (hyper-connections, mHC) as a frontier.
6. **What Architectures Can Really Do** — time mixing compared: RNN/LSTM
   (Pascanu 2013), attention, linear attention, state-space and delta-rule
   models (DeltaNet) on associative-recall and copying tasks; depth vs
   width at matched parameters (Telgarsky 2016, Hanin & Rolnick 2019);
   theoretical vs realised expressivity (trained networks use far fewer
   linear regions than they could); the softmax bottleneck; shortcuts vs
   algorithms (Transformers learn shortcuts to automata) and length
   generalisation failures.
7. **Generalisation Gets Weird** — surprises in high-dimensional least
   squares: double descent, benign overfitting, when ridge helps and when
   the optimal ridge is negative; grokking; repeated data (how many epochs
   before it hurts, Muennighoff 2023); data-limited regimes and what to do
   with infinite compute (ensembling, heavy regularisation, distillation);
   scaling laws for transfer and fine-tuning; memorisation.
8. **The Dark Arts of Reinforcement Learning** — what changes when the
   model collects its own data: high-variance gradients and baselines;
   seeds and collapsed runs; entropy collapse and exploration; sampler/
   learner mismatch (off-policy drift, importance ratios); proxy vs true
   reward and reward hacking (Pan 2022; Gao 2022 over-optimisation curves);
   why RL results need 3+ seeds and their spread shown. Experiments on
   small bandits and gridworlds in JAX/NumPy.
