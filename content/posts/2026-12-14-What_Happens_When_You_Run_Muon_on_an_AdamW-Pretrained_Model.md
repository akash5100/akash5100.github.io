---
title: What Happens When You Run Muon on an AdamW-Pretrained Model?
date: 2026-12-14
draft: false
tags:
  - deeplearning
  - optimizer
  - catastrophic-forgetting
  - training-dynamics
  - research
math: true
ShowToc: true
TocOpen: false
---

When an [AdamW](https://arxiv.org/abs/1711.05101) pre-trained model is fine-tuned with [Muon](https://kellerjordan.github.io/posts/muon/), the two optimizers update weights using different geometries. Even though Muon can learn well on the downstream task, the optimizer's update (using different geometry) step mismatch causes a sharp increase in pre-training loss. The knowledge of the fine-tuning downstream task is not added cleanly, but the weight updates overwrite those pre-trained network connections too much and hence the increase in pre-training loss and decrease in the fine-tuning loss.

Because an AdamW optimization step scales per parameter **variance** (diagonal) and ignores off-diagonal correlation (**covariance**), the gradient direction of those updates stays concentrated along those few dominant directions, And even after few hundred to thousands of those uneven steps plus weight decay, the pre-trained weights matrix $W_0$ itself (broken down using SVD) - ends up with a skewed singular value spectrum, which means most of its energy sits at the top singular direction, while the tail direction stays small or starved.

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/file-20261215133637150.png" alt="Illustrative singular value decay: skewed vs. flat spectrum" style="max-width: 100%; height: auto;">
  <figcaption><em>Illustrative example:</em> a skewed (ill-conditioned) singular value spectrum concentrates energy in a few dominant modes while starving the tail, whereas a flat spectrum distributes energy evenly.</figcaption>
</figure>

Muon does not do this. Muon pushes all directions equally.

The prior work ([LASER](https://arxiv.org/abs/2312.13558), [PiSSA](https://arxiv.org/abs/2404.02948)) already shows that the core pre-trained knowledge sits in the top singular directions. Even if the tail does not hold that pretrained knowledge, before running the experiment, my intuition was that fine-tuning AdamW pre-trained weights $W_0$ with Muon shocks those starved tail directions. This breaks the circuits which AdamW might have created across the layers during pre-trained phase and we see large loss ($L_\text{PT}$) in the pre-trained corpus, in comparison to the $W_0$ fine-tuned using AdamW (or similar diagonal [AdaGrad](https://jmlr.org/papers/v12/duchi11a.html)'s lineage) optimizers which starves those tails.

So when we post-train an Adam/AdamW (diagonal AdaGrad lineage) pre-trained checkpoint $W_0$ using Muon, because Adam starves those quiet directions, updating them breaks the pretrained circuits more compared to when those quiet directions experience similar geometric update using similar optimization methods. I wanted to test if we make Muon **not** change those starved tail directions, catastrophic forgetting should be less compared to normal finetuning at the same downstream loss ($L_\text{PT}$ should remain less compared to full Muon). To test this with a simple symmetric, we can just put an equal rank 50/50 split where we do Top 50%, Bottom 50% and Random 50%.

Earlier studies showed that the Adam-to-Muon optimizer mismatch happens because the two optimizers have different implicit biases, Qu et al. ([2026](https://arxiv.org/abs/2605.10468)) showed that, switching optimizer makes the model much more sensitive to update strength, causing the stronger updates to disrupt the pretrained knowledge and worsen catastrophic forgetting. They restricted the updates using standard LoRA (LoRA-Muon), freezing $W_0$ and capping update rank so Muon could match or beat LoRA-Adam.

Similarly, Li et al. ([2026](https://arxiv.org/abs/2611.03633)) showed that at larger pretraining scales, AdamW-pretrained models dominate the learning–forgetting frontier, and fine-tuning them with AdamW still outperforms the full-parameter Muon.

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/file-20261215175629336.png" alt="" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 1.</strong> Fine-tuning loss vs. forgetting across pretraining scales (1.2B to 76.8B tokens) for AdamW vs. Muon. (Image source: Fig. 15 in <a href="https://arxiv.org/abs/2611.03633">Li et al., 2026</a>)</figcaption>
</figure>

Together, both papers establish that full-parameter Muon hurts forgetting on AdamW-pretrained models, but neither isolates which singular subspace of $W_0$ actually drives that forgetting.

In the existing papers I read, there are two kinds of research directions: one is using PEFT tricks (PiSSA, MiLoRA, MiCA, OPLoRA), and the other is fixing the optimizer itself (Muon-OGD).

PiSSA ([Meng et al., 2024](https://arxiv.org/abs/2404.02948)) uses an initialization trick with the SVD of $W_0$ instead of starting from random weights. It gives A and B a non-zero starting point aligned with $W_0$ at step 0. In PiSSA, they take the top-r singular components for A and B, and subtract them out of $W_0$ to make the frozen residual. That is what keeps the initial model output unchanged at step 0. PiSSA only measured single-task convergence and accuracy, not catastrophic forgetting and also during the optimization step, they did not constrain the adapters A and B during training. So updates can drift out of that top-r subspace.

MiLoRA ([Wang et al., 2024](https://arxiv.org/abs/2406.09044)) is the exact opposite of PiSSA. It initializes A and B with the bottom-r **minor** singular components of $W_0$ so the top components stay in the frozen residual. Similar to PiSSA, they did not constrain A and B during training, so during optimization the updates can drift out of that minor subspace.

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/file-20261215184641645.png" alt="" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 2.</strong> GSM8K and MATH accuracy comparing LoRA, PiSSA, and MiLoRA. (Image source: Table 2 in <a href="https://arxiv.org/abs/2406.09044">Wang et al., 2024</a>)</figcaption>
</figure>

In MiCA ([Rüdiger & Raschka, 2026](https://arxiv.org/abs/2604.01694)), setting aside the instruct-delta weight addition at the end, the core idea is straightforward. They take the SVD of each pre-trained attention weight matrix (`q_proj`, `v_proj`), initialize B to the bottom minor-$r$ singular vectors and freeze B so the adaptation is permanently locked to those directions and cannot drift back toward the dominant ones. And then initialize A = 0 (so $\Delta W = \frac{\alpha}{r}BA = 0$ at step 0) and train only A. This forces every output update into those minor-r left singular directions. They showed locking updates to minor-r gained more new knowledge (75.63%) than locking to major-r (74.21%) or random-r (73.75%). Although they only tested small ranks on attention layers and didn't report forgetting.

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/file-20261215191646146.png" alt="" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 3.</strong> BLOGS-MC accuracy comparing frozen minor-<i>r</i> (MiCA), major-<i>r</i>, and random-<i>r</i> adaptation. (Image source: Table 3 in <a href="https://arxiv.org/abs/2604.01694">Rüdiger &amp; Raschka, 2026</a>)</figcaption>
</figure>

OPLoRA ([Xiong & Xie, 2025](https://arxiv.org/abs/2510.13003)) fixes the subspace-drift problem of init-only methods (PiSSA, MiLoRA) and the one-sided loophole of left-only constraints (like MiCA) without touching the optimizer (standard AdamW, `WD = 0.0`) or subtracting $W_{\text{res}}$ from $W_0$. Instead, they apply double-sided orthogonal projection directly to the LoRA update ($\Delta W = P_L B A P_R$) using two frozen projectors:

$P_L = I - U_k U_k^\top$ on the output side and
$P_R = I - V_k V_k^\top$ on the input side.

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/file-20261215200334819.png" alt="" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 4.</strong> Subspace alignment ($\rho_k$) with top-<i>k</i> singular directions across LoRA variants, showing OPLoRA keeping updates orthogonal to the top-<i>k</i> subspace. (Image source: Fig. 2 in <a href="https://arxiv.org/abs/2510.13003">Xiong &amp; Xie, 2025</a>)</figcaption>
</figure>

Muon-OGD ([Lu et al., 2026](https://arxiv.org/abs/2605.08949)) moved away from PEFT and put anti-forgetting guardrails directly inside full fine-tuning with Muon, though a few confounders remain for our question:

- They never tested plain unconstrained Muon as a baseline.
- Just like OPLoRA, they never ran a bottom-$k$ or random-$k$ control to prove top-$k$ is actually worth saving.
- Muon-OGD only updates the 2D attention matrices (`q`, `k`, `v`, `o`) while an AdamW branch updates the MLP and remaining layers—and on decoder-only Qwen2.5-1.5B, Muon's step size (`1e-6`) is set 50x lower than the AdamW branch (`5e-5`), meaning AdamW still carries most of the non-attention plastic updates.

So you cannot tell how much of the gain comes from muon itself versus the anti-forgetting loop and how much Muon helped or just LR artifact.

It turned out the exact opposite happened: freezing the top 50% and updating only the bottom 50% had the lowest forgetting, beating both Top-50% and Random-50%. Moreover, even though Bottom-50% beat Top-50%, Random-50%, and Full-Muon at fixed learning rates, on the actual learning–forgetting Pareto frontier it still failed to beat simply lowering plain unconstrained Full-Muon's learning rate.

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/blog_hero_summary.png" alt="Headline findings: fixed-LR forgetting across subspaces and pure-2D Pareto frontier" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 5.</strong> Headline results: (a) pure-2D forgetting across subspaces at fixed LRs; (b) pure-2D learning-forgetting Pareto frontier.</figcaption>
</figure>

## Experimental Setup: Pythia-160M and the Embedding Confounder

To test this, I needed a model which is pre-trained on AdamW and where the pre-training data is also open. I chose [EleutherAI/pythia-160m](https://huggingface.co/EleutherAI/pythia-160m) for that because we know it was pre-trained on [The Pile](https://huggingface.co/datasets/EleutherAI/pile), which also has an open subset ([monology/pile-uncopyrighted](https://huggingface.co/datasets/monology/pile-uncopyrighted)) I could use to measure the pre-training loss ($L_\text{PT}$) and benchmark on first. I also followed Li et al. ([2026](https://arxiv.org/abs/2611.03633))'s setup of 20 million tokens on GSM8K (305 steps, `WD = 0.0`) as my fine-tuning dataset to check the learning-forgetting plots.

I did not land on GSM8K directly. I originally planned for FineMath and then StackMathQA, but I changed those because I came to know that **The Pile** already had too many arXiv papers, so that fine-tuning was not actually steering much as a CPT objective. I changed it to GSM8K following Li et al. ([2026](https://arxiv.org/abs/2611.03633)) because GSM8K is a QA-structured dataset, still using the CPT's loss objective, with no prompt masking.

I used LAMBADA (OpenAI), SciQ, PIQA, and ARC-Easy as zero-shot benchmarks because Pythia-160M actually gets non-random scores on them.

I planned two different stages in the experiment. The first one uses Pythia to reproduce the learning-forgetting curve which we get when we fine-tune it with AdamW and Muon across different LR on GSM8K and stage two runs the 50-50 subspace split with updated muon optimizer for ablations.

Running AdamW and Muon on different LRs, I needed to match the LR scale first, so before comparing standard AdamW and Muon on the 20M token GSM8K sweep, I switched Muon from its default aspect-ratio scaling to Kimi's Moonlight `0.2 * sqrt(max(m, n))` RMS matching ([Liu et al., 2025](https://arxiv.org/abs/2502.16982), also used in [Qu et al., 2026](https://arxiv.org/abs/2605.10468) Appendix B) so Muon and AdamW have matched update RMS and live on the same LR scale.

The strange thing is, even with the matched LR scale, running standard AdamW and Muon did not reproduce Li et al. ([2026](https://arxiv.org/abs/2611.03633)). On end-to-end pretraining loss ($L_\text{PT}$) Muon was still better than standard AdamW. Inspecting the trained checkpoints ($\Delta W = W_\text{final} - W_0$), Pythia has untied input embeddings and output head which together make up 47.6% of all parameters alone. Muon only updates the 48 hidden-layer 2D matrices, while its helper AdamW updates embeddings and 1D parameters at a lower LR (0.25x). Standard AdamW hit the entire 47.6% embedding block with a full 1x LR, causing most of the forgetting and making Muon look better.

To make a fair comparison of 2D hidden layers learning-forgetting, I added a "Split-LR AdamW" control, AdamW on the 48 hidden 2D matrices at the main LR and the exact same 0.25x on the embeddings and 1D parameters. Once both optimizers had the same brakes, AdamW cleanly matched and beat Muon again, reproducing the paper. See Figure 6 (b) for the clear difference visible for AdamW's Standard (Unified / Unif) vs Split vs Muon, the purple (Embedding 1D only) have higher $\Delta L_{PT}$. 

| Optimizers     | LR sweeps                            |
| -------------- | ------------------------------------ |
| AdamW          | `3e-6, 1e-5, 3e-5, 1e-4`             |
| Muon           | `1e-5, 3e-5, 5e-5, 7e-5, 1e-4, 3e-4` |
| Split-LR AdamW | `1e-5, 3e-5, 5e-5`                   |
 

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/blog_stage1_confounder.png" alt="Stage 1 end-to-end frontier and embedding vs hidden 2D forgetting breakdown" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 6.</strong> Stage 1: (a) end-to-end frontier before and after Split-LR AdamW; (b) forgetting split between embeddings/1D and hidden 2D layers.</figcaption>
</figure>

So the Muon holds up to 5e-5 but collapses sharply on the higher LRs. The split-LR AdamW performs well and checking the SVD on the $\Delta W$ confirms that AdamW updates stayed low-rank with high singular values at the top and a sharp drop at the bottom, while the Muon updates stay high-rank and spread roughly equally across the spectrum.

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/gsm8k_cigar_vs_sphere.png" alt="Singular value spectrum of Delta W for AdamW vs Muon across module families" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 7.</strong> Normalized singular value spectrum of $\Delta W$ across the four hidden layer families (AdamW vs. Muon).</figcaption>
</figure>


## Designing SubspaceMuon

What I wanted to do inside Muon, without adding any extra hyperparameters, and I already decided to keep it simple Top 50%, Bottom 50% and Random 50%. On top of that I did not want to have any kind of masking, which would be "hacky". Therefore the right way is to block those directions before the Newton-Schulz operation.

**Original Muon:**

$$
\begin{align*}
&\text{Momentum:} && B_t = \mu B_{t-1} + (1-\mu)\, G_t \\
&\text{Orthogonalize:} && O_t = \mathrm{NS5}(B_t) \\
&\text{Update:} && \theta_t = \theta_{t-1} - \eta\, O_t
\end{align*}
$$

**Subspace Muon:**

$$
\begin{align*}
&\text{SVD (once, at init):} && W_0 = U \Sigma V^\top \\
&\text{Basis:} && Q = \begin{cases} V_{:,\,\mathcal{I}} & \text{tall/square } (m \ge n) \\ U_{:,\,\mathcal{I}} & \text{wide } (m < n) \end{cases} \in \mathbb{R}^{768 \times 384} \\
&\text{Index set:} && \mathcal{I} = \text{top } \{1..384\},\ \text{bottom } \{385..768\},\ \text{or random } 384 \\
&\text{Frozen:} && Q \text{ fixed for all } t
\end{align*}
$$

$$
\begin{align*}
&\text{Momentum:} && B_t = \mu B_{t-1} + (1-\mu)\, G_t \\
&\text{Orthogonalize + lift:} && \Delta_t = \begin{cases} \mathrm{NS5}(B_t Q)\, Q^\top & m \ge n \\ Q\, \mathrm{NS5}(Q^\top B_t) & m < n \end{cases} \\
&\text{Update:} && \theta_t = \theta_{t-1} - \eta\, \Delta_t
\end{align*}
$$

Muon-OGD only blocks a tiny corner where the top-k input meets the top-k output space. Initially I run the SVD on pre-trained weights, slice the 384 allowed singular vectors into a matrix Q and freeze Q during training and at every update step, we rotate the momentum `m` into that frozen Q, run NS5 on those 384 dimensions and rotate out. I also intentionally locked weight decay to 0 so weight decay doesn't shrink the frozen half.

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/file-20261230104612818.png" alt="" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 8.</strong> What Bot-50% blocks, in $W_0$'s SVD coordinates: (A) tall MLP Up is fenced on the input side, (B) wide MLP Down on the output side, and (C) square attn.out on the input side, same as tall. Grey is blocked, white is updated, light grey is the unranked long side, and the orange hatch is the one-sided trade-off the free side leaves open.</figcaption>
</figure>


The hidden layers in Pythia 160M have a short side of 768. Three-fourths of the layer types, QKV (2304, 768), Attn out (768, 768) and MLP Up (3072, 768), are tall or square, so with 768 on the input side, we rotate from the right (`m @ Q`), run NS5 and then rotate back with `@ Q.T`. Only MLP Down, which is wide (768, 3072), has 768 on the output side, so there we rotate from the left `Q.T @ m`, run NS5 and then rotate back with `Q @`.

OPLoRA blocks inputs and outputs at once, which works only when we have to limit it to small top-k. But when I wanted to do 50% of those rectangular 3072 x 768 MLP layers, top and bottom 50% don't get equal space anymore. Blocking only the short 768 side keeps top-50%, bottom-50% and random-50% equal in all 48 layers. And this is the clear tradeoff, it's one-sided, not two-sided (unlike OPLoRA) (Fig. 8).

And to verify this, I checked and plotted $\Delta W$ across all 9 runs (Fig. 9):

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/file-20261216144013819.png" alt="" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 9.</strong> Subspace isolation check across all 9 runs: (a) 100% update energy stays in the intended subspace (49.8% / 50.2% for Rand-50%); (b) mean update stable rank (~136.5–141.8) and displacement remain matched.</figcaption>
</figure>

## I Had It Backwards

The opposite happened, previously I thought that *freezing the bottom-50%* so *not touching the starved tail*, can reduce the catastrophic forgetting but really the opposite happened, and therefore, writing this part is so confusing to me because my brain already lives in the state that *freeze the top* and update the bottom-only is obviously correct. And practically that is what all the papers mentioned above tried to do!

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/stage2_dose_response.png" alt="Stage 2 pure-2D forgetting and downstream learning across subspaces" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 10.</strong> Stage 2 pure-2D forgetting and GSM8K downstream loss across Bot-50%, Rand-50%, and Top-50% at 5e-5, 7e-5, and 1e-4.</figcaption>
</figure>

$\Delta L_{\text{PT}} = L_{\text{PT}}(\text{final}) - L_{\text{PT}}(W_0)$  

$\Delta L_{PT}$ tells how much the Pile's pretraining loss went up, compared to the base pretrained model $W_0$ , $\downarrow$  tells lower is better. 

The **Pure 2D (Hidden Full)** uses a post hoc *model grafting* ([Panigrahi et al., 2023](https://arxiv.org/abs/2302.06600); [Ilharco et al., 2023](https://arxiv.org/abs/2212.04089)). At eval time, we keep the fine tuned 2D weights. And reset the embedding and 1D parameters back to $W_0$ with no retraining, because short fine-tuning stays anchored to $W_0$ And this can help us isolate the forgetting caused only by the 48 hidden 2D matrices without breaking the alignment.

Figure 10 (a) for $L_{PT}$ low means better retaining the pretrained knowledge and (b) for $L_{FT}$  low means better downstream task learning -- shows from the experiments of bot-50%, top-50% and rand-50%, across different LR's and the horizontal line shows full Muon fine-tuning. The Bot-50% has the lowest forgetting at every single LR (1e-4, 7e-5, 5e-5). 

At 5e-5, Rand-50% is jumping up above both the Bot-50% and Top-50%, see Figure 12 (b) on more diagnosis on this (which i think shows the reason).

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/stage2_mechanism_strip.png" alt="Stage 2 gradient norm stability and embedding confounder isolation" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 11.</strong> Stage 2 training gradient norm trajectory and embedding vs. hidden-2D forgetting breakdown at 7e-5 and 1e-4.</figcaption>
</figure>

The figure 11 (a) shows the gradient norms at every step, and figure 11 (b) breaks pretraining forgetting ($\Delta L_{PT}$) into two separate pieces, the damage from embeddings/1d weights (purple) and damage from 48 hidden 2D layers (green).

figure 11 (b) makes two simple points:
- Purple Embeddings/1D params add constant background noise, they are constant because they share same lower LR (0.25x)
- Green 2D hidden layers shows a clear trend, the forgetting climbs in the exact same order for the LR `7e-5` and `1e-4` (Bot-50% < Rand-50% < Top-50% < Full). At 7e-5 bottom 50 happened to pick up extra forgetting in its embedding from the helper AdamW compared to rand-50% and if we only picked or checked the total model loss that extra embedding forgetting would hide the bot-50%'s advantage. So resetting the embedding back to $W_0$ removes the Muon's helper AdamW's effect so that we can only see what muon did to the 2D layers.

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/blog_stage2_5e5_dynamics.png" alt="Step-by-step pretraining loss and gradient norm dynamics at 5e-5" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 12.</strong> Step-by-step dynamics at 5e-5 showing Rand-50%'s elevated gradient norm (~156–237) and higher pretraining loss.</figcaption>
</figure>

Figure 12 (a) shows that the bottom-50% and the top-50% at the same LR **5e-5**, the bottom-50% has lower forgetting than the top-50% (CPT style validation loss $L_{PT}$ on Pile's subset) and the random-50% clearly has more forgetting than the both top-50% and bot-50%.

Figure 12 (b) shows that the top-50% settles quickly in the gradient norm, the random-50% likely not/never settles and the bottom-50% spiked and then settles down close to top-50%.


## So, Is Protecting the Top 10% Enough?

So after bot-50% performed better than rand/top 50%, the next immediate and obvious question was "Oh if we want to change only those bot 50%, why don't we give more degree of freedom?" which means, what if we preserve only the top-10% and let muon change all the bot-90%? And I expected that it should be better at learning than bot-50%.

But strangely it increased the pretrained knowledge forgetting close to full muon setup, see Figure 13 (b), the downstream learning loss, didn't change much.

<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/blog_stage2_90pct_control.png" alt="Top-10% control at 7e-5 comparing Bot-90%, Top-90%, Full-Muon, and 50% splits" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 13.</strong> Top-10% control at 7e-5: freezing only the top 10% (Bot-90%) captures just 7.8% of Bot-50%'s pure-2D forgetting reduction.</figcaption>
</figure>
Figure 13 (a & b) shows the Top-90% and Bot-90% plots against Top-50% and Bot-50%


## Forgetting vs. Learning: The Trade-off Curve
<figure style="text-align: center;">
  <img src="../../assets/2026-12-14-What_Happens_When_You_Run_Muon_on_an_AdamW-Pretrained_Model/stage2_zoomed_hidden_frontier.png" alt="Zoomed pure-2D hidden Pareto frontier across all optimizers and subspace splits" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. 14.</strong> Zoomed pure-2D learning-forgetting Pareto frontier (50% splits, 90% controls, Full-Muon, and Split-LR AdamW).</figcaption>
</figure>
Figure 14, Bottom left is the best where the pretrained loss ($L_{PT}$) and finetuning loss ($L_{FT}$) both are low.

I ran this subspace split purely as a diagnostic to test on my intuition not to propose any new optimizer. Still, plotting the trade-off curve gives an important reality check.

So while the diagnostic clearly proved my original thinking was the complete opposite. Forgetting is driven by disturbing the top singular directions. Not the starved tail so simply blocking those directions isn't a magic shortcut over just lowering muon's learning rate.

## Limitations & Reproducibility

Swapping the embedding back to $W_0$ after training during the evaluation time, we did to calculate the $\Delta L_{PT}$ (forgetting) is not the same as training the model with frozen embedding layers from step zero. But because the embedding moved very little (0.3% to 0.4%) and in the end, when we draw the plot, it showed the same `bottom < random < top` order at 1e-4 LR, so it is good. Also, if changing the embeddings back to $W_0$ given that all the hidden layers are already adapted to the downstream task, breaks the global adapted circuits, then the output should have been gibberish not a clear trend.

I tested this on one model, Pythia-160m only given the compute constraints, it can be also expanded to different small or large model like [huggingface/SmolLM](https://huggingface.co/collections/HuggingFaceTB/smollm) or [Meta/MobileLLM](https://huggingface.co/collections/facebook/mobilellm).

The CPT horizon was very short, only 20M tokens and 305 steps.

The code to reproduce is [here](https://github.com/akash5100/trainbench/tree/main/experiments/adam_to_muon) and the command is [here in the notebook](https://github.com/akash5100/trainbench/blob/main/experiments/adam_to_muon/adam-to-muon.ipynb), here is the [wandb logs](https://forge.coreweave.com/wandb/akash5100-trainbench/adam_to_muon/reports/What-Happens-When-You-Run-Muon-on-an-AdamW-Pretrained-Model---VmlldzoxODQ0OTc0MA?accessToken=03lmm0uwft0jjog2vbn9pd2rw1j1n8uolb4bnwjo6n47t7jdzzs012v0hioy8gio) or the exported logs are [here](https://github.com/akash5100/trainbench/tree/main/experiments/adam_to_muon/records) in the codebase.

## Citation

Please cite this work as:

> Verma, Akash. "What Happens When You Run Muon on an AdamW-Pretrained Model". *Akash's Blog* (Dec 2026).

```bibtex
@article{verma2026whathappenswhenyourunmuononanadamwpretrainedmodel,
  title   = {What Happens When You Run Muon on an AdamW-Pretrained Model},
  author  = {Verma, Akash},
  journal = {akash5100.github.io},
  year    = {2026},
  month   = {December},
  url     = {https://akash5100.github.io/posts/2026-12-14-what_happens_when_you_run_muon_on_an_adamw-pretrained_model/}
}
```

## References

1. Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
2. Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., & Bernstein, J. (2024). *Muon: An optimizer for hidden layers in neural networks*. [kellerjordan.github.io/posts/muon](https://kellerjordan.github.io/posts/muon/)
3. Sharma, P., Ash, J. T., & Misra, D. (2023). *The Truth is in There: Improving Reasoning in Language Models with Layer-Selective Rank Reduction*. [arXiv:2312.13558](https://arxiv.org/abs/2312.13558)
4. Meng, F., Wang, Z., & Zhang, M. (2024). *PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models*. [arXiv:2404.02948](https://arxiv.org/abs/2404.02948)
5. Duchi, J., Hazan, E., & Singer, Y. (2011). *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*. [JMLR 2011](https://jmlr.org/papers/v12/duchi11a.html)
6. Qu, X., Huang, P., & Horvath, S. (2026). *Can Muon Fine-tune Adam-Pretrained Models?* [arXiv:2605.10468](https://arxiv.org/abs/2605.10468)
7. Li, C., Gai, J., Risteski, A., Springer, J. M., & Raghunathan, A. (2026). *Pretraining Data Scale Reverses the Muon-AdamW Fine-Tuning Gap*. [arXiv:2611.03633](https://arxiv.org/abs/2611.03633)
8. Wang, H., et al. (2024). *MiLoRA: Harnessing Minor Singular Components for Parameter-Efficient LLM Finetuning*. [arXiv:2406.09044](https://arxiv.org/abs/2406.09044)
9. Rüdiger, S., & Raschka, S. (2026). *MiCA Learns More Knowledge Than LoRA and Full Fine-Tuning*. [arXiv:2604.01694](https://arxiv.org/abs/2604.01694)
10. Xiong, Y., & Xie, X. (2025). *OPLoRA: Orthogonal Projection LoRA Prevents Catastrophic Forgetting during Parameter-Efficient Fine-Tuning*. [arXiv:2510.13003](https://arxiv.org/abs/2510.13003)
11. Lu, B., Deng, Z., Zhang, R., Hu, B., Zhao, Y., Tian, Y., Mou, C., Lin, G., & Li, X. (2026). *Muon-OGD: Muon-based Spectral Orthogonal Gradient Projection for LLM Continual Learning*. [arXiv:2605.08949](https://arxiv.org/abs/2605.08949)
12. Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., Qin, Y., Xu, W., Lu, E., Yan, J., Chen, Y., Zheng, H., Liu, Y., Liu, S., Yin, B., He, W., Zhu, H., Wang, Y., Wang, J., Dong, M., Zhang, Z., Kang, Y., Zhang, H., Xu, X., Zhang, Y., Wu, Y., Zhou, X., & Yang, Z. (2025). *Muon is Scalable for LLM Training*. [arXiv:2502.16982](https://arxiv.org/abs/2502.16982)
13. Panigrahi, A., Saunshi, N., Zhao, H., & Arora, S. (2023). *Task-Specific Skill Localization in Fine-tuned Language Models*. [arXiv:2302.06600](https://arxiv.org/abs/2302.06600)
14. Ilharco, G., Ribeiro, M. T., Wortsman, M., Gururangan, S., Schmidt, L., Hajishirzi, H., & Farhadi, A. (2023). *Editing Models with Task Arithmetic*. [arXiv:2212.04089](https://arxiv.org/abs/2212.04089)