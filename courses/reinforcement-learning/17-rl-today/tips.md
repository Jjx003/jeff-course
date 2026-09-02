# How to Read This Appendix

**Read one frontier paper this week, with your lab open.** The exercise that cements this course: open the DeepSeek-R1 report (or any 2025 GRPO-variant paper) next to your module 13 `reinforce_step`, and annotate the paper's objective symbol-by-symbol with your variable names. The parts that don't map — length normalization, clip asymmetries, data curricula — are the actual research content, now legible as *deviations* from a baseline you own.

**Keep two ledgers when reading claims.** For every "RL improved X": (1) what does the grader actually check, and what is it silent about? (2) did pass@1 improve by concentration (diversity down) or by capability (support up)? Papers that report only pass@1 with no diversity or large-k numbers are showing you the left panel of your beta-sweep figure and hiding the right one.

**The vocabulary shifts, the levers don't.** "Cold-start SFT" is reference-policy preparation (module 12). "Difficulty filtering" is exploration budgeting (module 2). "Length hacking" is Goodhart (module 14). "Entropy collapse" is your mode-collapse experiment (module 13). Translating jargon to module numbers is not a party trick — it is how you tell genuinely new ideas from renamed ones, which is most of what reading this literature well consists of.

# A Self-Test

1. What replaces the learned reward model in RLVR, and for what slice of behaviour is it actually ground truth?
2. In GRPO, what plays the role of PPO's critic? Name the lab where you implemented it.
3. Why do all-correct or all-wrong groups contribute nothing, and what practice does that force?
4. Give two concrete forms reward hacking takes when the reward is a test suite.
5. What does a rising pass@1 with falling pass@256 tell you about what training did?

# Further Reading

- DeepSeek-AI (2025), "DeepSeek-R1" — the published recipe: RLVR at scale, emergent reasoning length, distillation.
- Shao et al. (2024), "DeepSeekMath" — GRPO's introduction; read section 4 against your module 13 code.
- Lambert et al. (2024), "Tülu 3" — RLVR as one stage of a fully documented open post-training pipeline.
- Lightman et al. (2023), "Let's Verify Step by Step" — process vs outcome supervision, argued with data.
- Yue et al. (2025), "Does RL Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" — the pass@k debate, stated sharply.
