# Deck: Post-Training and RL

Twenty-eight cards on modules 35 and 36. Try to answer aloud before you flip the card.

- **For a method card, say what it removed and what that cost.** DPO removed the reward model and the sampling loop, and in return learns only from fixed data. GRPO removed the value network, and in return samples a group of responses per prompt.
- **For an equation card, explain each part.** Say what is averaged, what each ratio compares, and whether the quantity is maximized or minimized. PPO's clipped objective is maximized; the DPO loss is minimized.
- **If an equation will not stick, go back to its example.** Two responses with rewards 1 and 0 lead to DPO. Rewards `[1, 0, 0, 0]` give GRPO advantages of 1.5 and −0.5.

This field moves quickly, so check claims about current practice before an interview.
