# Lesion-and-Restore Training: Does Temporary Body Loss Make Robots Learn Faster?

**Author:** Sun Yuxuan
**Idea first recorded:** December 5, 2026
**Status:** Idea and proposed experiment, not yet run

## The idea

1. Train a robot policy with its full body until it can do a task.
2. Take away parts of the body: disable one limb, then a different one, one after another. Make it relearn the same task with what is left.
3. Give the full body back.
4. Test whether the robot now learns new tasks faster, or moves more robustly, than a robot trained only with its full body.

The intuition: working through a "disabled" body may force the policy to find redundant, more general ways to move, so it relies less on any one limb. This is similar to Dropout in neural networks, applied to the body instead of to neurons.

## 中文简述

先用完整的身体训练机器人完成任务，然后轮流"拿掉"某条腿或某只手，让它带着原来的经验，用残缺的身体重新学会同样的任务，最后再把完整身体还给它。要验证的问题是：经历过"残缺训练"之后，机器人学新任务会不会更快、动作会不会更稳。

## Hypothesis

Compared with the same total training steps using the full body only, lesion-and-restore training leads to:

- faster learning of new tasks after the body is restored (sample efficiency)
- more robustness to unexpected damage, pushes, or terrain changes

## Related work (what is different here)

- **Dropout** randomly turns off neurons during training. This idea turns off body parts.
- **Damage adaptation** (for example Cully et al., *Nature* 2015, "Robots that can adapt like animals") studies how a robot keeps moving after it is damaged. It does not test whether restoring the body afterwards improves learning.
- **Morphology curricula** change the body step by step during training (for example from a child-sized body to an adult one). The body only becomes more complete; it is never taken apart and put back.
- **Constraint-induced movement therapy** in human rehabilitation restricts the healthy limb to force use of the injured one. This idea runs in a different direction.

As of this date, I have not found work that tests this exact full body → partial body → full body sequence as a way to improve later learning.

## Proposed experiment

- **Simulator:** MuJoCo with Gymnasium, `Ant` (4-legged robot)
- **Algorithm:** PPO or SAC (for example from Stable-Baselines3)
- **Group A (control):** full body for all N training steps
- **Group B (lesion-and-restore):** full body → disable leg 1 → disable leg 2 → … → full body again, same total N steps
- **Disabling a limb:** set its joint torques to zero, or lock its joints
- **Evaluation after training:**
  - learning speed on a new task (for example walking backwards, turning, carrying a load)
  - performance when a random leg is suddenly disabled at test time
  - performance on rough terrain or under random pushes
- **Rigor:** at least 5 random seeds per group, identical step budgets, report means and confidence intervals

## Next steps

- [ ] Implement the limb-disabling wrapper for `Ant`
- [ ] Run the baseline and lesion-and-restore groups
- [ ] Do a fuller literature search before claiming novelty
- [ ] Publish code, plots, and a short write-up (GitHub, arXiv)
