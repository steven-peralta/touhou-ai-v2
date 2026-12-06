"""PPO that keeps imitating human demos while it trains.

Behaviour cloning before PPO (pretrain.py) gives a head start that PPO then trains away: nothing in the
PPO loss remembers the demos. Here every PPO minibatch also carries an imitation term,

    loss = PPO loss + coef(t) * NLL(demo actions | demo observations)

where coef falls linearly from --imitation-coef at step 0 to zero at --imitation-decay-steps, so the
human prior steers the early training and the game reward has the last word.
"""
import numpy as np
import torch as th
from sb3_contrib import RecurrentPPO

from pretrain import SEQUENCE_LENGTH, DemoDataset, evaluate, zero_states

VAL_WINDOWS = 256  # held-out demo windows scored after every update (a fixed sample)


class ImitationTerm:
    """The demos and the settings of the imitation term of one run."""

    def __init__(self, demo_dir, frame_stack_size, action_repeat, gamma, coef, decay_steps, batch_size, max_steps=None,
                 seed=0):
        self.coef0, self.decay_steps = coef, decay_steps
        self.n_windows = max(batch_size // SEQUENCE_LENGTH, 1)
        self.dataset = DemoDataset(demo_dir, frame_stack_size, action_repeat, gamma, max_steps=max_steps, seed=seed)
        self.rng = np.random.default_rng()
        val = self.dataset.val_idx
        self.val_sample = np.random.default_rng(seed).choice(val, min(VAL_WINDOWS, len(val)), replace=False)

    def coef(self, num_timesteps):
        return self.coef0 * max(0.0, 1.0 - num_timesteps / self.decay_steps)

    def describe(self):
        d = self.dataset
        return (f"{d.n_episodes} demo episodes ({len(d)} steps, {d.nbytes / 1e9:.1f} GB of observations), "
                f"coef {self.coef0:g} falling linearly to 0 at {self.decay_steps:,} steps, "
                f"{self.n_windows} windows of {SEQUENCE_LENGTH} demo steps per PPO minibatch")

    __str__ = describe  # wandb's SB3 callback puts str() of every model attribute into the run config

    def loss(self, policy, device):
        """NLL of the demo actions on a random batch of training windows (steps around hits excluded)."""
        windows = self.dataset.train_idx[self.rng.integers(len(self.dataset.train_idx), size=self.n_windows)]
        obs, actions, _, imitate, episode_starts = self.dataset.sequence_batch(windows, device)
        _, log_prob, _ = policy.evaluate_actions(obs, actions, zero_states(policy, len(windows), device), episode_starts)
        weight = imitate.float()
        return -(log_prob * weight).sum() / weight.sum().clamp(min=1.0)


class ImitationPPO(RecurrentPPO):
    """RecurrentPPO with an optional imitation term (set_imitation). Checkpoints are plain RecurrentPPO
    checkpoints: the demos are not saved with the model."""

    imitation = None

    def set_imitation(self, term):
        self.imitation = term

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ['imitation']

    def train(self):
        term = self.imitation
        coef = term.coef(self.num_timesteps) if term is not None else 0.0
        if coef <= 0.0:
            if term is not None:
                self.logger.record('imitation/coef', 0.0)
            return super().train()

        # RecurrentPPO.train() runs, for every minibatch: optimizer.zero_grad(), loss.backward(), clip, step.
        # Backpropagating the imitation term right after zero_grad() leaves its gradient in .grad, PPO's own
        # backward() adds to it, and the clipped step is then exactly a step on the summed loss, without a
        # copy of the library's training loop here.
        optimizer = self.policy.optimizer
        zero_grad = optimizer.zero_grad
        losses = []

        def zero_grad_then_imitate(*args, **kwargs):
            zero_grad(*args, **kwargs)
            loss = term.loss(self.policy, self.device)
            (coef * loss).backward()
            losses.append(loss.item())

        optimizer.zero_grad = zero_grad_then_imitate
        try:
            super().train()
        finally:
            del optimizer.zero_grad  # back to the class's method

        self.logger.record('imitation/coef', coef)
        self.logger.record('imitation/nll', float(np.mean(losses)) if losses else float('nan'))
        if len(term.val_sample):
            # how human-like the policy still is, on demo windows it is never trained on
            nll, accuracy, _ = evaluate(self.policy, term.dataset, term.val_sample, 1024, self.device)
            self.logger.record('imitation/val_nll', nll)
            self.logger.record('imitation/val_acc_direction', float(accuracy[0]))
            self.logger.record('imitation/val_acc_focus', float(accuracy[2]))
