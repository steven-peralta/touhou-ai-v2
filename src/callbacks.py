import numpy as np

from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

from touhou_gym import REWARD_TERMS

# Per-episode values copied from the env info dict at episode end and logged as
# rollout/ep_<key>_mean and eval/mean_ep_<key>. The reward_<term> keys are the
# per-episode sums of each reward term, so their sum matches ep_rew_mean.
EPISODE_METRICS = ('hits', 'bombs', 'score', 'cleared', 'frames', 'items', 'score_per_life') + tuple(f'reward_{term}' for term in REWARD_TERMS)
# Episode tags used to group the metrics (also copied from info by VecMonitor, never averaged).
EPISODE_TAGS = ('stage', 'lives')
# Metrics also logged per stage (rollout/ep_<key>_mean_stage<n>) and per env type (rollout/ep_<key>_mean_<type>).
GROUP_METRICS = ('hits', 'bombs', 'score', 'cleared', 'frames', 'items', 'score_per_life', 'reward_score', 'reward_hits')


# An eval episode that lasts this many game frames (20 s) has survived the opening of its stage. The
# mean reward of one-life episodes is mostly a count of those that do: of 30 replayed stage-6 episodes,
# 14 ended in the first 18 s (with no bomb used) and the others lasted up to 3 minutes.
OPENING_FRAMES = 1200


def env_type_name(lives):
    lives = int(lives)
    return 'invincible' if lives <= 0 else 'mortal' if lives == 1 else f'lives{lives}'


def log_episode_metrics(logger, episodes, prefix='rollout/ep_', suffix='_mean'):
    """Log the mean of every episode metric, then the same per stage, per env type and per outcome."""
    if not episodes:
        return

    def mean(key, subset):
        return float(np.mean([ep[key] for ep in subset]))

    for key in EPISODE_METRICS:
        logger.record(f'{prefix}{key}{suffix}', mean(key, episodes))
    hit_reward = -mean('reward_hits', episodes)
    logger.record(f'{prefix}reward_score_to_hits', mean('reward_score', episodes) / max(hit_reward, 1e-6))

    groups = {}
    for ep in episodes:
        if 'stage' in ep:
            groups.setdefault(f'stage{int(ep["stage"])}', []).append(ep)
        if 'lives' in ep:
            groups.setdefault(env_type_name(ep['lives']), []).append(ep)
    for name, subset in sorted(groups.items()):
        for key in GROUP_METRICS:
            logger.record(f'{prefix}{key}{suffix}_{name}', mean(key, subset))

    # Episodes that can end on a hit: score when they did vs when they cleared the stage
    finite = [ep for ep in episodes if int(ep.get('lives', 0)) > 0]
    for name, subset in (('cleared', [ep for ep in finite if ep['cleared']]), ('died', [ep for ep in finite if not ep['cleared']])):
        if subset:
            logger.record(f'{prefix}score{suffix}_{name}', mean('score', subset))
            logger.record(f'{prefix}frames{suffix}_{name}', mean('frames', subset))


class EpisodeMetricsCallback(BaseCallback):
    def __init__(self, stream=None):
        super().__init__()
        self.stream = stream

    def _on_step(self):
        if self.stream is not None and self.n_calls % 20 == 0:
            self.stream.set_progress(self.model.num_timesteps, self._steps_to_eval())
        return True

    def _on_rollout_start(self):
        if self.stream is not None:
            self.stream.set_phase('collecting rollout')

    def _on_rollout_end(self):
        episodes = [ep for ep in self.model.ep_info_buffer if all(key in ep for key in EPISODE_METRICS)]
        log_episode_metrics(self.logger, episodes)
        if self.stream is not None:
            self.stream.update_metrics({'time/total_timesteps': self.model.num_timesteps})
            self.stream.set_phase('policy update')

    def _on_training_start(self):
        if self.stream is None:
            return
        logger = self.logger
        original_record = logger.record
        stream = self.stream

        def record(key, value, exclude=None):
            original_record(key, value, exclude)
            if isinstance(value, (int, float, np.floating, np.integer)):
                stream.update_metrics({key: float(value)})

        logger.record = record

        buffer = self.model.rollout_buffer
        original_get = buffer.get
        n_epochs = self.model.n_epochs
        epoch = [0]

        def get(batch_size=None):
            epoch[0] = epoch[0] % n_epochs + 1
            stream.set_phase(f'policy update, epoch {epoch[0]}/{n_epochs}')
            return original_get(batch_size)

        buffer.get = get

    def _steps_to_eval(self):
        eval_callback = getattr(self, 'eval_callback', None)
        if eval_callback is None or eval_callback.eval_freq <= 0:
            return 0
        if self.stream is not None:
            self.stream.update_metrics({'_eval_span': eval_callback.eval_freq * self.training_env.num_envs})
        calls_left = eval_callback.eval_freq - (eval_callback.n_calls % eval_callback.eval_freq)
        return calls_left * self.training_env.num_envs


def keep_finished_envs_playing(locals_):
    """Call from an evaluate_policy callback (at least once per eval step; more often does no harm).

    evaluate_policy only updates episode_starts for the envs that still have episodes to play. An env
    that has played its share keeps the True of its last counted episode, so its LSTM state is reset at
    every step from then on and it plays without memory (it drifts into a corner and stays there).
    Nothing of that is scored, but the streamed env is watched for the whole eval."""
    counts, targets = locals_['episode_counts'], locals_['episode_count_targets']
    finished = counts >= targets
    locals_['episode_starts'][finished] = locals_['dones'][finished]


class MetricsEvalCallback(EvalCallback):
    def __init__(self, *args, stream=None, seed=None, **kwargs):
        """seed: reseed the eval envs (env i: seed + i) before every eval, so that every eval plays the same
        stages with the same game seeds; None plays new ones each time."""
        super().__init__(*args, **kwargs)
        self._episode_metrics = {key: [] for key in EPISODE_METRICS}
        self.stream = stream
        self.seed = seed
        self._eval_episode = 0

    def _log_success_callback(self, locals_, globals_):
        super()._log_success_callback(locals_, globals_)
        keep_finished_envs_playing(locals_)  # the env with a window is watched after its own episode too
        if self.stream is not None:
            # This runs once per step for every env that still has episodes to play. Env 0 is the one
            # with a window: show it once per step for as long as the eval lasts, also after it has
            # played its own share of the episodes (it keeps playing while the others finish).
            counts, targets = locals_['episode_counts'], locals_['episode_count_targets']
            if locals_['i'] == next(j for j in range(len(counts)) if counts[j] < targets[j]):
                frame = self.eval_env.env_method('render', indices=0)[0]
                if frame is not None:
                    self.stream.push_frame(np.ascontiguousarray(frame[..., :3]))
            if locals_['done']:
                self._eval_episode += 1
                # the phase line already names the stage; keep this within the panel's 34 characters
                self.stream.set_status(f'episode {self._eval_episode}/{self.n_eval_episodes} done: {locals_["info"].get("hits", "?")} hits')
        if not locals_['done']:
            return
        info = locals_['info']
        for key in EPISODE_METRICS:
            if key in info:
                self._episode_metrics[key].append(info[key])
                self.logger.record(f'eval/mean_ep_{key}', float(np.mean(self._episode_metrics[key])))
        if 'frames' in info:
            frames = np.array(self._episode_metrics['frames'])
            self.logger.record('eval/share_past_opening', float(np.mean(frames >= OPENING_FRAMES)))
            self.logger.record('eval/median_ep_frames', float(np.median(frames)))

    def _eval_stage(self):
        try:
            return self.eval_env.get_attr('stage_num', indices=0)[0]
        except Exception:
            return '?'

    def _on_step(self):
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self._episode_metrics = {key: [] for key in EPISODE_METRICS}
            self._eval_episode = 0
            if self.seed is not None:
                self.eval_env.seed(self.seed)  # used by the reset evaluate_policy starts with
            if self.stream is not None:
                stage = self._eval_stage()
                self.stream.set_phase('evaluating on generated stages' if stage == 0 else f'evaluating on stage {stage}')
                self.stream.set_status(f'eval at {self.model.num_timesteps:,} steps')
        continue_training = super()._on_step()
        if self.stream is not None and self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.stream.record_eval({k: v for k, v in self.stream.metrics.items() if k.startswith('eval/')})
            # evals run inside a rollout: the rollout continues afterwards
            self.stream.set_phase('collecting rollout')
            self.stream.set_status(f'last eval at {self.model.num_timesteps:,} steps')
        return continue_training
