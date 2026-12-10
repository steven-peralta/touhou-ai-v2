import atexit
import os
import time
from datetime import datetime

from PIFE import PIFEFeatureExtractor, CombinedPIFEFeatureExtractor
from touhou_gym import TouhouGym
from pretrain import pretrain
from callbacks import EPISODE_METRICS, EPISODE_TAGS, EpisodeMetricsCallback, MetricsEvalCallback
from gym_utils import parse_lives_envs
from lr import AdaptiveLRCallback, anchored_schedule, linear_schedule, progress_at_start, set_lr_schedule
from stream import TwitchStream

import wandb
from wandb.integration.sb3 import WandbCallback

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecTransposeImage, VecFrameStack, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from sb3_contrib import RecurrentPPO as PPO

from imitation import ImitationPPO, ImitationTerm


def policy_architecture(entity_hidden, entity_out, trunk_width, lstm_size):
    return dict(
        features_extractor_class=CombinedPIFEFeatureExtractor,
        features_extractor_kwargs=dict(pife_hidden_dim=entity_hidden, pife_out_dim=entity_out),
        net_arch=dict(pi=[trunk_width, trunk_width], vf=[trunk_width, trunk_width]),
        lstm_hidden_size=lstm_size,
    )


def pretrain_only(
        save_base_path,
        pretrain_demos,
        device,
        frame_stack_size=1,
        load_from_checkpoint=None,
        game_res_path='./res/game/',
        action_repeat=2,
        gamma=None,
        pretrain_epochs=10,
        pretrain_batch_size=256,
        pretrain_learning_rate=3e-4,
        pretrain_skip_value=False,
        entity_hidden=256,
        entity_out=128,
        trunk_width=256,
        lstm_size=256,
        **reward_kwargs,
):
    """Behavior-clone the demos into a new (or loaded) model and save it, without PPO or wandb.

    The result is a normal checkpoint: continue from it with --train --load, or look at it with
    --reward-report or --record-video.
    """
    run_name = datetime.now().strftime("pretrain-%Y-%m-%d_%H-%M-%S")
    # the env only provides the spaces (and the engine check); no game is played here
    env = DummyVecEnv([lambda: TouhouGym(disable_render=True, game_path=game_res_path, action_repeat=action_repeat,
                                         **reward_kwargs)])
    env = VecFrameStack(env, n_stack=frame_stack_size)
    if load_from_checkpoint:
        model = PPO.load(load_from_checkpoint, env, device=device)
    else:
        optional_kwargs = {} if gamma is None else {'gamma': gamma}
        model = PPO("MultiInputLstmPolicy", env, device=device, verbose=0,
                    policy_kwargs=policy_architecture(entity_hidden, entity_out, trunk_width, lstm_size),
                    **optional_kwargs)
    metrics = pretrain(
        model,
        demo_dir=pretrain_demos,
        frame_stack_size=frame_stack_size,
        action_repeat=action_repeat,
        epochs=pretrain_epochs,
        batch_size=pretrain_batch_size,
        learning_rate=pretrain_learning_rate,
        fit_value=not pretrain_skip_value,
    )
    pretrained_path = os.path.join(save_base_path, f'pretrained/{run_name}')
    model.save(pretrained_path)
    print(f"Saved pretrained model to {pretrained_path}.zip")
    return pretrained_path + '.zip', metrics


def stop_env_processes(vec_env, timeout=10):
    """Stop a SubprocVecEnv's processes at interpreter exit, whatever state they are in.

    Left to multiprocessing's own exit handler they get SIGTERM and are then joined without a timeout,
    and an env with a window never dies from SIGTERM (SDL turns it into a quit event nobody reads), so
    the exit hung. Registered with atexit right after the envs are made, this runs before that handler
    on every way out: the end of training, an exception anywhere in train(), Ctrl-C.
    It does not use SubprocVecEnv.close(), which waits for replies that never come once a worker has
    died mid-step: it asks every worker to close, waits, and kills the ones still there.
    """
    while hasattr(vec_env, 'venv'):
        vec_env = vec_env.venv
    if getattr(vec_env, 'closed', True):
        return
    vec_env.closed = True
    for remote in vec_env.remotes:
        try:
            remote.send(('close', None))
        except Exception:
            pass
    deadline = time.time() + timeout
    for process in vec_env.processes:
        process.join(max(0.0, deadline - time.time()))
    for process in vec_env.processes:
        if process.is_alive():
            process.kill()
            process.join(5)


def train(
        save_base_path,
        total_steps,
        n_envs,
        n_eval_envs,
        load_from_checkpoint,
        stage_num,
        frame_stack_size,
        random_stage,
        device,
        n_steps,
        batch_size,
        n_epochs,
        n_eval_episodes=5,
        wandb_entity=None,
        game_res_path='./res/game/',
        learning_rate=3e-4,
        ent_coef=0.0,
        gamma=None,
        reset_timesteps=False,
        eval_freq=100_000,
        train_stages=None,
        eval_stages=None,
        render_train=False,
        action_repeat=2,
        pretrain_demos=None,
        pretrain_epochs=10,
        pretrain_batch_size=256,
        pretrain_learning_rate=3e-4,
        pretrain_skip_value=False,
        imitation_demos=None,
        imitation_coef=0.1,
        imitation_decay_steps=20_000_000,
        imitation_batch_size=256,
        imitation_max_steps=0,
        stream_key=None,
        entity_hidden=256,
        entity_out=128,
        trunk_width=256,
        lstm_size=256,
        hit_penalty=2.0,
        fatal_hit_penalty=5.0,
        score_reward_scale=0.1,
        score_reward_cap=None,
        danger_weighted_score=False,
        bomb_penalty=1.0,
        bomb_refill=False,
        generated_hosts=None,
        generated_difficulty=1.0,
        lives=0,
        lives_envs=None,
        eval_lives=1,
        eval_seed=None,
        gae_lambda=None,
        target_kl=None,
        lr_schedule='constant',
        lr_adaptive=False,
        kl_target=0.012,
        lr_min=1e-5,
        lr_max=1e-4,
        lr_adapt_every=5,
        lr_freeze_updates=20,
        lr_reset=False,
):
    run_name = datetime.now().strftime("touhou-%Y-%m-%d_%H-%M-%S")

    run = wandb.init(
        entity=wandb_entity or os.getenv('WANDB_ENTITY', 'k9rosie'),
        project='touhou-ai-v2',
        sync_tensorboard=True,
        name=run_name
    )
    run.config.update(dict(load_from_checkpoint=load_from_checkpoint))

    save_path = os.path.join(save_base_path, f'checkpoints/{run_name}')
    best_path = os.path.join(save_base_path, f'best/{run_name}')
    logs_path = os.path.join(save_base_path, f'logs')

    save_freq = 100_000

    clip_range = linear_schedule(0.2, min_value=0.05)
    # None keeps the loaded checkpoint's value (SB3 defaults for a new model)
    optional_kwargs = {key: value for key, value in dict(gamma=gamma, gae_lambda=gae_lambda).items() if value is not None}

    save_freq = max(save_freq // n_envs, 1)
    eval_freq = max(eval_freq // n_envs, 1)

    reward_kwargs = dict(hit_penalty=hit_penalty, fatal_hit_penalty=fatal_hit_penalty, score_reward_scale=score_reward_scale,
                         score_reward_cap=score_reward_cap, danger_weighted_score=danger_weighted_score,
                         bomb_penalty=bomb_penalty, bomb_refill=bomb_refill, generated_hosts=generated_hosts,
                         generated_difficulty=generated_difficulty)

    # training envs, each with its own lives budget (0 = invincible, 1 = mortal, N = N-th hit ends the episode)
    env_lives = parse_lives_envs(lives_envs, n_envs, lives)
    env = SubprocVecEnv([lambda l=l: TouhouGym(disable_render=not render_train, stage_num=stage_num, random_stage=random_stage, stages=train_stages, game_path=game_res_path, action_repeat=action_repeat, lives=l, **reward_kwargs) for l in env_lives], start_method='spawn')
    env = VecFrameStack(env, n_stack=frame_stack_size)
    env = VecMonitor(env, info_keywords=EPISODE_METRICS + EPISODE_TAGS)
    atexit.register(stop_env_processes, env)

    # eval env — render only if a display is available
    has_display = os.environ.get('DISPLAY') is not None
    eval_stages_list = eval_stages or train_stages
    eval_label = f"eval (stage{'s' if eval_stages_list and len(eval_stages_list) > 1 else ''} {','.join(map(str, eval_stages_list or [stage_num]))})"
    stream = TwitchStream(stream_key, title=run_name, total_steps=total_steps, eval_label=eval_label) if stream_key else None
    if stream is not None and not has_display:
        raise ValueError("Streaming needs a display for the eval env; pass --headless or set DISPLAY")
    # Only the first eval env has a window (the one that is streamed or watched); it runs at 60 fps and,
    # as the envs step together, sets the pace of the others. Without a display none is paced.
    eval_env = SubprocVecEnv([lambda i=i: TouhouGym(disable_render=not (has_display and i == 0), stage_num=stage_num, random_stage=random_stage, stages=eval_stages_list, fps_limit=60, unlock_fps=False, game_path=game_res_path, action_repeat=action_repeat, lives=eval_lives, **reward_kwargs) for i in range(n_eval_envs)], start_method='spawn')
    eval_env = VecFrameStack(eval_env, n_stack=frame_stack_size)
    eval_env = VecMonitor(eval_env)
    atexit.register(stop_env_processes, eval_env)

    # callbacks
    eval_callback = MetricsEvalCallback(
        eval_env,
        stream=stream,
        seed=eval_seed,
        best_model_save_path=best_path,
        log_path=logs_path,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(save_freq, 1),
        save_path=save_path,
        name_prefix='touhou-ai',
        save_vecnormalize=True
    )
    wandb_callback = WandbCallback(
        model_save_path=f"models/{run_name}",
        gradient_save_freq=100,
        verbose=2,
    )

    policy_kwargs = policy_architecture(entity_hidden, entity_out, trunk_width, lstm_size)
    run.config.update(dict(entity_hidden=entity_hidden, entity_out=entity_out, trunk_width=trunk_width, lstm_size=lstm_size))
    run.config.update(dict(hit_penalty=hit_penalty, fatal_hit_penalty=fatal_hit_penalty, score_reward_scale=score_reward_scale,
                           score_reward_cap=score_reward_cap, danger_weighted_score=danger_weighted_score,
                           bomb_penalty=bomb_penalty, bomb_refill=bomb_refill, generated_difficulty=generated_difficulty,
                           lives=lives, lives_envs=env_lives, eval_lives=eval_lives,
                           n_envs=n_envs, train_stages=train_stages, eval_stages=eval_stages_list,
                           n_eval_envs=n_eval_envs, n_eval_episodes=n_eval_episodes))

    # ImitationPPO is RecurrentPPO until set_imitation() gives it demos; its checkpoints are the same
    if load_from_checkpoint:
        model = ImitationPPO.load(
            load_from_checkpoint,
            env,
            device=device,
            tensorboard_log=logs_path,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            learning_rate=learning_rate,
            clip_range=clip_range,
            ent_coef=ent_coef,
            target_kl=target_kl,
            **optional_kwargs,
        )
    else:
        model = ImitationPPO(
            "MultiInputLstmPolicy",
            env,
            n_steps=n_steps,
            batch_size=batch_size,
            device=device,
            verbose=2,
            tensorboard_log=logs_path,
            n_epochs=n_epochs,
            learning_rate=learning_rate,
            clip_range=clip_range,
            ent_coef=ent_coef,
            target_kl=target_kl,
            policy_kwargs=policy_kwargs,
            **optional_kwargs,
        )

    # LR schedule anchored to the step this run starts at, so a linear decay starts at the flag value
    p0 = progress_at_start(model, total_steps, reset_timesteps)
    set_lr_schedule(model, anchored_schedule(learning_rate, p0, decay=lr_schedule))
    run.config.update(dict(gamma=model.gamma, gae_lambda=model.gae_lambda, learning_rate=learning_rate, lr_schedule=lr_schedule,
                           lr_adaptive=lr_adaptive, kl_target=kl_target, lr_min=lr_min, lr_max=lr_max, lr_adapt_every=lr_adapt_every,
                           lr_freeze_updates=lr_freeze_updates, target_kl=target_kl, ent_coef=ent_coef, total_steps=total_steps))

    if stream is not None:
        stream.start_steps = model.num_timesteps

    if pretrain_demos:
        metrics = pretrain(
            model,
            demo_dir=pretrain_demos,
            frame_stack_size=frame_stack_size,
            action_repeat=action_repeat,
            epochs=pretrain_epochs,
            batch_size=pretrain_batch_size,
            learning_rate=pretrain_learning_rate,
            fit_value=not pretrain_skip_value,
        )
        run.summary.update(metrics)
        pretrained_path = os.path.join(save_base_path, f'pretrained/{run_name}')
        model.save(pretrained_path)
        print(f"Saved pretrained model to {pretrained_path}.zip")

    if imitation_demos and imitation_coef > 0:
        if model.num_timesteps >= imitation_decay_steps and not reset_timesteps:
            print(f"Imitation: the weight reached zero at {imitation_decay_steps:,} steps; not loading the demos")
        else:
            term = ImitationTerm(imitation_demos, frame_stack_size, action_repeat, model.gamma, coef=imitation_coef,
                                 decay_steps=imitation_decay_steps, batch_size=imitation_batch_size,
                                 max_steps=imitation_max_steps or None)
            term.dataset.check_spaces(model.observation_space, model.action_space)
            model.set_imitation(term)
            print(f"Imitation during PPO: {term.describe()}", flush=True)
            run.config.update(dict(imitation_demos=os.path.basename(os.path.normpath(imitation_demos)),
                                   imitation_coef=imitation_coef, imitation_decay_steps=imitation_decay_steps,
                                   imitation_batch_size=imitation_batch_size, imitation_demo_episodes=term.dataset.n_episodes,
                                   imitation_demo_steps=len(term.dataset)))
            # the run's description in wandb: what is different about it, in words
            run.notes = '\n\n'.join(filter(None, [
                run.notes,
                "PPO with an imitation term (src/imitation.py). Every PPO minibatch adds "
                "coef x NLL(human action | human observation) on windows from the demos to the PPO loss, so the "
                "behaviour learned in pretraining is not trained away in the first few million steps.",
                f"Demos: {term.describe()}. Steps within 30 before / 32 after a hit are not imitated.",
                f"Started from {load_from_checkpoint or 'a new model'} at {model.num_timesteps:,} steps.",
                "Read imitation/coef (the weight), imitation/nll (the term, on the demo batches it trains on) and "
                "imitation/val_nll, val_acc_direction, val_acc_focus (a fixed sample of held-out demo windows: how "
                "human-like the policy still is).",
            ]))

    metrics_callback = EpisodeMetricsCallback(stream=stream)
    metrics_callback.eval_callback = eval_callback
    callbacks = [checkpoint_callback, eval_callback, wandb_callback, metrics_callback]
    if lr_adaptive:
        callbacks.append(AdaptiveLRCallback(learning_rate, p0, lr_schedule, kl_target=kl_target, lr_min=lr_min, lr_max=lr_max,
                                            adapt_every=lr_adapt_every, freeze_updates=lr_freeze_updates, reset=lr_reset))

    try:
        model.learn(
            total_timesteps=total_steps,
            reset_num_timesteps=reset_timesteps,
            progress_bar=True,
            callback=callbacks,
            tb_log_name=run_name
        )
    except Exception as e:
        print(e)
        run.alert(title="Run crashed", text=f"Run crashed with this error: {e}")
        raise
    finally:
        if stream is not None:
            stream.close()
        run.finish()
