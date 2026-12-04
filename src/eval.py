import sys

from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, VecFrameStack, VecCheckNan, VecMonitor, VecTransposeImage, DummyVecEnv
from sb3_contrib import RecurrentPPO as PPO
from touhou_gym import TouhouGym
from stable_baselines3.common.evaluation import evaluate_policy

def eval_model(
        n_eval_envs,
        n_eval_episodes,
        frame_stack_size,
        load_from_checkpoint,
        random_stage,
        stage_num,
        device,
        game_res_path='./res/game/',
        stages=None,
        action_repeat=2,
        lives=1,
        **reward_kwargs,
):
    if not load_from_checkpoint:
        print("Error: --load is required for evaluation")
        sys.exit(1)

    eval_env = SubprocVecEnv([lambda: TouhouGym(disable_render=False, stage_num=stage_num,
                                                random_stage=random_stage, stages=stages, fps_limit=60, unlock_fps=False, game_path=game_res_path, action_repeat=action_repeat, lives=lives, **reward_kwargs) for _ in
                              range(n_eval_envs)], start_method='spawn')
    eval_env = VecFrameStack(eval_env, n_stack=frame_stack_size)
    eval_env = VecMonitor(eval_env)

    model = PPO.load(
        load_from_checkpoint,
        eval_env,
        verbose=2,
        device=device
    )

    def stop_on_quit(locals_, globals_):
        # ESC or closing the game window ends the session
        if locals_['info'].get('quit'):
            raise KeyboardInterrupt

    print("Watching the model play: ESC or closing the game window stops")
    try:
        rewards, lengths = evaluate_policy(model, eval_env, n_eval_episodes=n_eval_episodes,
                                           return_episode_rewards=True, callback=stop_on_quit)
        for episode, (reward, length) in enumerate(zip(rewards, lengths), 1):
            print(f"episode {episode}: return {reward:.2f}, {length} steps ({length * action_repeat / 60:.0f}s of play)")
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        eval_env.close()
