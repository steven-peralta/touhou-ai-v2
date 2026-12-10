import argparse
import multiprocessing
import os
import signal
from pyvirtualdisplay import Display

from eval import eval_model
from record import record
from reward_report import reward_report
from video import record_video
from train import train, pretrain_only

parser = argparse.ArgumentParser(description='Touhou AI')
parser.add_argument('--train', action='store_true', help='Train model')
parser.add_argument('-o', '--output', default=os.getenv('OUTPUT_DIR', 'train/'), type=str, help='Output directory')
parser.add_argument('-t', '--total-steps', default=int(os.getenv('TOTAL_STEPS', '100000000')), type=int, help='Total training steps')
parser.add_argument('-n', '--n-envs', default=os.getenv('N_ENVS', multiprocessing.cpu_count()), type=int, help='Number of environments')
parser.add_argument('--n-eval-envs', default=os.getenv('N_EVAL_ENVS', multiprocessing.cpu_count()), type=int, help='Number of eval environments')
parser.add_argument('--frame-stack', default=os.getenv('FRAME_STACK', '1'), type=int, help='Frame stack')
parser.add_argument('--action-repeat', default=os.getenv('ACTION_REPEAT', '2'), type=int, help='Game frames per agent action')
parser.add_argument('-l', '--load', default=os.getenv('LOAD_MODEL'), type=str, help='Load model')
parser.add_argument('--stage', default=os.getenv('STAGE', '1'), type=int, help='Stage (0 = a generated stage, a new one every episode; see src/stage_gen.py)')
parser.add_argument('--random-stage', action='store_true', help='Random stage')
parser.add_argument('--train-stages', default=None, type=str, help='Comma-separated list of training stages (e.g. 1,2,3,4,5)')
parser.add_argument('--eval-stages', default=None, type=str, help='Comma-separated list of eval stages (e.g. 6; 0 = generated stages the agent has never seen)')
parser.add_argument('--generated-hosts', default=os.getenv('GENERATED_HOSTS'), type=str, help='Host stages generated stages (stage 0) draw their sprites, background and enemy/boss pool from (default 1,2,3,4,5,6)')
parser.add_argument('-d', '--device', default=os.getenv('DEVICE', 'cuda'), type=str, help='Device')
parser.add_argument('--stream', action='store_true', help='Stream the eval env with live metrics to Twitch (needs STREAM_KEY)')
parser.add_argument('--headless', action='store_true', help='Headless')
parser.add_argument('--render-train', action='store_true', help='Enable rendering on training envs')
parser.add_argument('--n-steps', default=os.getenv('N_STEPS', '2048'), type=int, help='N steps')
parser.add_argument('--batch-size', default=os.getenv('BATCH_SIZE', '64'), type=int, help='Batch size')
parser.add_argument('--n-epochs', default=os.getenv('N_EPOCHS', '8'), type=int, help='N epochs')
parser.add_argument('--n-eval-episodes', default=os.getenv('N_EVAL_EPISODES', '5'), type=int, help='N eval episodes')
parser.add_argument('--game-res-path', default=os.getenv('GAME_RES_PATH', './res/game/'), type=str, help='Game resource path')
parser.add_argument('--learning-rate', default=float(os.getenv('LEARNING_RATE', '3e-4')), type=float, help='Learning rate (linearly decayed)')
parser.add_argument('--ent-coef', default=float(os.getenv('ENT_COEF', '0.0')), type=float, help='Entropy coefficient')
parser.add_argument('--gamma', default=float(os.getenv('GAMMA')) if os.getenv('GAMMA') else None, type=float, help='Discount factor (default: keep the loaded checkpoint\'s value, 0.99 for a new model)')
parser.add_argument('--gae-lambda', default=float(os.getenv('GAE_LAMBDA')) if os.getenv('GAE_LAMBDA') else None, type=float, help='GAE lambda (default: keep the loaded checkpoint\'s value, 0.95 for a new model)')
parser.add_argument('--target-kl', default=float(os.getenv('TARGET_KL')) if os.getenv('TARGET_KL') else None, type=float, help='PPO early-stops the epoch loop when approx_kl exceeds 1.5x this value')
parser.add_argument('--lr-schedule', default=os.getenv('LR_SCHEDULE', 'constant'), choices=['constant', 'linear'], help='LR shape: constant, or linear decay to 0 over the remaining steps, anchored to the loaded step count')
parser.add_argument('--lr-adaptive', action='store_true', default=os.getenv('LR_ADAPTIVE', '0').lower() in ('1', 'true', 'yes'), help='KL-adaptive LR: scale the LR by 1.5 when train/approx_kl leaves the [target/1.5, target*1.5] band')
parser.add_argument('--kl-target', default=float(os.getenv('KL_TARGET', '0.012')), type=float, help='approx_kl target of the adaptive LR controller')
parser.add_argument('--lr-min', default=float(os.getenv('LR_MIN', '1e-5')), type=float, help='Lower clamp of the adaptive LR')
parser.add_argument('--lr-max', default=float(os.getenv('LR_MAX', '1e-4')), type=float, help='Upper clamp of the adaptive LR')
parser.add_argument('--lr-adapt-every', default=int(os.getenv('LR_ADAPT_EVERY', '5')), type=int, help='Minimum PPO updates between adaptive LR changes')
parser.add_argument('--lr-freeze-updates', default=int(os.getenv('LR_FREEZE_UPDATES', '20')), type=int, help='PPO updates after a (re)start during which the adaptive LR holds')
parser.add_argument('--lr-reset', action='store_true', default=os.getenv('LR_RESET', '0').lower() in ('1', 'true', 'yes'), help='Start the adaptive LR from --learning-rate instead of the level saved in the checkpoint')
parser.add_argument('--reset-timesteps', action='store_true', help='Reset timestep counter (restarts LR/clip schedule)')
parser.add_argument('--record', action='store_true', help='Record human demonstrations')
parser.add_argument('--record-dir', default=os.getenv('RECORD_DIR', 'demos/'), type=str, help='Demonstration output directory')
parser.add_argument('--record-episodes', default=int(os.getenv('RECORD_EPISODES', '1')), type=int, help='Number of episodes to record')
parser.add_argument('--mortal', action='store_true', help='Alias for --lives 1 when recording or running the reward report')
parser.add_argument('--lives', default=int(os.getenv('LIVES', '0')), type=int, help='Hits an episode survives before it ends: 0 = invincible, 1 = mortal, N = the N-th hit ends it (training envs not covered by --lives-envs, recording, reward report)')
parser.add_argument('--lives-envs', default=os.getenv('LIVES_ENVS'), type=str, help='Per-env lives for training, e.g. "4:1,10:3" = 4 mortal envs then 10 envs with 3 lives; the rest use --lives')
parser.add_argument('--generated-difficulty', default=os.getenv('GENERATED_DIFFICULTY', '1.0'), type=str, help='Difficulty of generated stages (stage 0): 1.0 = the easiest, as first made; higher = denser and faster patterns, longer boss phases, longer stages. "LOW:HIGH" draws a difficulty from that range for each episode')
parser.add_argument('--eval-seed', default=int(os.getenv('EVAL_SEED')) if os.getenv('EVAL_SEED') else None, type=int, help='Seed the eval envs with this (env i: seed + i) before every eval, so each eval plays the same stages and game seeds (with --eval-stages 0: the same generated stages); default: new ones every eval')
parser.add_argument('--eval-lives', default=int(os.getenv('EVAL_LIVES', '1')), type=int, help='Lives of the eval env (1 = mortal, as before)')
parser.add_argument('--pretrain-demos', default=os.getenv('PRETRAIN_DEMOS'), type=str, help='Directory of recorded demonstrations to behavior-clone before PPO training')
parser.add_argument('--pretrain-only', action='store_true', help='Behavior-clone --pretrain-demos into a new (or --load) model and save it; no PPO, no wandb')
parser.add_argument('--pretrain-epochs', default=int(os.getenv('PRETRAIN_EPOCHS', '10')), type=int, help='Behavior cloning epochs')
parser.add_argument('--pretrain-batch-size', default=int(os.getenv('PRETRAIN_BATCH_SIZE', '256')), type=int, help='Behavior cloning batch size')
parser.add_argument('--pretrain-learning-rate', default=float(os.getenv('PRETRAIN_LEARNING_RATE', '3e-4')), type=float, help='Behavior cloning learning rate')
parser.add_argument('--imitation-demos', default=os.getenv('IMITATION_DEMOS'), type=str, help='Directory of demonstrations to keep imitating during PPO: every minibatch adds coef x NLL of the demo actions to the PPO loss (src/imitation.py)')
parser.add_argument('--imitation-coef', default=float(os.getenv('IMITATION_COEF', '0.1')), type=float, help='Weight of the imitation term at step 0')
parser.add_argument('--imitation-decay-steps', default=int(os.getenv('IMITATION_DECAY_STEPS', '20000000')), type=int, help='Step at which the imitation weight, falling linearly, reaches zero')
parser.add_argument('--imitation-batch-size', default=int(os.getenv('IMITATION_BATCH_SIZE', '256')), type=int, help='Demo steps per PPO minibatch (in windows of 32)')
parser.add_argument('--imitation-max-steps', default=int(os.getenv('IMITATION_MAX_STEPS', '0')), type=int, help='Load a random subset of the demo episodes of about this many steps (0 = all); the demos are held in memory')
parser.add_argument('--pretrain-skip-value', action='store_true', help='Skip fitting the value head to demo returns (use when the demos were recorded under a different reward)')
parser.add_argument('--record-video', default=None, type=str, help='Record one episode of the loaded model to this mp4 path')
parser.add_argument('--reward-report', action='store_true', help='Run the loaded model and report the per-episode sum of each reward term per stage (uses --eval-stages, --n-eval-episodes, --n-eval-envs)')
parser.add_argument('--hit-penalty', default=float(os.getenv('HIT_PENALTY', '2.0')), type=float, help='Penalty per hit in invincible (training) envs')
parser.add_argument('--score-reward-scale', default=float(os.getenv('SCORE_REWARD_SCALE', '0.1')), type=float, help='Multiplier on the log1p score term')
parser.add_argument('--score-reward-cap', default=float(os.getenv('SCORE_REWARD_CAP')) if os.getenv('SCORE_REWARD_CAP') else None, type=float, help='Optional per-frame cap on the score term')
parser.add_argument('--bomb-penalty', default=float(os.getenv('BOMB_PENALTY', '1.0')), type=float, help='Penalty per bomb used')
parser.add_argument('--bomb-refill', action='store_true', default=os.getenv('BOMB_REFILL', '0').lower() in ('1', 'true', 'yes'), help='Refill the bomb stock to 3 after every hit, as the game does at a respawn. Default: one stock per episode (3 plus bomb items), which is what a one-life episode has')
parser.add_argument('--fatal-hit-penalty', default=float(os.getenv('FATAL_HIT_PENALTY', '5.0')), type=float, help='Penalty for the hit that ends an episode (envs with lives)')
parser.add_argument('--danger-weighted-score', action='store_true', default=os.getenv('DANGER_WEIGHTED_SCORE', '0').lower() in ('1', 'true', 'yes'), help='Scale the score term by (1 - min(danger, 1)) so pickups under fire pay less')
parser.add_argument('--mortal-envs', default=int(os.getenv('MORTAL_ENVS', '0')), type=int, help='Shorthand for --lives-envs "N:1": the first N training envs are mortal')
parser.add_argument('--entity-hidden', default=int(os.getenv('ENTITY_HIDDEN', '256')), type=int, help='Hidden width of the per-entity MLPs')
parser.add_argument('--entity-out', default=int(os.getenv('ENTITY_OUT', '128')), type=int, help='Pooled feature size per entity type')
parser.add_argument('--trunk-width', default=int(os.getenv('TRUNK_WIDTH', '256')), type=int, help='Width of the policy and value trunks')
parser.add_argument('--lstm-size', default=int(os.getenv('LSTM_SIZE', '256')), type=int, help='LSTM hidden size')
parser.add_argument('--eval-freq', default=int(os.getenv('EVAL_FREQ', '100000')), type=int, help='Eval frequency in steps')

stream_key = os.getenv('STREAM_KEY')

def main():
    args = parser.parse_args()
    is_train = args.train
    output_dir = args.output
    total_steps = args.total_steps
    n_envs = args.n_envs
    n_eval_envs = args.n_eval_envs
    load_model = args.load
    frame_stack = args.frame_stack
    stage = args.stage
    random_stage = args.random_stage
    device = args.device
    stream = args.stream
    headless = args.headless
    n_steps = args.n_steps
    batch_size = args.batch_size
    n_epochs = args.n_epochs
    n_eval_episodes = args.n_eval_episodes
    game_res_path = args.game_res_path
    learning_rate = args.learning_rate
    ent_coef = args.ent_coef
    reset_timesteps = args.reset_timesteps
    eval_freq = args.eval_freq
    render_train = args.render_train
    train_stages = [int(s) for s in args.train_stages.split(',')] if args.train_stages else None
    eval_stages = [int(s) for s in args.eval_stages.split(',')] if args.eval_stages else None

    if headless:
        display = Display()
        display.start()

    if stream and not stream_key:
        print("STREAM_KEY is required for --stream")
        exit(1)

    reward_kwargs = dict(
        hit_penalty=args.hit_penalty,
        fatal_hit_penalty=args.fatal_hit_penalty,
        score_reward_scale=args.score_reward_scale,
        score_reward_cap=args.score_reward_cap,
        danger_weighted_score=args.danger_weighted_score,
        bomb_penalty=args.bomb_penalty,
        bomb_refill=args.bomb_refill,
        generated_hosts=[int(s) for s in args.generated_hosts.split(',')] if args.generated_hosts else None,
        generated_difficulty=tuple(float(s) for s in args.generated_difficulty.split(':')) * (1 if ':' in args.generated_difficulty else 2),
    )
    lives = 1 if args.mortal else args.lives
    lives_envs = args.lives_envs
    if args.mortal_envs and not lives_envs:
        lives_envs = f'{args.mortal_envs}:1'

    if args.reward_report:
        if not load_model:
            print("--load is required for --reward-report")
            exit(1)
        reward_report(
            load_from_checkpoint=load_model,
            stages=eval_stages or [stage],
            n_episodes=n_eval_episodes,
            n_envs=n_eval_envs,
            output_dir=output_dir,
            frame_stack_size=frame_stack,
            action_repeat=args.action_repeat,
            game_res_path=game_res_path,
            device=device,
            lives=lives,
            seed=args.eval_seed,
            **reward_kwargs,
        )
    elif args.record_video:
        if not load_model:
            print("--load is required for --record-video")
            exit(1)
        record_video(
            output_path=args.record_video,
            load_from_checkpoint=load_model,
            stage_num=stage,
            game_res_path=game_res_path,
            action_repeat=args.action_repeat,
            device=device,
        )
    elif args.record:
        record(
            output_dir=args.record_dir,
            n_episodes=args.record_episodes,
            stage_num=stage,
            random_stage=random_stage,
            stages=train_stages,
            lives=lives,
            action_repeat=args.action_repeat,
            game_res_path=game_res_path,
            **reward_kwargs,
        )
    elif args.pretrain_only:
        if not args.pretrain_demos:
            print("--pretrain-demos is required for --pretrain-only")
            exit(1)
        pretrain_only(
            save_base_path=output_dir,
            pretrain_demos=args.pretrain_demos,
            device=device,
            frame_stack_size=frame_stack,
            load_from_checkpoint=load_model,
            game_res_path=game_res_path,
            action_repeat=args.action_repeat,
            gamma=args.gamma,
            pretrain_epochs=args.pretrain_epochs,
            pretrain_batch_size=args.pretrain_batch_size,
            pretrain_learning_rate=args.pretrain_learning_rate,
            pretrain_skip_value=args.pretrain_skip_value,
            entity_hidden=args.entity_hidden,
            entity_out=args.entity_out,
            trunk_width=args.trunk_width,
            lstm_size=args.lstm_size,
            **reward_kwargs,
        )
    elif is_train:
        train(
            save_base_path=output_dir,
            total_steps=total_steps,
            n_envs=n_envs,
            n_eval_envs=n_eval_envs,
            n_eval_episodes=n_eval_episodes,
            frame_stack_size=frame_stack,
            stage_num=stage,
            random_stage=random_stage,
            device=device,
            load_from_checkpoint=load_model,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            game_res_path=game_res_path,
            learning_rate=learning_rate,
            ent_coef=ent_coef,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            target_kl=args.target_kl,
            lr_schedule=args.lr_schedule,
            lr_adaptive=args.lr_adaptive,
            kl_target=args.kl_target,
            lr_min=args.lr_min,
            lr_max=args.lr_max,
            lr_adapt_every=args.lr_adapt_every,
            lr_freeze_updates=args.lr_freeze_updates,
            lr_reset=args.lr_reset,
            reset_timesteps=reset_timesteps,
            eval_freq=eval_freq,
            train_stages=train_stages,
            eval_stages=eval_stages,
            render_train=render_train,
            action_repeat=args.action_repeat,
            pretrain_demos=args.pretrain_demos,
            pretrain_epochs=args.pretrain_epochs,
            pretrain_batch_size=args.pretrain_batch_size,
            pretrain_learning_rate=args.pretrain_learning_rate,
            pretrain_skip_value=args.pretrain_skip_value,
            imitation_demos=args.imitation_demos,
            imitation_coef=args.imitation_coef,
            imitation_decay_steps=args.imitation_decay_steps,
            imitation_batch_size=args.imitation_batch_size,
            imitation_max_steps=args.imitation_max_steps,
            stream_key=stream_key if stream else None,
            entity_hidden=args.entity_hidden,
            entity_out=args.entity_out,
            trunk_width=args.trunk_width,
            lstm_size=args.lstm_size,
            lives=args.lives,
            lives_envs=lives_envs,
            eval_lives=args.eval_lives,
            eval_seed=args.eval_seed,
            **reward_kwargs,
        )
    else:
        eval_model(
            n_eval_envs=n_eval_envs,
            frame_stack_size=frame_stack,
            stage_num=stage,
            random_stage=random_stage,
            stages=eval_stages,
            device=device,
            load_from_checkpoint=load_model,
            n_eval_episodes=n_eval_episodes,
            game_res_path=game_res_path,
            action_repeat=args.action_repeat,
            lives=args.eval_lives,
            **reward_kwargs,
        )

if __name__ == '__main__':
    # Started in the background by a shell (nohup, a supervisor script), a process inherits an ignored
    # SIGINT and Python then never raises KeyboardInterrupt. Take it back, so that an interrupt ends the
    # run through its normal clean-up (stream, wandb, env processes).
    signal.signal(signal.SIGINT, signal.default_int_handler)
    main()
