import math
import multiprocessing
import os
import subprocess
import threading
import time
from queue import Empty, Full

import textwrap
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GAME_WIDTH = 640
GAME_HEIGHT = 480
PANEL_WIDTH = 320
FRAME_WIDTH = GAME_WIDTH + PANEL_WIDTH
FPS = 30

FONT_CANDIDATES = (
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
    '/System/Library/Fonts/Menlo.ttc',
    '/System/Library/Fonts/Monaco.ttf',
)

# (key, label, transform); train/entropy_loss is SB3's negative entropy
METRIC_LABELS = (
    ('time/total_timesteps', 'steps', None),
    ('time/fps', 'fps', None),
    ('rollout/ep_rew_mean', 'train reward', None),
    ('rollout/ep_hits_mean', 'train hits', None),
    ('rollout/ep_bombs_mean', 'bombs / episode', None),
    ('train/entropy_loss', 'entropy', lambda v: -v),
    ('train/approx_kl', 'approx kl', None),
    ('train/explained_variance', 'explained var', None),
)
STAGE_HITS_PREFIX = 'rollout/ep_hits_mean_stage'
ROW = 21
STARTUP_CHECK = 4      # seconds the renderer watches a new ffmpeg before reporting the stream as started
STARTUP_TIMEOUT = 90   # seconds to wait for the renderer process to report
RESTART_DELAY = 10     # seconds before a stopped ffmpeg is started again

EVAL_DELTA_LABELS = (
    ('eval/mean_ep_frames', 'frames to hit', True),
    ('eval/mean_ep_hits', 'hits', False),
    ('eval/mean_ep_cleared', 'clear rate', True),
    ('eval/mean_reward', 'reward', True),
)


def load_font(size):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def format_value(value):
    if value is None:
        return '-'
    if abs(value) >= 1e5:
        return f'{value:,.0f}'
    if abs(value) >= 100:
        return f'{value:.0f}'
    return f'{value:.3g}'


def format_duration(seconds):
    seconds = int(seconds)
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes = seconds // 60
    if days:
        return f'{days}d {hours}h'
    if hours:
        return f'{hours}h {minutes:02d}m'
    return f'{minutes}m'


def format_delta(delta):
    if delta is None:
        return ''
    sign = '+' if delta > 0 else ''
    if abs(delta) >= 100:
        return f'{sign}{delta:.0f}'
    return f'{sign}{delta:.2g}'


def delta_color(delta, higher_is_better):
    if delta is None or delta == 0:
        return (150, 150, 170)
    improving = (delta > 0) == higher_is_better
    return (120, 220, 140) if improving else (240, 110, 110)


class StreamRenderer:
    """Composes the stream frames and feeds ffmpeg. Runs in its own process (see TwitchStream)."""

    def __init__(self, stream_key, title='touhou-ai', bitrate='2500k', total_steps=None, start_steps=0, eval_label='eval'):
        self.title = title
        self.eval_label = eval_label
        self.total_steps = total_steps
        self.start_steps = start_steps
        self.started_at = datetime.now()
        self.font = load_font(18)
        self.small_font = load_font(14)
        self.table_font = load_font(15)
        self.metrics = {}
        self.eval_history = []
        self.best_eval = {}
        self.status = 'waiting for the first eval'
        self.phase = 'starting'
        self.has_game_frame = False
        self.progress = None
        self.rate_samples = []
        self.lock = threading.Lock()
        self.latest_game_frame = np.zeros((GAME_HEIGHT, GAME_WIDTH, 3), dtype=np.uint8)
        self.stream_key = stream_key
        self.bitrate = bitrate
        self.restarts = 0
        self.process = self._start_ffmpeg()
        self.running = True
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()
        # ffmpeg only connects once frames arrive; a bad key or an unwritable file shows within seconds
        time.sleep(STARTUP_CHECK)
        if self.restarts or self.process.poll() is not None:
            code = self.process.poll()
            self.close()
            raise RuntimeError(f'ffmpeg stopped right after starting (exit code {code}); its message is above')

    def _start_ffmpeg(self):
        key = self.stream_key
        # 'file:<path>' records to a file instead of going live (for tests and benchmarks)
        output = ['-y', key[5:]] if key.startswith('file:') else [f'rtmp://live.twitch.tv/app/{key}']
        return subprocess.Popen([
            'ffmpeg', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{FRAME_WIDTH}x{GAME_HEIGHT}', '-r', str(FPS), '-i', '-',
            '-f', 'lavfi', '-i', 'anullsrc=channel_layout=stereo:sample_rate=44100',
            '-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency', '-pix_fmt', 'yuv420p',
            '-g', str(FPS * 2), '-b:v', self.bitrate, '-minrate', self.bitrate, '-maxrate', self.bitrate, '-bufsize', '5000k',
            '-c:a', 'aac', '-b:a', '64k', '-shortest',
            '-f', 'flv', *output,
        ], stdin=subprocess.PIPE)

    def _stop_ffmpeg(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=10)
        except Exception:
            self.process.kill()

    def update_metrics(self, metrics):
        with self.lock:
            self.metrics.update(metrics)

    def set_status(self, status):
        with self.lock:
            self.status = status

    def record_eval(self, metrics):
        with self.lock:
            self.eval_history.append(dict(metrics))
            self.eval_history = self.eval_history[-2:]
            for key, _, higher_is_better in EVAL_DELTA_LABELS:
                if key not in metrics:
                    continue
                current = self.best_eval.get(key)
                value = metrics[key]
                if current is None or (value > current if higher_is_better else value < current):
                    self.best_eval[key] = value

    def set_phase(self, phase):
        with self.lock:
            self.phase = phase

    def set_progress(self, timesteps, steps_to_eval, now=None):
        now = now or time.time()
        with self.lock:
            self.rate_samples.append((now, timesteps))
            self.rate_samples = [(t, n) for t, n in self.rate_samples if now - t < 120]
            self.progress = (timesteps, steps_to_eval)

    def _rate(self):
        if len(self.rate_samples) < 2:
            return None
        (t0, n0), (t1, n1) = self.rate_samples[0], self.rate_samples[-1]
        if t1 <= t0 or n1 <= n0:
            return None
        return (n1 - n0) / (t1 - t0)

    def _eta(self):
        rate = self._rate()
        if rate is None or self.progress is None:
            return None
        return self.progress[1] / rate

    def _completion_eta(self):
        if self.total_steps is None or self.progress is None:
            return None
        elapsed = (datetime.now() - self.started_at).total_seconds()
        done = self.progress[0] - self.start_steps
        if elapsed <= 0 or done <= 0:
            return None
        return (self.total_steps - self.progress[0]) / (done / elapsed)

    def push_frame(self, game_frame):
        with self.lock:
            self.latest_game_frame = game_frame
            self.has_game_frame = True

    def _compose(self):
        with self.lock:
            game = self.latest_game_frame
            metrics = dict(self.metrics)
            status = self.status
            phase = self.phase
            progress = self.progress
            eta = self._eta()
            history = list(self.eval_history)
            best = dict(self.best_eval)
            completion = self._completion_eta()
            has_game_frame = self.has_game_frame
        canvas = Image.new('RGB', (FRAME_WIDTH, GAME_HEIGHT), (16, 16, 24))
        canvas.paste(Image.fromarray(game), (0, 0))
        draw = ImageDraw.Draw(canvas)
        if not has_game_frame:
            # nothing is drawn until the eval env plays; say so instead of showing a black screen
            message = f'gameplay appears here\nduring each {self.eval_label}'
            draw.multiline_text((GAME_WIDTH // 2, GAME_HEIGHT // 2), message, font=self.font, fill=(150, 150, 170),
                                anchor='mm', align='center', spacing=8)
        x = GAME_WIDTH + 16
        draw.text((x, 12), self.title, font=self.font, fill=(240, 240, 240))
        draw.text((x, 38), phase, font=self.small_font, fill=(255, 210, 120))
        y = 58
        for line in textwrap.wrap(status, 34)[:1]:
            draw.text((x, y), line, font=self.small_font, fill=(180, 180, 200))
        y = 82
        if progress is not None and not phase.startswith('evaluating'):
            timesteps, remaining = progress
            eval_freq = remaining if remaining else 1
            eta_text = f'~{int(eta // 60)}m {int(eta % 60):02d}s' if eta is not None else '...'
            draw.text((x, y), f'next eval in {remaining:,} steps  {eta_text}', font=self.small_font, fill=(180, 180, 200))
            draw.rectangle((x, y + 18, x + 288, y + 26), outline=(90, 90, 110))
            span = self.metrics.get('_eval_span', remaining)
            filled = 0 if span <= 0 else int(288 * max(0.0, 1.0 - remaining / span))
            if filled > 0:
                draw.rectangle((x, y + 18, x + filled, y + 26), fill=(120, 180, 255))
            y += 36
        else:
            y += 8
        pulse = 0.6 + 0.4 * abs(math.sin(time.time() * 2))
        draw.ellipse((x + 276, 40, x + 288, 52), fill=(int(255 * pulse), int(80 * pulse), int(80 * pulse)))
        latest = history[-1] if history else {}
        previous = history[-2] if len(history) > 1 else {}
        draw.text((x, y), self.eval_label, font=self.small_font, fill=(200, 200, 220))
        draw.text((x + 140, y), 'latest', font=self.small_font, fill=(200, 200, 220))
        draw.text((x + 200, y), 'delta', font=self.small_font, fill=(200, 200, 220))
        draw.text((x + 252, y), 'best', font=self.small_font, fill=(200, 200, 220))
        y += 18
        for key, label, higher_is_better in EVAL_DELTA_LABELS:
            value = latest.get(key)
            delta = value - previous[key] if value is not None and key in previous else None
            is_best = value is not None and best.get(key) == value
            draw.text((x, y), label, font=self.small_font, fill=(150, 150, 170))
            draw.text((x + 140, y), format_value(value), font=self.table_font, fill=(120, 220, 140) if is_best else (240, 240, 240))
            draw.text((x + 200, y), format_delta(delta), font=self.table_font, fill=delta_color(delta, higher_is_better))
            draw.text((x + 252, y), format_value(best.get(key)), font=self.table_font, fill=(200, 200, 220))
            y += 22
        y += 6
        for key, label, transform in METRIC_LABELS:
            value = metrics.get(key)
            if value is not None and transform is not None:
                value = transform(value)
            draw.text((x, y + 2), label, font=self.small_font, fill=(150, 150, 170))
            draw.text((x + 150, y), format_value(value), font=self.font, fill=(240, 240, 240))
            y += ROW
        # training hits per stage on one line: "1:12  2:17  3:24 ..."
        stages = sorted(int(k[len(STAGE_HITS_PREFIX):]) for k in metrics
                        if k.startswith(STAGE_HITS_PREFIX) and k[len(STAGE_HITS_PREFIX):].isdigit())
        if stages:
            draw.text((x, y + 2), 'train hits by stage', font=self.small_font, fill=(150, 150, 170))
            y += 18
            cx = x
            for stage in stages:
                value = metrics[f'{STAGE_HITS_PREFIX}{stage}']
                draw.text((cx, y), f'{stage}:', font=self.small_font, fill=(150, 150, 170))
                cx += draw.textlength(f'{stage}:', font=self.small_font)
                text = f'{value:.0f}' if abs(value) >= 10 else f'{value:.1f}'
                draw.text((cx, y), text, font=self.table_font, fill=(240, 240, 240))
                cx += draw.textlength(text + '  ', font=self.table_font)
            y += 18
        y += 4
        elapsed = datetime.now() - self.started_at
        draw.text((x, y), f'started {self.started_at:%b %d %H:%M}, up {format_duration(elapsed.total_seconds())}', font=self.small_font, fill=(150, 150, 170))
        y += 18
        if self.total_steps is not None and progress is not None:
            pct = 100.0 * progress[0] / self.total_steps
            eta_text = f'ETA {format_duration(completion)}' if completion is not None else 'ETA ...'
            draw.text((x, y), f'{pct:.1f}% of {self.total_steps / 1e6:.0f}M steps, {eta_text}', font=self.small_font, fill=(150, 150, 170))
        return np.asarray(canvas)

    def _pump(self):
        interval = 1.0 / FPS
        while self.running:
            start = time.time()
            frame = self._compose()
            try:
                self.process.stdin.write(frame.tobytes())
            except (OSError, ValueError):
                if not self.running:
                    break
                # ffmpeg is gone: Twitch dropped the connection (it also ends broadcasts after 48 hours)
                self.restarts += 1
                print(f'stream: ffmpeg stopped (exit code {self.process.poll()}), restarting in {RESTART_DELAY} s', flush=True)
                self._stop_ffmpeg()
                deadline = time.time() + RESTART_DELAY
                while self.running and time.time() < deadline:
                    time.sleep(0.5)
                if self.running:
                    self.process = self._start_ffmpeg()
                continue
            time.sleep(max(0.0, interval - (time.time() - start)))

    def close(self):
        self.running = False
        if self.thread is not threading.current_thread():
            self.thread.join(timeout=5)
        self._stop_ffmpeg()


def _renderer_main(states, frames, ready, stream_key, kwargs, parent_pid):
    try:
        renderer = StreamRenderer(stream_key, **kwargs)
    except Exception as e:
        ready.put(f'{type(e).__name__}: {e}')
        return
    ready.put(None)

    def watch_parent():
        # the training process was killed: stop streaming instead of looping on the last frame
        while os.getppid() == parent_pid:
            time.sleep(1.0)
        renderer.close()
        os._exit(0)

    def read_frames():
        while True:
            renderer.push_frame(frames.get())

    threading.Thread(target=watch_parent, daemon=True).start()
    threading.Thread(target=read_frames, daemon=True).start()
    while True:
        name, payload = states.get()
        if name == 'close':
            break
        if name == 'start_steps':
            renderer.start_steps = payload[0]
        else:
            getattr(renderer, name)(*payload)
    renderer.close()


class TwitchStream:
    """The training side of the stream. Composing 30 frames a second in the training process competes
    with the rollout for the GIL (measured on a 32-vCPU pod, 30 envs: about 350 steps/s with the renderer
    in-process, 630 with it in its own process), so the renderer and ffmpeg run in their own process and
    this class only queues the updates.

    Game frames and state updates use separate queues: only the newest frames are kept (older ones are
    dropped when the renderer is busy), and a backlog of frames cannot push out an eval result. Nothing
    here blocks training, and a renderer that died is only reported: the run goes on without a stream.
    """

    def __init__(self, stream_key, title='touhou-ai', bitrate='2500k', total_steps=None, start_steps=0, eval_label='eval'):
        self.metrics = {}  # read by MetricsEvalCallback
        self._start_steps = start_steps
        self._warned = False
        ctx = multiprocessing.get_context('spawn')
        self._states = ctx.Queue(maxsize=4096)
        self._frames = ctx.Queue(maxsize=2)
        ready = ctx.Queue()
        for queue in (self._states, self._frames):
            # never wait at interpreter exit for a renderer that stopped reading
            queue.cancel_join_thread()
        kwargs = dict(title=title, bitrate=bitrate, total_steps=total_steps, start_steps=start_steps, eval_label=eval_label)
        self._process = ctx.Process(target=_renderer_main, name='twitch-stream', daemon=True,
                                    args=(self._states, self._frames, ready, stream_key, kwargs, os.getpid()))
        self._process.start()
        # fail at the start, as when the renderer was in this process, not silently hours later
        try:
            error = ready.get(timeout=STARTUP_TIMEOUT)
        except Empty:
            error = 'no answer from the renderer process'
        if error is not None:
            self._process.terminate()
            raise RuntimeError(f'the stream could not start: {error}')

    def _put(self, queue, item):
        if not self._process.is_alive():
            if not self._warned:
                self._warned = True
                print(f'stream: the renderer process stopped (exit code {self._process.exitcode}); training continues without a stream', flush=True)
            return
        try:
            queue.put_nowait(item)
        except Full:
            pass

    def _send(self, name, *payload):
        self._put(self._states, (name, payload))

    @property
    def start_steps(self):
        return self._start_steps

    @start_steps.setter
    def start_steps(self, value):
        self._start_steps = value
        self._send('start_steps', value)

    def update_metrics(self, metrics):
        self.metrics.update(metrics)
        self._send('update_metrics', dict(metrics))

    def set_status(self, status):
        self._send('set_status', status)

    def record_eval(self, metrics):
        self._send('record_eval', dict(metrics))

    def set_phase(self, phase):
        self._send('set_phase', phase)

    def set_progress(self, timesteps, steps_to_eval):
        self._send('set_progress', timesteps, steps_to_eval, time.time())

    def push_frame(self, game_frame):
        self._put(self._frames, game_frame)

    def close(self):
        if self._process.is_alive():
            try:
                self._states.put(('close', ()), timeout=5)
            except Full:
                pass
            self._process.join(timeout=20)
        if self._process.is_alive():
            self._process.terminate()
