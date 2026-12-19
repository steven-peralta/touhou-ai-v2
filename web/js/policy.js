// The exported policy (src/export_onnx.py): one agent step per call, LSTM states kept here.
export class Policy {
  // ort: the onnxruntime-web (or -node) module. meta: the model's .json.
  static async load(ort, meta, modelData, sessionOptions = {}) {
    const session = await ort.InferenceSession.create(modelData, sessionOptions);
    return new Policy(ort, meta, session);
  }

  constructor(ort, meta, session) {
    this.ort = ort;
    this.meta = meta;
    this.session = session;
    this.flat = new Float32Array(meta.flat_sizes.reduce((a, b) => a + b, 0));
    this.reset();
  }

  reset() {
    const zeros = () => new this.ort.Tensor('float32', new Float32Array(this.meta.lstm_size), [1, 1, this.meta.lstm_size]);
    this.states = { h_pi: zeros(), c_pi: zeros(), h_vf: zeros(), c_vf: zeros() };
  }

  // obs: Engine.observation(). Returns {logits: Float32Array, value: number}.
  async step(obs) {
    const { Tensor } = this.ort;
    const feeds = { ...this.states };
    for (const name of ['bullets', 'enemies', 'items', 'lasers']) {
      const table = obs[name];
      // a copy: the observation is a view of the engine's memory, which the session must not hold on to
      feeds[name] = new Tensor('float32', table.data.slice(), [1, Math.max(table.rows, 1), table.width]);
    }
    // the flat rows in the order of the model's keys: game_boss, game_closest_bullet, ...
    let offset = 0;
    for (const key of this.meta.flat_keys) {
      const row = obs[key.replace(/^game_/, '')].data;
      this.flat.set(row, offset);
      offset += row.length;
    }
    feeds.flat = new Tensor('float32', this.flat.slice(), [1, this.flat.length]);

    const out = await this.session.run(feeds);
    this.states = { h_pi: out.h_pi_out, c_pi: out.c_pi_out, h_vf: out.h_vf_out, c_vf: out.c_vf_out };
    return { logits: out.logits.data, value: out.value.data[0] };
  }

  // The action for these logits: the most likely choice of each branch, or a sample when random is given.
  action(logits, random = null) {
    const action = [];
    let offset = 0;
    for (const n of this.meta.action_dims) {
      const branch = logits.subarray(offset, offset + n);
      offset += n;
      let choice = 0;
      if (random) {
        const max = Math.max(...branch);
        const weights = Array.from(branch, (v) => Math.exp(v - max));
        let r = random() * weights.reduce((a, b) => a + b, 0);
        for (choice = 0; choice < n - 1; choice++) {
          r -= weights[choice];
          if (r < 0) break;
        }
      } else {
        for (let i = 1; i < n; i++) if (branch[i] > branch[choice]) choice = i;
      }
      action.push(choice);
    }
    return action;
  }
}
