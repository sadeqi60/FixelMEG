// Promise-based RPC to the engine worker.
export class EngineClient {
  constructor() {
    this.w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    this.seq = 0; this.pending = new Map();
    this.ready = new Promise((res, rej) => { this._res = res; this._rej = rej; });
    this.w.onmessage = (e) => {
      const m = e.data;
      if (m.ready !== undefined) { m.ready ? this._res(m) : this._rej(new Error(m.error)); return; }
      const p = this.pending.get(m.id);
      if (!p) return;
      if (m.progress) { p.onProgress && p.onProgress(...m.progress); return; }
      this.pending.delete(m.id);
      if (m.error) p.reject(new Error(m.error)); else p.resolve(m.result, m.ms);
    };
    this.w.onerror = (e) => this._rej(e);
  }
  call(method, args = [], onProgress = null, transfer = []) {
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      this.w.postMessage({ id, method, args }, transfer);
    });
  }
  async json(method, args = [], onProgress = null, transfer = []) {
    return JSON.parse(await this.call(method, args, onProgress, transfer));
  }
}
