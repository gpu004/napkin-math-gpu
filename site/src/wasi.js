const OK = 0;
const BAD_FILE = 8;
const NOT_SUPPORTED = 52;

class Exit extends Error {
  constructor(code) {
    super(`exit ${code}`);
    this.code = code;
  }
}

export function runCli(module, args) {
  const encoder = new TextEncoder();
  const argv = ["napkin", ...args].map((arg) => encoder.encode(`${arg}\0`));
  const written = { 1: [], 2: [] };
  let memory;
  const view = () => new DataView(memory.buffer);

  const supported = {
    args_sizes_get(count, size) {
      view().setUint32(count, argv.length, true);
      view().setUint32(size, argv.reduce((sum, arg) => sum + arg.length, 0), true);
      return OK;
    },
    args_get(pointers, buffer) {
      for (const arg of argv) {
        view().setUint32(pointers, buffer, true);
        new Uint8Array(memory.buffer).set(arg, buffer);
        pointers += 4;
        buffer += arg.length;
      }
      return OK;
    },
    environ_sizes_get(count, size) {
      view().setUint32(count, 0, true);
      view().setUint32(size, 0, true);
      return OK;
    },
    environ_get: () => OK,
    clock_time_get(_clock, _precision, out) {
      view().setBigUint64(out, BigInt(Date.now()) * 1_000_000n, true);
      return OK;
    },
    fd_prestat_get: () => BAD_FILE,
    fd_fdstat_get: () => BAD_FILE,
    fd_write(fd, vectors, count, out) {
      if (!written[fd]) return BAD_FILE;
      let total = 0;
      for (let i = 0; i < count; i++) {
        const start = view().getUint32(vectors + i * 8, true);
        const length = view().getUint32(vectors + i * 8 + 4, true);
        written[fd].push(new Uint8Array(memory.buffer).slice(start, start + length));
        total += length;
      }
      view().setUint32(out, total, true);
      return OK;
    },
    proc_exit(code) {
      throw new Exit(code);
    },
  };

  const wasi = Object.fromEntries(
    WebAssembly.Module.imports(module).map(({ name }) => [name, supported[name] ?? (() => NOT_SUPPORTED)]),
  );
  const instance = new WebAssembly.Instance(module, { wasi_snapshot_preview1: wasi });
  memory = instance.exports.memory;

  let code = 0;
  try {
    instance.exports._start();
  } catch (error) {
    if (!(error instanceof Exit)) throw error;
    code = error.code;
  }
  const text = (fd) => {
    const decoder = new TextDecoder();
    return written[fd].map((chunk) => decoder.decode(chunk, { stream: true })).join("");
  };
  return { ok: code === 0, text: code === 0 ? text(1) : text(2) || text(1) };
}
