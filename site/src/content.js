export const GPUS = ["h100", "a100", "b200", "b300"];

export const RACE = [
  { name: "inside HBM", stage: "memory", color: "memory", flags: "--bytes 1GB" },
  { name: "GPU to GPU", stage: "g2g", color: "link", flags: "--bytes 0 --g2g 1GB" },
  { name: "host to GPU", stage: "h2d", color: "host", flags: "--bytes 0 --h2d 1GB" },
];
export const raceCommand = (gpu, { flags }) => `estimate --gpu ${gpu} --flops 0 ${flags}`;
export const summaryCommand = (gpu) => `summary --gpu ${gpu}`;

export const PRESETS = [
  {
    name: "read a prompt",
    say: "Llama-3-70B reads 16,384 prompt tokens. One pass over the weights serves all of them, so the arithmetic is the slow part.",
    command: "estimate --gpu h100 --dtype bf16 --flops 2.34P --bytes 188GB",
  },
  {
    name: "write 8 tokens",
    say: "The same model writes one token for each of 8 requests. It still has to read all the weights, so now memory is the slow part.",
    command: "estimate --gpu h100 --dtype bf16 --flops 1.17T --bytes 147GB",
  },
  {
    name: "does it fit?",
    say: "Both of those pretend that one H100 can hold the model. It can’t.",
    command: "fit --gpu h100 --params 70B --bits 16 --extra 6.71GB",
  },
  {
    name: "a mixed job",
    say: "Upload 2 GB, then do 200 TFLOP over 1 TB of memory traffic in 20 kernels.",
    command: "estimate --gpu h100 --dtype bf16 --flops 200T --bytes 1TB --h2d 2GB --launches 20",
  },
  {
    name: "what does it cost?",
    say: "Ten seconds of work on 8 GPUs, after 44 seconds of loading weights. You pay for the loading too.",
    command: "cost --gpus 8 --price 4.29 --time 10s --startup 44s",
  },
];
export const FIRST_PRESET = 1;

export const QUESTIONS = [
  {
    ask: "An H100 copies a 1 GiB buffer to another place in its own memory. How long does it take?",
    work: ["bytes   1 GiB read + 1 GiB written ≈ 2.1 GB", "time    2.1 GB ÷ 3 TB/s ≈ 0.7 ms"],
    lesson: "A copy moves twice the size of its buffer.",
    napkin: 0.7e-3,
    command: "estimate --gpu h100 --flops 0 --bytes 2GiB",
  },
  {
    ask: "You upload 10,000 vectors of 4 KB to an H100, and wait for each copy before you start the next. How long does it take?",
    work: ["waiting   10,000 × 6 μs = 60 ms", "bytes     40 MB ÷ 60 GB/s ≈ 0.7 ms"],
    lesson: "Nearly all of it is waiting. One packed copy takes under 1 ms.",
    napkin: 60e-3,
    command: "estimate --gpu h100 --flops 0 --bytes 0 --h2d 40MB --h2d-copies 10000",
  },
  {
    ask: "An H100 multiplies two dense 8192 × 8192 matrices in bf16. How long does it take?",
    work: ["work    2 × 8192³ ≈ 1.1 TFLOP", "time    1.1 TFLOP ÷ 700 TFLOP/s ≈ 1.6 ms"],
    lesson: "Each output number needs 8192 multiplies and 8192 adds.",
    napkin: 1.6e-3,
    command: "estimate --gpu h100 --dtype bf16 --gemm 8192x8192x8192",
  },
  {
    ask: "Llama-3-70B has 140 GB of 16-bit weights, already in pinned host RAM. How long do they take to reach the GPUs over one host link?",
    work: ["time    140 GB ÷ 60 GB/s ≈ 2.3 s"],
    lesson: "Getting them into RAM from disk or blob storage takes 10 to 20 times longer.",
    napkin: 2.3,
    command: "estimate --gpu h100 --flops 0 --bytes 0 --h2d 140GB",
  },
  {
    ask: "Pretend one H100 could hold Llama-3-70B. Writing one token for each of 8 requests reads 147 GB. How long does that step take?",
    work: ["memory    147 GB ÷ 3 TB/s ≈ 50 ms", "compute   1.2 TFLOP ÷ 700 TFLOP/s ≈ 2 ms"],
    lesson: "The slower side decides, so more FLOPs would not help.",
    napkin: 50e-3,
    command: "estimate --gpu h100 --dtype bf16 --flops 1.17T --bytes 147GB",
  },
];

export const CACHED_COMMANDS = [
  ...GPUS.flatMap((gpu) => [summaryCommand(gpu), ...RACE.map((lane) => raceCommand(gpu, lane))]),
  ...PRESETS.map(({ command }) => command),
  ...QUESTIONS.map(({ command }) => command),
];
