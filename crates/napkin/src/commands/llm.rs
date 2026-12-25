//! `napkin llm`: memory, prefill and decode inputs for a transformer.

use std::fmt::Write as _;
use std::num::NonZeroU64;

use napkin::fit;
use napkin::llm::{self, Model, Workload};
use napkin::profile::{self, Dtype};
use napkin::units::{self, fmt_bytes, fmt_si};

use super::opt_bytes;

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// GPU profile to use.
    #[arg(long, default_value = "h100")]
    gpu: String,
    /// Compute and activation dtype.
    #[arg(long, value_enum, default_value_t = Dtype::Bf16)]
    dtype: Dtype,
    /// Number of transformer layers.
    #[arg(long)]
    layers: NonZeroU64,
    /// Hidden width.
    #[arg(long)]
    hidden: NonZeroU64,
    /// Query heads.
    #[arg(long)]
    heads: NonZeroU64,
    /// KV heads (equal to --heads for multi-head attention, fewer for GQA).
    #[arg(long)]
    kv_heads: NonZeroU64,
    /// Width of each attention head.
    #[arg(long)]
    head_dim: NonZeroU64,
    /// Parameter count, e.g. "70B".
    #[arg(long)]
    params: String,
    /// Bits per model weight.
    #[arg(long, default_value_t = 16.0)]
    weight_bits: f64,
    /// Bits per KV-cache element.
    #[arg(long, default_value_t = 16.0)]
    kv_bits: f64,
    /// Concurrent requests.
    #[arg(long, default_value = "1")]
    batch: NonZeroU64,
    /// Prompt tokens per request.
    #[arg(long)]
    prompt: NonZeroU64,
    /// Generated tokens per request.
    #[arg(long)]
    generated: NonZeroU64,
    /// Bytes every GPU holds regardless of GPU count, e.g. CUDA context and activation workspace.
    #[arg(long)]
    per_gpu: Option<String>,
    /// Per-GPU memory fraction held in reserve.
    #[arg(long)]
    headroom: Option<f64>,
}

impl Args {
    pub(super) fn run(&self) -> Result<String, String> {
        let p = profile::find(&self.gpu)?;
        let model = Model {
            layers: self.layers,
            hidden: self.hidden,
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            params: units::parse_count(&self.params).map_err(|e| e.to_string())?,
            weight_bits: self.weight_bits,
            kv_bits: self.kv_bits,
        };
        let workload = Workload {
            batch: self.batch,
            prompt_tokens: self.prompt,
            generated_tokens: self.generated,
            activation: self.dtype,
        };
        let recipe = llm::recipe(&model, &workload).map_err(|e| e.to_string())?;
        let per_gpu_bytes = opt_bytes(self.per_gpu.as_deref())?;
        let capacity = fit::fit(
            p,
            model.params,
            model.weight_bits,
            recipe.kv_cache_bytes,
            per_gpu_bytes,
            self.headroom.unwrap_or(0.1),
        )
        .map_err(|e| e.to_string())?;
        let group_size = self.heads.get() / self.kv_heads;
        let batch = self.batch.get();
        let prompt = self.prompt.get();
        let generated = self.generated.get();
        let layers = self.layers.get();
        let hidden = self.hidden.get();
        let heads = self.heads.get();
        let kv_heads = self.kv_heads.get();
        let head_dim = self.head_dim.get();
        let weight_bits = units::fmt_sig(model.weight_bits, 3);
        let kv_bits = units::fmt_sig(model.kv_bits, 3);
        let mut out = format!(
            "{} · {} params · {layers} layers · {heads} heads ({kv_heads} KV heads, GQA {group_size}:1) × {head_dim} head dim · hidden {hidden}\n",
            p.name, self.params
        );
        let _ = writeln!(
            out,
            "weights {weight_bits}-bit · KV {kv_bits}-bit · activations {} · batch {batch} × ({prompt} prompt + {generated} generated)\n",
            self.dtype
        );
        render_memory(&mut out, self, &model, &recipe, per_gpu_bytes);
        render_prefill(&mut out, self, &recipe);
        render_decode(&mut out, self, &recipe);

        if capacity.fits_one {
            let _ = writeln!(
                out,
                "\nfits on one {}: {} of {} usable",
                p.name,
                fmt_bytes(capacity.working_bytes, 3),
                fmt_bytes(capacity.usable_bytes_per_gpu, 3)
            );
        } else {
            let _ = writeln!(
                out,
                "\nhypothetical: the {} working set exceeds {} usable on one {},\nso both estimates assume one GPU's bandwidth and compute. Sharding needs at least {} GPUs;\nit divides weights and KV, not per-GPU memory, and a tensor-parallel speedup needs\na communication term (napkin collective) before you claim one.",
                fmt_bytes(capacity.working_bytes, 3),
                fmt_bytes(capacity.usable_bytes_per_gpu, 3),
                p.name,
                capacity.min_gpus
            );
        }
        Ok(out)
    }
}

fn byte_arg(bytes: f64) -> String {
    fmt_bytes(bytes, 3).replace(' ', "")
}

fn flops_arg(flops: f64) -> String {
    fmt_si(flops, 3)
}

fn fmt_tokens(value: f64) -> String {
    format!("{value:.0}")
}

fn render_memory(
    out: &mut String,
    args: &Args,
    model: &Model,
    recipe: &llm::Recipe,
    per_gpu_bytes: f64,
) {
    let layers = args.layers.get();
    let batch = args.batch.get();
    let prompt = args.prompt.get();
    let generated = args.generated.get();
    let kv_heads = args.kv_heads.get();
    let head_dim = args.head_dim.get();
    let weight_bits = units::fmt_sig(model.weight_bits, 3);
    out.push_str("memory: what must stay resident\n");
    let _ = writeln!(
        out,
        "{:<13}{} × {} / 8 = {}",
        "weights",
        args.params,
        weight_bits,
        fmt_bytes(recipe.weight_bytes, 3)
    );
    let _ = writeln!(
        out,
        "{:<13}2 × {layers} layers × {kv_heads} KV heads × {head_dim} × {} B = {}",
        "KV/token",
        units::fmt_sig(model.kv_bits / 8.0, 3),
        fmt_bytes(recipe.kv_bytes_per_token, 3)
    );
    let _ = writeln!(
        out,
        "{:<13}{batch} × ({prompt} + {generated}) = {}",
        "live tokens",
        fmt_tokens(recipe.live_tokens)
    );
    let _ = writeln!(
        out,
        "{:<13}{} × {} = {}",
        "KV cache",
        fmt_bytes(recipe.kv_bytes_per_token, 3),
        fmt_tokens(recipe.live_tokens),
        fmt_bytes(recipe.kv_cache_bytes, 3)
    );
    let _ = write!(
        out,
        "$ napkin fit --gpu {} --params {} --bits {} --extra {}",
        args.gpu,
        args.params,
        weight_bits,
        byte_arg(recipe.kv_cache_bytes)
    );
    if args.per_gpu.is_some() {
        let _ = write!(out, " --per-gpu {}", byte_arg(per_gpu_bytes));
    }
    if let Some(headroom) = args.headroom {
        let _ = write!(out, " --headroom {}", units::fmt_sig(headroom, 3));
    }
    out.push_str("\n\n");
}

fn render_prefill(out: &mut String, args: &Args, recipe: &llm::Recipe) {
    let batch = args.batch.get();
    let prompt = args.prompt.get();
    let layers = args.layers.get();
    let hidden = args.hidden.get();
    let heads = args.heads.get();
    let head_dim = args.head_dim.get();
    let prefill_tokens = recipe.prefill.tokens;
    let _ = writeln!(
        out,
        "prefill: one forward over {batch} × {prompt} = {} prompt tokens",
        fmt_tokens(prefill_tokens)
    );
    let _ = writeln!(
        out,
        "{:<13}2 × {} × {} = {} FLOP",
        "linear",
        args.params,
        fmt_tokens(prefill_tokens),
        flops_arg(recipe.prefill.linear_flops)
    );
    let _ = writeln!(
        out,
        "{:<13}2 × {layers} × {heads} × {head_dim} × {batch} × {prompt}² (causal) = {} FLOP",
        "attention",
        flops_arg(recipe.prefill.attention_flops)
    );
    let _ = writeln!(
        out,
        "{:<13}read once = {}",
        "weights",
        fmt_bytes(recipe.prefill.weight_bytes, 3)
    );
    let _ = writeln!(
        out,
        "{:<13}{} × {} = {}",
        "KV write",
        fmt_bytes(recipe.kv_bytes_per_token, 3),
        fmt_tokens(prefill_tokens),
        fmt_bytes(recipe.prefill.kv_bytes, 3)
    );
    let _ = writeln!(
        out,
        "{:<13}2 × {layers} × {} × {hidden} × {} B (floor) = {}",
        "activations",
        fmt_tokens(prefill_tokens),
        units::fmt_sig(llm::element_bytes(args.dtype), 3),
        fmt_bytes(recipe.prefill.activation_bytes, 3)
    );
    let _ = writeln!(
        out,
        "$ napkin estimate --gpu {} --dtype {} --flops {} --bytes {}",
        args.gpu,
        args.dtype,
        flops_arg(recipe.prefill.flops()),
        byte_arg(recipe.prefill.hbm_bytes())
    );
    out.push('\n');
}

fn render_decode(out: &mut String, args: &Args, recipe: &llm::Recipe) {
    let batch = args.batch.get();
    let layers = args.layers.get();
    let hidden = args.hidden.get();
    let heads = args.heads.get();
    let head_dim = args.head_dim.get();
    let decode_bytes = recipe.decode.hbm_bytes();
    let context = fmt_tokens(recipe.decode_context);
    let _ = writeln!(
        out,
        "decode step: {batch} new tokens at context {context} (the last, largest step)"
    );
    let _ = writeln!(
        out,
        "{:<13}2 × {} × {batch} = {} FLOP",
        "linear",
        args.params,
        flops_arg(recipe.decode.linear_flops)
    );
    let _ = writeln!(
        out,
        "{:<13}4 × {layers} × {heads} × {head_dim} × {batch} × {context} = {} FLOP",
        "attention",
        flops_arg(recipe.decode.attention_flops)
    );
    let _ = writeln!(
        out,
        "{:<13}read once, shared by {batch} requests = {}",
        "weights",
        fmt_bytes(recipe.decode.weight_bytes, 3)
    );
    let _ = writeln!(
        out,
        "{:<13}{} × {batch} × {context} = {}",
        "KV read",
        fmt_bytes(recipe.kv_bytes_per_token, 3),
        fmt_bytes(recipe.decode.kv_bytes, 3)
    );
    let _ = writeln!(
        out,
        "{:<13}2 × {layers} × {batch} × {hidden} × {} B (floor) = {}",
        "activations",
        units::fmt_sig(llm::element_bytes(args.dtype), 3),
        fmt_bytes(recipe.decode.activation_bytes, 3)
    );
    let _ = writeln!(
        out,
        "{:<13}{} / {batch} = {}",
        "per token",
        fmt_bytes(decode_bytes, 3),
        fmt_bytes(decode_bytes / recipe.decode.tokens, 3)
    );
    let _ = writeln!(
        out,
        "$ napkin estimate --gpu {} --dtype {} --flops {} --bytes {}",
        args.gpu,
        args.dtype,
        flops_arg(recipe.decode.flops()),
        byte_arg(decode_bytes)
    );
}
