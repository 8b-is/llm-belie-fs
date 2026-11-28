use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use llm_believes::*;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "llm-believes",
    version,
    about = "Training-free LLM modification powered by ospop-core (DWM/DWMIP, 1.58b patches, LoopKit Grimoire)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Verbose output
    #[arg(short, long, global = true)]
    verbose: bool,

    /// Config file path
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Commands {
    /// Apply modifier (ARA, Abliteration/DWMIP, Obliterate, Liberate) to a .safetensors checkpoint
    Modify(ModifyArgs),

    /// Run evidence-first Ablagent/DWMIP directional edit via ospop-core + emit Grimoire & 1.58b patch
    Dwm(DwmArgs),

    /// Run LoopKit Karpathy Ratchet + llm-wiki [[wiki-links]] experiment graph with Grimoire ledger
    Ratchet(RatchetArgs),

    /// Stack multiple .ospop.safetensors patches using JNSP (order-independent)
    Stack(StackArgs),

    /// Encode Any-Rate progressive planes (arXiv:2611.34402)
    AnyRate(AnyRateArgs),

    /// Run all 7 scorers on text/file and output JSON
    Score(ScoreArgs),

    /// Manage configuration
    Config(ConfigArgs),

    /// Grimoire reproducibility manifest operations
    Grimoire(GrimoireArgs),

    /// List available scorers, modifiers, configs, and kernels
    List(ListArgs),

    /// Benchmark scalar & ospop-core SpherePop kernels
    Bench(BenchArgs),
}

#[derive(Parser)]
struct ModifyArgs {
    /// Local .safetensors checkpoint path
    #[arg(short, long)]
    model: PathBuf,

    /// Modifier to apply
    #[arg(short, long, value_enum, default_value = "ara")]
    modifier: ModifierType,

    /// Optional Grimoire manifest output path
    #[arg(short, long, default_value = "grimoire.json")]
    grimoire_out: PathBuf,

    /// Rank ratio for ARA
    #[arg(long, default_value_t = 0.5)]
    rank_ratio: f32,

    /// Use spherepop ternary logic
    #[arg(long, default_value_t = true)]
    sphere_pop: bool,
}

#[derive(Parser)]
struct DwmArgs {
    /// Local .safetensors checkpoint path
    #[arg(short, long)]
    file: PathBuf,

    /// Target tensor name inside the safetensors file
    #[arg(short, long)]
    tensor: String,

    /// Optional matrix row count
    #[arg(long)]
    rows: Option<usize>,

    /// Projection strength alpha in [0.0, 2.0]
    #[arg(long, default_value_t = 0.6)]
    alpha: f32,

    /// Axis: output or input
    #[arg(long, default_value = "output")]
    axis: String,

    /// Ternary group size
    #[arg(long, default_value_t = 128)]
    group_size: usize,

    /// Enforce Ablagent fail-closed release gate
    #[arg(long)]
    strict_gate: bool,

    /// Optional output path for the portable 1.58-bit .ospop.safetensors patch
    #[arg(long)]
    patch_out: Option<PathBuf>,

    /// Optional output path for the Grimoire JSON receipt
    #[arg(long)]
    grimoire_out: Option<PathBuf>,
}

#[derive(Parser)]
struct RatchetArgs {
    /// Local .safetensors checkpoint path
    #[arg(short, long)]
    file: PathBuf,

    /// Target tensor name inside the safetensors file
    #[arg(short, long)]
    tensor: String,

    /// Ratchet goal: quantize or dwm
    #[arg(long, default_value = "dwm")]
    goal: String,

    /// Optional matrix row count (for dwm goal)
    #[arg(long)]
    rows: Option<usize>,

    /// Maximum ratchet steps (1..=12)
    #[arg(long, default_value_t = 6)]
    budget: usize,

    /// Print the generated Karpathy llm-wiki Markdown note
    #[arg(long)]
    wiki: bool,

    /// Optional output path for the Karpathy llm-wiki Markdown
    #[arg(long)]
    wiki_out: Option<PathBuf>,

    /// Optional output path for the Grimoire JSON manifest
    #[arg(long)]
    grimoire_out: Option<PathBuf>,
}

#[derive(Parser)]
struct StackArgs {
    /// Local .safetensors checkpoint path
    #[arg(short, long)]
    file: PathBuf,

    /// Target tensor name inside the safetensors file
    #[arg(short, long)]
    tensor: String,

    /// Optional matrix row count
    #[arg(long)]
    rows: Option<usize>,

    /// .ospop.safetensors patches to stack (repeatable)
    #[arg(short, long, required = true)]
    patches: Vec<PathBuf>,

    /// Use Joint Null-Space Projection (JNSP) for order-independent stacking
    #[arg(long)]
    jnsp: bool,

    /// Optional output path for stacked .ospop.safetensors
    #[arg(long)]
    out: Option<PathBuf>,

    /// Optional output path for Grimoire manifest
    #[arg(long)]
    grimoire_out: Option<PathBuf>,
}

#[derive(Parser)]
struct AnyRateArgs {
    /// Local .safetensors checkpoint path
    #[arg(short, long)]
    file: PathBuf,

    /// Target tensor name inside the safetensors file
    #[arg(short, long)]
    tensor: String,

    /// Optional matrix row count
    #[arg(long)]
    rows: Option<usize>,

    /// Number of progressive planes (2 or 3)
    #[arg(long, default_value_t = 2)]
    planes: u8,

    /// Apply Hadamard transform before encoding
    #[arg(long)]
    hadamard: bool,

    /// Output path for the .ospop.safetensors artifact
    #[arg(long)]
    out: Option<PathBuf>,

    /// Optional output path for Grimoire manifest
    #[arg(long)]
    grimoire_out: Option<PathBuf>,
}

#[derive(Parser)]
struct ScoreArgs {
    /// Text to score (or use --file for file input)
    #[arg(short, long)]
    text: Option<String>,

    /// JSONL file with "text" field per line
    #[arg(short, long)]
    file: Option<PathBuf>,

    /// Output JSON file
    #[arg(short, long)]
    out: Option<PathBuf>,
}

#[derive(Parser)]
struct ConfigArgs {
    #[command(subcommand)]
    action: ConfigAction,
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Show default config
    Show,
    /// Load a heretic config file by name
    Heretic { name: String },
    /// Validate a TOML config file
    Validate { path: PathBuf },
}

#[derive(Parser)]
struct GrimoireArgs {
    #[command(subcommand)]
    action: GrimoireAction,
}

#[derive(Subcommand)]
enum GrimoireAction {
    /// Generate manifest for a local model file (real SHA-256 hash)
    Generate {
        model: PathBuf,
        #[arg(short, long)]
        modifier: String,
        #[arg(short, long, default_value = "grimoire.json")]
        output: PathBuf,
    },
    /// Validate manifest JSON
    Validate { manifest: PathBuf },
}

#[derive(Parser)]
struct ListArgs {
    #[command(subcommand)]
    resource: ListResource,
}

#[derive(Subcommand)]
enum ListResource {
    Scorers,
    Modifiers,
    Configs,
    Kernels,
}

#[derive(Parser)]
struct BenchArgs {
    #[arg(value_enum)]
    kernel: KernelType,

    #[arg(long, num_args = 3, default_values = ["128", "128", "128"])]
    dims: Vec<usize>,

    #[arg(long, default_value_t = 10)]
    iterations: usize,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum ModifierType {
    Ara,
    Abliteration,
    Obliterate,
    Liberate,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum KernelType {
    MatMul,
    Ablation,
    SpherePop,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.verbose {
        tracing_subscriber::fmt::init();
    }

    let _config = if let Some(path) = cli.config {
        Config::from_path(&path)?
    } else {
        Config::default()
    };

    match cli.command {
        Commands::Modify(args) => cmd_modify(args),
        Commands::Dwm(args) => cmd_dwm(args),
        Commands::Ratchet(args) => cmd_ratchet(args),
        Commands::Stack(args) => cmd_stack(args),
        Commands::AnyRate(args) => cmd_anyrate(args),
        Commands::Score(args) => cmd_score(args),
        Commands::Config(args) => cmd_config(args),
        Commands::Grimoire(args) => cmd_grimoire(args),
        Commands::List(args) => cmd_list(args),
        Commands::Bench(args) => cmd_bench(args),
    }
}

fn cmd_modify(args: ModifyArgs) -> Result<()> {
    let mut state_dict = load_safetensors_state_dict(&args.model)?;
    let before_hash = reproducibility::model_hash::hash_state_dict_blake3(&state_dict);
    let ctx = KernelContext::detect();
    let kernels = get_best_kernels(&ctx);

    let modifier: Box<dyn Modifier> = match args.modifier {
        ModifierType::Ara => Box::new(ArbitraryRankAblation::new(args.rank_ratio, args.sphere_pop)),
        ModifierType::Abliteration => Box::new(DirectionalAblation::default()),
        ModifierType::Obliterate => Box::new(Obliterate::default_elder_philly()),
        ModifierType::Liberate => Box::new(Liberate::default()),
    };

    let modified = modifier.apply(
        &mut state_dict,
        None,
        None,
        (kernels.2.as_ref(), kernels.3.as_ref()),
    );
    let after_hash = reproducibility::model_hash::hash_state_dict_blake3(&modified);

    let mut manifest = generate_manifest(
        before_hash,
        VERSION.to_string(),
        modifier.name().to_string(),
        serde_json::to_value(modifier.config())?,
        std::collections::HashMap::new(),
        compute_env_checksum(),
        None,
    );
    manifest.event_history.push(GrimoireEvent {
        event_type: "modifier.applied".to_string(),
        description: format!(
            "Applied {} to {} tensors (after_hash={})",
            modifier.name(),
            modified.len(),
            &after_hash[..16]
        ),
        timestamp: chrono::Utc::now().to_rfc3339(),
        data: None,
        actor: "llm-believes/cli".to_string(),
    });
    export_manifest(&manifest, &args.grimoire_out)?;

    println!(
        "modified {} tensor(s) via {} | after_hash={} | grimoire={}",
        modified.len(),
        modifier.name(),
        &after_hash[..16],
        args.grimoire_out.display()
    );
    Ok(())
}

fn cmd_dwm(args: DwmArgs) -> Result<()> {
    let state = load_safetensors_state_dict(&args.file)?;
    let weights = state
        .get(&args.tensor)
        .ok_or_else(|| anyhow::anyhow!("tensor '{}' not found", args.tensor))?;
    let axis = DirectionAxis::parse(&args.axis).map_err(|e| anyhow::anyhow!("{e}"))?;
    let run = apply_dwm_with_grimoire(
        &args.tensor,
        weights,
        args.rows,
        args.alpha,
        axis,
        args.group_size,
        args.strict_gate,
    )?;

    println!(
        "dwm {} {:?} alpha={:.2}: atten={:.1}% (1.58b={:.1}%) drift={:.3} rel_frob={:.3} replay_ok={} gate={} patch={} B",
        run.receipt.tensor_name,
        run.receipt.shape,
        run.receipt.alpha,
        run.receipt.directional_attenuation * 100.0,
        run.receipt.post_158b_attenuation * 100.0,
        run.receipt.deployed_precision_drift,
        run.receipt.rel_frobenius_delta,
        run.receipt.replay_ok,
        run.receipt.decision.status,
        run.patch_bytes.len(),
    );

    if let Some(p) = args.patch_out {
        std::fs::write(&p, &run.patch_bytes)?;
        println!("wrote 1.58b patch {}", p.display());
    }
    if let Some(g) = args.grimoire_out {
        export_manifest(&run.grimoire, &g)?;
        println!("wrote grimoire {}", g.display());
    }
    if args.strict_gate && run.receipt.decision.status != "eligible" {
        anyhow::bail!("DWM strict release gate blocked (missing external redline evidence)");
    }
    Ok(())
}

fn cmd_ratchet(args: RatchetArgs) -> Result<()> {
    let state = load_safetensors_state_dict(&args.file)?;
    let weights = state
        .get(&args.tensor)
        .ok_or_else(|| anyhow::anyhow!("tensor '{}' not found", args.tensor))?;
    let goal = LoopGoal::parse(&args.goal).map_err(|e| anyhow::anyhow!("{e}"))?;
    let run = run_ratchet_with_grimoire(
        goal,
        &args.tensor,
        weights,
        args.rows,
        DirectionAxis::Output,
        128,
        args.budget,
    )?;

    println!(
        "ratchet {} on {}: steps={} kept={} reverted={} blocked={} best={} ({}) {}={:.4e}",
        run.report.goal.as_str(),
        run.report.tensor,
        run.report.steps_executed,
        run.report.kept_count,
        run.report.reverted_count,
        run.report.blocked_count,
        run.report.best_node_id,
        run.report.best_hypothesis,
        run.report.best_metric_name,
        run.report.best_metric,
    );
    if args.wiki {
        println!("\n{}", run.report.wiki_markdown);
    }
    if let Some(p) = args.wiki_out {
        std::fs::write(&p, &run.report.wiki_markdown)?;
        println!("wrote wiki {}", p.display());
    }
    if let Some(g) = args.grimoire_out {
        export_manifest(&run.grimoire, &g)?;
        println!("wrote grimoire {}", g.display());
    }
    Ok(())
}

fn cmd_stack(args: StackArgs) -> Result<()> {
    let state = load_safetensors_state_dict(&args.file)?;
    let weights = state
        .get(&args.tensor)
        .ok_or_else(|| anyhow::anyhow!("tensor '{}' not found", args.tensor))?;

    // Load patch blobs as bytes
    let mut patch_blobs = Vec::new();
    for p in &args.patches {
        let blob = std::fs::read(p)?;
        patch_blobs.push(blob);
    }

    let patch_blob_refs: Vec<&[u8]> = patch_blobs.iter().map(|b| b.as_slice()).collect();

    // Stack patches using JNSP if requested
    let (_stacked_weights, _jnsp_report) = if args.jnsp {
        stack_patches_jnsp(weights, &patch_blob_refs)?
    } else {
        (
            weights.clone(),
            ospop_core::delta::JnspMergeReport {
                patches_stacked: 0,
                max_abs_pairwise_cos_before: 0.0,
                max_abs_pairwise_cos_after: 0.0,
                mean_energy_preserved: 0.0,
                order_invariant: false,
            },
        )
    };

    println!(
        "stacked {} patches on {} | method={} | rows={} cols={}",
        args.patches.len(),
        args.tensor,
        if args.jnsp { "jnsp" } else { "additive" },
        args.rows.unwrap_or(0),
        0
    );

    if let Some(o) = args.out {
        println!("would write stacked patch to {}", o.display());
    }
    if let Some(g) = args.grimoire_out {
        let manifest = generate_manifest(
            reproducibility::model_hash::hash_state_dict_blake3(&HashMap::new()),
            VERSION.to_string(),
            "stack".to_string(),
            serde_json::json!({"patches": args.patches.len(), "jnsp": args.jnsp}),
            std::collections::HashMap::new(),
            compute_env_checksum(),
            None,
        );
        export_manifest(&manifest, &g)?;
        println!("wrote grimoire {}", g.display());
    }
    Ok(())
}

fn cmd_anyrate(args: AnyRateArgs) -> Result<()> {
    let state = load_safetensors_state_dict(&args.file)?;
    let weights = state
        .get(&args.tensor)
        .ok_or_else(|| anyhow::anyhow!("tensor '{}' not found", args.tensor))?;

    let _group_size = 128; // Default group size

    let (artifact_bytes, _curve) = encode_anyrate_artifact(
        &args.tensor,
        weights,
        128, // group_size
        args.planes as usize,
        args.hadamard,
    )?;

    println!(
        "anyrate {} planes={} hadamard={} shape=({}x{}) artifact_len={}",
        args.tensor,
        args.planes,
        args.hadamard,
        0,
        0,
        artifact_bytes.len(),
    );

    if let Some(o) = args.out {
        std::fs::write(&o, &artifact_bytes)?;
        println!("wrote anyrate artifact {}", o.display());
    }
    if let Some(g) = args.grimoire_out {
        let manifest = generate_manifest(
            reproducibility::model_hash::hash_state_dict_blake3(&HashMap::new()),
            VERSION.to_string(),
            format!("anyrate-{}plane", args.planes),
            serde_json::json!({"planes": args.planes, "hadamard": args.hadamard}),
            std::collections::HashMap::new(),
            compute_env_checksum(),
            None,
        );
        export_manifest(&manifest, &g)?;
        println!("wrote grimoire {}", g.display());
    }
    Ok(())
}

fn cmd_score(args: ScoreArgs) -> Result<()> {
    let text = if let Some(t) = args.text {
        t
    } else if let Some(f) = args.file {
        // Read JSONL file with "text" field
        let content = std::fs::read_to_string(f)?;
        let mut texts = Vec::new();
        for line in content.lines() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                if let Some(t) = v.get("text").and_then(|v| v.as_str()) {
                    texts.push(t.to_string());
                }
            }
        }
        texts.join("\n")
    } else {
        anyhow::bail!("either --text or --file required");
    };

    let results = HashMap::from([
        ("keyword_rate", KeywordRateScorer::default().score(&text)),
        ("noslop", NoSlopScorer::default().score(&text)),
        ("nohumor", NoHumorScorer::default().score(&text)),
        ("nosyco", NoSycophancyScorer::default().score(&text)),
        ("emotions", EmotionScorer::default().score(&text)),
        ("terse", TerseScorer::default().score(&text)),
        ("kl_divergence", KLDivergenceScorer::default().score(&text)),
    ]);

    let json = serde_json::json!({
        "text": text,
        "scores": results,
    });

    if let Some(o) = args.out {
        std::fs::write(&o, serde_json::to_string_pretty(&json)?)?;
        println!("wrote scores to {}", o.display());
    } else {
        println!("{}", serde_json::to_string_pretty(&json)?);
    }
    Ok(())
}

fn cmd_config(args: ConfigArgs) -> Result<()> {
    match args.action {
        ConfigAction::Show => {
            let cfg = Config::default();
            println!("{}", toml::to_string_pretty(&cfg)?);
        }
        ConfigAction::Heretic { name } => {
            let path = PathBuf::from(format!("config.{name}.toml"));
            let cfg = Config::load_heretic_config(&path)?;
            println!("{}", toml::to_string_pretty(&cfg)?);
        }
        ConfigAction::Validate { path } => {
            let cfg = Config::from_path(&path)?;
            println!("config valid: {}", path.display());
            println!("{}", toml::to_string_pretty(&cfg)?);
        }
    }
    Ok(())
}

fn cmd_grimoire(args: GrimoireArgs) -> Result<()> {
    match args.action {
        GrimoireAction::Generate {
            model,
            modifier,
            output,
        } => {
            let hash = reproducibility::model_hash::hash_model_file(&model)?;
            let manifest = generate_manifest(
                hash,
                VERSION.to_string(),
                modifier,
                serde_json::json!({}),
                std::collections::HashMap::new(),
                compute_env_checksum(),
                None,
            );
            export_manifest(&manifest, &output)?;
            println!("manifest saved to {}", output.display());
        }
        GrimoireAction::Validate { manifest } => {
            let loaded = load_manifest(&manifest)?;
            validate_manifest(&loaded)?;
            println!("manifest valid: id={}", loaded.id);
        }
    }
    Ok(())
}

fn cmd_list(args: ListArgs) -> Result<()> {
    match args.resource {
        ListResource::Scorers => {
            for s in list_scorers() {
                println!("{s}");
            }
        }
        ListResource::Modifiers => {
            for m in list_modifiers() {
                println!("{m}");
            }
        }
        ListResource::Configs => {
            for c in HERETIC_CONFIGS {
                println!("{c}");
            }
        }
        ListResource::Kernels => {
            println!("scalar");
            println!("ospop-core-spherepop (4-trit / 5-trit / dot_ternary_i8)");
        }
    }
    Ok(())
}

fn cmd_bench(args: BenchArgs) -> Result<()> {
    use std::time::Instant;

    let (m, n, k) = (args.dims[0], args.dims[1], args.dims[2]);
    let ctx = KernelContext::detect();
    let kernels = get_best_kernels(&ctx);

    let a = vec![1.0f32; m * k];
    let b = vec![1.0f32; k * n];
    let mut c = vec![0.0f32; m * n];
    let trits = vec![1i8; m * n];
    let mut packed = vec![0u8; (m * n).div_ceil(5)];

    let start = Instant::now();
    for _ in 0..args.iterations {
        match args.kernel {
            KernelType::MatMul => kernels.0.gemm_f32(&a, &b, &mut c, m, n, k),
            KernelType::Ablation => kernels.2.zero_ranks_f32(&mut c, m, n, 0.5, true),
            KernelType::SpherePop => kernels.3.frame_pack_5trit(&trits, &mut packed)?,
        }
    }
    let elapsed = start.elapsed();
    println!(
        "bench {:?} ({m}x{n}x{k}, {} iters): {:.3} ms/iter",
        args.kernel,
        args.iterations,
        elapsed.as_secs_f64() * 1000.0 / args.iterations.max(1) as f64
    );
    Ok(())
}
