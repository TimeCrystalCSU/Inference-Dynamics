"""Command-line entry point for the complete experimental workflow."""

from __future__ import annotations

import argparse
import json

from .config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="idynamics", description="Inference Dynamics and Evidence Reset")
    commands = parser.add_subparsers(dest="command", required=True)

    def configured(name, help):
        command = commands.add_parser(name, help=help)
        command.add_argument("--config", required=True)
        command.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        return command

    train = configured("train-backbone", "Fit ERM, GroupDRO, or the second JTT stage")
    train.add_argument("--method", choices=["erm", "groupdro", "jtt"], default="erm")
    train.add_argument("--identify")
    train.add_argument("--resume")
    scan = configured("scan", "Trace independent cue withdrawal at every network cut")
    scan.add_argument("--checkpoint", required=True)
    scan.add_argument("--split", choices=["train", "val", "test"], required=True)
    scan.add_argument("--output", required=True)
    reset = configured("train-reset", "Train the layer selector and masked state reconstruction")
    reset.add_argument("--backbone", required=True)
    reset.add_argument("--train-cache", required=True)
    reset.add_argument("--resume")
    evaluation = configured("evaluate", "Evaluate complete classification and paired cue diagnostics")
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--split", choices=["val", "test", "train"], default="test")
    evaluation.add_argument("--mode", choices=["dynamic", "fixed", "oracle", "random", "no_reset", "input_removal", "without_no_reset"], default="dynamic")
    evaluation.add_argument("--fixed-layer", type=int)
    evaluation.add_argument("--cache")
    evaluation.add_argument("--paired-metrics", action="store_true")
    evaluation.add_argument("--output", required=True)
    fixed = configured("fit-fixed-sweep", "Train fixed-depth comparators and select on validation")
    fixed.add_argument("--backbone", required=True)
    fixed.add_argument("--train-cache", required=True)
    fixed.add_argument("--layers", nargs="+", type=int)
    fixed.add_argument("--output")
    dfr = configured("fit-dfr", "Refit a group-balanced classifier on an independent reweight split")
    dfr.add_argument("--checkpoint", required=True)
    dfr.add_argument("--regularization", nargs="+", type=float)
    dfr.add_argument("--repetitions", type=int, default=5)
    rescore = configured("rescore", "Recompute supervision from saved raw dynamics")
    rescore.add_argument("--cache", required=True)
    rescore.add_argument("--output", required=True)
    profile = configured("profile", "Measure inference latency on validation images")
    profile.add_argument("--checkpoint", required=True)
    profile.add_argument("--output", required=True)
    profile.add_argument("--repetitions", type=int, default=100)
    profile.add_argument("--warmup", type=int, default=10)
    check = configured("check-config", "Validate and print the resolved configuration")
    check.add_argument("--output")
    analyze = commands.add_parser("analyze", help="Plot trajectories and source-level confidence intervals")
    analyze.add_argument("--cache", required=True)
    analyze.add_argument("--output", required=True)
    analyze.add_argument("--bootstrap", type=int, default=2000)
    analyze.add_argument("--seed", type=int, default=17)
    analyze.add_argument("--locality-threshold", type=float, default=0.5)
    analyze.add_argument("--locality-persistence", type=int, default=2)
    aggregate = commands.add_parser("aggregate", help="Aggregate measured reports by condition and seed")
    aggregate.add_argument("--reports", nargs="+", required=True)
    aggregate.add_argument("--output", required=True)
    infer = commands.add_parser("infer", help="Predict from one image and its cue mask")
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--image", required=True)
    infer.add_argument("--mask", required=True)
    infer.add_argument("--device", default="cuda")
    infer.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.set) if hasattr(args, "config") else None
    if args.command == "train-backbone":
        from .training.engine import train_backbone
        result = train_backbone(cfg, method=args.method, identify=args.identify, resume=args.resume)
    elif args.command == "train-reset":
        from .training.engine import train_reset
        result = train_reset(cfg, backbone_checkpoint=args.backbone, train_cache=args.train_cache, resume=args.resume)
    elif args.command == "scan":
        from .workflows import scan_workflow
        result = scan_workflow(cfg, checkpoint_path=args.checkpoint, split=args.split, output=args.output)
    elif args.command == "evaluate":
        from .workflows import evaluate_workflow
        result = evaluate_workflow(cfg, checkpoint_path=args.checkpoint, split=args.split, output=args.output,
            mode=args.mode, paired_metrics=args.paired_metrics, cache_path=args.cache, fixed_layer=args.fixed_layer)
    elif args.command == "fit-fixed-sweep":
        from .workflows import fixed_layer_sweep
        result = fixed_layer_sweep(cfg, backbone_checkpoint=args.backbone, train_cache=args.train_cache,
                                   layers=args.layers, output=args.output)
    elif args.command == "fit-dfr":
        from .training.dfr import fit_dfr
        result = fit_dfr(cfg, checkpoint_path=args.checkpoint, regularization=args.regularization, repetitions=args.repetitions)
    elif args.command == "rescore":
        from .reporting import rescore_cache
        result = rescore_cache(cfg, cache_path=args.cache, output=args.output)
    elif args.command == "analyze":
        from .dynamics.analysis import analyze_cache
        result = analyze_cache(args.cache, args.output, bootstrap=args.bootstrap, seed=args.seed,
            locality_threshold=args.locality_threshold, locality_persistence=args.locality_persistence)
    elif args.command == "aggregate":
        from .reporting import aggregate_reports
        result = aggregate_reports(args.reports, args.output)
    elif args.command == "profile":
        from .reporting import profile_checkpoint
        result = profile_checkpoint(cfg, checkpoint_path=args.checkpoint, output=args.output,
                                     repetitions=args.repetitions, warmup=args.warmup)
    elif args.command == "infer":
        from .workflows import infer_image
        result = infer_image(checkpoint_path=args.checkpoint, image_path=args.image, mask_path=args.mask,
                             device=args.device, output=args.output)
    else:
        from .runtime import atomic_json
        if args.output:
            atomic_json(args.output, cfg.to_dict())
        print(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2))
        return
    print(json.dumps({"output": {k: str(v) for k, v in result.items()} if isinstance(result, dict) else str(result)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
