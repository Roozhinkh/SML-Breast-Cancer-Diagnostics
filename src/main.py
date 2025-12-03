from __future__ import annotations
import argparse, os, sys
import pandas as pd

from .utils import ensure_dir, infer_task_type, save_json
from .eda import generate_eda
from .modeling import fit_models

def pars_args():
    p = argparse.ArgumentParser(description="EDA + Supervised ML (klassificering/regression)")
    p.add_argument("--data", required=True, help="Sökväg till CSV")
    p.add_argument("--target", required=True, help="Målkolumn")
    p.add_argument("--task", default="auto", choices=["auto","classification","regression"], help="Uppgiftstyp")
    p.add_argument("--cv", type=int, default=5, help="CV-folds")
    p.add_argument("--test-size", type=float, default=0.2, help="Teststorlek (0–1)")
    p.add_argument("--random-state", type=int, default=42, help="Slumptalfrö")
    p.add_argument("--models", default="all", help="Kommaseparerade modeller att testa (t.ex. 'log_reg,rf,knn,gb')")
    p.add_argument("--class-weight", default=None, choices=[None, "balanced"], help="För klassificering: balansera klasser")
    p.add_argument("--output-dir", default="outputs", help="Mapp för resultat")
    return p.parse_args()

def main():
    args = pars_args()
    ensure_dir(args.output_dir)

    df = pd.read_csv(args.data)

    if args.target not in df.columns:
        print(f"[ERROR] Target '{args.target}' saknas. Kolumner: {list(df.columns)}")
        sys.exit(1)

    y = df[args.target]
    task = infer_task_type(y, None if args.task == "auto" else args.task)
    print(f"[INFO] Task: {task}")

    eda_dir = os.path.join(args.output_dir, "eda")
    generate_eda(df, args.target, eda_dir)

    models_to_try = None if args.models == "all" else [m.strip() for m in args.models.split(",")]
    result = fit_models(
        df=df,
        target=args.target,
        task=task,
        outdir=args.output_dir,
        models_to_try=models_to_try,
        cv=args.cv,
        test_size=args.test_size,
        random_state=args.random_state,
        class_weight=args.class_weight,
    )

    report = {
        "task": task,
        "data_path": args.data,
        "target": args.target,
        "cv": args.cv,
        "test_size": args.test_size,
        "random_state": args.random_state,
        "models": args.models,
        "results": result,
    }
    save_json(report, os.path.join(args.output_dir, "report.json"))
    print("[DONE] All outputs saved to:", args.output_dir)

if __name__ == "__main__":
    main()

    