import argparse
import shutil
import subprocess
from pathlib import Path
from tabulate import tabulate

from core.config import ensure_dirs, LANDING_DIR, STTM_DIR
from core.audit import new_run_id, AuditLogger
from core.state import PipelineState

from agents import profiler, sttm_generator, bronze_agent, silver_agent, gold_agent, reporter


def banner(text: str):
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60 + "\n")


def display_sttm(sttm_path: str, layer: str):
    import pandas as pd
    df = pd.read_csv(sttm_path)
    print(tabulate(df, headers="keys", tablefmt="rounded_outline", showindex=False))


def hitl_gate(layer: str, sttm_path: str) -> bool:
    while True:
        banner(f"HITL review: {layer} STTM")
        display_sttm(sttm_path, layer)
        ans = input("[y]es / [e]dit then re-review / [n]o abort > ").strip().lower()
        if ans == "y":
            return True
        if ans == "e":
            editor = shutil.which("code") or shutil.which("notepad") or shutil.which("nano")
            if editor:
                subprocess.run([editor, sttm_path])
            else:
                print("No editor found; open the file manually:", sttm_path)
            continue
        if ans == "n":
            print("Aborting run per user request.")
            return False


def run_pipeline(files: list[str], intent: str) -> PipelineState:
    ensure_dirs()
    run_id = new_run_id()
    audit = AuditLogger(run_id)
    state = PipelineState(run_id=run_id, input_files=files, business_intent=intent)

    # Phase 1: profile + bronze sttm
    state.profile_path = profiler.profile(files, run_id)
    state.bronze_sttm_path = sttm_generator.generate_bronze_sttm(state.profile_path, intent, run_id)
    if not hitl_gate("Bronze", state.bronze_sttm_path):
        return state

    # Phase 2: bronze exec + silver sttm
    state.bronze_paths = bronze_agent.run(files, state.bronze_sttm_path, run_id)
    state.silver_sttm_path = sttm_generator.generate_silver_sttm(state.bronze_paths, state.bronze_sttm_path, intent, run_id)
    if not hitl_gate("Silver", state.silver_sttm_path):
        return state

    # Phase 3: silver exec + gold sttm
    state.silver_paths = silver_agent.run(state.bronze_paths, state.silver_sttm_path, run_id)
    state.gold_sttm_path = sttm_generator.generate_gold_sttm(state.silver_paths, state.silver_sttm_path, intent, run_id)
    if not hitl_gate("Gold", state.gold_sttm_path):
        return state

    # Phase 4: gold exec + report
    state.gold_paths = gold_agent.run(state.silver_paths, state.gold_sttm_path, intent, run_id)
    state.report_path = reporter.generate_report(state.gold_paths, intent, run_id)

    print(f"Run complete: run_id={run_id}")
    print(f"Report: {state.report_path}")
    print(f"Audit log: {audit.log_path}")
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", help="input CSV files")
    p.add_argument("--intent", type=str, help="business intent / question")
    p.add_argument("--auto-approve", action="store_true", help="auto-approve HITL gates")
    args = p.parse_args()
    files = args.files
    intent = args.intent
    auto_approve = getattr(args, "auto_approve", False)
    if not files:
        files = input("Enter input files (space-separated): ").strip().split()
    if not intent:
        intent = input("Enter business intent/question: ").strip()

    # copy inputs into data/landing if needed
    ensure_dirs()
    landing_files = []
    for f in files:
        src = Path(f)
        dst = LANDING_DIR / src.name
        if not src.resolve() == dst.resolve():
            try:
                shutil.copy(src, dst)
            except Exception:
                # maybe it is already in landing
                pass
        landing_files.append(str(dst))

    # run with or without interactive HITL gates
    if auto_approve:
        # monkeypatch hitl_gate to auto-approve
        def _always_approve(layer, sttm_path):
            print(f"Auto-approving {layer} STTM: {sttm_path}")
            return True
        globals()["hitl_gate"] = _always_approve

    run_pipeline(landing_files, intent)


if __name__ == "__main__":
    main()
