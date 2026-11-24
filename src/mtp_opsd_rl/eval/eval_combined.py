"""Combined evaluation: AIME24 + AIME25 + HMMT25 (90 problems) in ONE vLLM call per model.

Same prompts, sampling and grading as eval/evaluate_math.py (its extract_boxed_answer / grade_answer
are imported), but:
  * all 90 problems x val_n samples go into a single llm.generate call, so long-generation tails of
    one benchmark overlap with the others instead of leaving the GPU idle;
  * the LoRA adapter is served unmerged via vLLM LoRA (bf16 merging is lossy for small LoRA updates);
  * models run in parallel, one per GPU, each worker in its own process group (stopping the
    scheduler kills the worker AND its vLLM engine -- no orphaned GPU memory).

Reports Avg@n / Pass@n / Maj@n per benchmark and over all 90, writes per-problem JSON and
tensorboard scalars (eval_<mode>/<bench>_avg@n at global_step = checkpoint step).

Scheduler (from repo root):
  .venv/bin/python src/mtp_opsd_rl/eval/eval_combined.py --exp outputs/think_sweep \
      --runs opsd_think_len1024 softkl_think_len1024 --steps 100 --base --modes thinking --gpus 0 1 2 3
"""
import argparse
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter

BENCHES = {  # name -> (hf id, split, problem key, answer key, id key)
    "aime24": ("HuggingFaceH4/aime_2024", "train", "problem", "answer", "id"),
    "aime25": ("yentinglin/aime_2025", "train", "problem", "answer", "problem_idx"),
    "hmmt25": ("MathArena/hmmt_feb_2025", "train", "problem", "answer", "problem_idx"),
}
REPO = pathlib.Path(__file__).resolve().parents[3]


def summarize(items, val_n, benches):
    """Avg/Pass/Maj@n etc. per benchmark and over all items."""
    def summary(sel):
        n = len(sel)
        toks = [g["num_tokens"] for it in sel for g in it["generations"]]
        return {"num_problems": n,
                "avg_at_n_pct": 100 * sum(it["num_correct"] for it in sel) / (n * val_n),
                "pass_at_n_pct": 100 * sum(it["pass_at_n"] for it in sel) / n,
                "maj_at_n_pct": 100 * sum(it["majority_vote_correct"] for it in sel) / n,
                "format_rate_pct": 100 * sum(g["formatted"] for it in sel for g in it["generations"]) / (n * val_n),
                "truncated_pct": 100 * sum(g["finish_reason"] == "length" for it in sel for g in it["generations"]) / (n * val_n),
                "mean_tokens": sum(toks) / len(toks)}
    metrics = {b: summary([it for it in items if it["bench"] == b]) for b in benches if any(it["bench"] == b for it in items)}
    metrics["all"] = summary(items)
    return metrics


# ----------------------------------------------------------------------------- worker
def worker(a):
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from evaluate_math import extract_boxed_answer, grade_answer

    out_json = pathlib.Path(a.out_json)
    tok = AutoTokenizer.from_pretrained(a.base_model)

    # 1) model: base weights + LoRA served by vLLM (NOT merged: merging into bf16 weights rounds away part of a
    #    small LoRA update; unmerged vLLM-LoRA matches the trained model at the engine noise floor)
    model_path, merged_dir, lora_req = a.base_model, None, None
    if a.adapter and a.merge:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        merged_dir = out_json.parent / f".merged_{out_json.stem}"
        base = AutoModelForCausalLM.from_pretrained(a.base_model, dtype=torch.bfloat16)
        PeftModel.from_pretrained(base, a.adapter).merge_and_unload().save_pretrained(merged_dir, safe_serialization=True)
        tok.save_pretrained(merged_dir)
        model_path = str(merged_dir)
    elif a.adapter:
        from vllm.lora.request import LoRARequest
        lora_req = LoRARequest("adapter", 1, a.adapter)

    # 2) all benchmarks -> one prompt list (optionally one data-parallel shard of it)
    items = []
    for bench in a.benches:
        hf, split, pk, ak, ik = BENCHES[bench]
        ds = load_dataset(hf, split=split)
        for i, ex in enumerate(ds):
            msg = [{"role": "user", "content": f"{ex[pk]}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."}]
            prompt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=(a.mode == "thinking"))
            items.append({"bench": bench, "problem_id": ex.get(ik, i), "problem": ex[pk],
                          "ground_truth": str(ex[ak]), "prompt": prompt})
    if a.num_shards > 1:
        items = items[a.shard::a.num_shards]                     # data-parallel split across GPUs
    print(f"[worker] {len(items)} problems x {a.val_n} samples, mode={a.mode}, shard {a.shard}/{a.num_shards}, model={model_path}", flush=True)

    # 3) one vLLM call
    lora_kw = {"enable_lora": True, "max_lora_rank": 64, "max_loras": 1, "max_cpu_loras": 1} if lora_req else {}
    llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_new_tokens + 2048, seed=a.seed, **lora_kw)
    top_p = a.top_p if a.top_p is not None else (0.95 if a.mode == "thinking" else 0.8)
    sp = SamplingParams(n=a.val_n, temperature=a.temperature, top_p=top_p, top_k=-1, min_p=0.0,
                        presence_penalty=0.0, max_tokens=a.max_new_tokens, seed=a.seed)
    t0 = time.time()
    outs = llm.generate([it["prompt"] for it in items], sp, lora_request=lora_req, use_tqdm=True)
    gen_min = (time.time() - t0) / 60

    # 4) grade (identical to evaluate_math.py)
    for it, o in zip(items, outs):
        gens = []
        for c in o.outputs:
            pred = extract_boxed_answer(c.text)
            gens.append({"predicted_answer": pred if pred else "[No boxed answer found]",
                         "correct": bool(grade_answer(pred, it["ground_truth"])), "formatted": pred is not None,
                         "num_tokens": len(c.token_ids), "finish_reason": c.finish_reason, "full_generation": c.text})
        fp = [g["predicted_answer"] for g in gens if g["formatted"]]
        it.update(generations=gens, num_correct=sum(g["correct"] for g in gens),
                  pass_at_n=any(g["correct"] for g in gens),
                  majority_vote_correct=bool(fp) and bool(grade_answer(Counter(fp).most_common(1)[0][0], it["ground_truth"])))
        del it["prompt"]

    metrics = summarize(items, a.val_n, a.benches)
    res = {"run": a.run, "step": a.step, "mode": a.mode, "adapter": a.adapter, "base_model": a.base_model,
           "val_n": a.val_n, "temperature": a.temperature, "top_p": top_p, "max_new_tokens": a.max_new_tokens,
           "generation_minutes": round(gen_min, 1), "shard": a.shard, "num_shards": a.num_shards, "metrics": metrics, "results": items}
    tmp = out_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.rename(out_json)
    if merged_dir is not None:
        shutil.rmtree(merged_dir, ignore_errors=True)
    print(f"[worker] done in {gen_min:.1f} min: " + json.dumps({k: round(v['avg_at_n_pct'], 2) for k, v in metrics.items()}), flush=True)


# ----------------------------------------------------------------------------- scheduler
def scheduler(a):
    exp = (REPO / a.exp).resolve()
    out_dir = exp / a.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for mode in a.modes:
        if a.base:
            jobs.append(("base", 0, None, mode))
        for step in a.steps:
            for run in a.runs:
                jobs.append((run, step, exp / "ckpt" / run / f"checkpoint-{step}", mode))

    procs = {}  # gpu -> (Popen, job, logfile)

    def kill_all(*_):
        for p, _, _ in procs.values():
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(10)
        for p, _, _ in procs.values():
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        sys.exit(1)

    signal.signal(signal.SIGTERM, kill_all)
    signal.signal(signal.SIGINT, kill_all)

    def log_tb(job, res_path):
        from torch.utils.tensorboard import SummaryWriter
        run, step, _, mode = job
        r = json.loads(res_path.read_text())
        targets = a.runs if run == "base" else [run]
        for t in targets:
            w = SummaryWriter(log_dir=str(exp / "tb" / t))
            for b, m in r["metrics"].items():
                w.add_scalar(f"eval_{mode}/{b}_avg@{a.val_n}", m["avg_at_n_pct"], step)
                w.add_scalar(f"eval_{mode}/{b}_pass@{a.val_n}", m["pass_at_n_pct"], step)
                w.add_scalar(f"eval_{mode}/{b}_maj@{a.val_n}", m["maj_at_n_pct"], step)
                w.add_scalar(f"eval_{mode}/{b}_mean_tokens", m["mean_tokens"], step)
            w.flush(); w.close()
        with open(out_dir / "summary.jsonl", "a") as f:
            f.write(json.dumps({"run": run, "step": step, "mode": mode, "minutes": r["generation_minutes"],
                                **{f"{b}_{k}": round(v, 3) for b, m in r["metrics"].items() for k, v in m.items()}}) + "\n")

    N = a.shards

    def job_name(job):
        run, step, _, mode = job
        return f"{run}_step{step}_{mode}"

    def shard_path(job, k):
        return out_dir / (f"{job_name(job)}.json" if N == 1 else f"{job_name(job)}.shard{k}of{N}.json")

    logged = set()

    def merge_if_complete(job):
        """True exactly once per job: when its final result file is (newly) complete."""
        final = out_dir / f"{job_name(job)}.json"
        if job_name(job) in logged:
            return False
        if N == 1 or final.exists():
            done = final.exists()
            if done:
                logged.add(job_name(job))
            return done
        parts = [shard_path(job, k) for k in range(N)]
        if not all(x.exists() for x in parts):
            return False
        rs = [json.loads(x.read_text()) for x in parts]
        items = [it for r in rs for it in r["results"]]
        merged = {**{k: v for k, v in rs[0].items() if k not in ("results", "metrics", "shard")},
                  "num_shards": N, "generation_minutes": max(r["generation_minutes"] for r in rs),
                  "metrics": summarize(items, a.val_n, a.benches), "results": items}
        final.write_text(json.dumps(merged, indent=1))
        logged.add(job_name(job))
        return True

    pending = []
    for job in jobs:
        if (out_dir / f"{job_name(job)}.json").exists():
            print(f"[skip] {job_name(job)}", flush=True); continue
        if job[2] is not None and not (job[2] / "adapter_model.safetensors").exists():
            print(f"[missing] {job_name(job)}: {job[2]}", flush=True); continue
        pending += [(job, k) for k in range(N) if not shard_path(job, k).exists()]
    free = list(a.gpus)
    while pending or procs:
        while pending and free:
            job, k = pending.pop(0)
            run, step, ckpt, mode = job
            res = shard_path(job, k)
            gpu = free.pop(0)
            cmd = [sys.executable, __file__, "--worker", "--out_json", str(res), "--run", run, "--step", str(step),
                   "--mode", mode, "--base_model", a.base_model, "--val_n", str(a.val_n), "--temperature", str(a.temperature),
                   "--max_new_tokens", str(a.max_new_tokens), "--gpu_mem", str(a.gpu_mem),
                   "--seed", str(a.seed), "--benches", *a.benches, "--shard", str(k), "--num_shards", str(N)] \
                + (["--adapter", str(ckpt)] if ckpt else []) + (["--top_p", str(a.top_p)] if a.top_p is not None else [])
            logf = open(res.with_suffix(".log"), "w")
            p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
            procs[gpu] = (p, (job, k), logf)
            print(f"[start] {job_name(job)} shard {k}/{N} on GPU {gpu}", flush=True)
        time.sleep(20)
        for gpu, (p, (job, k), logf) in list(procs.items()):
            if p.poll() is None:
                continue
            logf.close()
            ok = p.returncode == 0 and shard_path(job, k).exists()
            print(f"[{'shard done' if ok else 'fail'}] {job_name(job)} shard {k}/{N} rc={p.returncode}", flush=True)
            del procs[gpu]
            free.append(gpu)
            if ok and merge_if_complete(job):
                res = out_dir / f"{job_name(job)}.json"
                if not a.no_tb:
                    log_tb(job, res)
                print(f"[done] {job_name(job)}: " + json.dumps({b: round(m["avg_at_n_pct"], 2) for b, m in json.loads(res.read_text())["metrics"].items()}), flush=True)
    print("ALL EVAL JOBS FINISHED", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    # scheduler
    p.add_argument("--exp", default="outputs/think_sweep")
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--steps", nargs="*", type=int, default=[100])
    p.add_argument("--base", action="store_true", help="also evaluate the base model (logged at step 0 for every run)")
    p.add_argument("--modes", nargs="+", default=["thinking"], choices=["thinking", "nonthinking"])
    p.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3"])
    p.add_argument("--out_name", default="eval_combined", help="output subdirectory of --exp")
    p.add_argument("--shards", type=int, default=1, help="split each model's problems across this many GPUs (data parallel)")
    p.add_argument("--no_tb", action="store_true", help="do not write tensorboard scalars (smoke tests)")
    # shared
    p.add_argument("--base_model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--benches", nargs="+", default=list(BENCHES))
    p.add_argument("--val_n", type=int, default=12)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=None, help="default: 0.95 thinking / 0.8 non-thinking (evaluate_math.py auto values)")
    p.add_argument("--max_new_tokens", type=int, default=38912)
    p.add_argument("--gpu_mem", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=0)
    # worker
    p.add_argument("--out_json"); p.add_argument("--run"); p.add_argument("--step", type=int)
    p.add_argument("--mode", default="thinking"); p.add_argument("--adapter", default=None)
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--merge", action="store_true", help="merge LoRA into bf16 weights (faster but LOSSY; not recommended)")
    args = p.parse_args()
    worker(args) if args.worker else scheduler(args)
