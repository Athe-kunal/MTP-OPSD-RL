"""Check that an eval serving path reproduces the trained model (HF PEFT = what training optimizes).

Scores one real training rollout (prompt + completion, ~1200 tokens) and compares per-token log-probs:
vLLM + LoRA (unmerged), bf16-merged model, and base -- against HF PEFT.
Usage: CUDA_VISIBLE_DEVICES=0 .venv/bin/python tests/gpu_lora_serving_check.py <adapter_dir> <generations_json>
"""
import sys, json, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def main():

    ck, gen_file = sys.argv[1], sys.argv[2]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    g = json.load(open(gen_file))["generations"][0]
    ids = tok(g["prompt"].replace(tok.pad_token, "") + g["completion"], add_special_tokens=False).input_ids[:1200]
    x = torch.tensor([ids]).cuda()

    def tok_lp(logits):
        return F.log_softmax(logits.float(), -1)[0, :-1].gather(-1, x[0, 1:, None])[:, 0].cpu()

    peft = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16).cuda(), ck).eval()
    with torch.no_grad():
        lp_peft = tok_lp(peft(x).logits)
        with peft.disable_adapter():
            lp_base = tok_lp(peft(x).logits)
        lp_merged = tok_lp(peft.merge_and_unload()(x).logits)
    del peft; torch.cuda.empty_cache()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    llm = LLM(model="Qwen/Qwen3-1.7B", dtype="bfloat16", gpu_memory_utilization=0.5, enable_lora=True,
              max_lora_rank=64, max_model_len=4096)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0)

    def vllm_lp(lora):
        o = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, lora_request=lora, use_tqdm=False)[0]
        return torch.tensor([d[t].logprob for d, t in zip(o.prompt_logprobs[1:], ids[1:])])

    lp_vlora, lp_vbase = vllm_lp(LoRARequest("a", 1, ck)), vllm_lp(None)
    m = lambda a, b: (a - b).abs().mean().item()
    eff = m(lp_peft, lp_base)
    print(f"tokens={len(ids)-1}  mean |Δ log-prob| vs HF PEFT (adapter effect PEFT-vs-base = {eff:.4f}):")
    print(f"  vLLM + LoRA (unmerged) : {m(lp_vlora, lp_peft):.4f}  ({m(lp_vlora, lp_peft)/eff:.0%} of adapter effect)")
    print(f"  bf16 merged (HF)       : {m(lp_merged, lp_peft):.4f}  ({m(lp_merged, lp_peft)/eff:.0%})")
    print(f"  vLLM base vs HF base   : {m(lp_vbase, lp_base):.4f}  (engine noise floor)")


if __name__ == "__main__":
    main()
