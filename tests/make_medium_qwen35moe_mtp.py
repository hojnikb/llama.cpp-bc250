"""Write a random-weight qwen35moe GGUF with one MTP (NextN) block after the trunk (rev 25 MTP tests).

Based on make_medium_qwen35moe.py: (hybrid gated-delta-net + attention MoE).

qwen35moe is one of the two architectures whose model code reads N3komata's
expert controls (Dynamic K, fixed keep-K), so this file lets the profiles'
K settings run through the real engine code.  Shapes follow
llama_model_qwen35moe::load_arch_tensors; top-K is 8 like the K=4..8 study.

    python3 make_tiny_qwen35moe.py OUT.gguf   (gguf package from llama.cpp's gguf-py)
"""
import sys

import numpy as np
import gguf

out = sys.argv[1]
rng = np.random.default_rng(4321)
arch = "qwen35moe"
n_embd, n_head, n_head_kv, head_dim = 512, 8, 2, 64
n_layer, n_expert, n_used, n_ff_exp, n_ff_sh = 8, 128, 8, 512, 256
d_conv, d_state, n_group, dt_rank = 4, 64, 2, 4          # gated delta net
key_dim, value_dim = d_state * n_group, d_state * dt_rank
conv_dim = key_dim * 2 + value_dim

w = gguf.GGUFWriter(out, arch)
w.add_name("medium-qwen35moe-mtp-random-test")
w.add_context_length(4096)
w.add_embedding_length(n_embd)
w.add_block_count(n_layer + 1)
w.add_uint32(f"{arch}.nextn_predict_layers", 1)
w.add_feed_forward_length(n_ff_exp)
w.add_expert_feed_forward_length(n_ff_exp)
w.add_uint32(f"{arch}.expert_shared_feed_forward_length", n_ff_sh)
w.add_expert_count(n_expert)
w.add_expert_used_count(n_used)
w.add_head_count(n_head)
w.add_head_count_kv(n_head_kv)
w.add_key_length(head_dim)
w.add_value_length(head_dim)
w.add_layer_norm_rms_eps(1e-6)
w.add_rope_freq_base(1000000.0)
w.add_uint32(f"{arch}.rope.dimension_count", head_dim)
w.add_array(f"{arch}.rope.dimension_sections", [8, 8, 16, 0])
w.add_uint32(f"{arch}.full_attention_interval", 4)
w.add_uint32(f"{arch}.ssm.conv_kernel", d_conv)
w.add_uint32(f"{arch}.ssm.inner_size", value_dim)
w.add_uint32(f"{arch}.ssm.state_size", d_state)
w.add_uint32(f"{arch}.ssm.time_step_rank", dt_rank)
w.add_uint32(f"{arch}.ssm.group_count", n_group)
w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)

tokens, scores, types = ["<unk>", "<s>", "</s>"], [0.0, 0.0, 0.0], [2, 3, 3]
for b in range(256):
    tokens.append(f"<0x{b:02X}>"); scores.append(0.0); types.append(6)
for piece in ["▁", "▁the", "▁a", "▁hello", "▁world", "e", "t", "a", "o", "n"]:
    tokens.append(piece); scores.append(-1.0); types.append(1)
for special in ["<|im_start|>", "<|im_end|>"]:
    tokens.append(special); scores.append(0.0); types.append(3)
n_vocab = len(tokens)
w.add_tokenizer_model("llama")
w.add_token_list(tokens)
w.add_token_scores(scores)
w.add_token_types(types)
w.add_bos_token_id(1)
w.add_eos_token_id(tokens.index("<|im_end|>"))
w.add_unk_token_id(0)
w.add_add_bos_token(False)
w.add_chat_template(
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def t(name, *shape, q8=False, scale=0.05):
    data = (rng.standard_normal(shape[::-1]) * scale).astype(np.float32)
    if q8:
        w.add_tensor(name, gguf.quants.quantize(data, gguf.GGMLQuantizationType.Q8_0),
                     raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    else:
        w.add_tensor(name, data)


def const(name, n, value):
    w.add_tensor(name, np.full(n, value, dtype=np.float32))


t("token_embd.weight", n_embd, n_vocab, q8=True)
const("output_norm.weight", n_embd, 1.0)
t("output.weight", n_embd, n_vocab, q8=True)
for i in range(n_layer):
    p = f"blk.{i}."
    const(p + "attn_norm.weight", n_embd, 1.0)
    const(p + "post_attention_norm.weight", n_embd, 1.0)
    if (i + 1) % 4 == 0:                       # full attention (q carries its gate: 2x)
        t(p + "attn_q.weight", n_embd, head_dim * n_head * 2)
        t(p + "attn_k.weight", n_embd, head_dim * n_head_kv)
        t(p + "attn_v.weight", n_embd, head_dim * n_head_kv)
        t(p + "attn_output.weight", head_dim * n_head, n_embd)
        const(p + "attn_q_norm.weight", head_dim, 1.0)
        const(p + "attn_k_norm.weight", head_dim, 1.0)
    else:                                      # gated delta net
        t(p + "attn_qkv.weight", n_embd, conv_dim)
        t(p + "attn_gate.weight", n_embd, value_dim)
        t(p + "ssm_conv1d.weight", d_conv, conv_dim, scale=0.2)
        const(p + "ssm_dt.bias", dt_rank, 0.0)
        w.add_tensor(p + "ssm_a", -np.exp(rng.standard_normal(dt_rank).astype(np.float32) * 0.1))
        t(p + "ssm_beta.weight", n_embd, dt_rank)
        t(p + "ssm_alpha.weight", n_embd, dt_rank)
        const(p + "ssm_norm.weight", d_state, 1.0)
        t(p + "ssm_out.weight", value_dim, n_embd)
    t(p + "ffn_gate_inp.weight", n_embd, n_expert, scale=0.5)
    t(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_expert, q8=True)
    t(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_expert, q8=True)
    t(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_expert, q8=True)
    t(p + "ffn_gate_inp_shexp.weight", n_embd)
    t(p + "ffn_gate_shexp.weight", n_embd, n_ff_sh)
    t(p + "ffn_up_shexp.weight", n_embd, n_ff_sh)
    t(p + "ffn_down_shexp.weight", n_ff_sh, n_embd)

# the MTP block: full attention + MoE, plus the NextN projection of [embedding, hidden]
p = f"blk.{n_layer}."
const(p + "attn_norm.weight", n_embd, 1.0)
const(p + "post_attention_norm.weight", n_embd, 1.0)
t(p + "attn_q.weight", n_embd, head_dim * n_head * 2)
t(p + "attn_k.weight", n_embd, head_dim * n_head_kv)
t(p + "attn_v.weight", n_embd, head_dim * n_head_kv)
t(p + "attn_output.weight", head_dim * n_head, n_embd)
const(p + "attn_q_norm.weight", head_dim, 1.0)
const(p + "attn_k_norm.weight", head_dim, 1.0)
t(p + "ffn_gate_inp.weight", n_embd, n_expert, scale=0.5)
t(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_expert, q8=True)
t(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_expert, q8=True)
t(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_expert, q8=True)
t(p + "ffn_gate_inp_shexp.weight", n_embd)
t(p + "ffn_gate_shexp.weight", n_embd, n_ff_sh)
t(p + "ffn_up_shexp.weight", n_embd, n_ff_sh)
t(p + "ffn_down_shexp.weight", n_ff_sh, n_embd)
t(p + "nextn.eh_proj.weight", 2 * n_embd, n_embd)
const(p + "nextn.enorm.weight", n_embd, 1.0)
const(p + "nextn.hnorm.weight", n_embd, 1.0)
const(p + "nextn.shared_head_norm.weight", n_embd, 1.0)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out, "vocab", n_vocab)
