#!/usr/bin/env python3
"""IP-543: acceptance-driven draft controller for the MTP draft head, and a per-step trace.
usage: apply_draft_ctl.py <ik_llama.cpp source tree>      (c1ff7dc1 + scripts/ip540/0004-ik-ip540-engine.patch)

Without the environment variables the engine behaves as before.
  IP543_CTL=1          controller on (the stage's p_min is then not used; n_max is the depth limit)
  IP543_TH1=0.45       send the first draft (it is computed by the accepted-token update, at no added cost) for
                       verification when its calibrated acceptance is at least this
  IP543_THD=0.60       compute one more draft while the cumulative calibrated acceptance of the drafts so far is at least this
  IP543_THV=0.50       send a deeper draft when the cumulative calibrated acceptance with it is at least this
  IP543_CAL=0          use the head's probability as it is (default 1: learn acceptance per probability bin from verification)
  IP543_WIN=48         samples of memory per bin
  IP543_SAMPLE=1       sampled drafts: when the request samples (temperature > 0, top_k != 1, no mirostat) the head draws its
                       draft from its own distribution after the request's top_k, top_p and temperature, and the server
                       verifies with the exact accept/resample rule the engine has for DFlash2 (accept with min(1, p/q), else
                       draw from max(0, p - q)). The output distribution is the target's. A greedy draft is accepted with
                       the target's probability of that one token; a sampled draft with the overlap of the two distributions.
  IP543_QTEMP=1.0      divides the head's logits before top_p (sampled drafts only). The verification is exact for any
                       proposal, so this only moves the acceptance: above 1 widens an over-confident head.
  IP543_RNG_REWIND=1   test only: the engine's old behaviour at a checkpoint restore (the sampler's random state goes back
                       to the state before the step). Default: the random state is kept, in every mode, also without
                       the controller. See step 5 below.
  IP543_TRACE=<file>   one line per decode step: entry time (us), draft time (us), draft decodes, drafts sent, drafts
                       accepted (-1: not reported), then "s" + head probability of each draft sent, "d" + of each draft
                       computed and not sent
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])
p = root / "common/speculative.cpp"
orig = p.with_suffix(".cpp.ip543-orig")
if orig.exists():
    s = orig.read_text()
else:
    s = p.read_text()
    if "ip543_ctl" in s:
        sys.exit("already applied and no saved original")
    orig.write_text(s)


def sub(old, new, count=1):
    global s
    if s.count(old) != count:
        sys.exit(f"anchor found {s.count(old)} times, expected {count}:\n{old[:200]}")
    s = s.replace(old, new)


sub("#include <cstdlib>\n", "#include <cmath>\n#include <cstdio>\n#include <cstdlib>\n")
sub("#include <map>\n", "#include <map>\n#include <random>\n")

# 1. controller state
sub("""struct mtp_last_embd {
    std::vector<float> embd;
    float prob = 0.0f;
    int   last_id = -1;
};
""", """struct mtp_last_embd {
    std::vector<float> embd;
    float prob = 0.0f;
    int   last_id = -1;
    common_speculative_token_dist dist; // IP-543: the distribution a sampled first draft was drawn from
};

// IP-543: acceptance-driven draft controller (IP543_CTL=1) and per-step trace (IP543_TRACE=<file>).
// The head's top-1 probability is mapped to a measured acceptance rate (probability bins, sliding mean), one table
// for the first draft and one for deeper drafts. A draft goes to verification only while the cumulative calibrated
// acceptance stays above a threshold: a rejected draft costs a verification row, a deeper draft also a head decode.
struct ip543_ctl {
    static constexpr int NB = 10;
    bool   on    = false;
    bool   calib = true;
    float  th1   = 0.45f;
    float  thd   = 0.60f;
    float  thv   = 0.50f;
    float  win   = 48.0f;
    float  hit[2][NB];
    float  cnt[2][NB];
    FILE * trace = nullptr;
    bool    pending    = false;
    bool    skip_first = false; // this step sends no draft by decision; the step still belongs to the MTP stage
    int64_t t_entry    = 0;
    int64_t t_draft    = 0;
    int     n_decode   = 0;
    int     n_acc      = -1;
    uint32_t n_probe   = 0;
    std::vector<float> sent;
    std::vector<float> dropped;
    uint64_t n_steps = 0, n_skip1 = 0, n_sent = 0, n_hit = 0, n_dropped = 0;
    // sampled drafts
    bool    sample_env = false;
    float   qtemp      = 1.0f;  // divides the head's logits: above 1 widens an over-confident head
    bool    sample_on  = false; // this request samples
    bool    reseed     = true;
    float   s_temp     = 1.0f;
    int     s_top_k    = 20;
    float   s_top_p    = 0.95f;
    std::mt19937 rng;
    bool    dists_ok   = false;
    std::vector<common_speculative_token_dist> dists; // one per draft of this step

    static float envf(const char * name, float def) {
        const char * v = getenv(name);
        return v && *v ? (float) atof(v) : def;
    }
    ip543_ctl() {
        for (int c = 0; c < 2; ++c) {
            for (int b = 0; b < NB; ++b) {
                hit[c][b] = (b + 0.5f) / NB;
                cnt[c][b] = 4.0f;
            }
        }
        on    = envf("IP543_CTL", 0.0f) > 0.0f;
        calib = envf("IP543_CAL", 1.0f) > 0.0f;
        th1   = envf("IP543_TH1", th1);
        thd   = envf("IP543_THD", thd);
        thv   = envf("IP543_THV", thv);
        win   = std::max(4.0f, envf("IP543_WIN", win));
        sample_env = envf("IP543_SAMPLE", 0.0f) > 0.0f;
        qtemp = std::max(0.25f, envf("IP543_QTEMP", qtemp));
        const char * t = getenv("IP543_TRACE");
        if (t && *t) {
            trace = fopen(t, "a");
        }
        if (on || trace) {
            LOG_INF("ip543: draft controller %s (th1=%.2f thd=%.2f thv=%.2f calibration=%s), sampled drafts %s (qtemp %.2f), trace %s\\n",
                    on ? "on" : "off", th1, thd, thv, calib ? "on" : "off", sample_env ? "on" : "off", qtemp, trace ? "on" : "off");
        }
    }
    ~ip543_ctl() {
        flush();
        if (trace) {
            fclose(trace);
        }
    }
    bool active() const { return on || trace != nullptr || sample_env; }
    bool sampled() const { return sample_env && sample_on; }
    void set_sampling(const common_params_sampling * sp) {
        sample_on = sample_env && sp != nullptr && sp->temp > 0.0f && sp->top_k != 1 && sp->mirostat == 0;
        if (!sample_on) {
            return;
        }
        s_temp  = sp->temp;
        s_top_k = sp->top_k > 0 ? std::min(sp->top_k, 64) : 40;
        s_top_p = sp->top_p > 0.0f ? sp->top_p : 1.0f;
        if (reseed) {
            reseed = false;
            rng.seed(sp->seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : sp->seed ^ 0x9e3779b9u);
        }
    }
    static int bin(float p) {
        const int b = (int) (p * NB);
        return b < 0 ? 0 : (b >= NB ? NB - 1 : b);
    }
    float cal(int cls, float p) const { return calib ? hit[cls][bin(p)] : p; }
    void learn(int cls, float p, bool ok) {
        const int b = bin(p);
        cnt[cls][b] = std::min(cnt[cls][b] + 1.0f, win);
        hit[cls][b] += ((ok ? 1.0f : 0.0f) - hit[cls][b]) / cnt[cls][b];
    }
    // every 16th refusal goes to verification, so a bin below the threshold can recover
    bool probe() { return (++n_probe & 15u) == 0; }
    void flush() {
        if (!pending) {
            return;
        }
        pending = false;
        if (trace) {
            fprintf(trace, "%lld %lld %d %d %d s", (long long) t_entry, (long long) t_draft, n_decode, (int) sent.size(), n_acc);
            for (float v : sent) {
                fprintf(trace, " %.4f", v);
            }
            fprintf(trace, " d");
            for (float v : dropped) {
                fprintf(trace, " %.4f", v);
            }
            fprintf(trace, "\\n");
        }
    }
    void begin_step() {
        flush();
        pending    = true;
        skip_first = false;
        t_entry    = ggml_time_us();
        t_draft    = 0;
        n_decode   = 0;
        n_acc      = -1;
        sent.clear();
        dropped.clear();
        n_steps++;
    }
    void on_accept(int n_accepted) {
        if (!pending) {
            return;
        }
        n_acc = n_accepted;
        const int n = (int) sent.size();
        for (int i = 0; i < n && i <= n_accepted; ++i) {
            learn(i > 0 ? 1 : 0, sent[i], i < n_accepted);
        }
        n_sent += n;
        n_hit  += std::min(n, n_accepted);
        if (trace) {
            flush();
            fflush(trace);
        }
    }
};

// Draws a draft token from the head's distribution after top_k, top_p (at temperature 1, as the sampler chain does) and
// the temperature. `dist` receives that distribution, `top1` its largest probability (the controller's confidence).
static llama_token ip543_propose(ip543_ctl & c, llama_context * ctx, int idx, float & top1, common_speculative_token_dist & dist) {
    const float * logits = llama_get_logits_ith(ctx, idx);
    const int n_vocab = llama_n_vocab(llama_get_model(ctx));
    const int k = std::max(1, std::min(c.s_top_k, n_vocab));
    std::vector<std::pair<float, llama_token>> top;
    top.reserve(k + 1);
    float floor = -std::numeric_limits<float>::infinity();
    const auto cmp = [](const std::pair<float, llama_token> & a, const std::pair<float, llama_token> & b) { return a.first > b.first; };
    for (int i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if ((int) top.size() < k) {
            top.emplace_back(v, i);
            std::push_heap(top.begin(), top.end(), cmp);
            if ((int) top.size() == k) {
                floor = top.front().first;
            }
        } else if (v > floor) {
            std::pop_heap(top.begin(), top.end(), cmp);
            top.back() = {v, i};
            std::push_heap(top.begin(), top.end(), cmp);
            floor = top.front().first;
        }
    }
    std::sort(top.begin(), top.end(), cmp);
    std::vector<float> pr(top.size());
    float sum = 0.0f;
    for (size_t i = 0; i < top.size(); ++i) {
        pr[i] = std::exp((top[i].first - top[0].first) / c.qtemp);
        sum += pr[i];
    }
    size_t n = top.size();
    if (c.s_top_p < 1.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < top.size(); ++i) {
            cum += pr[i] / sum;
            if (cum >= c.s_top_p) {
                n = i + 1;
                break;
            }
        }
    }
    sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (c.s_temp != 1.0f) {
            pr[i] = std::pow(pr[i], 1.0f / c.s_temp);
        }
        sum += pr[i];
    }
    dist.ids.resize(n);
    dist.probs.resize(n);
    for (size_t i = 0; i < n; ++i) {
        dist.ids[i]   = top[i].second;
        dist.probs[i] = pr[i] / sum;
    }
    top1 = dist.probs[0];
    std::discrete_distribution<size_t> pick(dist.probs.begin(), dist.probs.end());
    return dist.ids[pick(c.rng)];
}
""")

# 2. member, step hooks
sub("""    std::unordered_map<llama_seq_id, mtp_last_embd> draft_cache_by_seq;

    common_speculative_state_mtp(""", """    std::unordered_map<llama_seq_id, mtp_last_embd> draft_cache_by_seq;
    ip543_ctl ip543;

    common_speculative_state_mtp(""")

sub("""        llama_context * ctx = ctx_mtp;
        mtp_heads_active = std::max<int32_t>(0, params.mtp_heads);

        const auto hidden_it = target_hidden_by_seq.find(seq_id);""", """        llama_context * ctx = ctx_mtp;
        mtp_heads_active = std::max<int32_t>(0, params.mtp_heads);
        if (ip543.active()) {
            ip543.begin_step();
        }

        const auto hidden_it = target_hidden_by_seq.find(seq_id);""")

sub("""            seq_id,
            constant_draft_positions
        );
    }

    void accept(uint16_t n_accepted) override {
        GGML_UNUSED(n_accepted);
    }
};""", """            seq_id,
            constant_draft_positions
        );
        if (ip543.active()) {
            ip543.t_draft = ggml_time_us() - ip543.t_entry;
        }
    }

    void accept(uint16_t n_accepted) override {
        if (ip543.active()) {
            ip543.on_accept((int) n_accepted);
        }
    }
};""")

# 3. a step without a draft, by decision, stays an MTP step (the commit pairs tokens and hidden rows by stage type)
sub("""        if (result.empty()) {
            continue;
        }

        if (common_speculative_type_is_self_spec(impl->type) && impl_params.n_min > 0 && (int)result.size() < impl_params.n_min) {""",
    """        if (result.empty()) {
            if (impl->type == COMMON_SPECULATIVE_TYPE_MTP) {
                auto * ip543_state = dynamic_cast<common_speculative_state_mtp *>(impl.get());
                if (ip543_state != nullptr && ip543_state->ip543.skip_first) {
                    spec->curr_impl = impl.get();
                    break;
                }
            }
            continue;
        }

        if (common_speculative_type_is_self_spec(impl->type) && impl_params.n_min > 0 && (int)result.size() < impl_params.n_min) {""")

# 4. the draft loop
sub("""    float prob;
    auto prob_ptr = p_min > 0 ? &prob : nullptr;

    llama_token current_input_id = id_last;
    llama_pos current_n_past = n_past;

    auto & last = mtp_get_last_embd(state, seq_id);
    int i0 = 0;
    if (last.last_id >= 0) {
        if (last.prob < p_min) {
            n_draft = 1;
        }
        current_input_id = last.last_id;""", """    float prob = 0.0f;
    ip543_ctl & ip543 = state.ip543;
    const bool ctl = ip543.on;
    float ip543_q = 1.0f; // cumulative calibrated acceptance of the drafts kept so far
    const bool ip543_sampled = ip543.sampled();
    ip543.dists.clear();
    ip543.dists_ok = ip543_sampled;
    auto prob_ptr = (p_min > 0 || ip543.active()) ? &prob : nullptr;

    llama_token current_input_id = id_last;
    llama_pos current_n_past = n_past;

    auto & last = mtp_get_last_embd(state, seq_id);
    int i0 = 0;
    if (last.last_id >= 0) {
        if (ctl) {
            ip543_q = ip543.cal(0, last.prob);
            if (ip543_q < ip543.th1 && !ip543.probe()) {
                ip543.dropped.push_back(last.prob);
                ip543.skip_first = true;
                ip543.n_skip1++;
                last.last_id = -1;
                llama_batch_free(mtp_batch);
                llama_set_mtp_step_idx(ctx, 0);
                llama_set_mtp_n_heads(ctx, 0);
                llama_set_mtp_op_type(ctx, MTP_OP_NONE);
                return drafts;
            }
            if (ip543_q < ip543.thd) {
                n_draft = 1;
            }
        } else if (last.prob < p_min) {
            n_draft = 1;
        }
        if (ip543.active()) {
            ip543.sent.push_back(last.prob);
        }
        if (ip543_sampled) {
            if (last.dist.ids.empty()) {
                ip543.dists_ok = false; // a greedy draft: the server compares tokens
            } else {
                ip543.dists.push_back(last.dist);
            }
        }
        current_input_id = last.last_id;""")

sub("""        ++n_decode;
        if (llama_decode(ctx, mtp_batch) != 0) {
            break;
        }

        llama_token id_next = common_sampler_sample_speculative(smpl, ctx, 0, prob_ptr);

        if (i > 0 && prob_ptr && prob < p_min) {
            break;
        }

        drafts.push_back(id_next);
""", """        ++n_decode;
        if (llama_decode(ctx, mtp_batch) != 0) {
            break;
        }
        ip543.n_decode = n_decode;

        common_speculative_token_dist ip543_dist;
        llama_token id_next = ip543_sampled
            ? ip543_propose(ip543, ctx, 0, prob, ip543_dist)
            : common_sampler_sample_speculative(smpl, ctx, 0, prob_ptr);

        if (ctl) {
            const float q = ip543_q * ip543.cal(i > 0 ? 1 : 0, prob);
            if (q < (i > 0 ? ip543.thv : ip543.th1) && !ip543.probe()) {
                ip543.dropped.push_back(prob);
                ip543.n_dropped++;
                break;
            }
            ip543_q = q;
        } else if (i > 0 && prob_ptr && prob < p_min) {
            if (ip543.active()) {
                ip543.dropped.push_back(prob);
            }
            break;
        }

        drafts.push_back(id_next);
        if (ip543.active()) {
            ip543.sent.push_back(prob);
        }
        if (ip543_sampled) {
            ip543.dists.push_back(std::move(ip543_dist));
        }
""")

sub("""        current_input_id = id_next;
        current_n_past++;

        if (prob_ptr && prob < p_min) {
            break;
        }
    }
    llama_batch_free(mtp_batch);""", """        current_input_id = id_next;
        current_n_past++;

        if (ctl) {
            if (ip543_q < ip543.thd) {
                break;
            }
        } else if (prob_ptr && prob < p_min) {
            break;
        }
    }
    llama_batch_free(mtp_batch);""")

sub("""    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        target_hidden_by_seq.clear();
        draft_cache_by_seq.clear();
    }""", """    void begin(const llama_tokens & prompt) override {
        GGML_UNUSED(prompt);
        target_hidden_by_seq.clear();
        draft_cache_by_seq.clear();
        ip543.reseed = true;
    }""")

# the first draft of the next step, computed by the accepted-token update
sub("""        last.last_id = common_sampler_sample_speculative(nullptr, state.ctx_mtp, accepted_batch.n_tokens - 1, &last.prob);""",
    """        last.dist.ids.clear();
        last.dist.probs.clear();
        last.last_id = state.ip543.sampled()
            ? ip543_propose(state.ip543, state.ctx_mtp, accepted_batch.n_tokens - 1, last.prob, last.dist)
            : common_sampler_sample_speculative(nullptr, state.ctx_mtp, accepted_batch.n_tokens - 1, &last.prob);""")

# the request's sampling goes to the MTP state before the draft; the distributions go back with it
sub("""    if (common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        if (!common_speculative_ensure_sequence_hidden(spec, ctx, draft_seq_id, draft_base_pos - 1)) {""",
    """    if (auto * ip543_state = common_speculative_get_mtp_state(spec); ip543_state != nullptr) {
        ip543_state->ip543.set_sampling(sampling);
    }

    if (common_speculative_has_type(spec, COMMON_SPECULATIVE_TYPE_MTP)) {
        if (!common_speculative_ensure_sequence_hidden(spec, ctx, draft_seq_id, draft_base_pos - 1)) {""")
sub("""    result.target_only = spec != nullptr && spec->last_step_target_only;
""", """    result.target_only = spec != nullptr && spec->last_step_target_only;
    if (spec != nullptr && spec->curr_impl != nullptr && spec->curr_impl->type == COMMON_SPECULATIVE_TYPE_MTP) {
        if (auto * ip543_state = common_speculative_get_mtp_state(spec); ip543_state != nullptr) {
            const auto & c = ip543_state->ip543;
            if (c.dists_ok && !result.tokens.empty() && c.dists.size() == result.tokens.size()) {
                result.proposal_dists = c.dists;
            }
        }
    }
""")

# 5. a checkpoint restore must not rewind the sampler's random state. The engine restores the whole sampler (grammar,
#    penalty window) from the copy made before the step; that copy also holds the two random generators. After a rejected
#    draft the next token was then drawn with the same random numbers as the token that rejected the draft: not an
#    independent draw, and conditioned on the rejection. IP543_RNG_REWIND=1 gives the old behaviour (for the test).
sub("""    if (restore_result == LLAMA_SPEC_CKPT_RESTORE_DIRECT) {
        if (ckpt.sampler != nullptr && sampler_dst != nullptr) {
            common_sampler_clone(ckpt.sampler, sampler_dst);
        }""", """    static const bool ip543_keep_rng = getenv("IP543_RNG_REWIND") == nullptr;
    if (restore_result == LLAMA_SPEC_CKPT_RESTORE_DIRECT) {
        if (ckpt.sampler != nullptr && sampler_dst != nullptr) {
            const auto ip543_rng  = sampler_dst->rng;
            const auto ip543_srng = sampler_dst->speculative_rng;
            common_sampler_clone(ckpt.sampler, sampler_dst);
            if (ip543_keep_rng) {
                sampler_dst->rng = ip543_rng;
                sampler_dst->speculative_rng = ip543_srng;
            }
        }""")
sub("""    } else {
        if (ckpt.sampler != nullptr && sampler_dst != nullptr) {
            common_sampler_clone(ckpt.sampler, sampler_dst);
        }

        if (!ids.empty()) {
            const int n_re = (int) ids.size();""", """    } else {
        if (ckpt.sampler != nullptr && sampler_dst != nullptr) {
            const auto ip543_rng  = sampler_dst->rng;
            const auto ip543_srng = sampler_dst->speculative_rng;
            common_sampler_clone(ckpt.sampler, sampler_dst);
            if (ip543_keep_rng) {
                sampler_dst->rng = ip543_rng;
                sampler_dst->speculative_rng = ip543_srng;
            }
        }

        if (!ids.empty()) {
            const int n_re = (int) ids.size();""")

# 6. a first draft refused by the controller in the decode path (start of a reply) is also an MTP step without a draft
sub("""            if (q < (i > 0 ? ip543.thv : ip543.th1) && !ip543.probe()) {
                ip543.dropped.push_back(prob);
                ip543.n_dropped++;
                break;
            }""", """            if (q < (i > 0 ? ip543.thv : ip543.th1) && !ip543.probe()) {
                ip543.dropped.push_back(prob);
                ip543.n_dropped++;
                if (drafts.empty()) {
                    ip543.skip_first = true;
                }
                break;
            }""")

p.write_text(s)
print("IP-543 draft controller applied to", p)
