#!/usr/bin/env python3
"""IP-555 patch 0020: paused conversations of the prompt cache on disk.

Applied on ik_llama.cpp c1ff7dc1 + patches 0004 to 0019. Usage: apply_0020.py <source tree>

- --cache-disk-dir DIR / --cache-disk-mib N: a saved state larger than half the RAM limit is written straight from the
  K/V cache to DIR with the streaming state writer; when the RAM part is over its limit its oldest entries go to DIR
  instead of being dropped; over N MiB the oldest disk entries are deleted. A lookup that picks a disk entry loads it
  with the streaming loader and deletes the file. The checkpoints of an entry go to disk with it.
- Spill files of context checkpoints get a sequence number (two conversations can hold a checkpoint at the same
  position), a cached conversation owns the spill files of its checkpoints, and a reloaded checkpoint is not written
  again (its file is still there).
- The folder is cleared at start, as the checkpoint spill folder is.
- IP555_MTP_UB=N: the MTP draft context gets a physical batch of N tokens and its prompt warm-up runs in slices of N.
  Its attention masks are n_ctx x n_ubatch (1.2 GB each at 307,200 x 2,048); slices keep them at n_ctx x N.
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(rel, old, new, count=1):
    p = root / rel
    s = p.read_text()
    n = s.count(old)
    assert n == count, f"{rel}: expected {count} match(es), found {n}: {old[:80]!r}"
    p.write_text(s.replace(old, new))


# ---- options -------------------------------------------------------------------------------------------------------
edit("common/common.h",
     "    float cache_ram_similarity = 0.5f; // similarity of tokens to cached tokens\n",
     "    float cache_ram_similarity = 0.5f; // similarity of tokens to cached tokens\n"
     "    std::string cache_disk_dir = \"\";  // IP-555: paused conversations on disk (empty = RAM only)\n"
     "    int32_t cache_disk_mib = 0;       // IP-555: disk limit of the prompt cache in MiB (0 = no limit)\n")

edit("common/common.cpp",
     '    if (arg == "-cram" || arg == "--cache-ram") {\n',
     '    if (arg == "--cache-disk-dir") {\n'
     '        CHECK_ARG\n'
     '        params.cache_disk_dir = argv[i];\n'
     '        return true;\n'
     '    }\n'
     '    if (arg == "--cache-disk-mib") {\n'
     '        CHECK_ARG\n'
     '        params.cache_disk_mib = std::stoi(argv[i]);\n'
     '        return true;\n'
     '    }\n'
     '    if (arg == "-cram" || arg == "--cache-ram") {\n')

edit("common/common.cpp",
     '    options.push_back({ "*",           "-crs,  --cache-ram-similarity N",',
     '    options.push_back({ "*",           "       --cache-disk-dir DIR",   "keep paused conversations of the prompt cache in DIR (NVMe) instead of dropping them; empty disables" });\n'
     '    options.push_back({ "*",           "       --cache-disk-mib N",     "disk limit of the prompt cache in MiB (default: %d, 0 = no limit)", params.cache_disk_mib });\n'
     '    options.push_back({ "*",           "-crs,  --cache-ram-similarity N",')

# ---- server-task.h -------------------------------------------------------------------------------------------------
edit("examples/server/server-task.h",
     "    std::list<server_prompt_checkpoint> checkpoints;\n\n    size_t size() const;\n\n    int n_tokens() const {",
     "    std::list<server_prompt_checkpoint> checkpoints;\n\n"
     "    // IP-555: the state blob is in this file (data is empty); \"\" = in RAM\n"
     "    std::string disk_path;\n"
     "    size_t disk_bytes = 0;\n\n"
     "    size_t size() const;\n\n    int n_tokens() const {")

edit("examples/server/server-task.h",
     "    server_prompt* alloc(const server_prompt& prompt, size_t state_size);\n\n"
     "    bool load(server_prompt& prompt, const server_tokens& tokens_new, llama_context* ctx, int32_t id_slot, float min_reusable_fraction);\n\n"
     "    void update();\n};",
     "    server_prompt* alloc(const server_prompt& prompt, size_t state_size, bool on_disk = false);\n\n"
     "    bool load(server_prompt& prompt, const server_tokens& tokens_new, llama_context* ctx, int32_t id_slot, float min_reusable_fraction);\n\n"
     "    void update();\n\n"
     "    // IP-555: paused conversations on disk\n"
     "    std::string disk_dir;      // \"\" = RAM only\n"
     "    size_t disk_limit = 0;     // bytes, 0 = no limit\n"
     "    uint64_t disk_seq = 0;\n"
     "    std::string next_disk_path(const char * suffix);\n"
     "    bool to_disk(server_prompt & state);    // RAM blob and resident checkpoints of an entry to files\n"
     "    size_t disk_size() const;\n"
     "    std::list<server_prompt>::iterator erase_state(std::list<server_prompt>::iterator it); // deletes its files\n"
     "    void clear();\n"
     "    static void drop_pages(const std::string & path); // written file out of the page cache\n"
     "};")

# ---- server-task.cpp -----------------------------------------------------------------------------------------------
edit("examples/server/server-task.cpp",
     '#include "server-task.h"\n',
     '#include "server-task.h"\n'
     '#include <algorithm>\n#include <cstdio>\n#include <filesystem>\n#include <fcntl.h>\n#include <unistd.h>\n')

edit("examples/server/server-task.cpp",
     "size_t server_prompt_cache::size() const {\n",
     r'''// IP-555: paused conversations on disk -----------------------------------------------------------------------------
void server_prompt_cache::drop_pages(const std::string & path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return;
    }
    fdatasync(fd);
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
}

// the format of a single-checkpoint spill file (server-context.cpp save_checkpoints_to_file)
static bool ip555_write_ckpt(const std::string & path, const server_prompt_checkpoint & c) {
    FILE * f = fopen(path.c_str(), "wb");
    if (f == nullptr) {
        return false;
    }
    const uint32_t magic = LLAMA_STATE_SEQ_MAGIC;
    const uint32_t version = LLAMA_STATE_SEQ_VERSION;
    const size_t count = 1;
    const size_t len = c.data.size();
    bool ok = fwrite(&magic, sizeof(magic), 1, f) == 1 && fwrite(&version, sizeof(version), 1, f) == 1 &&
              fwrite(&count, sizeof(count), 1, f) == 1 && fwrite(&c.pos_min, sizeof(c.pos_min), 1, f) == 1 &&
              fwrite(&c.pos_max, sizeof(c.pos_max), 1, f) == 1 && fwrite(&c.n_tokens, sizeof(c.n_tokens), 1, f) == 1 &&
              fwrite(&len, sizeof(len), 1, f) == 1 && (len == 0 || fwrite(c.data.data(), 1, len, f) == len);
    ok = fclose(f) == 0 && ok;
    if (!ok) {
        remove(path.c_str());
        return false;
    }
    server_prompt_cache::drop_pages(path);
    return true;
}

std::string server_prompt_cache::next_disk_path(const char * suffix) {
    return disk_dir + "/prompt-" + std::to_string(++disk_seq) + suffix;
}

bool server_prompt_cache::to_disk(server_prompt & st) {
    if (disk_dir.empty()) {
        return false;
    }
    const std::string base = next_disk_path("");
    if (!st.data.empty()) {
        const std::string path = base + ".bin";
        FILE * f = fopen(path.c_str(), "wb");
        if (f == nullptr) {
            return false;
        }
        // the header of llama_state_seq_save_file with no tokens (the cache keeps the tokens)
        const uint32_t hdr[3] = { LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION, 0 };
        bool ok = fwrite(hdr, sizeof(hdr), 1, f) == 1 && fwrite(st.data.data(), 1, st.data.size(), f) == st.data.size();
        ok = fclose(f) == 0 && ok;
        if (!ok) {
            LLAMA_LOG_INFO(" - writing a cached prompt to %s failed\n", path.c_str());
            remove(path.c_str());
            return false;
        }
        drop_pages(path);
        st.disk_path = path;
        st.disk_bytes = sizeof(hdr) + st.data.size();
        st.data.clear();
        st.data.shrink_to_fit();
    }
    int k = 0;
    for (auto & c : st.checkpoints) {
        if (c.data.empty()) {
            continue;
        }
        if (!c.spill_path.empty()) { // reloaded from its spill file, which is still on disk
            c.data.clear();
            c.data.shrink_to_fit();
            continue;
        }
        const std::string cp = base + "-ckpt-" + std::to_string(k++) + ".bin";
        if (ip555_write_ckpt(cp, c)) {
            c.spill_path = cp;
            c.data.clear();
            c.data.shrink_to_fit();
        }
    }
    return true;
}

size_t server_prompt_cache::disk_size() const {
    size_t res = 0;
    std::error_code ec;
    for (const auto & st : states) {
        res += st.disk_bytes;
        for (const auto & c : st.checkpoints) {
            if (!c.spill_path.empty()) {
                const auto n = std::filesystem::file_size(c.spill_path, ec);
                if (!ec) {
                    res += n;
                }
            }
        }
    }
    return res;
}

std::list<server_prompt>::iterator server_prompt_cache::erase_state(std::list<server_prompt>::iterator it) {
    if (!it->disk_path.empty()) {
        remove(it->disk_path.c_str());
    }
    for (const auto & c : it->checkpoints) {
        if (!c.spill_path.empty()) {
            remove(c.spill_path.c_str());
        }
    }
    return states.erase(it);
}

void server_prompt_cache::clear() {
    while (!states.empty()) {
        erase_state(states.begin());
    }
}

size_t server_prompt_cache::size() const {
''')

# load(): a disk entry comes back through the streaming loader; the slot's own spill files go with the replaced prompt
edit("examples/server/server-task.cpp",
     r'''        LLAMA_LOG_INFO(" - found better prompt with f_keep = %.3f, sim = %.3f, n_keep = %d, n_discarded_prompt = %d\n", f_keep_best, sim_best, it_best->n_kept_prompt, it_best->n_discarded_prompt);
        const size_t size = it_best->data.size();
        const size_t n = llama_state_seq_set_data(ctx, it_best->data.data(), size, id_slot, 0);
        if (n != size) {
            LLAMA_LOG_INFO("failed to restore state with size %zu\n", size);
            return false;
        }
''',
     r'''        LLAMA_LOG_INFO(" - found better prompt with f_keep = %.3f, sim = %.3f, n_keep = %d, n_discarded_prompt = %d\n", f_keep_best, sim_best, it_best->n_kept_prompt, it_best->n_discarded_prompt);
        // IP-555: the checkpoints the slot holds belong to the prompt that is replaced; their spill files go with it
        for (const auto & c : prompt.checkpoints) {
            if (!c.spill_path.empty()) {
                remove(c.spill_path.c_str());
            }
        }
        if (!it_best->disk_path.empty()) {
            const int64_t t_load = ggml_time_us();
            llama_token no_tokens[1] = { 0 };
            size_t n_tok = 0;
            const size_t n = llama_state_seq_load_file(ctx, it_best->disk_path.c_str(), id_slot, no_tokens, 1, &n_tok);
            remove(it_best->disk_path.c_str());
            it_best->disk_path.clear();
            if (n == 0) {
                LLAMA_LOG_INFO("failed to restore a cached prompt from disk (%zu bytes)\n", it_best->disk_bytes);
                llama_kv_cache_seq_rm(ctx, id_slot, -1, -1);
                prompt.tokens.clear();
                prompt.checkpoints.clear();
                erase_state(it_best);
                return false;
            }
            LLAMA_LOG_INFO(" - restored %.3f MiB from disk in %.2f ms\n", n / (1024.0 * 1024.0), (ggml_time_us() - t_load) / 1000.0);
            it_best->disk_bytes = 0;
        } else {
            const size_t size = it_best->data.size();
            const size_t n = llama_state_seq_set_data(ctx, it_best->data.data(), size, id_slot, 0);
            if (n != size) {
                LLAMA_LOG_INFO("failed to restore state with size %zu\n", size);
                llama_kv_cache_seq_rm(ctx, id_slot, -1, -1);
                prompt.tokens.clear();
                prompt.checkpoints.clear();
                return false;
            }
        }
''')

edit("examples/server/server-task.cpp",
     "server_prompt* server_prompt_cache::alloc(const server_prompt& prompt, size_t state_size) {",
     "server_prompt* server_prompt_cache::alloc(const server_prompt& prompt, size_t state_size, bool on_disk) {")

edit("examples/server/server-task.cpp",
     r'''            LLAMA_LOG_INFO(" - removing obsolete cached prompt with length %d\n", (int)len);
            it = states.erase(it);''',
     r'''            LLAMA_LOG_INFO(" - removing obsolete cached prompt with length %d\n", (int)len);
            it = erase_state(it);''')

edit("examples/server/server-task.cpp",
     "        state_data.resize(state_size);\n",
     "        if (!on_disk) {\n            state_data.resize(state_size);\n        }\n")

edit("examples/server/server-task.cpp",
     r'''void server_prompt_cache::update() {
    if (limit_size > 0) {
        // always keep at least one state, regardless of the limits
        while (states.size() > 1 && size() > limit_size) {
            if (states.empty()) {
                break;
            }

            LLAMA_LOG_INFO(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }

        // Trim checkpoints when the remaining state exceeds the limit. Keep the
        // prompt-end checkpoint while another checkpoint can be evicted instead.
        for (auto& state : states) {
            while (size() > limit_size && !state.checkpoints.empty()) {
                auto it = state.checkpoints.begin();
                if (it->prompt_end && std::next(it) != state.checkpoints.end()) {
                    ++it;
                }
''',
     r'''void server_prompt_cache::update() {
    // IP-555: the RAM part is over its limit - its oldest entries go to disk instead of being dropped
    if (!disk_dir.empty() && limit_size > 0) {
        for (auto it = states.begin(); it != states.end() && size() > limit_size; ++it) {
            const size_t sz = it->size();
            if (sz > 0 && to_disk(*it)) {
                LLAMA_LOG_INFO(" - cache RAM limit reached, moved an entry to disk (%d tokens, %.3f MiB)\n", it->n_tokens(), sz / (1024.0 * 1024.0));
            }
        }
    }
    if (!disk_dir.empty() && disk_limit > 0) {
        while (states.size() > 1 && disk_size() > disk_limit) {
            LLAMA_LOG_INFO(" - cache disk limit reached, removing oldest entry (%d tokens)\n", states.front().n_tokens());
            erase_state(states.begin());
        }
    }
    if (limit_size > 0) {
        // always keep at least one state, regardless of the limits
        while (states.size() > 1 && size() > limit_size) {
            if (states.empty()) {
                break;
            }

            LLAMA_LOG_INFO(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            erase_state(states.begin());
        }

        // Trim checkpoints when the remaining state exceeds the limit. Keep the
        // prompt-end checkpoint while another checkpoint can be evicted instead.
        // IP-555: only checkpoints held in RAM count; spilled ones stay.
        const auto resident = [](const server_prompt_checkpoint & c) { return !c.data.empty(); };
        for (auto& state : states) {
            while (size() > limit_size) {
                auto it = std::find_if(state.checkpoints.begin(), state.checkpoints.end(), resident);
                if (it == state.checkpoints.end()) {
                    break;
                }
                if (it->prompt_end) {
                    const auto it2 = std::find_if(std::next(it), state.checkpoints.end(), resident);
                    if (it2 != state.checkpoints.end()) {
                        it = it2;
                    }
                }
''')

edit("examples/server/server-task.cpp",
     r'''    LLAMA_LOG_INFO(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
        states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);
''',
     r'''    LLAMA_LOG_INFO(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
        states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);
    if (!disk_dir.empty()) {
        LLAMA_LOG_INFO(" - cache on disk: %.3f MiB (limit %.3f MiB)\n", disk_size() / (1024.0 * 1024.0), disk_limit / (1024.0 * 1024.0));
    }
''')

edit("examples/server/server-task.cpp",
     r'''        LLAMA_LOG_INFO("   - prompt %p: %7d tokens, %7d discarded, checkpoints: %2zu, %9.3f MiB\n",
            (const void*)&state, state.n_tokens(), state.n_discarded_prompt, state.checkpoints.size(), state.size() / (1024.0 * 1024.0));''',
     r'''        LLAMA_LOG_INFO("   - prompt %p: %7d tokens, %7d discarded, checkpoints: %2zu, %9.3f MiB, disk %9.3f MiB\n",
            (const void*)&state, state.n_tokens(), state.n_discarded_prompt, state.checkpoints.size(), state.size() / (1024.0 * 1024.0),
            state.disk_bytes / (1024.0 * 1024.0));''')

# ---- server-context ------------------------------------------------------------------------------------------------
edit("examples/server/server-context.h",
     "    void prompt_save(server_prompt_cache& prompt_cache) const;",
     "    bool prompt_save(server_prompt_cache& prompt_cache) const;")

edit("examples/server/server-context.cpp",
     "#include <filesystem>\n",
     "#include <filesystem>\n#include <atomic>\n")

edit("examples/server/server-context.cpp",
     r'''void server_slot::prompt_save(server_prompt_cache& prompt_cache) const {
    assert(server_cached_prompt.data.size() == 0);

    const size_t cur_size = llama_state_seq_get_size(ctx, id, 0);

    LLAMA_LOG_INFO(" - saving prompt with length %d, total state size = %.3f MiB\n",
        (int)server_cached_prompt.tokens.size(), cur_size / (1024.0 * 1024.0));

    auto* cur = prompt_cache.alloc(server_cached_prompt, cur_size);
    if (cur == nullptr) {
        return;
    }

    llama_state_seq_get_data(ctx, cur->data.data(), cur_size, id, 0);
}''',
     r'''bool server_slot::prompt_save(server_prompt_cache& prompt_cache) const {
    assert(server_cached_prompt.data.size() == 0);

    const size_t cur_size = llama_state_seq_get_size(ctx, id, 0);
    // IP-555: a state larger than half the RAM limit goes straight from the K/V cache to disk (streaming writer)
    const bool on_disk = !prompt_cache.disk_dir.empty() && (prompt_cache.limit_size == 0 || cur_size > prompt_cache.limit_size / 2);

    LLAMA_LOG_INFO(" - saving prompt with length %d, total state size = %.3f MiB%s\n",
        (int)server_cached_prompt.tokens.size(), cur_size / (1024.0 * 1024.0), on_disk ? " (to disk)" : "");

    auto* cur = prompt_cache.alloc(server_cached_prompt, cur_size, on_disk);
    if (cur == nullptr) {
        return false;
    }

    if (on_disk) {
        const std::string path = prompt_cache.next_disk_path(".bin");
        llama_token no_tokens[1] = { 0 };
        const size_t n = llama_state_seq_save_file(ctx, path.c_str(), id, no_tokens, 0);
        if (n == 0) {
            LLAMA_LOG_INFO(" - writing the prompt state to %s failed\n", path.c_str());
            remove(path.c_str());
            for (auto & c : cur->checkpoints) {
                c.spill_path.clear(); // the slot still owns these files
            }
            prompt_cache.states.pop_back();
            return false;
        }
        server_prompt_cache::drop_pages(path);
        cur->disk_path = path;
        cur->disk_bytes = n;
        prompt_cache.to_disk(*cur); // the resident checkpoint copies of the entry
    } else {
        llama_state_seq_get_data(ctx, cur->data.data(), cur_size, id, 0);
    }
    return true;
}''')

edit("examples/server/server-context.cpp",
     r'''            ret->prompt_save(*prompt_cache);
''',
     r'''            if (ret->prompt_save(*prompt_cache)) {
                // IP-555: the cached entry owns the spill files of these checkpoints now
                auto & ck = ret->server_cached_prompt.checkpoints;
                for (auto it = ck.begin(); it != ck.end();) {
                    it = it->spill_path.empty() ? std::next(it) : ck.erase(it);
                }
            }
''')

edit("examples/server/server-context.cpp",
     "        prompt_cache = std::make_unique<server_prompt_cache>(ctx, params_base.cache_ram_mib, 0);\n",
     r'''        prompt_cache = std::make_unique<server_prompt_cache>(ctx, params_base.cache_ram_mib, 0);
        if (!params_base.cache_disk_dir.empty()) {
            // IP-555: paused conversations on disk; a fresh session owns the folder
            std::error_code ec; // fs_create_directory_with_parents makes only the parents of the last component
            std::filesystem::create_directories(params_base.cache_disk_dir, ec);
            int wiped = 0;
            for (const auto & entry : std::filesystem::directory_iterator(params_base.cache_disk_dir, ec)) {
                if (entry.path().filename().string().rfind("prompt-", 0) == 0 && std::filesystem::remove(entry.path())) {
                    wiped++;
                }
            }
            prompt_cache->disk_dir = params_base.cache_disk_dir;
            prompt_cache->disk_limit = 1024ull * 1024ull * (size_t) std::max(0, params_base.cache_disk_mib);
            LLAMA_LOG_INFO("prompt cache on disk: %s, limit %d MiB (%d stale files wiped)\n",
                params_base.cache_disk_dir.c_str(), params_base.cache_disk_mib, wiped);
        }
''')

edit("examples/server/server-context.cpp",
     "        prompt_cache->states.clear();\n",
     "        prompt_cache->clear();\n")

edit("examples/server/server-context.cpp",
     '    snprintf(buf, sizeof(buf), "%s/ckpt-s%d-p%d-n%lld.bin", dir.c_str(), slot_id, (int) ckpt.pos_max, (long long) ckpt.n_tokens);\n',
     '    static std::atomic<unsigned long long> seq{0}; // IP-555: two conversations can hold a checkpoint at the same position\n'
     '    snprintf(buf, sizeof(buf), "%s/ckpt-s%d-p%d-n%lld-u%llu.bin", dir.c_str(), slot_id, (int) ckpt.pos_max, (long long) ckpt.n_tokens, ++seq);\n')

edit("examples/server/server-context.cpp",
     r'''    if (ckpt.data.empty() || dir.empty()) {
        return !ckpt.data.empty();
    }
''',
     r'''    if (ckpt.data.empty() || dir.empty()) {
        return !ckpt.data.empty();
    }
    if (!ckpt.spill_path.empty()) { // IP-555: reloaded from its spill file, which is still on disk
        ckpt.data.clear();
        ckpt.data.shrink_to_fit();
        return true;
    }
''')

# ---- MTP draft context: physical batch of its own (IP555_MTP_UB) ----------------------------------------------------
edit("common/speculative.cpp",
"""        gpt_params params_mtp = params_base;
""",
"""        gpt_params params_mtp = params_base;
        if (const char * e = getenv("IP555_MTP_UB"); e && atoi(e) > 0) {
            // IP-555: the draft context's masks are n_ctx x n_ubatch; its prompt warm-up runs in slices of this size
            params_mtp.n_ubatch = std::min(params_mtp.n_ubatch, (int32_t) atoi(e));
        }
""")
edit("common/speculative.cpp",
"""    if (!llama_set_draft_input_hidden_state_copy(mtp_state->ctx_mtp, conditioned_hidden_rows, hidden_rows_storage.size())) {
        return -1;
    }
    const int32_t ret = mtp_update_kv_cache(mtp_state->ctx_mtp, batch, true, mtp_state->mtp_heads_active);
""",
"""    // IP-555: warm the draft context in slices of its physical batch, as consecutive prompt blocks are
    const int32_t n_ub = (int32_t) llama_n_ubatch(mtp_state->ctx_mtp);
    int32_t ret = 0;
    if (batch.n_tokens <= n_ub || batch.embd != nullptr || batch.pos == nullptr) {
        if (!llama_set_draft_input_hidden_state_copy(mtp_state->ctx_mtp, conditioned_hidden_rows, hidden_rows_storage.size())) {
            return -1;
        }
        ret = mtp_update_kv_cache(mtp_state->ctx_mtp, batch, true, mtp_state->mtp_heads_active);
    } else {
        for (int32_t i0 = 0; i0 < batch.n_tokens && ret == 0; i0 += n_ub) {
            const int32_t n = std::min(n_ub, batch.n_tokens - i0);
            llama_batch part = batch;
            part.n_tokens = n;
            part.token    = batch.token    ? batch.token    + i0 : nullptr;
            part.pos      = batch.pos + i0;
            part.n_seq_id = batch.n_seq_id ? batch.n_seq_id + i0 : nullptr;
            part.seq_id   = batch.seq_id   ? batch.seq_id   + i0 : nullptr;
            part.logits   = batch.logits   ? batch.logits   + i0 : nullptr;
            if (!llama_set_draft_input_hidden_state_copy(mtp_state->ctx_mtp,
                    conditioned_hidden_rows + (size_t) i0 * features.width, (size_t) n * features.width)) {
                return -1;
            }
            ret = mtp_update_kv_cache(mtp_state->ctx_mtp, part, true, mtp_state->mtp_heads_active);
        }
    }
""")

print("APPLY_0020_OK")
