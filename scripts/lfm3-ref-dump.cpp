// SPDX-License-Identifier: Apache-2.0
// Reference values from llama.cpp b13598: logits of given token ids, and optionally every named tensor of the graph (first/last rows), as JSON + raw f32.
// usage: dump <model.gguf> <ids.txt> <outdir> <tensors 0|1> [n_generate]
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
static std::string out; static bool want = false; static FILE * idx = nullptr; static std::map<std::string,int> seen;
static bool cb(ggml_tensor * t, bool ask, void *) {
    std::string n = t->name; if (n.empty() || !want) return false;
    bool keep = n.rfind("l_out", 0) == 0 || n.rfind("model.", 0) == 0 || n.rfind("attn_out", 0) == 0 || n.rfind("result", 0) == 0;
    if (ask) return keep; if (!keep) return true;
    if (t->type != GGML_TYPE_F32 || seen[n]++) return true;
    size_t ne = ggml_nelements(t); std::vector<float> v(ne);
    if (ggml_is_contiguous(t)) ggml_backend_tensor_get(t, v.data(), 0, ne * 4); else return true;
    std::string f = n; for (auto & c : f) if (c == '/' || c == ' ' || c == '{' || c == '}') c = '_';
    FILE * o = fopen((out + "/" + f + ".f32").c_str(), "wb"); fwrite(v.data(), 4, ne, o); fclose(o);
    fprintf(idx, "%s\t%lld\t%lld\t%lld\t%lld\n", f.c_str(), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    return true;
}
int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_WARN) fputs(s, stderr); }, nullptr);
    out = argv[3]; want = atoi(argv[4]) != 0; int ngen = argc > 5 ? atoi(argv[5]) : 0;
    std::ifstream in(argv[2]); std::vector<llama_token> ids; int x; while (in >> x) ids.push_back(x);
    ggml_backend_load_all(); auto mp = llama_model_default_params(); mp.n_gpu_layers = getenv("CPU") ? 0 : 99;
    auto * m = llama_model_load_from_file(argv[1], mp); if (!m) return 1;
    auto cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = 4096; cp.n_ubatch = 4096; cp.cb_eval = want ? cb : nullptr;
    auto * c = llama_init_from_model(m, cp); if (!c) return 2;
    idx = fopen((out + "/index.tsv").c_str(), "w");
    auto b = llama_batch_init(4096, 0, 1); int V = llama_vocab_n_tokens(llama_model_get_vocab(m));
    auto fill = [&](const std::vector<llama_token> & t, int p0) { b.n_tokens = t.size(); for (size_t i = 0; i < t.size(); i++) { b.token[i] = t[i]; b.pos[i] = p0 + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i + 1 == t.size(); } };
    fill(ids, 0); if (llama_decode(c, b)) return 3;
    float * l = llama_get_logits_ith(c, ids.size() - 1); FILE * o = fopen((out + "/logits.f32").c_str(), "wb"); fwrite(l, 4, V, o); fclose(o);
    want = false; std::vector<llama_token> gen; int pos = ids.size();
    for (int i = 0; i < ngen; i++) { int best = 0; for (int k = 1; k < V; k++) if (l[k] > l[best]) best = k; gen.push_back(best); fill({best}, pos++); if (llama_decode(c, b)) return 4; l = llama_get_logits_ith(c, 0); }
    FILE * g = fopen((out + "/gen.txt").c_str(), "w"); for (auto t : gen) fprintf(g, "%d ", t); fclose(g); fclose(idx);
    printf("ok %zu tokens, vocab %d, generated %zu\n", ids.size(), V, gen.size()); llama_free(c); llama_model_free(m);
}
