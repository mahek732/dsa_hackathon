#include "context_agent.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool contains_ci(const char *haystack, const char *needle) {
    if (!haystack || !needle || needle[0] == '\0') return false;
    size_t hlen = strlen(haystack);
    size_t nlen = strlen(needle);
    if (nlen > hlen) return false;
    for (size_t i = 0; i <= hlen - nlen; i++) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)haystack[i + j]) ==
                               tolower((unsigned char)needle[j])) {
            j++;
        }
        if (j == nlen) return true;
    }
    return false;
}

static size_t append_str(char *dst, size_t max_len, size_t pos, const char *src) {
    if (!dst || !src || pos >= max_len) return pos;
    int n = snprintf(dst + pos, max_len - pos, "%s", src);
    if (n < 0) return pos;
    if ((size_t)n >= max_len - pos) {
        return max_len - 1;
    }
    return pos + (size_t)n;
}

ContextState *ca_state_init(double theta_sim) {
    ContextState *state = calloc(1, sizeof(ContextState));
    if (!state) {
        fprintf(stderr, "Fatal: failed to allocate ContextState\n");
        exit(EXIT_FAILURE);
    }
    state->history = ca_forest_create();
    state->active_tree = NULL;
    state->active_branch = NULL;
    state->current_node = NULL;
    state->total_turns = 0;
    state->theta_sim = (theta_sim > 0.0 && theta_sim <= 1.0) ? theta_sim : CA_LEX_THETA_SIM;
    return state;
}

void ca_state_free(ContextState *state) {
    if (!state) return;
    ca_forest_free(state->history);
    free(state);
}

/*
 * Step 4: Context Construction (Section 3.3, Algorithm 1 lines 13-16)
 * C_{t+1} = Concat(
 *   {c_i | n_i in Path(n_cur, T_act)},
 *   Concat_{B_j in T_act, B_j != B_act} S(B_j),
 *   Concat_{T_k in H_t, T_k != T_act} S(T_k)
 * )
 */
bool ca_construct_context(const ContextState *state, char *out_context, size_t max_len) {
    if (!out_context || max_len == 0) return false;
    out_context[0] = '\0';
    if (!state || !state->history) return false;

    size_t pos = 0;

    /* (1) Complete dialogue history of the current active path */
    pos = append_str(out_context, max_len, pos, "=== [1] ACTIVE PATH FULL CONTENT ===\n");
    if (state->current_node != NULL) {
        const DialogueNode *path[256];
        size_t path_len = ca_get_active_path(state->current_node, path, 256);
        for (size_t i = 0; i < path_len; i++) {
            pos = append_str(out_context, max_len, pos, path[i]->content);
            pos = append_str(out_context, max_len, pos, "\n");
        }
    } else {
        pos = append_str(out_context, max_len, pos, "(New topic root - no prior turns on active path)\n");
    }

    /* (2) Summaries of all other branches within the active topic tree */
    pos = append_str(out_context, max_len, pos, "\n=== [2] INACTIVE BRANCH SUMMARIES (Active Tree) ===\n");
    bool has_inactive_branch = false;
    if (state->active_tree != NULL) {
        char b_sum[2048];
        for (size_t j = 0; j < state->active_tree->branch_count; j++) {
            Branch *bj = state->active_tree->branches[j];
            if (bj != state->active_branch && bj->node_count > 0) {
                ca_aggregate_branch_summary(bj, b_sum, sizeof(b_sum));
                pos = append_str(out_context, max_len, pos, b_sum);
                pos = append_str(out_context, max_len, pos, "\n");
                has_inactive_branch = true;
            }
        }
    }
    if (!has_inactive_branch) {
        pos = append_str(out_context, max_len, pos, "(None)\n");
    }

    /* (3) Summaries of all other topic trees in the conversation history */
    pos = append_str(out_context, max_len, pos, "\n=== [3] INACTIVE TOPIC TREE SUMMARIES (Forest) ===\n");
    bool has_inactive_tree = false;
    char t_sum[4096];
    for (size_t k = 0; k < state->history->tree_count; k++) {
        TopicTree *tk = state->history->trees[k];
        if (tk != state->active_tree && tk->node_count > 0) {
            ca_aggregate_tree_summary(tk, t_sum, sizeof(t_sum));
            pos = append_str(out_context, max_len, pos, t_sum);
            pos = append_str(out_context, max_len, pos, "\n");
            has_inactive_tree = true;
        }
    }
    if (!has_inactive_tree) {
        pos = append_str(out_context, max_len, pos, "(None)\n");
    }

    return true;
}

/*
 * Baseline 1: Full-History Concatenation
 */
size_t ca_build_full_history_context(const LinearTurn *history, size_t count,
                                     char *out_buf, size_t max_len) {
    if (!out_buf || max_len == 0) return 0;
    out_buf[0] = '\0';
    size_t pos = 0;
    for (size_t i = 0; i < count; i++) {
        char line[CA_MAX_TEXT_LEN];
        snprintf(line, sizeof(line), "[Turn %d] User: %s\nAssistant: %s\n",
                 history[i].turn_number, history[i].query, history[i].reply);
        pos = append_str(out_buf, max_len, pos, line);
    }
    return ca_estimate_tokens(out_buf);
}

/*
 * Baseline 2: Sliding-Window Truncation (retains most recent k turns, k=4)
 */
size_t ca_build_truncation_context(const LinearTurn *history, size_t count, size_t k,
                                   char *out_buf, size_t max_len) {
    if (!out_buf || max_len == 0) return 0;
    out_buf[0] = '\0';
    size_t start = (count > k) ? (count - k) : 0;
    size_t pos = 0;
    for (size_t i = start; i < count; i++) {
        char line[CA_MAX_TEXT_LEN];
        snprintf(line, sizeof(line), "[Turn %d] User: %s\nAssistant: %s\n",
                 history[i].turn_number, history[i].query, history[i].reply);
        pos = append_str(out_buf, max_len, pos, line);
    }
    return ca_estimate_tokens(out_buf);
}

/*
 * Executes one complete turn of Algorithm 1 (Context-Agent Framework):
 *   1. Topic Decision (Psi) & State Update
 *   2. Fork Point Identification (argmax Sim)
 *   3. Heuristic Filter (H_filter) + Branch Decision (Phi) & State Update
 *   4. Context Construction (C_{t+1}) for response generation f_gen(q_{t+1}, C_{t+1})
 *   5. Node Update: create n_new under n_cur, summarize s_new = S_node(n_new), n_cur <- n_new
 */
TurnTrace ca_process_turn(ContextState *state, const char *query, const char *reply,
                          const LinearTurn *linear_history, size_t linear_count,
                          char *out_context, size_t out_context_len) {
    TurnTrace trace;
    memset(&trace, 0, sizeof(trace));
    if (!state || !query) return trace;

    state->total_turns++;
    trace.turn_number = state->total_turns;

    /* Compute baseline token footprints prior to appending the current turn's reply */
    char *baseline_buf = malloc(CA_MAX_CONTEXT_LEN);
    if (!baseline_buf) {
        fprintf(stderr, "Fatal: out of memory allocating baseline buffer\n");
        exit(EXIT_FAILURE);
    }
    size_t q_tokens = ca_estimate_tokens(query);
    trace.tokens_full_history =
        ca_build_full_history_context(linear_history, linear_count, baseline_buf, CA_MAX_CONTEXT_LEN) + q_tokens;
    trace.tokens_truncation =
        ca_build_truncation_context(linear_history, linear_count, CA_DEFAULT_TRUNC_K, baseline_buf, CA_MAX_CONTEXT_LEN) + q_tokens;
    free(baseline_buf);

    /* --- Step 1: Topic Decision --- */
    TopicDecision tdec = ca_topic_decision_psi(state, query);
    trace.topic_dec = tdec;

    if (tdec.action == TOPIC_CREATE) {
        char core_obj[CA_MAX_LABEL_LEN];
        ca_extract_core_object(query, core_obj, sizeof(core_obj));
        TopicTree *new_tree = ca_tree_create(state->history, core_obj);
        Branch *new_branch = ca_branch_create(state->history, new_tree, core_obj);
        state->active_tree = new_tree;
        state->active_branch = new_branch;
        state->current_node = NULL;
    } else if (tdec.action == TOPIC_SWITCH && tdec.target_tree != NULL) {
        state->active_tree = tdec.target_tree;
        if (state->active_tree->branch_count > 0) {
            Branch *last_b = state->active_tree->branches[state->active_tree->branch_count - 1];
            state->active_branch = last_b;
            state->current_node = (last_b->node_count > 0) ? last_b->nodes[last_b->node_count - 1] : NULL;
        } else {
            state->current_node = NULL;
        }
    }

    /* --- Step 2 & Step 3: Fork Point Identification & Branch Decision --- */
    if (state->active_tree != NULL && state->active_tree->node_count > 0 && state->current_node != NULL) {
        double q_vec[CA_EMBED_DIM];
        ca_compute_embedding(query, q_vec);

        double best_sim = 0.0;
        DialogueNode *fork_node = ca_find_fork_point(state->active_tree, q_vec, &best_sim);
        BranchDecision bdec = ca_branch_decision_phi(state, query, fork_node, best_sim);
        trace.branch_dec = bdec;

        if (bdec.action == BRANCH_CREATE && bdec.fork_node != NULL) {
            char blabel[CA_MAX_LABEL_LEN];
            ca_extract_core_object(query, blabel, sizeof(blabel));
            Branch *new_branch = ca_branch_create(state->history, state->active_tree, blabel);
            state->active_branch = new_branch;
            state->current_node = bdec.fork_node; /* New node becomes child of fork_node */
        } else if (bdec.action == BRANCH_SWITCH && bdec.target_branch != NULL) {
            state->active_branch = bdec.target_branch;
            if (state->active_branch->node_count > 0) {
                state->current_node = state->active_branch->nodes[state->active_branch->node_count - 1];
            }
        }
    } else {
        trace.branch_dec.action = BRANCH_CONTINUE;
        trace.branch_dec.heuristic_triggered = false;
        snprintf(trace.branch_dec.reason, sizeof(trace.branch_dec.reason),
                 "Root turn of new TopicTree; no prior nodes to fork.");
    }

    /* --- Step 4: Construct C_{t+1} for response generation --- */
    char *ctx_buf = out_context;
    size_t ctx_len = out_context_len;
    char *temp_ctx = NULL;
    if (!ctx_buf || ctx_len == 0) {
        temp_ctx = malloc(CA_MAX_CONTEXT_LEN);
        if (!temp_ctx) {
            fprintf(stderr, "Fatal: out of memory allocating context buffer\n");
            exit(EXIT_FAILURE);
        }
        ctx_buf = temp_ctx;
        ctx_len = CA_MAX_CONTEXT_LEN;
    }
    ca_construct_context(state, ctx_buf, ctx_len);
    trace.tokens_context_agent = ca_estimate_tokens(ctx_buf) + q_tokens;
    if (temp_ctx) {
        free(temp_ctx);
    }

    /* --- Node Update (Algorithm 1 lines 10-12) --- */
    DialogueNode *parent = state->current_node;
    DialogueNode *n_new = ca_node_create(state->history, state->active_tree, state->active_branch,
                                         parent, state->total_turns, query, reply ? reply : "");
    state->current_node = n_new;

    trace.active_topic_id = state->active_tree ? state->active_tree->topic_id : 0;
    trace.active_branch_id = state->active_branch ? state->active_branch->branch_id : 0;
    trace.new_node_id = n_new ? n_new->node_id : 0;
    trace.parent_node_id = parent ? parent->node_id : 0;

    return trace;
}

/*
 * Evaluates objective NTM Checkpoints against a constructed context string.
 * Returns Task Completion Rate (TCR) in [0.0, 1.0].
 */
double ca_evaluate_tcr(const char *context, const NTMCheckpoint *checkpoints, size_t num_cp,
                       bool *out_passed) {
    if (!context || !checkpoints || num_cp == 0) return 0.0;
    size_t passed_count = 0;

    for (size_t i = 0; i < num_cp; i++) {
        bool ok = true;
        for (size_t k = 0; k < checkpoints[i].keyword_count; k++) {
            if (!contains_ci(context, checkpoints[i].required_keywords[k])) {
                ok = false;
                break;
            }
        }
        if (ok) {
            for (size_t f = 0; f < checkpoints[i].forbidden_count; f++) {
                if (contains_ci(context, checkpoints[i].forbidden_keywords[f])) {
                    ok = false;
                    break;
                }
            }
        }
        if (out_passed) out_passed[i] = ok;
        if (ok) passed_count++;
    }

    return (double)passed_count / (double)num_cp;
}
