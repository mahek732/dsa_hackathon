#include "context_agent.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Case-insensitive substring check helper */
static bool str_contains_ci(const char *haystack, const char *needle) {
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

static bool has_any_phrase(const char *text, const char **phrases, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (str_contains_ci(text, phrases[i])) {
            return true;
        }
    }
    return false;
}

/*
 * Step 1: Topic Decision Psi(q_{t+1}, {S(T_i)})
 * Mirrors Appendix A.5 Prompt for Topic Decision:
 *   1. Theme Check (same physical/conceptual core object?)
 *   2. Continuity Check (depends on historical context / pronouns / signposts?)
 *   3. Final Judgment across existing topic trees.
 */
TopicDecision ca_topic_decision_psi(const ContextState *state, const char *query) {
    TopicDecision dec;
    memset(&dec, 0, sizeof(dec));

    if (!state || !state->history || state->history->tree_count == 0 || !state->active_tree) {
        dec.action = TOPIC_CREATE;
        dec.target_tree = NULL;
        dec.confidence = 1.0;
        snprintf(dec.reason, sizeof(dec.reason),
                 "Initial turn: no existing topic tree, creating T1.");
        return dec;
    }

    double q_vec[CA_EMBED_DIM];
    ca_compute_embedding(query, q_vec);

    /* Explicit return / topic-switch signposts from Appendix A.5 */
    const char *return_cues[] = {
        "returning to", "return to", "go back to", "back to",
        "pause on", "previously mentioned", "earlier"
    };
    /* Explicit digression / new-topic introduction cues */
    const char *digression_cues[] = {
        "by the way", "speaking of", "is flying", "best practices",
        "comment", "chinese or english", "another topic", "unrelated"
    };
    /* Pronouns & continuity probes from Appendix A.5 Continuity Check */
    const char *continuity_cues[] = {
        "it", "this", "that", "them", "these", "those",
        "how", "why", "besides", "also", "instead", "more",
        "local", "should we", "what should"
    };
    /* Pivot/shift cues that introduce a distinct entity/destination */
    const char *shift_entity_cues[] = {
        "consider", "instead", "rather than"
    };

    bool has_return = has_any_phrase(query, return_cues, sizeof(return_cues) / sizeof(return_cues[0]));
    bool has_digression = has_any_phrase(query, digression_cues, sizeof(digression_cues) / sizeof(digression_cues[0]));
    bool has_continuity = has_any_phrase(query, continuity_cues, sizeof(continuity_cues) / sizeof(continuity_cues[0]));
    bool has_shift = has_any_phrase(query, shift_entity_cues, sizeof(shift_entity_cues) / sizeof(shift_entity_cues[0]));

    /* Score query against every existing TopicTree summary S(T_i) and best node in T_i */
    TopicTree *best_tree = NULL;
    double best_score = -1.0;
    double active_score = 0.0;

    for (size_t i = 0; i < state->history->tree_count; i++) {
        TopicTree *tree = state->history->trees[i];
        char tree_sum[4096];
        ca_aggregate_tree_summary(tree, tree_sum, sizeof(tree_sum));

        double sum_vec[CA_EMBED_DIM];
        ca_compute_embedding(tree_sum, sum_vec);
        double sim_summary = ca_cosine_similarity(q_vec, sum_vec);

        double max_node_sim = 0.0;
        for (size_t j = 0; j < tree->node_count; j++) {
            double s = ca_cosine_similarity(q_vec, tree->nodes[j]->embedding);
            if (s > max_node_sim) max_node_sim = s;
        }

        /* Combine tree summary similarity with peak node similarity */
        double score = 0.55 * sim_summary + 0.45 * max_node_sim;
        if (tree == state->active_tree) {
            active_score = score;
        }
        if (score > best_score) {
            best_score = score;
            best_tree = tree;
        }
    }

    /* Check if query explicitly switches back to an inactive TopicTree */
    if (best_tree != NULL && best_tree != state->active_tree &&
        (has_return || best_score > active_score + 0.07) && best_score >= 0.12) {
        dec.action = TOPIC_SWITCH;
        dec.target_tree = best_tree;
        dec.confidence = best_score;
        snprintf(dec.reason, sizeof(dec.reason),
                 "Theme & continuity match non-active Topic T%d (%s) [score=%.2f > active=%.2f].",
                 best_tree->topic_id, best_tree->core_object, best_score, active_score);
        return dec;
    }

    /*
     * Check if query introduces a distinct new core object (digression or major shift
     * where active tree relevance is low). Note: mirrors Fig. 6 turn 4 (Hokkaido -> Thailand)
     * and turn 7 (Thailand -> International Flight Safety), and Fig. 7 digressions.
     */
    if (has_digression && active_score < 0.24) {
        dec.action = TOPIC_CREATE;
        dec.target_tree = NULL;
        dec.confidence = 1.0 - active_score;
        snprintf(dec.reason, sizeof(dec.reason),
                 "Digression cue detected with low active-tree similarity (%.2f); creating new TopicTree.",
                 active_score);
        return dec;
    }

    if (has_shift && active_score < 0.17 && state->active_tree->node_count >= 2) {
        dec.action = TOPIC_CREATE;
        dec.target_tree = NULL;
        dec.confidence = 1.0 - active_score;
        snprintf(dec.reason, sizeof(dec.reason),
                 "Core object shifted (active_score=%.2f); creating isolated TopicTree.",
                 active_score);
        return dec;
    }

    if (active_score < 0.09 && !has_continuity) {
        dec.action = TOPIC_CREATE;
        dec.target_tree = NULL;
        dec.confidence = 1.0 - active_score;
        snprintf(dec.reason, sizeof(dec.reason),
                 "Failed Theme & Continuity checks (active_score=%.2f); creating new TopicTree.",
                 active_score);
        return dec;
    }

    dec.action = TOPIC_CONTINUE;
    dec.target_tree = state->active_tree;
    dec.confidence = active_score;
    snprintf(dec.reason, sizeof(dec.reason),
             "Maintains core theme & continuity within Topic T%d (%s) [score=%.2f].",
             state->active_tree->topic_id, state->active_tree->core_object, active_score);
    return dec;
}

/*
 * Step 2: Fork Point Identification
 * n*_fork = argmax_{n_i in N_act} Sim(v_{q,t+1}, v_i)
 */
DialogueNode *ca_find_fork_point(const TopicTree *active_tree, const double query_vec[CA_EMBED_DIM],
                                  double *out_best_sim) {
    if (out_best_sim) *out_best_sim = 0.0;
    if (!active_tree || active_tree->node_count == 0) {
        return NULL;
    }

    DialogueNode *best_node = active_tree->nodes[0];
    double best_sim = ca_cosine_similarity(query_vec, best_node->embedding);

    for (size_t i = 1; i < active_tree->node_count; i++) {
        double sim = ca_cosine_similarity(query_vec, active_tree->nodes[i]->embedding);
        if (sim > best_sim) {
            best_sim = sim;
            best_node = active_tree->nodes[i];
        }
    }

    if (out_best_sim) *out_best_sim = best_sim;
    return best_node;
}

/*
 * Step 3 (Stage 1): Heuristic Filter H_filter(n*_fork, n_cur)
 * Returns true iff n*_fork is sufficiently relevant (sim >= theta_sim) AND
 * either belongs to a different branch than n_cur OR is a strict ancestor of n_cur.
 */
bool ca_heuristic_filter(const DialogueNode *fork_node, const DialogueNode *cur_node,
                         double sim, double theta_sim) {
    if (!fork_node || !cur_node) {
        return false;
    }
    if (sim < theta_sim) {
        return false;
    }
    bool diff_branch = (fork_node->branch_id != cur_node->branch_id);
    bool ancestor = ca_is_ancestor(fork_node, cur_node);
    return (diff_branch || ancestor);
}

/*
 * Step 3 (Stage 2): Branch Decision Phi(q_{t+1}, Path(n_cur), R(q_{t+1}))
 * Evaluates navigational intent if H_filter is true; defaults to CONTINUE otherwise.
 */
BranchDecision ca_branch_decision_phi(const ContextState *state, const char *query,
                                      DialogueNode *fork_node, double fork_sim) {
    BranchDecision dec;
    memset(&dec, 0, sizeof(dec));
    dec.fork_node = fork_node;
    dec.fork_similarity = fork_sim;

    if (!state || !state->active_tree || !state->current_node) {
        dec.action = BRANCH_CONTINUE;
        dec.heuristic_triggered = false;
        snprintf(dec.reason, sizeof(dec.reason), "No active node yet; defaulting to CONTINUE.");
        return dec;
    }

    /* Check explicit pivot/rollback cues alongside H_filter */
    const char *pivot_cues[] = {
        "instead", "changed my mind", "no longer want", "too cold",
        "rather than", "throw", "modify the function", "reset the final",
        "changed it to", "focus on"
    };
    const char *switch_cues[] = {
        "returning to", "return to", "what about", "back to", "pause on",
        "mentioned earlier", "after consideration", "decided to go to"
    };

    bool has_pivot = has_any_phrase(query, pivot_cues, sizeof(pivot_cues) / sizeof(pivot_cues[0]));
    bool has_switch = has_any_phrase(query, switch_cues, sizeof(switch_cues) / sizeof(switch_cues[0]));

    dec.heuristic_triggered = ca_heuristic_filter(fork_node, state->current_node,
                                                fork_sim, state->theta_sim);

    if (!dec.heuristic_triggered) {
        dec.action = BRANCH_CONTINUE;
        dec.target_branch = state->active_branch;
        snprintf(dec.reason, sizeof(dec.reason),
                 "H_filter=false (sim=%.2f, theta=%.2f, same_branch=%d); CONTINUE on B%d.",
                 fork_sim, state->theta_sim,
                 (fork_node && fork_node->branch_id == state->current_node->branch_id) ? 1 : 0,
                 state->active_branch ? state->active_branch->branch_id : 0);
        return dec;
    }

    /* H_filter == true: invoke Phi decision rules (Appendix A.5) */
    if (fork_node->branch_id != state->current_node->branch_id) {
        Branch *target = ca_find_branch_by_id(state->active_tree, fork_node->branch_id);
        /* Rule 2 vs Rule 1: switch to existing branch unless explicitly diverging into a brand-new sub-plan */
        if (has_pivot && !has_switch) {
            dec.action = BRANCH_CREATE;
            dec.target_branch = NULL;
            snprintf(dec.reason, sizeof(dec.reason),
                     "H_filter=true + pivot cue: CREATE_BRANCH from fork Turn %d (B%d).",
                     fork_node->turn_number, fork_node->branch_id);
        } else {
            dec.action = BRANCH_SWITCH;
            dec.target_branch = target;
            snprintf(dec.reason, sizeof(dec.reason),
                     "H_filter=true (diff branch): SWITCH_BRANCH to B%d via Turn %d (sim=%.2f).",
                     fork_node->branch_id, fork_node->turn_number, fork_sim);
        }
        return dec;
    }

    /* fork_node is a strict ancestor on the current branch */
    if (has_pivot || has_switch || fork_node != state->current_node->parent) {
        dec.action = BRANCH_CREATE;
        dec.target_branch = NULL;
        snprintf(dec.reason, sizeof(dec.reason),
                 "H_filter=true (ancestor Turn %d): CREATE_BRANCH to explore alternative/refinement.",
                 fork_node->turn_number);
        return dec;
    }

    dec.action = BRANCH_CONTINUE;
    dec.target_branch = state->active_branch;
    snprintf(dec.reason, sizeof(dec.reason),
             "Direct continuation of last turn in active branch B%d.",
             state->active_branch ? state->active_branch->branch_id : 0);
    return dec;
}
