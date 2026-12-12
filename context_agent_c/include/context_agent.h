#ifndef CONTEXT_AGENT_H
#define CONTEXT_AGENT_H

#include <stdbool.h>
#include <stddef.h>

/* =========================================================================
 * Context-Agent: Dynamic Discourse Trees for Non-Linear Dialogue (C11)
 * Reference: Hu et al., Shandong University (arXiv:2604.05552v2, 2026)
 * ========================================================================= */

#define CA_EMBED_DIM        256     /* Dimension d of vector v in R^d */
#define CA_MAX_TEXT_LEN     2048    /* Max buffer for turn content c */
#define CA_MAX_SUMMARY_LEN  384     /* Max buffer for node summary s_i */
#define CA_MAX_LABEL_LEN    128     /* Max buffer for topic/branch labels */
#define CA_MAX_CONTEXT_LEN  32768   /* Max buffer for constructed context C_{t+1} */
#define CA_DEFAULT_TRUNC_K  4       /* Paper baseline truncation window k = 4 */
#define CA_PAPER_THETA_SIM  0.60    /* Paper threshold theta_sim (Appendix A.2) */
#define CA_LEX_THETA_SIM    0.18    /* Calibrated threshold for C hash embeddings */

/* Step 1: Topic Decision Actions (Section 3.3, Algorithm 1) */
typedef enum {
    TOPIC_CONTINUE = 0,
    TOPIC_CREATE   = 1,
    TOPIC_SWITCH   = 2
} TopicAction;

/* Step 3: Branch Decision Actions (Section 3.3, Algorithm 1) */
typedef enum {
    BRANCH_CONTINUE = 0,
    BRANCH_CREATE   = 1,
    BRANCH_SWITCH   = 2
} BranchAction;

/* Forward declarations */
typedef struct DialogueNode DialogueNode;
typedef struct Branch Branch;
typedef struct TopicTree TopicTree;
typedef struct DialogueForest DialogueForest;

/* Core Component 1: Node n = (c, v, p, beta, s_i) */
struct DialogueNode {
    int node_id;                        /* Unique node identifier */
    int turn_number;                    /* Conversation turn index (1-based) */
    char query[CA_MAX_TEXT_LEN / 2];    /* User query q_t */
    char reply[CA_MAX_TEXT_LEN / 2];    /* Assistant reply r_t */
    char content[CA_MAX_TEXT_LEN + 128]; /* Combined content c_t */
    double embedding[CA_EMBED_DIM];     /* Normalized embedding v in R^d */
    DialogueNode *parent;               /* Parent node pointer p (NULL for root) */
    int branch_id;                      /* Branch identifier beta */
    char summary[CA_MAX_SUMMARY_LEN];   /* Concise node summary s_i = S_node(c_i) */

    /* Explicit adjacency list E = {(n_i, n_j) | p(n_j) = n_i} */
    DialogueNode **children;
    size_t child_count;
    size_t child_capacity;
};

/* Core Component 2: Branch B = <n_1, n_2, ..., n_k> */
struct Branch {
    int branch_id;                      /* Shared branch identifier beta */
    char label[CA_MAX_LABEL_LEN];       /* Descriptive branch label */
    DialogueNode **nodes;               /* Ordered sequence of nodes */
    size_t node_count;
    size_t node_capacity;
};

/* Core Component 3: Topic Tree T = (N, E) */
struct TopicTree {
    int topic_id;                       /* Unique topic tree identifier */
    char core_object[CA_MAX_LABEL_LEN]; /* Core physical/conceptual object */
    DialogueNode *root;                 /* Root node (parent == NULL) */

    DialogueNode **nodes;               /* Set N of all nodes in this tree */
    size_t node_count;
    size_t node_capacity;

    Branch **branches;                  /* Set of branches within this topic tree */
    size_t branch_count;
    size_t branch_capacity;
};

/* Core Component 4: Dialogue Forest H = F = {T_1, T_2, ..., T_m} */
struct DialogueForest {
    TopicTree **trees;
    size_t tree_count;
    size_t tree_capacity;
    int next_node_id;
    int next_topic_id;
    int next_branch_id;
};

/* Conversational State S_t = (H_t, T_act, B_act, n_cur) */
typedef struct {
    DialogueForest *history;            /* H_t = F_t */
    TopicTree *active_tree;             /* T_act */
    Branch *active_branch;              /* B_act */
    DialogueNode *current_node;         /* n_cur */
    int total_turns;                    /* Turn counter t */
    double theta_sim;                   /* Similarity threshold theta_sim */
} ContextState;

/* Linear history turn record for baseline comparison & evaluation */
typedef struct {
    int turn_number;
    char query[CA_MAX_TEXT_LEN / 2];
    char reply[CA_MAX_TEXT_LEN / 2];
} LinearTurn;

/* Topic decision output from Psi */
typedef struct {
    TopicAction action;
    TopicTree *target_tree;
    double confidence;
    char reason[256];
} TopicDecision;

/* Branch decision output from Phi */
typedef struct {
    BranchAction action;
    DialogueNode *fork_node;            /* n*_fork */
    Branch *target_branch;              /* Target branch for SWITCH_BRANCH */
    double fork_similarity;
    bool heuristic_triggered;           /* Result of H_filter */
    char reason[256];
} BranchDecision;

/* Per-turn execution trace and token efficiency metrics */
typedef struct {
    int turn_number;
    TopicDecision topic_dec;
    BranchDecision branch_dec;
    size_t tokens_context_agent;        /* |C_{t+1}| tokens */
    size_t tokens_full_history;         /* |H_t| tokens */
    size_t tokens_truncation;           /* |Trunc_k(H_t)| tokens */
    int active_topic_id;
    int active_branch_id;
    int new_node_id;
    int parent_node_id;
} TurnTrace;

/* NTM Benchmark checkpoint for objective TCR evaluation */
typedef struct {
    char description[192];
    char required_keywords[4][48];      /* Keywords verifying info preserved in C_{t+1} */
    size_t keyword_count;
    char forbidden_keywords[2][48];     /* Keywords that must be overridden/excluded */
    size_t forbidden_count;
} NTMCheckpoint;

/* =========================================================================
 * Module 1: Embedding, Similarity & Summarization (src/embedding.c)
 * ========================================================================= */
void ca_compute_embedding(const char *text, double out_vec[CA_EMBED_DIM]);
double ca_cosine_similarity(const double a[CA_EMBED_DIM], const double b[CA_EMBED_DIM]);
size_t ca_estimate_tokens(const char *text);
void ca_summarize_node(const char *query, const char *reply, char *out_summary, size_t max_len);
void ca_extract_core_object(const char *text, char *out_label, size_t max_len);

/* =========================================================================
 * Module 2: Dynamic Tree & Forest Operations (src/tree_ops.c)
 * ========================================================================= */
DialogueForest *ca_forest_create(void);
void ca_forest_free(DialogueForest *forest);

TopicTree *ca_tree_create(DialogueForest *forest, const char *core_object);
Branch *ca_branch_create(DialogueForest *forest, TopicTree *tree, const char *label);
DialogueNode *ca_node_create(DialogueForest *forest, TopicTree *tree, Branch *branch,
                             DialogueNode *parent, int turn_number,
                             const char *query, const char *reply);

bool ca_is_ancestor(const DialogueNode *candidate, const DialogueNode *node);
Branch *ca_find_branch_by_id(const TopicTree *tree, int branch_id);
size_t ca_get_active_path(const DialogueNode *cur, const DialogueNode **out_path, size_t max_nodes);

void ca_aggregate_branch_summary(const Branch *branch, char *out_buf, size_t max_len);
void ca_aggregate_tree_summary(const TopicTree *tree, char *out_buf, size_t max_len);
void ca_print_forest(const ContextState *state);

/* =========================================================================
 * Module 3: Topic & Branch Decision Modules (src/decision.c)
 * ========================================================================= */
TopicDecision ca_topic_decision_psi(const ContextState *state, const char *query);
DialogueNode *ca_find_fork_point(const TopicTree *active_tree, const double query_vec[CA_EMBED_DIM],
                                  double *out_best_sim);
bool ca_heuristic_filter(const DialogueNode *fork_node, const DialogueNode *cur_node,
                         double sim, double theta_sim);
BranchDecision ca_branch_decision_phi(const ContextState *state, const char *query,
                                      DialogueNode *fork_node, double fork_sim);

/* =========================================================================
 * Module 4: Context-Agent Engine & Evaluation (src/context_agent.c)
 * ========================================================================= */
ContextState *ca_state_init(double theta_sim);
void ca_state_free(ContextState *state);

bool ca_construct_context(const ContextState *state, char *out_context, size_t max_len);
TurnTrace ca_process_turn(ContextState *state, const char *query, const char *reply,
                          const LinearTurn *linear_history, size_t linear_count,
                          char *out_context, size_t out_context_len);

size_t ca_build_full_history_context(const LinearTurn *history, size_t count,
                                     char *out_buf, size_t max_len);
size_t ca_build_truncation_context(const LinearTurn *history, size_t count, size_t k,
                                   char *out_buf, size_t max_len);
double ca_evaluate_tcr(const char *context, const NTMCheckpoint *checkpoints, size_t num_cp,
                       bool *out_passed);

#endif /* CONTEXT_AGENT_H */
