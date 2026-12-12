#include "context_agent.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *safe_realloc(void *ptr, size_t new_size) {
    void *p = realloc(ptr, new_size);
    if (!p) {
        fprintf(stderr, "Fatal: out of memory during dynamic allocation (%zu bytes)\n", new_size);
        exit(EXIT_FAILURE);
    }
    return p;
}

DialogueForest *ca_forest_create(void) {
    DialogueForest *forest = calloc(1, sizeof(DialogueForest));
    if (!forest) {
        fprintf(stderr, "Fatal: failed to allocate DialogueForest\n");
        exit(EXIT_FAILURE);
    }
    forest->next_node_id = 1;
    forest->next_topic_id = 1;
    forest->next_branch_id = 1;
    return forest;
}

static void free_node(DialogueNode *node) {
    if (!node) return;
    free(node->children);
    free(node);
}

static void free_branch(Branch *branch) {
    if (!branch) return;
    free(branch->nodes);
    free(branch);
}

static void free_tree(TopicTree *tree) {
    if (!tree) return;
    for (size_t i = 0; i < tree->node_count; i++) {
        free_node(tree->nodes[i]);
    }
    free(tree->nodes);
    for (size_t i = 0; i < tree->branch_count; i++) {
        free_branch(tree->branches[i]);
    }
    free(tree->branches);
    free(tree);
}

void ca_forest_free(DialogueForest *forest) {
    if (!forest) return;
    for (size_t i = 0; i < forest->tree_count; i++) {
        free_tree(forest->trees[i]);
    }
    free(forest->trees);
    free(forest);
}

TopicTree *ca_tree_create(DialogueForest *forest, const char *core_object) {
    if (!forest) return NULL;
    TopicTree *tree = calloc(1, sizeof(TopicTree));
    if (!tree) {
        fprintf(stderr, "Fatal: failed to allocate TopicTree\n");
        exit(EXIT_FAILURE);
    }
    tree->topic_id = forest->next_topic_id++;
    snprintf(tree->core_object, sizeof(tree->core_object), "%s",
             (core_object && core_object[0] != '\0') ? core_object : "topic");

    if (forest->tree_count == forest->tree_capacity) {
        forest->tree_capacity = (forest->tree_capacity == 0) ? 4 : forest->tree_capacity * 2;
        forest->trees = safe_realloc(forest->trees, forest->tree_capacity * sizeof(TopicTree *));
    }
    forest->trees[forest->tree_count++] = tree;
    return tree;
}

Branch *ca_branch_create(DialogueForest *forest, TopicTree *tree, const char *label) {
    if (!forest || !tree) return NULL;
    Branch *branch = calloc(1, sizeof(Branch));
    if (!branch) {
        fprintf(stderr, "Fatal: failed to allocate Branch\n");
        exit(EXIT_FAILURE);
    }
    branch->branch_id = forest->next_branch_id++;
    snprintf(branch->label, sizeof(branch->label), "%s",
             (label && label[0] != '\0') ? label : "branch");

    if (tree->branch_count == tree->branch_capacity) {
        tree->branch_capacity = (tree->branch_capacity == 0) ? 4 : tree->branch_capacity * 2;
        tree->branches = safe_realloc(tree->branches, tree->branch_capacity * sizeof(Branch *));
    }
    tree->branches[tree->branch_count++] = branch;
    return branch;
}

DialogueNode *ca_node_create(DialogueForest *forest, TopicTree *tree, Branch *branch,
                             DialogueNode *parent, int turn_number,
                             const char *query, const char *reply) {
    if (!forest || !tree || !branch) return NULL;

    DialogueNode *node = calloc(1, sizeof(DialogueNode));
    if (!node) {
        fprintf(stderr, "Fatal: failed to allocate DialogueNode\n");
        exit(EXIT_FAILURE);
    }

    node->node_id = forest->next_node_id++;
    node->turn_number = turn_number;
    node->parent = parent;
    node->branch_id = branch->branch_id;

    snprintf(node->query, sizeof(node->query), "%s", query ? query : "");
    snprintf(node->reply, sizeof(node->reply), "%s", reply ? reply : "");
    snprintf(node->content, sizeof(node->content),
             "[Turn %d] User: %s\nAssistant: %s",
             turn_number, node->query, node->reply);

    /* Compute d-dimensional embedding v and node summary s_i = S_node(c_i) */
    ca_compute_embedding(node->content, node->embedding);
    ca_summarize_node(node->query, node->reply, node->summary, sizeof(node->summary));

    /* Register node in TopicTree N */
    if (tree->node_count == tree->node_capacity) {
        tree->node_capacity = (tree->node_capacity == 0) ? 8 : tree->node_capacity * 2;
        tree->nodes = safe_realloc(tree->nodes, tree->node_capacity * sizeof(DialogueNode *));
    }
    tree->nodes[tree->node_count++] = node;

    /* Set root or add directed edge (parent, node) in E */
    if (parent == NULL) {
        if (tree->root == NULL) {
            tree->root = node;
        }
    } else {
        if (parent->child_count == parent->child_capacity) {
            parent->child_capacity = (parent->child_capacity == 0) ? 4 : parent->child_capacity * 2;
            parent->children = safe_realloc(parent->children,
                                            parent->child_capacity * sizeof(DialogueNode *));
        }
        parent->children[parent->child_count++] = node;
    }

    /* Append node to Branch ordered sequence B = <n_1, ..., n_k> */
    if (branch->node_count == branch->node_capacity) {
        branch->node_capacity = (branch->node_capacity == 0) ? 8 : branch->node_capacity * 2;
        branch->nodes = safe_realloc(branch->nodes, branch->node_capacity * sizeof(DialogueNode *));
    }
    branch->nodes[branch->node_count++] = node;

    return node;
}

/*
 * Returns true if `candidate` is a strict ancestor of `node` (candidate != node).
 * Used in H_filter(n*_fork, n_cur) in Step 3.
 */
bool ca_is_ancestor(const DialogueNode *candidate, const DialogueNode *node) {
    if (!candidate || !node || candidate == node) {
        return false;
    }
    const DialogueNode *p = node->parent;
    while (p != NULL) {
        if (p == candidate) {
            return true;
        }
        p = p->parent;
    }
    return false;
}

Branch *ca_find_branch_by_id(const TopicTree *tree, int branch_id) {
    if (!tree) return NULL;
    for (size_t i = 0; i < tree->branch_count; i++) {
        if (tree->branches[i]->branch_id == branch_id) {
            return tree->branches[i];
        }
    }
    return NULL;
}

/*
 * Extracts root-to-cur path Path(n_cur, T_act) in chronological order.
 * Returns number of nodes written into `out_path`.
 */
size_t ca_get_active_path(const DialogueNode *cur, const DialogueNode **out_path, size_t max_nodes) {
    if (!cur || !out_path || max_nodes == 0) {
        return 0;
    }
    const DialogueNode *rev[256];
    size_t count = 0;
    const DialogueNode *it = cur;
    while (it != NULL && count < 256) {
        rev[count++] = it;
        it = it->parent;
    }

    size_t out_count = 0;
    for (size_t i = count; i > 0 && out_count < max_nodes; i--) {
        out_path[out_count++] = rev[i - 1];
    }
    return out_count;
}

/*
 * Implements S(B) = Concat(s_1, ..., s_k) (Step 0, Section 3.3).
 */
void ca_aggregate_branch_summary(const Branch *branch, char *out_buf, size_t max_len) {
    if (!out_buf || max_len == 0) return;
    out_buf[0] = '\0';
    if (!branch || branch->node_count == 0) return;

    size_t pos = 0;
    int hdr = snprintf(out_buf, max_len, "[Branch %d: %s] ", branch->branch_id, branch->label);
    if (hdr > 0) pos += (size_t)hdr;

    for (size_t i = 0; i < branch->node_count && pos + 4 < max_len; i++) {
        int n = snprintf(out_buf + pos, max_len - pos, "(T%d) %s ",
                         branch->nodes[i]->turn_number, branch->nodes[i]->summary);
        if (n < 0 || (size_t)n >= max_len - pos) {
            pos = max_len - 1;
            break;
        }
        pos += (size_t)n;
    }
}

/*
 * Implements S(T) = Concat(s_1, ..., s_k) across all nodes in TopicTree T.
 */
void ca_aggregate_tree_summary(const TopicTree *tree, char *out_buf, size_t max_len) {
    if (!out_buf || max_len == 0) return;
    out_buf[0] = '\0';
    if (!tree || tree->node_count == 0) return;

    size_t pos = 0;
    int hdr = snprintf(out_buf, max_len, "[Topic %d (%s)] ", tree->topic_id, tree->core_object);
    if (hdr > 0) pos += (size_t)hdr;

    for (size_t i = 0; i < tree->node_count && pos + 4 < max_len; i++) {
        int n = snprintf(out_buf + pos, max_len - pos, "(T%d) %s ",
                         tree->nodes[i]->turn_number, tree->nodes[i]->summary);
        if (n < 0 || (size_t)n >= max_len - pos) {
            pos = max_len - 1;
            break;
        }
        pos += (size_t)n;
    }
}

static bool node_in_array(const DialogueNode *target, const DialogueNode **arr, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (arr[i] == target) return true;
    }
    return false;
}

static void print_subtree(const DialogueNode *node, const ContextState *state,
                          const DialogueNode **active_path, size_t path_len,
                          const char *prefix, bool is_last) {
    if (!node) return;
    bool on_active_path = node_in_array(node, active_path, path_len);
    bool is_cur = (node == state->current_node);

    char q_short[56];
    snprintf(q_short, sizeof(q_short), "%.52s", node->query);
    if (strlen(node->query) > 52) {
        strcpy(q_short + 49, "...");
    }

    printf("%s%s Turn %d [B%d]%s%s: \"%s\"\n",
           prefix,
           is_last ? "`-- " : "|-- ",
           node->turn_number,
           node->branch_id,
           on_active_path ? " [ACTIVE_PATH]" : " [inactive]",
           is_cur ? " <-- n_cur" : "",
           q_short);

    char next_prefix[256];
    snprintf(next_prefix, sizeof(next_prefix), "%s%s", prefix, is_last ? "    " : "|   ");

    for (size_t i = 0; i < node->child_count; i++) {
        print_subtree(node->children[i], state, active_path, path_len,
                      next_prefix, (i + 1 == node->child_count));
    }
}

void ca_print_forest(const ContextState *state) {
    if (!state || !state->history) return;
    const DialogueNode *active_path[256];
    size_t path_len = ca_get_active_path(state->current_node, active_path, 256);

    printf("\n=== Dialogue Forest F (Trees: %zu, Active: T%d / B%d / Turn %d) ===\n",
           state->history->tree_count,
           state->active_tree ? state->active_tree->topic_id : 0,
           state->active_branch ? state->active_branch->branch_id : 0,
           state->current_node ? state->current_node->turn_number : 0);

    for (size_t i = 0; i < state->history->tree_count; i++) {
        TopicTree *t = state->history->trees[i];
        bool is_act_tree = (t == state->active_tree);
        printf("TopicTree T%d (%s) %s [Nodes: %zu, Branches: %zu]\n",
               t->topic_id, t->core_object,
               is_act_tree ? "[ACTIVE TREE]" : "[inactive tree]",
               t->node_count, t->branch_count);
        if (t->root) {
            print_subtree(t->root, state, active_path, path_len, "  ", true);
        }
    }
    printf("===================================================================\n");
}
