#include "context_agent.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Common English stop-words ignored during feature extraction and core object detection */
static const char *STOP_WORDS[] = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "her",
    "was", "one", "our", "out", "day", "get", "has", "him", "his", "how",
    "its", "may", "new", "now", "old", "see", "two", "way", "who", "boy",
    "did", "let", "put", "say", "she", "too", "use", "with", "that", "this",
    "have", "from", "they", "will", "what", "when", "make", "like", "time",
    "just", "know", "take", "into", "year", "your", "good", "some", "could",
    "them", "than", "then", "look", "only", "come", "over", "think", "also",
    "back", "after", "work", "first", "well", "even", "want", "because",
    "these", "give", "most", "about", "which", "there", "their", "would",
    "should", "please", "could", "would", "where", "being", "instead",
    "regarding", "returning", "consider", "another", "rather", "prefer",
    "around", "really", "actually", "still", "more", "very", "much", "need",
    "does", "doing", "done", "user", "assistant", "help", "write", "explain"
};

static bool is_stop_word(const char *word) {
    size_t n = sizeof(STOP_WORDS) / sizeof(STOP_WORDS[0]);
    for (size_t i = 0; i < n; i++) {
        if (strcmp(word, STOP_WORDS[i]) == 0) {
            return true;
        }
    }
    return false;
}

/* FNV-1a 32-bit hash for deterministic feature projection into R^d */
static unsigned int fnv1a_hash(const char *str, size_t len) {
    unsigned int hash = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        hash ^= (unsigned char)str[i];
        hash *= 16777619u;
    }
    return hash;
}

/* Normalize and add weighted feature token into d-dimensional vector using signed hashing */
static void add_feature(double vec[CA_EMBED_DIM], const char *feat, size_t len, double weight) {
    if (len == 0) {
        return;
    }
    unsigned int h = fnv1a_hash(feat, len);
    unsigned int idx = h % CA_EMBED_DIM;
    double sign = ((h >> 31) & 1u) ? -1.0 : 1.0;
    vec[idx] += sign * weight;
}

/*
 * Implements deterministic feature-hash text embedding epsilon: C -> R^d.
 * Combines unigram tokens (weight 1.0), bigrams (weight 1.2), and character
 * trigrams (weight 0.35) followed by L2 normalization so dot product equals
 * exact cosine similarity.
 */
void ca_compute_embedding(const char *text, double out_vec[CA_EMBED_DIM]) {
    memset(out_vec, 0, sizeof(double) * CA_EMBED_DIM);
    if (!text || text[0] == '\0') {
        return;
    }

    char prev_word[64] = {0};
    char word[64];
    size_t wlen = 0;
    size_t len = strlen(text);

    for (size_t i = 0; i <= len; i++) {
        unsigned char ch = (i < len) ? (unsigned char)text[i] : ' ';
        if (isalnum(ch)) {
            if (wlen + 1 < sizeof(word)) {
                word[wlen++] = (char)tolower(ch);
            }
        } else if (wlen > 0) {
            word[wlen] = '\0';
            if (wlen >= 2 && !is_stop_word(word)) {
                add_feature(out_vec, word, wlen, 1.0);

                if (prev_word[0] != '\0') {
                    char bigram[132];
                    int blen = snprintf(bigram, sizeof(bigram), "%s_%s", prev_word, word);
                    if (blen > 0) {
                        add_feature(out_vec, bigram, (size_t)blen, 1.2);
                    }
                }
                /* Character trigrams capture morphological stems (e.g. snorkel/snorkeling) */
                if (wlen >= 4) {
                    for (size_t j = 0; j + 3 <= wlen; j++) {
                        add_feature(out_vec, word + j, 3, 0.35);
                    }
                }
                snprintf(prev_word, sizeof(prev_word), "%s", word);
            }
            wlen = 0;
        }
    }

    /* L2-normalize vector v in R^d */
    double norm_sq = 0.0;
    for (int i = 0; i < CA_EMBED_DIM; i++) {
        norm_sq += out_vec[i] * out_vec[i];
    }
    if (norm_sq > 1e-12) {
        double inv_norm = 1.0 / sqrt(norm_sq);
        for (int i = 0; i < CA_EMBED_DIM; i++) {
            out_vec[i] *= inv_norm;
        }
    }
}

/*
 * Computes Sim(v_q, v_i) = (v_q . v_i) / (||v_q|| * ||v_i||).
 */
double ca_cosine_similarity(const double a[CA_EMBED_DIM], const double b[CA_EMBED_DIM]) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (int i = 0; i < CA_EMBED_DIM; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na < 1e-12 || nb < 1e-12) {
        return 0.0;
    }
    double sim = dot / (sqrt(na) * sqrt(nb));
    if (sim > 1.0) sim = 1.0;
    if (sim < -1.0) sim = -1.0;
    return sim;
}

/*
 * Approximates subword LLM token count (~1.3 tokens per whitespace/punct word)
 * for computing Average Context Tokens (ACT) consistently across methods.
 */
size_t ca_estimate_tokens(const char *text) {
    if (!text || text[0] == '\0') {
        return 0;
    }
    size_t words = 0;
    bool in_word = false;
    for (size_t i = 0; text[i] != '\0'; i++) {
        unsigned char c = (unsigned char)text[i];
        if (isspace(c)) {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            words++;
        }
    }
    return (size_t)((double)words * 1.35 + 0.5);
}

/*
 * Implements S_node(c_i): produces an information-concentrated third-person
 * declarative summary combining user intent and assistant action, preserving
 * numeric constraints (Appendix A.5 Prompt for Node Summarization).
 */
void ca_summarize_node(const char *query, const char *reply, char *out_summary, size_t max_len) {
    if (!out_summary || max_len == 0) {
        return;
    }
    if (!query) query = "";
    if (!reply) reply = "";

    char q_clip[128];
    char r_clip[96];
    size_t qlen = strlen(query);
    size_t rlen = strlen(reply);

    if (qlen <= 110) {
        snprintf(q_clip, sizeof(q_clip), "%s", query);
    } else {
        /* Preserve opening context and trailing constraint/request */
        snprintf(q_clip, sizeof(q_clip), "%.52s ... %s", query, query + qlen - 52);
    }

    if (rlen <= 80) {
        snprintf(r_clip, sizeof(r_clip), "%s", reply);
    } else {
        snprintf(r_clip, sizeof(r_clip), "%.77s...", reply);
    }

    for (size_t i = 0; q_clip[i] != '\0'; i++) {
        if (q_clip[i] == '\n' || q_clip[i] == '\r') q_clip[i] = ' ';
    }
    for (size_t i = 0; r_clip[i] != '\0'; i++) {
        if (r_clip[i] == '\n' || r_clip[i] == '\r') r_clip[i] = ' ';
    }

    snprintf(out_summary, max_len, "User (%s) -> Assistant (%s).",
             q_clip, r_clip);
}

/*
 * Extracts top non-stopword domain keywords from a query to label a new TopicTree's
 * core physical/conceptual object (Appendix A.5 Core Object Definition).
 */
void ca_extract_core_object(const char *text, char *out_label, size_t max_len) {
    if (!out_label || max_len == 0) {
        return;
    }
    out_label[0] = '\0';
    if (!text || text[0] == '\0') {
        snprintf(out_label, max_len, "general_topic");
        return;
    }

    char tokens[6][32];
    size_t count = 0;
    char word[32];
    size_t wlen = 0;
    size_t len = strlen(text);

    for (size_t i = 0; i <= len && count < 4; i++) {
        unsigned char ch = (i < len) ? (unsigned char)text[i] : ' ';
        if (isalnum(ch)) {
            if (wlen + 1 < sizeof(word)) {
                word[wlen++] = (char)tolower(ch);
            }
        } else if (wlen > 0) {
            word[wlen] = '\0';
            if (wlen >= 3 && !is_stop_word(word)) {
                bool dup = false;
                for (size_t k = 0; k < count; k++) {
                    if (strcmp(tokens[k], word) == 0) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    snprintf(tokens[count++], sizeof(tokens[0]), "%s", word);
                }
            }
            wlen = 0;
        }
    }

    if (count == 0) {
        snprintf(out_label, max_len, "general_topic");
        return;
    }

    size_t pos = 0;
    for (size_t i = 0; i < count && pos + 2 < max_len; i++) {
        int written = snprintf(out_label + pos, max_len - pos, "%s%s",
                               (i > 0) ? " " : "", tokens[i]);
        if (written > 0) {
            pos += (size_t)written;
        }
    }
}
