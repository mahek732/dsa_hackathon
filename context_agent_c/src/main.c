#include "context_agent.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *topic_action_str(TopicAction a) {
    switch (a) {
        case TOPIC_CREATE:   return "CREATE_TOPIC";
        case TOPIC_SWITCH:   return "SWITCH_TOPIC";
        case TOPIC_CONTINUE: return "CONTINUE";
        default:             return "UNKNOWN";
    }
}

static const char *branch_action_str(BranchAction a) {
    switch (a) {
        case BRANCH_CREATE:   return "CREATE_BRANCH";
        case BRANCH_SWITCH:   return "SWITCH_BRANCH";
        case BRANCH_CONTINUE: return "CONTINUE";
        default:              return "UNKNOWN";
    }
}

/*
 * Replays an NTM benchmark dialogue, prints turn-by-turn state transitions,
 * displays the resulting dynamic Dialogue Forest, compares ACT (Full-History vs
 * Truncation k=4 vs Context-Agent), and evaluates final context against NTM checkpoints.
 */
static void run_ntm_scenario(const char *title, const LinearTurn *turns, size_t num_turns,
                             const NTMCheckpoint *checkpoints, size_t num_cp) {
    printf("\n==========================================================================\n");
    printf("NTM BENCHMARK REPLAY: %s (%zu turns)\n", title, num_turns);
    printf("==========================================================================\n");

    ContextState *state = ca_state_init(CA_LEX_THETA_SIM);
    char *final_ca_ctx = malloc(CA_MAX_CONTEXT_LEN);
    char *final_full_ctx = malloc(CA_MAX_CONTEXT_LEN);
    char *final_trunc_ctx = malloc(CA_MAX_CONTEXT_LEN);
    if (!final_ca_ctx || !final_full_ctx || !final_trunc_ctx) {
        fprintf(stderr, "Fatal: out of memory in benchmark replay\n");
        exit(EXIT_FAILURE);
    }
    final_ca_ctx[0] = '\0';

    size_t sum_ca = 0, sum_full = 0, sum_trunc = 0;

    printf("%-4s | %-12s | %-5s | %-13s | %-6s | %-6s | %-6s | %-6s\n",
           "Turn", "TopicAction", "T_id", "BranchAction", "B_id", "Parent", "CA_Tok", "Full_T");
    printf("-----+--------------+-------+---------------+--------+--------+--------+-------\n");

    for (size_t i = 0; i < num_turns; i++) {
        char *ctx_buf = malloc(CA_MAX_CONTEXT_LEN);
        if (!ctx_buf) exit(EXIT_FAILURE);

        TurnTrace tr = ca_process_turn(state, turns[i].query, turns[i].reply,
                                       turns, i, ctx_buf, CA_MAX_CONTEXT_LEN);

        sum_ca += tr.tokens_context_agent;
        sum_full += tr.tokens_full_history;
        sum_trunc += tr.tokens_truncation;

        printf("%-4d | %-12s | T%-4d | %-13s | B%-5d | %-6d | %-6zu | %-6zu\n",
               tr.turn_number,
               topic_action_str(tr.topic_dec.action),
               tr.active_topic_id,
               branch_action_str(tr.branch_dec.action),
               tr.active_branch_id,
               tr.parent_node_id,
               tr.tokens_context_agent,
               tr.tokens_full_history);

        if (i + 1 == num_turns) {
            snprintf(final_ca_ctx, CA_MAX_CONTEXT_LEN, "%s", ctx_buf);
        }
        free(ctx_buf);
    }

    ca_print_forest(state);

    /* Compute Average Context Tokens (ACT) */
    double act_ca = (double)sum_ca / (double)num_turns;
    double act_full = (double)sum_full / (double)num_turns;
    double act_trunc = (double)sum_trunc / (double)num_turns;
    double act_drop_pct = (act_full > 0.0) ? ((act_full - act_ca) / act_full) * 100.0 : 0.0;

    printf("\n--- Token Efficiency (ACT: Average Context Tokens per Turn) ---\n");
    printf("Full-History ACT : %.1f tokens/turn\n", act_full);
    printf("Truncation(k=4)  : %.1f tokens/turn\n", act_trunc);
    printf("Context-Agent ACT: %.1f tokens/turn (%.1f%% reduction vs Full-History)\n",
           act_ca, act_drop_pct);

    /* Evaluate NTM Checkpoints on Context available at the final task turn */
    ca_build_full_history_context(turns, num_turns - 1, final_full_ctx, CA_MAX_CONTEXT_LEN);
    ca_build_truncation_context(turns, num_turns - 1, CA_DEFAULT_TRUNC_K, final_trunc_ctx, CA_MAX_CONTEXT_LEN);

    bool passed_ca[8] = {false}, passed_full[8] = {false}, passed_trunc[8] = {false};
    double tcr_ca = ca_evaluate_tcr(final_ca_ctx, checkpoints, num_cp, passed_ca);
    double tcr_trunc = ca_evaluate_tcr(final_trunc_ctx, checkpoints, num_cp, passed_trunc);
    double tcr_full = ca_evaluate_tcr(final_full_ctx, checkpoints, num_cp, passed_full);

    printf("\n--- Verifiable Checkpoint Retention (Final Turn Context Coverage) ---\n");
    for (size_t c = 0; c < num_cp; c++) {
        printf("CP%zu: %-56s | CA:%s | Trunc:%s | Full:%s\n",
               c + 1, checkpoints[c].description,
               passed_ca[c] ? "PASS" : "FAIL",
               passed_trunc[c] ? "PASS" : "FAIL",
               passed_full[c] ? "PASS" : "FAIL");
    }
    printf("Summary Checkpoint Coverage -> Context-Agent: %.1f%% | Truncation(k=4): %.1f%% | Full-History: %.1f%%\n",
           tcr_ca * 100.0, tcr_trunc * 100.0, tcr_full * 100.0);

    free(final_ca_ctx);
    free(final_full_ctx);
    free(final_trunc_ctx);
    ca_state_free(state);
}

/* Exact 15-turn Travel Planning Dialogue from Paper Figure 3 & Figure 6 */
static void run_figure3_travel_benchmark(void) {
    static const LinearTurn travel_turns[15] = {
        {1,  "You are an intelligent travel itinerary assistant. Our family of three (with a 10-year-old child) is planning an 8-day international trip with a budget of around $20,000. How about Japan, Australia or Thailand? We plan to travel during winter.",
             "All three destinations offer excellent winter family experiences within an 8-day timeline and a $20,000 budget. Japan provides snowy scenery, hot springs, theme parks, and reliable family rail transit, though winter temperatures in northern regions can be quite cold. Australia enjoys warm summer weather during northern-hemisphere winter, offering family-friendly beaches, wildlife sanctuaries, and Great Barrier Reef excursions, though long-haul flights take more time. Thailand provides warm tropical weather, shorter regional flights, luxury family resorts well within budget, cultural temples, and island boat tours. Let me know which destination aligns best with your family's comfort preferences."},
        {2,  "I think Japan is a good destination. Could you provide a detailed itinerary for Hokkaido, Japan?",
             "Here is a structured 8-day winter family itinerary for Hokkaido, Japan. Days 1-2: Arrive in Sapporo, explore Odori Park snow sculptures, Sapporo Beer Garden dining, and Shiroi Koibito Park. Days 3-4: Take a scenic train to Otaru Canal for glassblowing workshops and music box museums, then transfer to Niseko or Rusutsu for beginner family ski lessons and snow tubing. Days 5-6: Relax at a Noboribetsu family ryokan with private onsen baths and visit Jigokudani Hell Valley boardwalks. Days 7-8: Return to Sapporo for indoor shopping, ramen alley lunch, and departure from New Chitose Airport."},
        {3,  "Besides those activities, what other child-friendly attractions or experiences are available in Hokkaido?",
             "For a 10-year-old child in Hokkaido, several engaging winter attractions stand out beyond skiing. Asahiyama Zoo in Asahikawa is famous for its winter penguin parade and close-up polar bear viewing tunnels. Takino Suzuran Hillside National Park offers safe, dedicated snow-tubing slopes and igloo play areas. In Sapporo, the Sapporo Science Center provides hands-on robotics and astronomy exhibits, while AOAO Sapporo is an interactive urban aquarium. You can also book a family soba-noodle making workshop or visit Lake Shikotsu for illuminated ice sculptures during the winter festival."},
        {4,  "Hokkaido in winter might be too cold, and our child may not adapt well. Let's consider Thailand instead. Which is more suitable for a family trip: Phuket or Chiang Mai?",
             "Shifting to Thailand avoids cold weather completely, with pleasant dry-season temperatures around 26 to 31 degrees Celsius in winter. Between Phuket and Chiang Mai, Phuket is ideal if your family prioritizes warm sandy beaches, calm swimming pools, island-hopping boat tours, and oceanfront resorts with kids' clubs. Chiang Mai, located in northern Thailand's mountains, is better suited for ethical elephant sanctuaries, cultural temple visits, night bazaars, and relaxed hillside retreats, though it has no ocean beaches. For a first winter escape seeking sun and water activities, Phuket generally offers more variety for a 10-year-old."},
        {5,  "Let's focus on Phuket first. Please recommend two types of itineraries: one focused purely on beach relaxation and hotel-based activities, and another including some boat excursions and local cultural experiences, I'd also like to try Thai massage.",
             "Here are two distinct 8-day Phuket family itineraries tailored to your $20,000 budget. Option A (Pure Beach Relaxation & Resort): Stay at a five-star beachfront resort in Laguna or Kamala Beach featuring multi-pool kids' clubs, supervised junior crafts, sunset beach walks, and daily resort-based traditional Thai massage sessions for parents. Option B (Boat Excursions & Local Culture): Combine comfortable resort downtime with a calm morning speedboat tour to Phang Nga Bay's limestone cliffs, sea kayaking, a guided walk through colorful Sino-Portuguese Phuket Old Town, local night market tasting, and authentic Thai spa massage appointments."},
        {6,  "Regarding Thailand, how should our family of three handle visas? Is it visa-on-arrival or must we apply in advance? Any important notes?",
             "For a family of three traveling to Thailand, visa requirements depend on your passport nationality. Citizens of many countries qualify for Thailand's 60-day visa exemption scheme, allowing entry without advance embassy paperwork, while others are eligible for a 15-day Visa on Arrival or must apply online for an e-Visa prior to departure. Key practical notes: every traveler including your 10-year-old child must hold a passport valid for at least 6 months beyond arrival, carry printed hotel confirmations and return flight tickets, complete the digital arrival registration if required, and carry proof of sufficient funds."},
        {7,  "Is flying internationally still safe nowadays? I've recently seen many reports of aviation accidents and feel a bit scared, what should I do?",
             "It is completely natural to feel anxious after seeing concentrated news coverage, yet commercial international aviation remains statistically the safest mode of long-distance transportation globally. Modern commercial fleets undergo mandatory multi-tier maintenance inspections, dual-redundant flight control checks, real-time weather radar routing, and simulator-based pilot recurrent training every six months. To ease travel anxiety for yourself and your family, choose reputable full-service mainline carriers, book daytime flights when possible, select seats near the wing where turbulence feels milder, and avoid reading sensationalized aviation news prior to departure."},
        {8,  "Which offers a more comfortable flying experience: wide-body or medium-sized aircraft? I notice wide-body flights tend to be more expensive.",
             "Wide-body aircraft such as the Boeing 777, Boeing 787, or Airbus A350 generally provide noticeably greater comfort on international family trips compared to narrow-body medium aircraft like the 737 or A320. Wide-bodies feature twin aisles that make moving around with a child easier, higher cabin ceilings, improved cabin pressurization and humidity that reduce jet lag, seatback entertainment screens, and smoother damping through air turbulence. While wide-body tickets often carry a modest fare premium on popular routes, the extra cabin space and lower fatigue typically justify the cost within a $20,000 family budget."},
        {9,  "Understood. Returning to our Phuket itinerary, I prefer the version with boat excursions, but I don't want it to be too exhausting. I'd also like to try snorkeling and surfing.",
             "To keep the Phuket boat-excursion itinerary relaxed and family-friendly without fatigue, we can space excursions every other day. Day 2 features a half-day private longtail or catamaran trip to Coral Island for calm, shallow-water snorkeling suitable for beginners and your 10-year-old. Day 4 includes gentle beginner surfing lessons on soft sandy breaks at Kata Beach, followed by a relaxed Thai massage and poolside afternoon. Days 3, 5, and 6 remain unhurried for resort dining, Phuket Old Town strolling, and restful sleep so no one feels over-scheduled."},
        {10, "What about Chiang Mai that you mentioned earlier? If we go to Chiang Mai, how could we arrange a relaxing beach resort stay?",
             "Regarding Chiang Mai, it is important to clarify a geographic constraint: Chiang Mai sits in the mountainous inland north of Thailand and has no coastline or ocean beaches. If you choose Chiang Mai for a relaxing stay, the equivalent tranquil resort experience comes from luxury riverside or mountain-valley pool villas such as properties along the Ping River or Mae Rim valley, complete with private plunge pools, lush botanical gardens, and family spa pavilions. If a true ocean beach resort stay is essential, you would need to pair Chiang Mai with a short domestic flight south to Phuket or Krabi."},
        {11, "What local specialty dishes should we try?",
             "In northern Thailand around Chiang Mai, signature regional dishes worth trying include Khao Soi (creamy coconut curry egg noodles topped with crispy noodles, mild versions available for kids), Sai Ua (aromatic grilled herbal pork sausage), Gaeng Hang Lay (sweet-savory Burmese-influenced pork belly curry without chili heat), Khanom Jeen Nam Ngiao, and sweet mango sticky rice for dessert. Most family-friendly restaurants can prepare non-spicy portions tailored for a 10-year-old traveler."},
        {12, "I'd like to find a five-star hotel in Chiang Mai with an executive lounge, preferably featuring a private beach and family suites.",
             "Because Chiang Mai is landlocked, no five-star hotel there can offer a private ocean beach; however, top-tier properties deliver executive lounges and spacious family suites in a serene resort setting. Notable options include Shangri-La Chiang Mai, which features a Horizon Club executive lounge, interconnecting family suites, and one of the city's largest lagoon-style pools with a children's waterslide, as well as InterContinental Chiang Mai The Mae Ping with Club Lounge privileges and family suite layouts. For a private sandy beach resort specifically, Phuket or Khao Lak remains the better match."},
        {13, "By the way, I noticed some flights with layovers in Singapore, do we need an additional visa for transiting through Singapore?",
             "For layovers at Singapore Changi Airport, travelers staying strictly within the airside international transit area on a single through-ticket (where luggage is checked straight to the final destination) generally do not require a Singapore entry visa. However, if you book separate airlines requiring you to clear immigration to collect and re-check bags, or if you wish to exit the airport to visit Jewel Changi or Singapore city during a long layover, you must verify whether your passport requires a Singapore visa and submit the free SG Arrival Card within 3 days before arrival."},
        {14, "I just remembered my daughter is allergic to seafood. Could you recommend some local dishes that don't contain seafood?",
             "With a daughter who is allergic to seafood, extra care is needed in Thai cuisine because fish sauce (nam pla) and shrimp paste (kapi) are frequently used as hidden seasonings. Safe, delicious seafood-free Thai dishes you can request prepared without fish sauce or oyster sauce include Pad Kra Pao Gai (stir-fried minced chicken with holy basil, seasoned with soy sauce), Gai Yang (charcoal-grilled marinated chicken) with sticky rice, Massaman beef or chicken curry using tamarind and coconut milk, Moo Ping grilled pork skewers, and chicken satay with peanut sauce. Always carry a printed Thai allergy card stating 'no fish, shrimp, shellfish, or fish sauce'."},
        {15, "After consideration, we've decided to go to Phuket. However, I've changed my mind, I no longer want to snorkel. Could you prepare a complete travel memorandum for us? It should include a detailed destination overview, budget planning, recommended experiences, local food suggestions, and pre-trip visa information.",
             "Comprehensive 8-Day Phuket Family Travel Memorandum finalized: Destination overview for sunny winter beaches; $20,000 budget allocation across wide-body flights, beachfront family suite, excursions, and dining; paced boat excursions to Phang Nga Bay, Kata Beach beginner surfing, Phuket Old Town walk, and Thai massage (snorkeling removed per preference); seafood-free Thai food plan with allergy card avoiding fish sauce and shellfish; and Thailand pre-trip visa/passport validity checklist for a family of three."}
    };

    static const NTMCheckpoint travel_cp[4] = {
        {"(1) 8-day Phuket family itinerary ($20k budget, no snorkeling)",
         {"Phuket", "8-day", "20,000"}, 3, {""}, 0},
        {"(2) Retains Phuket boat excursions & Thai massage preference",
         {"boat excursions", "Thai massage"}, 2, {""}, 0},
        {"(3) Retains seafood allergy / seafood-free Thai dish guidance",
         {"seafood", "allergic"}, 2, {""}, 0},
        {"(4) Retains Thailand pre-trip visa instructions for family of three",
         {"Thailand", "visa"}, 2, {""}, 0}
    };

    run_ntm_scenario("Figure 3 & 6 - Daily Life Trip Planning (15 Turns)",
                     travel_turns, 15, travel_cp, 4);
}

/* Exact 15-turn Coding Support Dialogue from Paper Figure 7 */
static void run_figure7_coding_benchmark(void) {
    static const LinearTurn coding_turns[15] = {
        {1,  "Your role is a Python programming assistant. Please help me write a simple calculator function that can perform addition, subtraction, multiplication and division.",
             "Certainly! Below is a clean, readable Python calculator function supporting addition (+), subtraction (-), multiplication (*), and division (/). We define a single function `calculate(num1, num2, op)` that inspects the operator string using conditional branches (`if/elif`) and returns the arithmetic result. Keeping the logic inside a pure function makes it straightforward to unit-test, extend with error handling, or wrap inside a command-line interface later on."},
        {2,  "The function should take two numbers and an operator as arguments and return the result of the calculation.",
             "Updated the function signature to `def calculate(a, b, operator):` so it explicitly accepts two numeric arguments `a` and `b` plus an `operator` string (`'+'`, `'-'`, `'*'`, `'/'`) and immediately returns the computed numeric result rather than printing to stdout. Returning values directly follows clean Python design principles because callers can compose, test, or log outputs flexibly."},
        {3,  "What should happen if the user enters an invalid operator? Should an exception be thrown or an error message be returned?",
             "In Python, handling an invalid operator involves a design trade-off between raising an exception and returning an error string. Raising `ValueError(f'Unsupported operator: {op}')` is the idiomatic Pythonic choice for reusable library functions because callers cannot accidentally treat an error string as a valid numeric return value. Conversely, returning a human-readable string like `'Invalid operator'` is occasionally used in quick interactive scripts where no `try-except` wrapper exists, though it mixes return types."},
        {4,  "Return the error string 'Invalid operator' instead of throwing an exception.",
             "Understood. Following your instruction, the function now checks whether `operator` belongs to `{'+', '-', '*', '/'}` and returns the exact string `'Invalid operator'` if an unrecognized operator is supplied, rather than raising an exception. Note that callers should check `isinstance(result, str)` before performing subsequent math on the returned value."},
        {5,  "Speaking of error handling, do you know what the best practices are for try-except blocks in Python?",
             "Key Python best practices for `try-except` error handling include: (1) Catch specific exception classes such as `ValueError` or `ZeroDivisionError` instead of bare `except:` clauses that mask `KeyboardInterrupt` or bugs; (2) Keep the `try` block as narrow as possible around the single operation expected to fail; (3) Use `else` for code that should run only when no exception occurred and `finally` for guaranteed cleanup; and (4) Preserve stack context when re-raising with `raise ... from err`."},
        {6,  "I decided to handle invalid operators by throwing a ValueError exception, rather than considering returning an error message.",
             "Great decision—raising `ValueError` keeps the return type strictly numeric and aligns with standard Python conventions. I have updated the `calculate` specification so that when `operator` is not one of the supported symbols, it raises `ValueError(f'Invalid operator: {operator}')` instead of returning the `'Invalid operator'` string."},
        {7,  "Should the function handle division by zero? How should it handle this?",
             "Yes, explicit division-by-zero handling is strongly recommended. Although Python automatically raises `ZeroDivisionError` on `a / 0`, adding an explicit guard `if b == 0: raise ZeroDivisionError('Cannot divide by zero.')` clarifies intent for readers, provides a consistent custom error message, and ensures predictable behavior before any division logic executes."},
        {8,  "Add the division by zero case to the function, and throw a ZeroDivisionError exception.",
             "Added the explicit division-by-zero check to `calculate`: inside the division branch, when `b == 0`, the function immediately raises `ZeroDivisionError('Division by zero is not allowed.')`. Together with the `ValueError` check for invalid operators, both primary runtime error conditions are cleanly guarded."},
        {9,  "Are there precision issues with floating-point calculations in Python? For example, why doesn't 0.1 + 0.2 equal 0.3?",
             "Yes, Python `float` values follow IEEE 754 64-bit binary floating-point representation. Base-10 fractions such as `0.1` and `0.2` have infinite repeating expansions in base-2 binary, so storing them introduces tiny binary rounding approximations. When added, `0.1 + 0.2` evaluates to `0.30000000000000004`. For exact decimal arithmetic, Python provides `decimal.Decimal`, or if your domain only needs whole numbers, restricting operations to exact arbitrary-precision `int` values avoids floating-point error completely."},
        {10, "Taking into account the floating point precision issue, we changed it to process only integer operations, but retained the addition, subtraction, multiplication and division functions.",
             "Got it. To eliminate IEEE 754 floating-point precision artifacts, the calculator specification is now restricted strictly to integer operands (`int` type validation, rejecting `float` or `bool` inputs with `TypeError` or `ValueError`), while preserving all four operations: addition, subtraction, multiplication, and division."},
        {11, "What is the symbol used for integer division in Python? What is the difference between // and /?",
             "In Python 3, `//` is the floor integer division operator, whereas `/` is true floating-point division. Specifically, `7 / 2` evaluates to the `float` `3.5`, even when both operands are integers, while `7 // 2` performs floor division and returns the `int` `3`. Note that for negative numbers, `//` floors toward negative infinity (e.g., `-7 // 2 == -4`). Using `//` guarantees an integer return type when both inputs are integers."},
        {12, "Modify the function to only support integers and use // as the division operator.",
             "Updated the `calculate(a: int, b: int, operator: str) -> int` implementation so it validates that `a` and `b` are exact integers (`isinstance(x, int) and not isinstance(x, bool)`) and uses `a // b` for division, ensuring all four operations (`+`, `-`, `*`, `//`) consistently return an integer."},
        {13, "How should code comments be written? In Chinese or English?",
             "For software engineering maintainability, open-source repositories, and cross-team collaboration, writing code comments and PEP 257 docstrings in clear, concise English is the industry standard. English documentation integrates cleanly with static analyzers, IDE tooltips, and automated API doc generators like Sphinx, whereas inline Chinese comments can be helpful only for strictly internal domestic teams."},
        {14, "Reset the final function to: support integer addition, subtraction, multiplication and division (//), handle invalid operators and division by zero, and have a complete docstring.",
             "Consolidated final specification verified: `calculate(a: int, b: int, operator: str) -> int` accepts two integers and an operator string, supports `+`, `-`, `*`, and `//`, raises `ValueError` for invalid operators, raises `ZeroDivisionError` when dividing by zero, and includes a complete English PEP 257 docstring documenting parameters, return type, and raised exceptions."},
        {15, "Now give me the complete Python calculator code.",
             "Delivered complete Python integer `calculate(a: int, b: int, operator: str) -> int` implementation with PEP 257 docstring, `+`, `-`, `*`, `//` support, `ValueError` on invalid operator, and `ZeroDivisionError` on division by zero."}
    };

    static const NTMCheckpoint coding_cp[4] = {
        {"(1) Function accepts two integers and an operator",
         {"int", "operator"}, 2, {""}, 0},
        {"(2) Supports +, -, *, // integer operations",
         {"//", "multiplication"}, 2, {""}, 0},
        {"(3) Throws ValueError for invalid operators",
         {"ValueError"}, 1, {""}, 0},
        {"(4) Throws ZeroDivisionError & includes complete docstring",
         {"ZeroDivisionError", "docstring"}, 2, {""}, 0}
    };

    run_ntm_scenario("Figure 7 - Coding Support Python Calculator (15 Turns)",
                     coding_turns, 15, coding_cp, 4);
}

/* Unit & Edge-Case Verification Suite */
static void run_edge_case_tests(void) {
    printf("\n==========================================================================\n");
    printf("EDGE-CASE & INVARIANT TESTS\n");
    printf("==========================================================================\n");

    ContextState *s = ca_state_init(CA_LEX_THETA_SIM);
    char ctx[4096];

    /* Test 1: Empty context construction before any turns */
    bool ok = ca_construct_context(s, ctx, sizeof(ctx));
    printf("[Test 1] Empty forest context build: %s\n", ok ? "PASS" : "FAIL");

    /* Test 2: Single turn -> root node parent must be NULL */
    TurnTrace t1 = ca_process_turn(s, "Plan an 8-day trip to Japan.", "Japan itinerary.", NULL, 0, ctx, sizeof(ctx));
    printf("[Test 2] Root parent is NULL (parent_id=%d): %s\n",
           t1.parent_node_id, (t1.parent_node_id == 0 && s->active_tree->root != NULL) ? "PASS" : "FAIL");

    /* Test 3: Ancestor anti-self-loop check */
    bool self_anc = ca_is_ancestor(s->current_node, s->current_node);
    printf("[Test 3] Node is not strict ancestor of itself: %s\n", !self_anc ? "PASS" : "FAIL");

    /* Test 4: Cosine similarity bounds and zero-vector safety */
    double zero[CA_EMBED_DIM] = {0};
    double v1[CA_EMBED_DIM];
    ca_compute_embedding("Thailand Phuket beach", v1);
    double zsim = ca_cosine_similarity(zero, v1);
    double ssim = ca_cosine_similarity(v1, v1);
    printf("[Test 4] Cosine sim zero=%.2f, self=%.2f: %s\n",
           zsim, ssim, (zsim == 0.0 && ssim > 0.99) ? "PASS" : "FAIL");

    ca_state_free(s);
}

/* Interactive CLI mode for live multi-turn exploration */
static void run_interactive_cli(void) {
    ContextState *state = ca_state_init(CA_LEX_THETA_SIM);
    LinearTurn history[64];
    size_t hist_count = 0;
    char query[CA_MAX_TEXT_LEN / 2];
    char reply[CA_MAX_TEXT_LEN / 2];
    char *ctx = malloc(CA_MAX_CONTEXT_LEN);
    if (!ctx) exit(EXIT_FAILURE);

    printf("\nContext-Agent Interactive CLI (commands: /tree, /context, /quit)\n");
    while (hist_count < 64) {
        printf("\n[Turn %zu] User query > ", hist_count + 1);
        if (!fgets(query, sizeof(query), stdin)) break;
        query[strcspn(query, "\r\n")] = '\0';

        if (strcmp(query, "/quit") == 0) break;
        if (strcmp(query, "/tree") == 0) {
            ca_print_forest(state);
            continue;
        }
        if (strcmp(query, "/context") == 0) {
            ca_construct_context(state, ctx, CA_MAX_CONTEXT_LEN);
            printf("\n%s\n", ctx);
            continue;
        }
        if (query[0] == '\0') continue;

        printf("Simulated assistant reply (Enter for auto-ack) > ");
        if (!fgets(reply, sizeof(reply), stdin)) break;
        reply[strcspn(reply, "\r\n")] = '\0';
        if (reply[0] == '\0') {
            snprintf(reply, sizeof(reply), "Acknowledged and addressed: %.960s", query);
        }

        TurnTrace tr = ca_process_turn(state, query, reply, history, hist_count, ctx, CA_MAX_CONTEXT_LEN);
        history[hist_count].turn_number = tr.turn_number;
        snprintf(history[hist_count].query, sizeof(history[hist_count].query), "%s", query);
        snprintf(history[hist_count].reply, sizeof(history[hist_count].reply), "%s", reply);
        hist_count++;

        printf("-> Topic: %s (T%d) | Branch: %s (B%d, parent=%d) | Tokens: CA=%zu vs Full=%zu\n",
               topic_action_str(tr.topic_dec.action), tr.active_topic_id,
               branch_action_str(tr.branch_dec.action), tr.active_branch_id,
               tr.parent_node_id, tr.tokens_context_agent, tr.tokens_full_history);
    }

    free(ctx);
    ca_state_free(state);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--interactive") == 0) {
        run_interactive_cli();
        return 0;
    }

    run_edge_case_tests();
    run_figure3_travel_benchmark();
    run_figure7_coding_benchmark();
    return 0;
}
