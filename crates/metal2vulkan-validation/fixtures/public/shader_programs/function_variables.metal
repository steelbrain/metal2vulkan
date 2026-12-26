// Owned fixture: pointers to functions that a kernel keeps in variables of its own, compares and
// calls. Slot 0 takes a thread's answer and slot 1 holds a word. No kernel calls through null.
// Written for this repository; no third-party source.
#include <metal_stdlib>
using namespace metal;

#define ARGS                                                                                       \
    device uint *out [[buffer(0)]], constant uint &m [[buffer(1)]],                                \
        uint tid [[thread_position_in_grid]]

typedef uint (*Step)(uint);

struct Task {
    Step step;
    uint given;
};

struct Plan {
    Task tasks[2];
    constant uint *words;
};

static __attribute__((noinline)) uint flipped(uint x) { return x ^ 44u; }
static __attribute__((noinline)) uint raised(uint x) { return x + 28u; }
static __attribute__((noinline)) uint tripled(uint x) { return x * 3u; }

constant uint words[3] = {5u, 6u, 7u};
constant Task tasks[4] = {{flipped, 1u}, {raised, 2u}, {tripled, 3u}, {nullptr, 4u}};

static __attribute__((noinline)) Step chosen(uint k) {
    switch (k & 3u) {
    case 0u:
        return flipped;
    case 1u:
        return raised;
    case 2u:
        return tripled;
    }
    return nullptr;
}

static __attribute__((noinline)) uint applied(Step step, uint x) {
    return step ? step(x) : 1000u;
}

// One variable, never changed.
kernel void fv_one(ARGS) {
    Step step = raised;
    out[tid] = step != nullptr ? step(tid) : 9u;
}

// Two, of which one takes the other's.
kernel void fv_two(ARGS) {
    Step a = flipped, b = raised;
    if ((tid & 1u) != 0u) {
        b = a;
    }
    out[tid] = a == b ? a(tid) : b(tid) + 100u;
}

// Null until a branch sets it.
kernel void fv_branch(ARGS) {
    Step step = nullptr;
    if ((tid & 1u) != 0u) {
        step = tripled;
    }
    out[tid] = step ? step(tid) : 9u;
}

// Null until a round of a loop sets it to what a function returns.
kernel void fv_loop(ARGS) {
    Step step = nullptr;
    for (uint k = 0u; k < 4u; k++) {
        if (k == (tid & 3u)) {
            step = chosen(k + m);
        }
    }
    out[tid] = (step ? step(tid) : 9u) + (step == raised ? 100u : 0u);
}

// Passed on.
kernel void fv_passed(ARGS) {
    Step step = chosen(tid);
    out[tid] = applied(step, m) + (step == nullptr ? 1u : 0u);
}

// One of an array's.
kernel void fv_array(ARGS) {
    Step steps[3] = {flipped, raised, nullptr};
    if ((m & 1u) != 0u) {
        steps[2] = tripled;
    }
    Step step = steps[tid % 3u];
    out[tid] = step == tripled ? 7u : applied(step, tid);
}

// Beside a word in a struct a constant holds, copied whole.
kernel void fv_task(ARGS) {
    Task task = tasks[tid & 3u];
    out[tid] = task.step ? task.step(task.given + tid) : task.given * 1000u;
}

// Two such structs that change places.
kernel void fv_swapped(ARGS) {
    Task held[2] = {tasks[m & 1u], {tripled, tid}};
    if ((tid & 1u) != 0u) {
        Task other = held[0];
        held[0] = held[1];
        held[1] = other;
    }
    uint r = 0u;
    for (uint k = 0u; k < 2u; k++) {
        r = r * 64u + held[k].step(held[k].given);
    }
    out[tid] = r;
}

// Whether an array holds one at a place only the run knows.
kernel void fv_held(ARGS) {
    Step steps[3] = {flipped, nullptr, tripled};
    if ((m & 1u) == 0u) {
        steps[1] = raised;
    }
    out[tid] = steps[tid % 3u] ? 5u : 6u;
}

// Of two such structs, copied to places the run picks, compared and called one after the other.
kernel void fv_picked(ARGS) {
    Task held[2] = {tasks[m & 3u], tasks[tid & 3u]};
    held[tid & 1u] = tasks[(tid + m) & 3u];
    uint r = held[0].step == held[1].step ? 1u : 2u;
    for (uint k = 0u; k < 2u; k++) {
        if (held[k].step) {
            r = held[k].step(r + held[k].given);
        }
    }
    out[tid] = r;
}

// In a struct beside a pointer to other memory, copied whole, one of its functions then replaced.
kernel void fv_plan(ARGS) {
    Plan plan;
    plan.tasks[0] = tasks[tid & 3u];
    plan.tasks[1] = tasks[m];
    plan.words = words + 1;
    Plan next = plan;
    next.tasks[tid & 1u].step = tripled;
    out[tid] = next.tasks[1].step(next.words[tid & 1u]) + (next.tasks[0].step != nullptr ? 100u : 0u);
}

// Beside a pointer to a word of the kernel's own, in a struct copied whole to a place the run picks out
// of two arrays, so no store names the array it lands in.
struct Beside {
    Step step;
    thread uint *at;
};

kernel void fv_beside(ARGS) {
    uint word = tid + 40u;
    Beside held[2] = {{flipped, nullptr}, {raised, nullptr}};
    Beside spare[2] = {{raised, nullptr}, {flipped, nullptr}};
    Beside given = {tripled, &word};
    thread Beside &to = ((tid >> 1u) & 1u) == m ? held[tid & 1u] : spare[tid & 1u];
    to = given;
    uint r = 0u;
    for (uint k = 0u; k < 2u; k++) {
        if (held[k].at != nullptr) {
            r += *held[k].at * 1000u;
        }
        if (held[k].at == held[k ^ 1u].at) {
            r += 1u;
        }
        if (held[k].step == held[1].step) {
            r += 10u;
        }
        r += held[k].step(k + 1u) * 100000u;
    }
    out[tid] = r;
}
