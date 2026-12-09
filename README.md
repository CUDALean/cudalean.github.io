# CUDALean: Formal Verification of Production GPU Kernels

\*Equal contribution.

## Abstract

GPU kernels are the computational core of modern AI, yet a single correctness bug can silently corrupt frontier models and ML frameworks, putting training and inference at risk. Formal verification promises correctness across all inputs, launch configurations, and schedules, but it has never reached production GPU kernels. We present TensorLean, the first framework to formally verify production GPU kernels. To reduce manual effort, TensorLean verifies the kernel’s compiled PTX against tensor-level specifications that can be shared across kernels and their thousands of instances. Given the kernel’s PTX, TensorLean builds a symbolic happens-before graph over formalized PTX semantics to capture all valid inputs, launch configurations, and concurrent schedules in a single run. On this graph, it first verifies data-race freedom and termination, thereby reducing concurrent executions to finite, sequential ones. It then uses a push/pull model to compute PTX memory updates and proves their functional correctness against the specification over reals with SMT solvers. Finally, TensorLean extends the correctness guarantee to the kernel’s actual floating-point PTX via inductive round-off bound inference. For scalability, TensorLean further automatically infers tile-loop invariants and decomposes proof goals via user-provided assertion hints. We mechanize the PTX semantics and soundness proofs in Lean 4 and evaluate TensorLean on 2,078 kernel instances covering all 143 kernels in FlashAttention-2, -3, and -4, DeepSeek DeepGEMM, and LinkedIn Liger Kernel. It proves 1,180 instances correct and uncovers 66 unique, previously unknown correctness bugs in 888 of the remaining instances, all reported to developers.

## 1 Introduction

GPU kernels serve as the computational core of modern AI. These programs implement a model’s tensor operators, such as matrix multiplication [Thakkar_CUTLASS_2023] and attention [vaswani2017attention, dao2022flashattention], and perform nearly all the computation for both training and inference. For performance, production kernels apply numerous hardware-aware optimizations, such as dynamic scheduling [osama2023stream, shah2024flashattention3], warp specialization [bauer2011cudadma, bauer2014singe], software pipelining [aiken1988optimal], floating-point quantization [micikevicius2022fp8, rouhani2023microscaling], and their combinations [soi2026twill, shah2024flashattention3, zadouri2026flashattention4]. However, this complexity exposes kernels to a variety of deep correctness bugs, such as data races, deadlocks, and algorithmic, memory, or floating-point errors. Such bugs have already hit both frontier models, disrupting thousand-GPU training and live serving [zhou2026opguard, grattafiori2024llama3herdmodels, openai2024unexpected, anthropic2025postmortem], and foundational operators in mainstream ML frameworks (e.g., softmax in PyTorch [paszke2019pytorch]), silently degrading training stability and accuracy for years [barron2026fix].

Formal verification promises to guarantee correctness and eliminate such bugs, yet it remains unrealized for production kernels. The challenge is that optimizations that make kernels fast also make them hard to verify. First, verification requires specifying kernel correctness, but for performance, each production kernel instantiates into thousands of PTX programs with distinct instructions, data types, and memory layouts. Specifying each instance from scratch demands heroic developer effort. Second, even with a specification, verification requires proving each instance correct under arbitrary schedules, but asynchronous pipelining and warp specialization create schedule-dependent synchronization. Third, under every schedule, verification requires reasoning about low-precision floating-point PTX, but rounding accumulates across thousands of instructions. Lastly, this correctness guarantee must hold across arbitrary inputs, shapes, and launches, but dynamic scheduling and tiling create input- and shape-dependent loops that cause state explosion. Previous work focuses on concurrency alone [GPUVerify, pug, esbmcgpu, faialaa, weft, tensorrace], or exact real equivalence for a fixed shape and launch [volta, sentryward], and thus leaves production-level verification beyond reach.

We present TensorLean, the first framework to verify production GPU kernels by addressing all of these challenges. TensorLean accepts tensor-level specifications that decouple the generic tensor computation from PTX-specific memory layouts and numerical tolerances, so the core specification is reused across kernels and their thousands of instances. Given the compiled PTX, TensorLean builds a symbolic happens-before graph over formalized PTX semantics that captures all valid inputs, shapes, launches, and schedules. On this graph, TensorLean first verifies data-race freedom and termination with SMT solvers, and thereby reduces the kernel’s concurrent memory updates to finite, sequential ones. It then uses a push/pull model to compute these memory updates as symbolic terms and prove their functional correctness against the specification over exact reals through algebraic rewriting and SMT solving. TensorLean next extends this real-valued correctness guarantee to the kernel’s actual floating-point PTX by inductively inferring round-off error bounds for the kernel’s output terms and verifying that they lie within user-specified tolerances. Together, TensorLean verifies the kernel’s data-race freedom, termination, and functional correctness within floating-point tolerances, with its PTX semantics and all soundness theorems formalized and mechanized in Lean 4 [moura2021lean4].

*User program (PyTorch/...):*

```python
for ...:
  out = flash_attn_with_kvcache(q, k, k_cache, rotary_cos, ...)
```

*FlashAttention-3 (CUDA):*

```cpp
append_kv(k, k_cache, ...);
```

```cpp
 1  template <int kHeadDim> void apply_K_contiguous(
 2    half *k_smem, half *k_cache, ..., int r, int D) {
 3    // k_smem[0...r]: RoPE to k_cache[head][0...r]
 4    // k_smem[r...D]: Copy to k_cache[head][r...D]
 5    int head = blockIdx.y;
 6    for (int i = 0; i < kHeadDim/32; ++i) {
 7      int col = 16*i + 8*(threadIdx.x%2); // col: 0...kHeadDim/2
 8      if (col < D) { // FIX: col < D/2
 9        bool rotate = col < r/2;
10        int left  = rotate ? col     : col+r/2;
11        int right = rotate ? col+r/2 : col+D/2;
12        // copy k_smem to rK
13        cute::copy(k_smem[left],  rK_left);
14        cute::copy(k_smem[right], rK_right);
15        if (rotate)
16          apply_rotary_contiguous(rK_left, rK_right, ...);
17        // left >= D: write to k_cache[(head+1)*D + 0]!
18        cute::copy(rK_left, k_cache[head*D + left]);// corruption
19        if (right < D) {
20          cute::copy(rK_right, k_cache[head*D + right]);
21  }}}}
```

> In the original figure, line 8 (the root cause) is highlighted yellow; line 18 (the write that corrupts `k_cache`), and `out` and `k_cache` in the user program, are highlighted red.

**Figure 1:** A (simplified) correctness bug in FlashAttention-3 [fa3issue3014] on NVIDIA H100, found by TensorLean. The yellow line marks the root cause. The red line marks the write that corrupts `k_cache` and the attention `out` of later calls.

To scale this sound reasoning to production kernels, TensorLean supports automated invariant inference and user-provided assertion hints. First, for tile loops with symbolic bounds, TensorLean models loop-carried state updates as recurrences over a semiring and automatically derives closed-form invariants. Second, TensorLean allows developers to write source-level assertions as inductive invariants, lemma instances, or proof-goal splits, thereby scaling verification to production kernels with data-dependent loops and intractable SMT queries. In verification, TensorLean first proves each assertion and then assumes it in subsequent proof goals.

![Figure 2](figures/fig02_kv_cache_chunks.png)

| `i` | `threadIdx.x%2` | `col` (line 7) | `rotate` (line 9) | `left` (line 10) | `right` (line 11) | |
|--:|--:|--:|---|--:|---|---|
| 0 | 0 | 0 | true | 0 | 40 | |
| 0 | 1 | 8 | true | 8 | 48 | 🟩 correctly rotated pair |
| 1 | 0 | 16 | true | 16 | 56 | |
| 1 | 1 | 24 | true | 24 | 64 | |
| 2 | 0 | 32 | true | 32 | 72 | |
| 2 | 1 | 40 | false | 80 | 80 (skipped) | 🟥 corrupting write |

**Figure 2:** How Figure 1’s buggy `apply_K_contiguous` rotates and copies the `(left,right)` chunks from `k_smem` to `k_cache`, with `r=D=80` and `kHeadDim=96`. Green marks a correctly rotated pair with `col=8`. Red marks the corrupting write into `k_cache[head+1]`, with `col=40` and `left=right=80`.

We evaluate TensorLean on 2,078 kernel instances covering all 143 kernels across three leading production kernel libraries: FlashAttention-2, -3, and -4 [dao2023flashattention2, shah2024flashattention3, zadouri2026flashattention4], DeepSeek DeepGEMM [deepseek2025deepgemm], and LinkedIn Liger Kernel [hsu2024liger]. These kernels are directly deployed in PyTorch, vLLM, SGLang, DeepSeek-V3.2, and DeepSeek-V4 [paszke2019pytorch, kwon2023vllm, zheng2024sglang, deepseekai2025deepseekv32pushingfrontieropen, deepseekai2026deepseekv4] across NVIDIA Ampere, Hopper, and Blackwell architectures [nvidia_a100, nvidia_h100, nvidia_blackwell], totaling 80.8K lines of source code. TensorLean supports 2,068 (99.5%) of instances and proves 1,180 correct in a median of 40 seconds and at most 78 minutes per instance, with a 0.1:1–0.5:1 proof-to-code ratio. Across the remaining 888 supported instances, TensorLean uncovers 66 unique, previously unknown bugs across all three libraries, including incorrect algorithm implementations, numerical bugs, uninitialized memory, memory access errors, data races, non-termination, and undefined behaviors. All 66 bugs have been reported to developers. We open-source our formalized PTX semantics and machine-checkable proofs in Lean 4 at <https://github.com/TensorLean/TensorLean>. To our knowledge, TensorLean is the first framework to formally verify production GPU kernels and the first to bring formal correctness guarantees to production kernel libraries.

## 2 Overview

![Figure 3](figures/fig03_overview.png)

**Figure 3:** TensorLean overview.

We illustrate the TensorLean workflow with a real kernel’s correctness bug [fa3issue3014] shown in Figure 1: FlashAttention-3’s attention forward kernel, `append_kv`, writes to the wrong slot of the Key-Value (KV) cache on an NVIDIA H100 GPU. It lies on the critical path of FlashAttention’s multi-head attention module, running for every decoded token [flashattnmha]. This correctness bug silently corrupts the keys of other heads, tokens, or sequences, and thus all later attention results.

**A KV-Cache Bug in FlashAttention-3.** Figures 1–2 show the buggy FlashAttention-3 function that applies *Rotary Position Embedding* (RoPE) [su2023roformerenhancedtransformerrotary] to the first `r` dimensions of a token’s `D`-dimensional key `k_smem` (lines 9–16), copies the remaining dimensions `k_smem[r...D]` unrotated, and appends both to the KV cache `k_cache` (lines 18–20). Figure 2 shows how threads process `k_smem` in parallel across loop iterations (line 6): in each iteration `i`, every thread handles a pair of 8-element chunks, `k_smem[left...left+8]` and `k_smem[right...right+8]` (lines 13–14). To locate its pair, an even-indexed thread computes column offset `col=16*i` and an odd-indexed one computes `col=16*i+8` (line 7): when `col<r/2` (line 9), it sets `left=col` and `right=col+r/2` and rotates the pair with RoPE (lines 10–16); otherwise, it sets `left=col+r/2` and `right=col+D/2` (lines 10–11) and copies the pair unrotated to cover `k_smem[r...D]`. Because the developer assumes `left<right`, the code appends the `left` elements unconditionally (line 18) and bounds-checks only `right<D` (line 19).

However, Figure 2 shows how this assumption breaks and the KV-cache corruption happens when `r=D<kHeadDim`, a real-world configuration of LLMs [weber2024redpajama, together2023redpajamaincite]: the key’s `k_smem[0...D]` are all rotated, and dimension `D` is smaller than FlashAttention’s pre-defined head dimension `kHeadDim`. To keep the coefficients of RoPE in registers, the loop bounds `col` by `kHeadDim/2` (lines 6–7), a compile-time constant, so that it can be fully unrolled, and checks `col<D` at runtime to append only `k_smem[0...D]` (line 8). However, `col=40` at `i=2` still passes `col<D` and takes the copy branch with `left=right=80` (lines 10–11). The check `right<D` (line 19) skips `right`, but `left` is unchecked, so the thread writes the zero padding `k_smem[80...88]` into the next head’s key at `k_cache[head*D+80]` (line 18), silently corrupting every later attention that reads it.

```lean
 1  import TensorLean    -- the Tensor.* operator library
 2  -- H: the number of heads, head < H     (Figure 1, line 5)
 3  -- D, r: the head and rotary dimensions (Figure 1, line 2)
 4  abbrev Key    := Tensor ℝ [1, H, D]
 5  abbrev KCache := Tensor ℝ [..., H, D]
 6
 7  spec append_kv (H D r:ℕ) (input: ... × Key × ...)
 8                 (state: KCache) where
 9    requires : Prop :=  -- ensured by host-side function
10      r ≤ D ∧ r % 16 = 0
11    spec_math ... := ...
12    spec_mut (input,state): KCache := -- apply_K_contiguous (Fig. 1)
13      let k_new  := Tensor.rotary(input.k, ...)
14      let state' := Tensor.cat(state, k_new)
15      state'
16    spec_layout : List Entry :=
17      [{ source := k_cache             -- source variable k_cache
18         tensor := state[..., head, d] -- bound logical tensor
19         layout := ... + head * D + d }, ...]
20    spec_tol : List Entry :=           -- FA-3 official configuration
21      [{ tensor := state'[...]
22         ε      := allclose(rtol=1e-3, atol=1e-3)}, ...]
```

**Figure 4:** The tensor-level TensorLean specification of the `append_kv` kernel in Figures 5–6 (simplified). The “`...`” omits details unrelated to the KV-cache update.

We now show how TensorLean verifies the GPU kernel against its functional specification and captures various correctness bugs, including the above KV-cache corruption. As Figure 3 shows, TensorLean takes the kernel’s compiled PTX, tensor-level specification, and optional source-level assertions as input (not needed for `append_kv` here). It then constructs a symbolic happens-before graph of the code, and proves it satisfies (1) data-race freedom, (2) termination, and (3) functional correctness within (4) floating-point tolerances.

**Tensor-Level Kernel Specification.** With TensorLean, developers write a kernel’s correctness specification at the tensor level in Lean. A GPU kernel reads `input` tensors, writes `output` tensors, and updates persistent `state` tensors in place, such as a KV cache that persists across launches, and `state'` denotes their values after a launch. The specification consists of five parts: (1) `requires`, the *precondition* on `state` and `input`; (2) `spec_math`, the *mathematical computation* the kernel implements, as a tensor function from `state` and `input` to `output` tensors of real numbers; (3) `spec_mut`, the *GPU memory update* the kernel makes in place, as a function from `state`’s and `input`’s values to `state'` values; (4) `spec_layout`, the *memory layouts* of the tensors, as a function from each tensor’s indices to GPU memory addresses; and (5) `spec_tol`, the *tolerance* $\varepsilon$ of an `output` or `state'` tensor, as a relation between its floating-point and expected real values.

Figure 4 shows the specification for the `append_kv` kernel in TensorLean. Parameterized by `H` heads of dimension `D` and rotary dimension `r`, it takes `input` (including the new key `k`) and the initial KV cache `state` (lines 4–8). The `requires` clause states the host-guaranteed bound and alignment condition on `r` (lines 9–10). The `spec_mut` function specifies the intended update of `apply_K_contiguous` (Figure 1): rotating the new key and appending it to `state` to produce the updated cache `state'` (lines 12–15). The `spec_layout` field binds `state` to the source variable `k_cache` and maps each head’s `D` elements to contiguous offsets (lines 16–19). The `spec_tol` field sets the floating-point tolerance on `state'` to its official `allclose` configuration (lines 20–22). To support tensor-level specifications, TensorLean provides a tensor operator library (line 1) on Lean’s Mathlib [mathlib2020].

```cpp
 1  void append_kv(half *k, half *k_cache, ...) {
 2    __shared__ half k_smem[2][kBlockN][kHeadDim];
 3    __shared__ mbarrier mbar_full[2], mbar_empty[2];
 4    if (threadIdx.x == 0) {                   // producer
 5      for (np = 0; np < N; ++np) {
 6        mbar_empty[np%2].wait((np/2+1)%2);
 7        mbar_full[np%2].arrive_and_expect_tx(...);
 8        TMA_LOAD(k_smem[np%2], k[np], mbar_full[np%2]);
 9      }
10      bar_AppendKV.sync();
11      attention(k_cache);
12    } else if (threadIdx.x >= 128) {           // consumers
13      for (nc = 0; nc < N; ++nc) {
14        mbar_full[nc%2].wait((nc/2)%2);
15        // calling Figure 1's buggy apply_K_contiguous
16        apply_K_contiguous(k_smem[nc%2], k_cache, ...);
17        mbar_empty[nc%2].arrive();
18      }
19      bar_AppendKV.arrive();
20  }}
```

**Figure 5:** The `append_kv` kernel in FlashAttention-3, calling Figure 1’s buggy `apply_K_contiguous` (simplified).

For reference, Figure 5 shows the simplified `append_kv` kernel’s CUDA C++ source. For each tile of the new key tensor `k`, the kernel asynchronously loads the tile into `k_smem` in shared memory (line 8), then rotates and appends it to `k_cache` by applying `apply_K_contiguous` (line 16), the buggy function in Figure 1. For performance, it splits the threads of each thread block (CTA) into two roles: producer and consumers, known as warp specialization [bauer2011cudadma, bauer2014singe, shah2024flashattention3]. The producer thread `0` loads the next tile into one slot of the double-slotted buffer `k_smem`, while the consumer threads (`threadIdx.x >= 128`) run the buggy `apply_K_contiguous` on the current tile in another slot. It uses mbarriers [cuda-guide] for synchronization between the two thread groups. `append_kv` initializes `mbar_full[2]` and `mbar_empty[2]` to signal whether each slot of the double-slotted buffer `k_smem[2]` has been filled with data or read by the consumers and can be overwritten by the next `TMA_LOAD`. These barriers naturally create a happens-before relation between the two thread groups. Given the PTX, TensorLean builds a symbolic happens-before graph to reason about its concurrent behavior, and verifies it against the specification on all inputs, launches, and schedules, as follows.

![Figure 6](figures/fig06_happens_before.png)

**Figure 6:** The happens-before relation of Figure 5’s `append_kv`. Black arrows denote happens-before edges, labeled ①–③ across threads. Blue boxes denote synchronizations and white denote memory accesses. Red boxes mark the two racing writes.

**Symbolic Happens-Before Graph.** TensorLean builds the kernel PTX’s happens-before relation [lamportHB], the order in which its operations take effect in all executions, as a directed graph. A node is one execution of an operation by one thread. An edge from one node to another is an ordering that the PTX ISA [nvidia2026ptx] guarantees, such as program order within a thread or a matching `arrive` and `wait` on an asynchronous mbarrier.

Figure 6 shows `append_kv`’s happens-before graph for the first iterations (`np<3`, `nc=0`). A non-asynchronous node happens before every node of its thread that follows it in program order, such as `mbar_full[0].wait(0)` (line 14, Figure 5) before `mbar_empty[0].arrive()` (line 17) in the consumer. An asynchronous node, such as the write of the `TMA_LOAD` (line 8) to `k_smem[0]` at `np=0`, is executed as if by another thread [cuda-guide] and takes effect only at its completion. Across threads, a wait on a barrier happens after the nodes it waits for (①–③), such as `mbar_full[0].wait(0)` after its `arrive_and_expect_tx` (line 7) and the write of the `TMA_LOAD`.

TensorLean automatically infers a symbolic happens-before graph, in which a node `op@⟨cta,tid,iters⟩` stands for thread `tid` of CTA `cta` running the PTX operation `op` at the iteration vector `iters` of its enclosing loops. A symbolic edge states, for all CTAs, threads and iterations of every launch, the condition under which an edge connects two such nodes. For the Figure 5 example, the symbolic edges ① order the producer’s `arrive_and_expect_tx` and `TMA_LOAD` of each tile before the consumers’ `wait` for it:

```lean
def mbar_full_sync : Prop :=                      -- ①
 ∀ (cta : dim3) (tid np nc : ℕ), 128 ≤ tid ∧ np < N ∧ nc < N ∧
 np%2 = nc%2 ∧ np/2 = nc/2 →
 hb_sync (mbar_full[np%2].arrive_..._tx @ ⟨cta,0,[np]⟩)  -- line 7
         (mbar_full[nc%2].wait @ ⟨cta,tid,[nc]⟩) ∧  -- line 14
 hb_sync (TMA_LOAD @ ⟨cta,0,[np]⟩)  -- line 8
         (mbar_full[nc%2].wait @ ⟨cta,tid,[nc]⟩)  -- line 14
```

The edges ② order the `mbar_empty[nc%2].arrive` of each consumer thread in iteration `nc` before `mbar_empty[np%2].wait` in the iteration `np` that next loads a tile into the same slot:

```lean
def mbar_empty_sync : Prop :=                     -- ②
 ∀ (cta : dim3) (tid nc np : ℕ), 128 ≤ tid ∧ nc < N ∧ np < N ∧
 nc%2 = np%2 ∧ (nc/2+1) = np/2 →
 hb_sync (mbar_empty[nc%2].arrive @ ⟨cta,tid,[nc]⟩)  -- line 17
         (mbar_empty[np%2].wait @ ⟨cta,0,[np]⟩)  -- line 6
```

The edges ③ order each consumer’s `bar_AppendKV.arrive` before the producer’s `bar_AppendKV.sync`, both after their loops:

```lean
def bar_AppendKV_sync : Prop :=                   -- ③
 ∀ (cta : dim3) (tid : ℕ), 128 ≤ tid →
 hb_sync (bar_AppendKV.arrive @ ⟨cta,tid,[]⟩)  -- line 19
         (bar_AppendKV.sync @ ⟨cta,0,[]⟩)  -- line 10
```

Given the happens-before graph, TensorLean verifies that it satisfies (1) data-race freedom, (2) termination, and (3) functional correctness against the user-provided tensor-level specifications (4) within a floating-point tolerance, as follows.

**Proving Data-Race Freedom.** Given the happens-before graph, TensorLean first verifies data-race freedom. Two distinct memory operations race when they access the same address, at least one is a write, and the happens-before relation orders them in neither direction [boehm2008foundations, WeakOrdering]. Data-race freedom lets TensorLean reason about the kernel on the happens-before graph alone: in a race-free kernel, every read returns the value of the last write to its address that happens before it.

In the `append_kv` example (Figure 5), the bug introduces a cross-CTA write–write race on `k_cache[(head+1)*80]`, the start of the next head’s key. The thread at `col=40` in the CTA of `head` writes its zero padding there (line 18, Figure 1), and the thread at `col=0` in the CTA of `head+1` writes the rotated key there. In `append_kv`’s happens-before graph (Figure 6), every edge connects two nodes of the same CTA, so neither write happens before the other. TensorLean therefore detects and reports the race between the two red nodes.

**Proving Termination.** A kernel’s PTX terminates when, under every launch, every thread exits, every loop ends, and every barrier `wait` returns. A kernel that hangs never reaches a final memory, so it would satisfy any postcondition vacuously. On the happens-before graph, TensorLean shows that each loop runs a bounded number of iterations by inferring a ranking function for each loop and proving that it strictly decreases and stays non-negative, and that each `wait` has edges from the arrivals of its phase with no cycle among the edges.

In the `append_kv` example (Figure 5), both loops end after `N` iterations (lines 5 and 13), and every wait receives the arrivals it waits for through the edges ①–③, which form no cycle. TensorLean thus proves that `append_kv` terminates, so every execution reaches a final PTX memory `mem'`, which TensorLean then checks for functional correctness below.

**Proving Functional Correctness.** Finally, TensorLean verifies the kernel’s functional correctness against the user-specified tensor-level specification. TensorLean first lowers the tensor-level specification automatically to a Hoare triple [hoare1969axiomatic] over PTX memory, with `mem` and `mem'` as the PTX memory before and after an execution of any launch of the kernel (for Figure 5’s `append_kv` here):

```lean
def append_kv_correct : Prop :=
  ∀ (input: ... × Key × ...) (state: KCache),
  let state' := spec_mut(input, state)
  { requires ∧ mem[spec_layout(state)] = state ∧ ... }
  append_kv
  { mem'[spec_layout(state)] ≈ε state' ∧
    ∀ addr ∉ spec_layout(state), mem'[addr] = mem[addr] ∧ ... }
```

It requires every execution that starts from a `mem` satisfying the precondition to end in a `mem'` satisfying the postcondition. Here, `mem[spec_layout(state)]` is the tensor that `mem` holds at the addresses that `spec_layout` assigns to `state`.

To prove that the correctness Hoare triple holds for every kernel launch and thread interleaving, TensorLean traverses the symbolic happens-before graph to compute the memory `mem'` as an expression over initial memory `mem`. It symbolically executes each thread group once and reasons about concurrent memory effects across groups with a novel push/pull model. At an `arrive`, or when an asynchronous copy completes, a group pushes the writes that happen before it, and at a `wait`, a group pulls in the writes that the matching arrives and copies push. Each read thus resolves to the last write before it, either of its own group in program order or pulled at a `wait`. For tile loops iterating over tensor dimensions or synchronizing with each other such as the producer and consumers, TensorLean automatically infers loop invariants across synchronizations so that symbolic execution treats both loops as single nodes rather than unrolling iterations.

In the `append_kv` example (Figure 5), the consumers call `apply_K_contiguous` to write to `k_cache[head*D+d]` (lines 18–20, Figure 1). Each of these writes has no write ordered after it in the happens-before graph, so `mem'` can hold its value at that address. This value is the key `k` received from the producer’s `TMA_LOAD` through happens-before edge ① (line 8, Figure 5), rotated by RoPE below `D` and zero-padded past `D`:

```lean
let kHeadDim := 96; let D := 80; let r := 80
∀ head (d: ℕ), d < kHeadDim/2 + r/2 →  -- = d: 0...88
  k_cache[head*D+d] ↦
    if d < D then rotary(k, ...)[head][d]
             else 0  -- write corruption, line 18, Figure 1
```

Given the symbolically computed `mem'`, TensorLean decomposes `append_kv_correct` into four proof goals that together imply correctness. The main goal, `final_values`, states that `mem'` holds every element of `state'`, the expected `k_cache`, within the user-specified floating-point tolerance $\varepsilon$:

```lean
def final_values : Prop :=              -- mem' as computed above
  ∀ (input: ... × Key × ...) (state: KCache),
  let state' := spec_mut(input, state)
  requires ∧ mem[spec_layout(state)] = state ∧ ... →
  mem'[spec_layout(state)] ≈ε state'
```

Here, `mem'` is the symbolic term that TensorLean computes above, and `state'` is specified as the old keys followed by the rotated `k` (lines 13–14, Figure 4). In the `append_kv` kernel, `mem'[k_cache[(head+1)*80]]` can equal `0` (the value written at `d=80` above when CTA `head` writes last), but the expected value in `state'` is the rotated key `rotary[head+1][0]` (line 13, Figure 4). TensorLean thus reports that the kernel violates its tensor-level specification over `spec_mut`, and finds the silent data corruption in `k_cache`.

Since the happens-before graph is symbolic over the CTAs, threads and iterations of every launch, TensorLean verifies data-race freedom, termination and functional correctness once, for all possible kernel launches and thread interleavings.

**Proving Correctness within Tolerance.** A kernel computes in floating point, so its results in PTX memory are rounded and cannot be exactly the same as the real values of its tensor-level specification, but are correct if they lie within a floating-point tolerance. TensorLean verifies that each of them lies within the user-specified tolerance $\varepsilon$ of its real value. Once the bug is fixed, it first proves that `mem'_ℝ`, the `mem'` computed under a real-number PTX semantics, equals `state'`:

```lean
def final_values_real : Prop := ...    -- as in final_values
  mem'ℝ[spec_layout(state)] = state'
```

Then, TensorLean bounds the round-off error of each value in `mem'` by propagating the rounding of each operation that computes it, and proves the bound within $\varepsilon$:

```lean
def final_values_fp : Prop := ...
  mem'[spec_layout(state)] ≈ε mem'ℝ[spec_layout(state)]
where ≈ε := allclose(_, _, rtol=1e-3, atol=1e-3)
```

**Table 1:** Components of a TensorLean kernel specification.

| Scope | Specification Component | Definition |
|---|---|---|
| Per Tensor Operator | `Tensor.*` | Formalized tensor operator library, built on Lean's Mathlib. |
| Per Kernel | Parameter tensors' types, shapes, names, etc. | The tensors that the kernel only reads (`input`), writes without reading their old values (`output`), and reads and overwrites (`state`, in-out), with real elements and symbolic shapes. |
| | `requires` | Precondition on `input` and `state`. |
| | `spec_math` | Mathematical computation the kernel implements, as a function from `input` and `state` to `output` tensors. |
| | `spec_mut` | In-place update of tensors, as a function from `input` and `state` to the after-execution `state'`. |
| Per Kernel Instance | `spec_layout` | Memory layout of each tensor, as a function from its elements' indices to their addresses in PTX memory. |
| | `spec_tol` | Tolerance by which each element of `output` and `state'` in memory may differ from its exact real value. |

**Verification Scope.** TensorLean verifies one kernel’s PTX at a time, for every launch of each of its instances. For synchronization, it models intra-CTA and intra-cluster mechanisms: mbarriers, named barriers, warp collectives, asynchronous copy and tensor-core wait groups, cluster-wide barriers [nvidia2026ptx], and two-CTA cluster tensor-core instructions [nvidia_blackwell]. Grid-wide synchronization across clusters [cuda-guide] is outside the scope.

## 3 Kernel Specification in TensorLean

A GPU kernel program is correct if, on every legitimate input it accepts and in every execution, it writes the same[^1] value as the operation it implements. In TensorLean, users specify this correctness as a tensor-level kernel specification.

**Motivation.** Verifying a kernel’s functional correctness requires a PTX-level specification stated directly over PTX memory. However, such a PTX-level specification is hard to write and audit, because it entangles the kernel’s functional, mathematical computation with the memory layouts of tensors, including their addresses and data types. For example, for Figure 1’s `append_kv`, which copies the key `k_smem[r...D]` to `k_cache[head][r...D]` (line 4), its correctness specification stated directly over PTX memory is:

```lean
∀ (head d : ℕ), head < H ∧ r ≤ d ∧ d < D →
  fp16(mem'[k_cache + 2*(head*D+d)]) = fp16(mem[k + 2*(head*D+d)])
```

where `mem` and `mem'` are the PTX memory before and after execution (§2). Here, `r`, `D`, and `head` are those of Figure 1 (lines 2, 5). Such a PTX-level specification does not scale to production kernels, in either the size of each specification or the number of specifications. First, within a kernel instance, it entangles the tensor computation with the memory layouts and data types of tensors, so its size grows with both. Second, across kernel instances, the same computation is duplicated for every instance that a kernel library specializes from one template. The same scalability problem holds for kernel equivalence checkers [volta, sentryward], whose reference programs must match these layouts and data types for each instance. Instead, production kernels separate the *tensor computation* from the *schedule* and *tensor layouts*[^2] [tvm, Thakkar_CUTLASS_2023], so all instances of a template share one tensor computation.

**TensorLean: Decouple Computation from Memory.** To scale specifications to production kernels, TensorLean allows developers to write a *tensor-level specification*, which it lowers into the PTX-level specification automatically. The key insight is that a kernel’s functional correctness is *extensional*[^3], i.e., it constrains only the memory before and after execution, as the PTX-level specification of `append_kv` above does. Therefore, a kernel’s correctness can be decoupled and specified as a computation over its tensors, which all instances of the kernel share, and the memory layouts of these tensors, which are specific to each instance.

In TensorLean, each tensor-level specification follows this decoupling. Table 1 defines all of its components, of which `requires`, `spec_math`, and `spec_mut` state the computation over tensors, and `spec_layout` and `spec_tol` relate these tensors to PTX memory. For example, Figure 7 shows how the specification of Figure 1’s `append_kv` decouples the tensor computation on `k_cache` from its PTX memory.

![Figure 7](figures/fig07_spec_components.png)

**Figure 7:** Components of the tensor-level specification, for Figure 1’s `append_kv` example. A tensor and the PTX memory that holds it share a color; $\varepsilon$ represents the tolerance `spec_tol`.

Figure 8 illustrates how, with this decoupling, tensor-level specifications share their components hierarchically across instances and kernels, and significantly reduce the effort to write and audit them. Across instances of the same kernel, one specification defines the tensor computation once, and specifies the memory layouts and tolerances of each instance as cases on the kernel’s parameters. For `append_kv`, `spec_layout` and `spec_tol` contain one case for each of its paged, variable-length, and contiguous instances (Figure 8, right). This sharing significantly reduces the specification effort for production kernels, because each kernel template is specialized into hundreds of instances. FlashAttention-3, for example, specializes its forward kernel into 220 instances for 8 head-dimension settings, 3 data types, and 10 combinations of optional features, such as paged KV caches and split-KV. However, these 220 instances share the same attention computation, which TensorLean specifies in only 113 lines, including its tensor definitions, with its core simplified as follows:

```lean
spec_mut  := (Tensor.cat(k_cache, Tensor.rotary(k_new, ...)),
              Tensor.cat(v_cache, v_new))
spec_math := Tensor.softmax(scale * q @ k_cache'ᵀ) @ v_cache'
...
```

Across kernels, specifications share the tensor operators of TensorLean’s library (Figure 8, left). The library defines each operator once on top of Lean’s Mathlib, and developers audit it once for all the kernels that use it.

**Lowering Tensor-Level Specification to PTX.** Given such a tensor-level specification, TensorLean automatically lowers it into the PTX-level specification, a Hoare triple [hoare1969axiomatic] over PTX memory that states the kernel’s correctness:

```lean
 1  def Correctness_PTX (kernel : PTX) : Prop :=
 2    ∀ (input : In) (state : State),
 3    let output := spec_math(input, state)
 4    let state' := spec_mut(input, state)
 5    { requires(input, state) ∧
 6      (∀ i, mem[spec_layout(input)(i)] = input[i]) ∧
 7      (∀ i, mem[spec_layout(state)(i)] = state[i]) }
 8    kernel
 9    { (∀ i, mem'[spec_layout(output)(i)] ≈ε output[i]) ∧
10      (∀ i, mem'[spec_layout(state)(i)] ≈ε state'[i]) ∧
11      (∀ addr ∉ spec_layout(output) ∪ spec_layout(state),
12         mem'[addr] = mem[addr]) }
```

The precondition (lines 5–7) assumes that `requires` holds and that the memory before execution, `mem`, holds `input` and `state` at the addresses that `spec_layout` assigns to them; it also requires valid launch dimensions, 64-bit address bounds, and non-aliasing across tensor buffers, omitted above for brevity. The postcondition (lines 9–12) requires the memory after every execution, `mem'`, to hold `output` and `state'` (lines 3–4) within `spec_tol`, and every other address unchanged. The lower half of Figure 7 shows these conditions on `append_kv`’s `state`. For example, TensorLean lowers the verification condition on `append_kv`’s `state` (line 7) to the PTX level as:

```lean
mem[spec_layout(state)(i)]
  ↦ fp16(mem[k_cache + sizeof(half)*(... + head*D + d)])
```

![Figure 8](figures/fig08_spec_sharing.png)

**Figure 8:** Tensor-level specification of Figure 1’s `append_kv` across its instances, on the `Tensor.*` library (simplified).

Here, the base address is the kernel source argument `k_cache`, whose declared type `half` determines the element size and the `fp16` decoding. TensorLean constructs such a triple for each kernel instance, and the triple is the top-level goal from which TensorLean constructs its proof goals (§4).

![Figure 9](figures/fig09_ptx_semantics.png)

**Figure 9:** Operational PTX semantics as a state machine on `append_kv`: each transition highlights the updated fields.

## 4 Compositional Kernel Verification

A production kernel runs thousands of threads. For efficiency, it combines asynchronous engines such as TMA copies and tensor core computations with warp-specialized designs that split a CTA into producer and consumer warps. All of these features involve intricate synchronization across threads, warps, and CTAs, so a single thread’s postcondition depends on interleavings with other threads. We introduce a compositional concurrency reasoning approach that first builds a happens-before graph capturing all synchronizations that order events across threads, and then reasons about each thread group locally and composes their behaviors across synchronization edges using a push/pull model. We first reason about functional correctness over the reals $\mathbb{R}$, then inductively analyze the error bound for each PTX instruction, and finally prove that the errors are within the tolerance bound.

### 4.1 Building Symbolic Happens-Before Graph

A launch runs thousands of threads that synchronize for reductions and warp specialization, creating an enormous number of interleavings where threads depend on data computed by one another. Reasoning about every interleaving of their steps directly is intractable, as the interleavings grow with the threads and loop iterations. PTX synchronization primitives restrict arbitrary interleavings and impose ordering through release and acquire barriers, inducing a happens-before relation [WeakOrdering, boehm2008foundations]. TensorLean builds this relation once, as a symbolic graph that covers every launch.

**Formalizing PTX Semantics.** To verify compiled PTX code, we formalize a small-step operational PTX semantics in Lean 4 following the PTX ISA manual 9.5 [nvidia2026ptx], covering 108 instruction families across Ampere, Hopper, and Blackwell. TensorLean reconstructs structured `if` and `loop` statements from flat branch instructions, and models integer, bit-level, and floating-point arithmetic, warp collectives, and asynchronous engines including `cp.async`, `TMA`, `wgmma`, and `tcgen05`. A machine state `mem` holds per-thread registers, global and parameter memory, shared and tensor memory, barrier states, and an `inflight` queue of pending asynchronous operations. Execution advances by interleaved small steps $\mathtt{mem} \to \mathtt{mem}'$, where either a thread or warp executes its next instruction in program order or an asynchronous engine completes a ready operation from `inflight`. The Hoare triple of §3 holds when every terminating execution from a precondition-satisfying `mem` reaches a postcondition-satisfying `mem'`.

For example, Figure 9 shows this operational state machine on `append_kv`’s TMA–mbarrier pipeline. Starting from $\mathtt{mem}_0$, the producer thread $\mathtt{t}_0$ first executes `arrive_tx` to decrement `pending` to zero and record `tx = size` ($\mathtt{mem}_1$), then issues an asynchronous `TMA` load that enqueues $\mathtt{TMA}(\ell)$ into `inflight` ($\mathtt{mem}_2$). While the load remains in flight, `phase` stays at 0, so the consumer’s `try_wait(0)` polls `phase % 2` and fails (the self-loop on $\mathtt{mem}_2$). Once the TMA engine completes $\mathtt{TMA}(\ell)$, it writes the tile to `k_smem[0]`, drains `inflight`, and clears `tx`; with both `pending` and `tx` at zero, the mbarrier advances `phase` to 1 and resets `pending` ($\mathtt{mem}_3$), allowing $\mathtt{t}_{128}$’s wait to unblock and execution to proceed toward `mem'`.

On real GPU hardware, however, memory accesses do not follow one global sequential order: a thread’s stores may remain invisible to other threads until a release–acquire barrier, and because threads and asynchronous engines such as `TMA` and `wgmma` use separate memory paths, a thread store also requires `fence.proxy.async` before an engine can observe it [nvidia2026ptx]. TensorLean captures this ordering by building a symbolic happens-before graph from the kernel’s synchronization operations and proving data-race freedom on it.

**Happens-Before Relation.** TensorLean splits a CTA’s threads into *groups* that take the same control-flow path, such as the producer and the consumers of Figure 5. In a given launch, each instruction execution is a node $\mathit{op} @ \langle \mathit{cta}, \mathit{tid}, n\rangle$, parameterized symbolically by `cta`, `tid`, and loop iteration $n$; for an asynchronous instruction, only its issue node sits in program order `po`, while its engine access is a separate node. Within a group, `po` joins each thread node to the next, continuing from iteration $n$ to $n+1$ across a loop’s back edge. Across groups and engines, synchronization edges `hb_sync` link each issue node to its engine node and each barrier arrival or engine node to the waits for its completion, leaving any access concurrent with an in-flight engine unordered with it. Each `hb_sync` edge carries PTX’s hardware ordering guarantee: barrier arrivals and `TMA` completions release prior memory writes to the acquiring waits, and engine waits ensure that prior asynchronous accesses have finished.

**Building Happens-Before Edges.** Each `hb_sync` edge pairs a releasing contribution or asynchronous completion with a matching acquiring wait on the same per-CTA (or cluster) synchronization object. Because kernels reuse the same barrier or engine queue repeatedly across prologues and loops whose groups may run at different pipeline offsets or rates, we index each reuse sequentially as $0, 1, 2, \ldots$ and call this index an operation’s *occurrence*: a release and an acquire on the same object synchronize at runtime when their occurrences match. PTX instructions name only the synchronization object, not this occurrence index. Within each thread group, however, each thread executes its operations in program order, so an operation’s occurrence is determined by the thread’s prior operations on that object. TensorLean therefore computes each instance’s occurrence by statically counting prior operations along `po` on the synchronization object, with one rule for each synchronization mechanism.

*Mbarrier arrivals.* Modern GPU kernels use mbarriers to synchronize warp-specialized producer and consumer groups across pipeline stages. Each mbarrier $b$ progresses through sequential *phases* $0, 1, 2, \ldots$ while exposing only its current phase’s *parity* ($\mathit{phase} \bmod 2$), which starts at $0$ and flips between $0$ and $1$ once all expected arrivals and `expect_tx` bytes for the phase are delivered. A `wait`$(q)$ blocks while $b$’s current parity equals $q$ and returns once it differs: at initialization (parity $0$), `wait`$(0)$ blocks until phase $0$ completes, whereas `wait`$(1)$ sees parity $0 \ne 1$ and returns immediately. When each thread in a group contributes $a_b$ arrivals per phase, TensorLean computes an arrival’s phase from prior arrivals in program order; on $b$, a thread’s first wait $w_1$ targets phase $0$ when $q(w_1)=0$ (or returns immediately at $-1$ when $q(w_1)=1$, matching no arrival), and each later wait advances one phase whenever its parity $q$ flips from the previous wait:

$$\begin{aligned}
\mathit{occ}^{\mathit{arrive}}_b(e) &= \textstyle\lfloor \sum_{e' \prec_{\mathit{po}} e} 1[e' \text{ arrives on } b] \,/\, a_b \rfloor,\\
\mathit{occ}^{\mathit{wait}}_b(w) &= -q(w_1) + \textstyle\sum_{w_1 \,\prec_{\mathit{po}}\, w' \,\preceq_{\mathit{po}}\, w} 1[w' \text{ flips parity on } b].
\end{aligned}$$

Under PTX, only non-relaxed mbarrier operations order memory: each releasing arrival happens before every acquiring wait for its phase:

```lean
def mbar_arrive_sync : Prop := ∀ (b : Barrier) (e w : Node),
  e.op = .arrive b ∧ w.op = .wait b ∧
  occ_arrive b e = occ_wait b w → hb_sync e w
```

*TMA loads.* An asynchronous TMA load tracks its completion on an mbarrier $b$, which advances a phase only after receiving all $x_b$ transaction bytes declared by `expect_tx` for that thread. TensorLean therefore computes the phase in which a TMA load $e$ completes by summing the delivered bytes $\mathit{bytes}_b(e')$ of prior TMA loads on $b$:

$$\mathit{occ}^{\mathit{tma}}_b(e) = \textstyle\lfloor \sum_{e' \prec_{\mathit{po}} e} \mathit{bytes}_b(e') \,/\, x_b \rfloor.$$

Intuitively, $\mathit{occ}^{\mathit{tma}}_b(e)$ counts how many $x_b$-byte phases the thread’s prior TMA loads fill, identifying the phase in which $e$ completes. Once it completes, $e$ releases the loaded tile to every acquiring wait for that phase:

```lean
def mbar_tma_sync : Prop := ∀ (b : Barrier) (e w : Node),
  e.op = .tma b ∧ w.op = .wait b ∧
  occ_tma b e = occ_wait b w → hb_sync e w
```

*Warpgroup MMAs.* Asynchronous Tensor Core operations (`wgmma`) synchronize through a per-warpgroup commit queue rather than a barrier: `wgmma.commit_group` (`.commitGroup` $g$) seals prior uncommitted `wgmma` instructions into the next $0$-indexed group, and `wgmma.wait_group` $N$ blocks until at most the $N$ newest committed groups remain pending. TensorLean therefore tracks each committed `wgmma` $e$ by the commit nodes preceding it and each wait $w$ by the oldest group allowed to remain pending:

$$\begin{aligned}
\mathit{occ}^{\mathit{mma}}_g(e) &= \textstyle\sum_{e' \prec_{\mathit{po}} e} 1[e'.\mathtt{op} = \mathtt{.commitGroup}\ g],\\
\mathit{occ}^{\mathit{wg}}_g(w) &= \textstyle\sum_{e' \prec_{\mathit{po}} w} 1[e'.\mathtt{op} = \mathtt{.commitGroup}\ g] - N.
\end{aligned}$$

Intuitively, a `wgmma` must finish before a `wait_group` $N$ whenever more than $N$ commits separate them, placing its group index strictly below the wait’s cutoff. Completing a committed `wgmma` thus releases its results to every acquiring `wait_group` whose cutoff exceeds its group:

```lean
def wgmma_sync : Prop := ∀ (g : Warpgroup) (e w : Node),
  e.op = .mma g ∧ w.op = .waitGroup g ∧
  occ_mma g e < occ_wg g w → hb_sync e w
```

TensorLean models named barriers (`bar.arrive`/`sync`), cluster barriers, and `tcgen05` queues analogously; the happens-before relation `hb` is the transitive closure of program order and these edges:

```lean
inductive hb : Node → Node → Prop
  | po    {src dst : Node} : po src dst → hb src dst
  | sync  {src dst : Node} : hb_sync src dst → hb src dst
  | trans {src mid dst : Node} :
      hb src mid → hb mid dst → hb src dst
```

Because threads and engines use separate memory paths, a thread store also requires `fence.proxy.async` along its `hb` path to an engine access:

```lean
def hb_fence (w e : Node) : Prop :=
  w.thread_write ∧ e.async →
    ∃ f, f.op = .fence_proxy_async ∧ hb w f ∧ hb f e
```

*Inferring Occurrence Closed Forms.* Inside a loop with a symbolic trip count, TensorLean cannot count prior operations by unrolling. Because synchronization guards and barrier indices depend only on local control registers, TensorLean uses the loop invariants of §5.1 to express the count accumulated before iteration $n$ as a closed form in $n$: when a $p$-stage pipeline cycles through barriers `b[i%p]` every $p$ iterations, the $n$ prior iterations complete $\lfloor n/p \rfloor$ full cycles across all $p$ barriers plus one extra pass over the first $n \bmod p$ barriers. An instruction’s total occurrence then sums the counts along program order up to it: sequential regions add their counts, branches select the taken side under their guard, completed loops plug in their trip count, and an operation inside iteration $n$ adds the count before iteration $n$ plus any operations before it in the body. Equating a release’s closed-form occurrence in iteration $k'$ with a wait’s in iteration $k$ solves the releasing iteration $k' = f(k)$ in terms of $k$.

In Figure 5, the producer cycles through `mbar_full[np%2]` with period $p = 2$, so before iteration `np`, slot `np%2` has $\lfloor \mathtt{np}/2 \rfloor$ arrivals; with $a_b = 1$ and no prior arrivals in the body, iteration `np`’s arrival and TMA completion have phase $\lfloor \mathtt{np}/2 \rfloor$. The consumers’ wait in iteration `nc` targets phase $\lfloor \mathtt{nc}/2 \rfloor$ of slot `nc%2`, so matching slots and phases gives $\mathtt{np} = \mathtt{nc}$ at ①. Likewise, the producer’s first wait on each `mbar_empty[np%2]` passes parity 1, so its waits target phase $\lfloor \mathtt{np}/2 \rfloor - 1$, matching the consumers’ arrival in phase $\lfloor \mathtt{nc}/2 \rfloor$ at $\mathtt{nc} = \mathtt{np} - 2$ for ②.

**Soundness of Happens-Before Relation.** The soundness of the happens-before relation depends on every execution using barriers and completing phases as expected. To ensure this, TensorLean checks seven well-formedness conditions that fix each group’s arrivals and expected bytes per phase or round (supporting multiple arrivals per thread) and order phases across groups. Four conditions concern per-group counts and are checked statically before building the edges:

1.  *Uniform*: within each thread group, every synchronization instruction’s guards, arguments, and enclosing loops’ trip counts are *CTA-uniform*, depending only on CTA-wide values so every thread in the group takes the same value.

2.  *Parity*: each wait tests its phase’s parity, at most one phase past its group’s previous wait on the mbarrier.

3.  *Exact-Arrivals*: in every phase or round, each thread in a contributing group arrives $a_b$ times, and all participating threads’ arrivals sum to the barrier’s expected count.

4.  *Exact-Bytes*: in every phase, each contributing group announces its expected bytes $x_b$ no later than its arrivals, and the groups’ TMA loads deliver the announced bytes.

The remaining three are cross-group ordering conditions that rely on synchronization edges, such as `bar.sync` after `mbarrier.init` or `mbar_empty` ordering a wait on `mbar_full` before its next phase, and are proved on the built graph:

5.  *In-Order*: every contribution to phase (or round) $J$ happens before every contribution to $J+1$.

6.  *NotLapped*: every wait for phase (or round) $J$ happens before some contribution to $J+1$, if $J+1$ completes.

7.  *Init*: each mbarrier lifetime is initialized once, by one thread, before every use, and any re-initialization follows an `mbarrier.inval` ordered after every prior use.

Condition (1) gives each group one count of occurrences: if its threads evaluated a guard or a trip count differently, they would execute different numbers of synchronizations, and counting them in program order would no longer pair them. When a loop’s trip count depends on runtime values such as a dynamic tile scheduler, developer assertions in §5.2 prove that all participating groups still execute the same sequence of iterations, preserving *Uniform*. Conditions (2)–(7) ensure that barriers are not misused and follow the PTX manual and CUDA Programming Guide [nvidia2026ptx, cuda-guide]: in particular, *In-Order* keeps an early arrival for phase (or round) $J+1$ from completing $J$, and *NotLapped* keeps $J+1$ from completing before a wait for $J$ completes. We prove in Lean by induction on execution steps that these conditions make the symbolic happens-before graph sound:

**Theorem 1 (Happens-Before Graph Soundness).** Assume that a kernel $\mathcal{K}$ satisfies conditions (1)–(7). Then every execution of $\mathcal{K}$ respects the static happens-before graph `hb`: each barrier wait tests its counted phase without being lapped, and no operation executes until all operations preceding it in `hb` have completed.

The graph is also complete: every releasing contribution and acquiring wait in the same phase or round are connected.

**Proving Data-Race Freedom.** With the sound happens-before graph `hb`, TensorLean proves data-race freedom to complete the weak-memory reduction. Two distinct memory operations conflict when they access the same byte and at least one is a write; they *race* when neither precedes the other under `hb` and `hb_fence`:

```lean
def race (node₁ node₂ : Node) : Prop := node₁ ≠ node₂ ∧
  (node₁.write ∨ node₂.write) ∧ node₁.addr = node₂.addr ∧
  ¬ (hb node₁ node₂ ∧ hb_fence node₁ node₂) ∧
  ¬ (hb node₂ node₁ ∧ hb_fence node₂ node₁)
```

For every unordered write–read or write–write pair, TensorLean queries an SMT solver to prove their addresses disjoint across all CTAs, threads, and loop iterations.

To prove soundness on hardware, we formalize the PTX weak memory model in Lean 4, extending Lustig et al. [ptxmcm] with cluster scope, `mbarrier`s, and asynchronous engine memory paths per PTX 9.5 [nvidia2026ptx]. Given the memory accesses and synchronizations of an execution, the model captures out-of-order execution and non-coherent caches across threads, CTAs, and engines by defining which store each load may legally read and how stores overwrite each byte. Without synchronization, stores may become visible in different orders and a load can read any concurrent store; along paths synchronized by scoped barriers, release–acquire operations, or `fence.proxy.async`, later stores must overwrite earlier ones and no load reads an overwritten store or one ordered after it. Over this model, we prove:

**Theorem 2 (Weak-Memory Reduction).** Assume that the happens-before graph `hb` of a kernel $\mathcal{K}$ is sound and acyclic, and $\mathcal{K}$ is data-race free. Then for every execution of $\mathcal{K}$ on the PTX weak memory model, there exists a sequentially consistent execution of $\mathcal{K}$ in our operational PTX semantics that reaches the same final memory.

We prove Theorem 2 by constructing an equivalent sequentially consistent (SC) trace $L$ from any weak-memory execution. When `hb` is sound (Theorem 1) and acyclic (§4.2), runtime synchronizations follow `hb`; together with data-race freedom, every conflicting pair of accesses to the same byte is synchronized along `hb`, so stores to that byte take effect strictly in `hb` order and every load $r$ must read the unique latest store preceding $r$ in `hb`. Topologically sorting all threads’ and engines’ operations along `hb` then yields a single global step sequence $L$ in our operational semantics: in $L$, earlier `hb` stores to that byte precede that latest store, later ones follow $r$, and accesses to different bytes commute. Replaying $L$ from initial memory therefore gives every load the same value and reaches the same final memory, so any postcondition proved in our operational semantics holds on GPU hardware.

### 4.2 Verifying Termination

Checking final memory values only shows correctness once a kernel finishes: if a kernel hangs on the GPU, it never reaches a final state or produces its output. TensorLean therefore proves that every thread eventually finishes. Termination is a *liveness property* that must rule out infinite executions. TensorLean reduces reasoning over infinite executions to a safety property using a *ranking function*: a map from states to natural numbers, $\mathit{rank}(s) \ge 0$, that strictly decreases on each progress step, $\mathit{rank}(s') < \mathit{rank}(s)$ [cook2007good, yao2024lvr]. Since natural numbers cannot decrease forever, an execution can take only finitely many such steps.

Even so, directly defining and proving one ranking function across thousands of interleaved threads and asynchronous operations is difficult. TensorLean therefore splits non-termination along the two ways a thread can run forever: inside a loop that never exits, or at a synchronization `wait` that never returns. TensorLean first bounds each loop with a loop ranking function to construct a ranking function for the whole kernel, and then proves on the happens-before graph `hb` that no `wait` blocks forever.

**Loop and Kernel Ranking Functions.** For most tile loops, TensorLean automatically infers the closed-form counter $i_n = i_0 + n \cdot s$ at iteration $n$ and the bound $B$ via the loop-invariant analysis of §5.1, giving the loop’s ranking function as the iterations remaining:

$$\mathit{rank}_{\mathit{loop}}(n, \mathit{args}) = \max\bigl(0,\, \lceil (B - i_n)/s \rceil\bigr).$$

For non-tile loops such as binary search or dynamic scheduling, TensorLean uses user-provided ranking functions. TensorLean then queries the SMT solver to verify across all valid launches that $\mathit{rank}_{\mathit{loop}}(n,\mathit{args}) \ge 0$ and $\mathit{rank}_{\mathit{loop}}(n{+}1,\mathit{args}) < \mathit{rank}_{\mathit{loop}}(n,\mathit{args})$ whenever the loop condition holds.

From $\mathit{rank}_{\mathit{loop}}$, TensorLean defines the remaining work of the whole kernel in state `mem` across all threads $t$ and pending asynchronous operations in `mem.inflight`:

$$\mathit{rank}_{\mathit{kernel}}(\mathtt{mem}) = 2 \textstyle\sum_t \mathit{remain}_t(\mathtt{mem}) + |\mathtt{mem}.\mathtt{inflight}|,$$

where $\mathit{remain}_t(\mathtt{mem})$ counts the instructions thread $t$ still has to run, using $\mathit{rank}_{\mathit{loop}}$ for remaining loop iterations and counting each `wait` as one instruction; weighting thread steps by 2 ensures that issuing an operation into `inflight` still lowers the sum. Every thread step and every completion from `inflight` strictly lowers $\mathit{rank}_{\mathit{kernel}}$, except a `try_wait` that finds its phase incomplete and leaves `mem` unchanged. Within a CTA, co-resident warps and independent thread scheduling [nvidia2026ptx] provide fair progress across enabled threads and `inflight`, so the kernel can run forever only if every unfinished thread is stuck at a wait whose occurrence never completes.

**Deadlock Freedom.** A thread waits on other threads or engines at an mbarrier `wait`, a named-barrier `bar.sync`, a warp-level `sync`, or a `wgmma.wait_group`. Under *Uniform*, threads in a group take the same path and engines eventually complete committed `wgmma` groups, so only mbarrier `wait`, `bar.sync`, and warp-level `sync` across split warps can block across groups. Such a wait can fail to return in two ways. First, a contributing group may finish early and never reach the phase or round the wait needs. Suppose the producer loop in Figure 5 ran while `np < N-1` instead of `np < N` (line 5), one iteration fewer than the consumers. Every phase the producer enters still gets its expected arrivals and bytes, satisfying *Exact-Arrivals* and *Exact-Bytes*, yet at `nc = N-1` the consumers’ wait on `mbar_full[(N-1)%2]` (line 14) targets a phase the producer never enters.

Second, threads may wait on each other in a cycle: a group that should contribute to a wait is itself blocked at an earlier wait that depends, through other threads, on the first wait returning; this is known as deadlock. On the happens-before graph `hb`, TensorLean rules out both cases with two conditions, *Fed* and *NoCycle*:

```lean
def Fed : Prop := ∀ (b : Barrier) (w : Node) (g : Group),
  w.op = .wait b ∧ 0 ≤ occ b w ∧
  contributes g b → ∃ (e : Node), e ∈ g ∧ hb_sync e w

def NoCycle : Prop := ∀ (n : Node), ¬ hb n n
```

*Fed* requires every group $g$ that contributes to $b$ through arrivals, TMA loads, or named or warp barriers to have an `hb_sync` edge into each wait $w$ with $\mathit{occ}_b(w) \ge 0$, because $\mathit{occ}_b(w) = -1$ is an initial `wait`$(1)$ that returns immediately and needs no contribution; by *Exact-Arrivals* and *Exact-Bytes*, once $g$ contributes to that phase at all, it supplies all of its arrivals and bytes for that phase. *NoCycle* requires `hb` to be acyclic, so no wait blocks on itself through other threads.

Together, these conditions ensure that some thread can always lower $\mathit{rank}_{\mathit{kernel}}$. Once pending operations in `inflight` complete, each unfinished thread stands at its next node; by *NoCycle*, at least one of these finitely many nodes $i$ is not preceded in `hb` by any other unfinished thread’s node. If $i$ is a wait, *Fed*, *Exact-Arrivals*, and *Exact-Bytes* ensure that all contributions to its phase or round have `hb_sync` edges into $i$ and have already completed, while Theorem 1 ensures the phase has not been lapped, so $i$ can return. We prove this termination theorem in Lean against the semantics of §4.1:

**Theorem 3 (Termination).** Assume that the happens-before graph of a kernel $\mathcal{K}$ is sound and each loop of $\mathcal{K}$ has a valid ranking function $\mathit{rank}_{\mathit{loop}}$. If *Fed* and *NoCycle* hold, then every execution of $\mathcal{K}$ under a fair scheduler terminates with all threads finished.

Together, Theorems 1 and 3 establish *well-synchronization* as defined by Weft [weft], generalized to symbolic launches and loop bounds. Theorem 1 ensures that in every execution, each barrier arrival, asynchronous transfer, and wait belongs to the same phase or round and reuses physical barriers without being overwritten early. *Fed* and *NoCycle* further ensure that every waited phase receives all its contributions and returns without deadlock.

**Checking *Fed* and *NoCycle*.** Using the closed forms of §4.1, TensorLean checks *Fed* directly via the SMT solver. For a wait operation $w$ on barrier $b$ (possibly indexed by $n$) inside a loop of $N = \mathit{rank}_{\mathit{loop}}(0, \mathit{args})$ iterations, its instance $w@\langle\mathit{cta},\mathit{tid},n\rangle$ in iteration $n$ needs occurrence $\mathit{occ}_b\bigl(w@\langle\mathit{cta},\mathit{tid},n\rangle\bigr)$, while each contributing group $g$ supplies $\mathit{total\_occ}_b(g)$ phases or rounds over its whole run, computed by summing §4.1’s counts and plugging each loop’s trip count into its closed form. Group $g$ feeds $w@\langle\mathit{cta},\mathit{tid},n\rangle$ whenever $\mathit{occ}_b\bigl(w@\langle\mathit{cta},\mathit{tid},n\rangle\bigr) < \mathit{total\_occ}_b(g)$, so TensorLean proves:

$$\begin{aligned}
\forall \mathit{args}, \mathit{cta}, \mathit{tid}, n.\;
& 0 \le n < N \wedge 0 \le \mathit{occ}_b\bigl(w@\langle\mathit{cta},\mathit{tid},n\rangle\bigr) \\
& \Rightarrow \mathit{occ}_b\bigl(w@\langle\mathit{cta},\mathit{tid},n\rangle\bigr) < \mathit{total\_occ}_b(g).
\end{aligned}$$

This ensures that a wait node’s occurrence is always between $0$ and $\mathit{total\_occ}_b(g) - 1$, meaning it receives a contribution from $g$ in every iteration $n$. In Figure 5, when the producer runs all $\mathtt{N}$ iterations, every consumer iteration $\mathtt{nc} < \mathtt{N}$ is fed; if the producer instead stops after $\mathtt{N}-1$ iterations, the barrier slot at $\mathtt{nc} = \mathtt{N}-1$ is one phase short, violating $\mathit{occ}_b\bigl(w@\langle\mathit{cta},\mathit{tid},\mathtt{nc}\rangle\bigr) < \mathit{total\_occ}_b(p)$.

![Figure 10](figures/fig10_nocycle_rank.png)

**Figure 10:** Proving *NoCycle* on `append_kv`: each loop-body operation receives a fixed offset $\mathit{offset}(\mathit{op})$ (top); combining it with $\mathit{rank}_{\mathit{loop}}$ yields a node ranking function $\mathit{rank}_{\mathit{node}} \ge 0$ (bottom) that strictly decreases along every `po` and `hb_sync` edge across arbitrary symbolic $N$.

Second, to check *NoCycle* without unrolling, TensorLean extends $\mathit{rank}_{\mathit{loop}}$ to a node ranking function $\mathit{rank}_{\mathit{node}}(u) \ge 0$ over nodes $u = \mathit{op}@\langle\mathit{cta},\mathit{tid},n\rangle$, and checks that every `po` and `hb_sync` edge strictly lowers it (Figure 10):

$$\forall \mathit{args}, u, v.\ \mathtt{po}(u, v) \vee \mathtt{hb\_sync}(u, v) \Rightarrow \mathit{rank}_{\mathit{node}}(v) < \mathit{rank}_{\mathit{node}}(u).$$

Because $\mathit{rank}_{\mathit{node}}$ strictly decreases along every edge, no path in `hb` can return to the same node $u$, proving *NoCycle* for all symbolic trip counts. Concretely, TensorLean orders code outside loops in program order, and inside synchronizing loops defines:

$$\mathit{rank}_{\mathit{node}}\bigl(\mathit{op}@\langle\mathit{cta},\mathit{tid},n\rangle\bigr) = M \cdot \mathit{rank}_{\mathit{loop}}(n, \mathit{args}) + \mathit{offset}(\mathit{op}),$$

where $\mathit{offset}(\mathit{op}) \ge 0$ is a fixed integer ordering synchronization operations within an iteration, $M$ equals the number of such operations plus $1$, and coupled loops advancing at different rates scale $\mathit{rank}_{\mathit{loop}}$ by their per-iteration rate. Each symbolic edge from iteration $n$ to $n'$ then reduces to a linear difference constraint on the finite set of offsets $\mathit{offset}(\mathit{op})$: in `append_kv` (Figure 10), where $\mathit{rank}_{\mathit{loop}}(n, \mathit{args}) = \mathtt{N} - n$ and $M = 5 + 1 = 6$, same-iteration `po` edges and ① ($n' = n$) require $\mathit{offset}(v) < \mathit{offset}(u)$, while loop back-edges ($n' = n+1$) and ② ($n' = n+2$) lower $\mathit{rank}_{\mathit{loop}}$ by 1 and 2, lowering $\mathit{rank}_{\mathit{node}}$ by $M{-}1$ and $2M{-}4$. Solving this finite system of difference constraints proves *NoCycle* across every launch; if none exists, the conflicting edges pinpoint a deadlock cycle.

### 4.3 Verifying Functional Correctness

To prove the kernel’s functional correctness in floating point, TensorLean first verifies over exact reals $\mathbb{R}$ that from any initial memory satisfying `requires`, the kernel reads only valid input tensors, writes the exact output tensors defined by the tensor specification under `spec_layout`, and leaves all other memory unchanged. We then discuss floating-point error bound analysis in §4.4.

TensorLean verifies functional correctness in two stages. First, it computes the symbolic final memory compositionally across thread groups and loops, exchanging writes at synchronization edges through a push/pull model and summarizing synchronizing loops with contextual invariants. Second, it resolves these byte-level memory accesses back to tensor coordinates via `spec_layout` and proves that the computed values equal the specification through e-graph anti-unification, algebraic rewriting, and SMT solving.

**Symbolic Execution with the Push/Pull Model.** Data-race freedom and the release–acquire ordering in `hb` follow a memory-ownership discipline: between synchronizations, no other thread can modify any cell a thread accesses, so each thread holds exclusive ownership of the shared memory cells it writes and sees stable values on the cells it reads, with ownership transferring only across `hb_sync` edges. Inspired by push/pull semantics [gu2016certikos, gu2018ccal], TensorLean gives each symbolic thread group a separate local memory view and executes it sequentially between synchronizations, logging its local events while pulling events from other groups across synchronization edges. At each `hb_sync` edge, a releasing source performs a **push**, transferring ownership of its modified cells by publishing the writes accumulated in its view, and a later acquiring destination performs a **pull**, importing the writes published by matching pushes before execution continues. In `append_kv`, the producer’s releasing `arrive` and `TMA` completion **push** the loaded tile writes to `k_smem`, and the consumers’ acquiring `wait` **pulls** them before reading `k_smem`. Because `bar.sync` is both release and acquire, it acts as a **push** followed by a **pull**: each thread pushes the tile slice it loaded into shared memory and pulls the full tile written by the CTA.

![Figure 11](figures/fig11_symbolic_execution.png)

**Figure 11:** Proving functional correctness against specification `C = A @ B`: ① symbolic execution (`f_sym`) runs each thread group over `hb` to collect memory writes $[a \mapsto v]$; ② `spec_layout` maps address $a$ to tensor coordinates $(r, c)$; ③ selects the last write `w` to $a$ in `hb`; and ④ proves $v = \mathtt{C}[r][c]$ over $\mathbb{R}$.

**Symbolic Execution on a Thread Group.** TensorLean starts with all threads in one symbolic group and splits a group whenever a branch condition depends on `cta` or `tid`, such as separating producer thread `tid == 0` from consumer threads `tid >= 128` in `append_kv`. TensorLean then symbolically executes each group once, keeping `cta` and `tid` symbolic and summarizing each loop with a closed-form loop invariant (§5.1). Each run maintains a symbolic state that keeps track of the kernel’s fixed parameters, the group’s guard (e.g., `tid >= 128`) and regular path conditions, and the symbolic memory expression `mem`.

To represent each group’s view of `mem`, the symbolic execution first records an *event log* in program order: starting from the initial `mem`, each store appends a write `w` with its execution guard, symbolic address `w.addr`, and symbolic value `w.val` depending on $\theta = \langle \mathtt{cta}, \mathtt{tid}, n \rangle$. Each load appends a read event. As shown in Figure 11 ①, we model symbolic execution as a function `f_sym` that executes the event log symbolically. Executing a thread group such as `tid < 128` produces $\mathtt{mem}[a' \mapsto v'][a \mapsto v]$ with its writes applied in order, where $a$ and $v$ denote the address and value of `w`. Cross-group synchronizations along `hb_sync` become push and pull events: a push publishes the group’s prior events, and a pull queries an oracle for external events that happen before it.

**Composition with Contextual Events.** At a cross-group synchronization node, symbolic execution pulls updates from other thread groups that happen before it. Suppose the threads are partitioned into disjoint groups $D = g_1 \uplus \cdots \uplus g_m$ defined by thread guards, such as `tid == 0` and `tid >= 128` in `append_kv`. We write $g$ for any group $g_i$, and write $x \in g$ when event $x$ runs on $g$. At each pull $p \in g$, we model an *oracle* that collects all external writes that happen before $p$:

$$\mathit{Oracle}_g(p) := \{\, w \notin g \mid w \prec_{\mathit{hb}} p \,\}.$$

These writes come from external pushes $e \notin g$ with $e \prec_{\mathit{hb}} p$. When two groups do not wait on each other in loops, synchronization between groups has no cycle. TensorLean can then run the groups one after another in `hb` order: at each pull $p \in g$, it queries $\mathit{Oracle}_g(p)$ and replays those external writes onto the symbolic `mem` expression at $p$. In a race-free kernel, `hb` orders all writes to the same address, so each address takes its latest write in `hb` and every valid replay order gives the same symbolic memory.

**Composition with Contextual Invariants.** Direct event replay does not work when two groups wait on each other inside loops. For example, in `append_kv` shown in Figure 12, consumers wait on the producer at ① while the producer waits on consumers at ② across `N` symbolic iterations, so neither group can finish first and TensorLean cannot unroll `N`. TensorLean therefore composes synchronizing loops in two steps: first exchanging per-iteration events on one symbolic iteration to decouple each loop body, and then folding all `N` iterations into a closed-form contextual invariant.

![Figure 12](figures/fig12_global_view.png)

**Figure 12:** Composing synchronization loops in `append_kv`: per-iteration events (top) and folded loop invariants (bottom). The → *push* arrows publish a group’s events or invariant into the global view, → *pull* arrows import preceding external writes or invariants into a waiting group, and the ⇢ *pull (drop)* arrow drops writes to disjoint memory regions unused by the pulling loop (keeping `k_cache` in the global view until ③).

Figure 12 illustrates both steps on `append_kv`. In the top half, producer iteration `np` writes `k_smem[np%2]` via `TMA_LOAD` and pushes $\mathtt{k\_smem}[\mathtt{np}\%2] \mapsto \mathtt{k}[\mathtt{np}]$ into the global view at ①; where $\mathtt{np} = \mathtt{nc}$, consumer iteration `nc` pulls that write at `mbar_full[nc%2].wait`, reads $v \leftarrow \mathtt{k\_smem}[\mathtt{nc}\%2]$, writes $\mathtt{k\_cache}[\mathtt{nc}] \mapsto \mathit{rope}(v)$, and pushes both events into the global view at `mbar_empty[nc%2].arrive` ②, ordering the write to `k_smem`, its read $v = \mathtt{k}[\mathtt{nc}]$, and the write to `k_cache`. At ②, producer iteration $\mathtt{np}+2$ waits on `mbar_empty[(np+2)%2]`: ordering after the read returns ownership of `k_smem[np%2]` for the producer to overwrite, while the producer’s pull safely drops `k_cache[nc]` because its loop never reads `k_cache`, leaving those writes in the global view until ③. In this way, each thread group executes locally over the memory it owns, reducing each loop iteration to a single-group update without entangled conditions from other threads: $\mathtt{mem}_{\mathtt{np}+1} = \mathtt{mem}_{\mathtt{np}}[\mathtt{k\_smem}[\mathtt{np}\%2] \mapsto \mathtt{k}[\mathtt{np}]]$ and $\mathtt{mem}_{\mathtt{nc}+1} = \mathtt{mem}_{\mathtt{nc}}[\mathtt{k\_cache}[\mathtt{nc}] \mapsto \mathit{rope}(\mathtt{k}[\mathtt{nc}])]$, from which TensorLean infers both invariants:

```lean
def Inv_p(np) : Prop :=
  ∀ j ∈ [max(0, np-2), np), k_smem[j%2] = k[j]
def Inv_c(nc) : Prop := ∀ j < nc, k_cache[j] = rope(k[j])
```

In the bottom half of Figure 12, TensorLean folds the producer and consumer loops into single nodes summarized by their invariants `Inv_p(N)` and `Inv_c(N)`: after the loops, the consumers push `Inv_c(N)` at `bar_AppendKV.arrive`, and the producer pulls `Inv_c(N)` at `bar_AppendKV.sync` ③ before calling `attention(k_cache)`.

To unify pulling and pushing both events and invariants, TensorLean captures push/pull synchronization as a *rely–guarantee interface* $I_g = (R_g, G_g)$ over the `hb`-ordered event log without user annotations: each push $e \in g$ establishes a *guarantee* $G_g(e)$ specifying the write events or folded invariant $\mathit{Inv}_g(\mathtt{N})$ in §5.1 that $g$ appends up to $e$, and each pull $p \in g$ assumes a *rely* $R_g(p)$ on the external events preceding $p$. Because each pull acquires ownership of a shared memory region, $R_g(p)$ restricts those preceding events to the region $g$ accesses in this round, safely dropping disjoint regions that do not interfere with $g$ in this round.

We then formalize the correctness of the push/pull model and show that composing the thread groups ensures that all cells written by all threads match the specification. We define $[\![\,\mathcal{K}\,]\!]_{g}$ for the local symbolic runs of group $g$ on kernel $\mathcal{K}$: at each pull $p$, $g$ reconstructs $\mathtt{mem}_p$ by symbolically executing its own event log together with the external events pulled at $p$ in `hb` order, and then executes $g$’s instructions up to the next push $e$. Group $g$ satisfies $I_g$, written $[\![\,\mathcal{K}\,]\!]_{g} \models I_g$, when on every run in $[\![\,\mathcal{K}\,]\!]_{g}$, assuming the relies at all preceding pulls implies the guarantee at each push:

$$\forall e \in g.\ \Bigl(\textstyle\bigwedge_{p \in g,\, p \prec_{\mathit{hb}} e} R_g(p)\Bigr) \Rightarrow G_g(e).$$

With symbolic `cta` and `tid`, TensorLean’s symbolic execution and loop folding on each group $g$ directly establish $[\![\,\mathcal{K}\,]\!]_{g} \models I_g$. Across the partition $D = g_1 \uplus \cdots \uplus g_m$, interfaces $I_{g_1}, \ldots, I_{g_m}$ are *compatible* when at every pull $p \in g_i$, its rely follows from the preceding guarantees of other groups:

$$\dfrac{
  \forall i,\, \forall p \in g_i,\ \Bigl(\textstyle\bigwedge_{j \ne i,\, e \in g_j,\, e \prec_{\mathit{hb}} p} G_{g_j}(e)\Bigr) \Rightarrow R_{g_i}(p)
}{\mathrm{compat}(I_{g_1}, \ldots, I_{g_m})}$$

Because TensorLean obtains $R_{g_i}(p)$ from those preceding external guarantees by dropping disjoint regions that $g_i$ never reads after the pull and before the next push or the end, compatibility holds by construction. Together, local satisfaction and compatibility compose across all groups of the kernel:

**Theorem 4 (Composition).** Assume that kernel $\mathcal{K}$ is data-race free, terminates (Theorem 3), and has a sound, acyclic happens-before graph `hb`. With $I_D = (\mathit{true}, G_D)$, where the full kernel $D$ has no external pulls and $G_D(e) = G_{g_i}(e)$ for $e \in g_i$,

$$\dfrac{
  [\![\,\mathcal{K}\,]\!]_{g_1} \models I_{g_1} \ \cdots\ [\![\,\mathcal{K}\,]\!]_{g_m} \models I_{g_m} \qquad
  \mathrm{compat}(I_{g_1}, \ldots, I_{g_m})
}{[\![\,\mathcal{K}\,]\!]_{D} \models I_D}$$

Because `hb` is acyclic across runtime instances, Theorem 4 follows by induction along $\prec_{\mathit{hb}}$: at each pull $p \in g_i$, every preceding push $e \prec_{\mathit{hb}} p$ has already established $G_{g_j}(e)$ on the append-only event log, compatibility gives $R_{g_i}(p)$, and since $\mathcal{K}$ is race-free, replaying $p$’s pulled events along `hb` reconstructs $\mathtt{mem}_p$ on $g_i$’s accessed region. The theorem ensures that each thread group soundly executes locally while pulling events from other threads and that their final postconditions can be soundly composed together.

**Resolving Events to Tensor Space.** Once symbolic execution produces the final memory updates, TensorLean checks them against the tensor specification (Figure 11): ② For each write `w` at instance $\theta$, TensorLean finds the output element $(r, c)$ of `C` it targets by solving `spec_layout(C)`$(r, c) =$ `w.addr` $\theta$. The equation is directly formulated as a fact in the SMT query. ③ TensorLean simplifies the final symbolic expression for `mem` by keeping only the last write to each address in `hb`. ④ For each last write with value $\mathit{val}$ (a term over initial memory cells, mapped by the precondition to elements of `A` and `B`), TensorLean proves $\mathit{val} = \mathtt{C}[r][c]$ over $\mathbb{R}$.

Checking values at written cells alone is not enough: a kernel might write outside the output tensor, miss some output elements, or read out-of-bounds inputs. TensorLean therefore also proves memory safety conditions:

```lean
lemma writes_in_outputs : Prop :=
  ∀ (w : Write) (θ : Instance), w.guard θ →
    ∃ (T : Tensor) (i : Index), T ∈ outputs ∧
      i ∈ T.shape ∧ spec_layout T i = w.addr θ
lemma outputs_covered : Prop :=
  ∀ (T : Tensor) (i : Index), T ∈ outputs ∧
    i ∈ T.shape → ∃ (w : Write) (θ : Instance),
      w.guard θ ∧ spec_layout T i = w.addr θ
lemma reads_from_inputs : Prop :=
  ∀ (x : Read) (θ : Instance), x.guard θ →
    ∃ (T : Tensor) (i : Index), T ∈ inputs ∧
      i ∈ T.shape ∧ spec_layout T i = x.addr θ
```

`writes_in_outputs`: every executed global write lands on an element of an output; the kernel writes nowhere else. `outputs_covered`: every element of an output is written (for an in-place `state` tensor, any unwritten element keeps its initial value and requires $\mathtt{state}'[i] = \mathtt{state}[i]$). `reads_from_inputs`: every executed global read lands on an element of an input, whose value the precondition gives. Together with value equivalence (④), these three conditions ensure both memory safety and functional correctness: the kernel reads only valid inputs and leaves every output or `state` element with its specified value, writing nowhere else.

**Proving Equivalence of PTX and Specification.** Even after mapping initial memory cells to input tensor elements, $\mathit{val} = \mathtt{C}[r][c]$ cannot be handed directly to an SMT solver. For example, in a tiled GEMM where four warp lanes $\mathtt{t} \in [0, 4)$ reduce each $4$-element tile via butterfly shuffles at bitwise-XOR lane offsets $\mathtt{t} \oplus m$, `C`$[r][c]$ and lane $\mathtt{t}$’s result $\mathit{val}$ are:

$$\begin{aligned}
\mathtt{C}[r][c] &= \textstyle\sum_{k < K} \mathtt{A}[r, k]\cdot\mathtt{B}[k, c],\\
\mathit{val} &= \textstyle\sum_{a < \lceil K/4 \rceil} \bigl(f(4a{+}\mathtt{t}) + f(4a{+}(\mathtt{t}{\oplus}1))\\[-2pt]
  &\phantom{{}= \textstyle\sum_{a < \lceil K/4 \rceil} \bigl(} + f(4a{+}(\mathtt{t}{\oplus}2)) + f(4a{+}(3{\oplus}\mathtt{t}))\bigr),
\end{aligned}$$

where $f(j) = \bigl(j < K \mathbin{?} \mathtt{A}[r, j]\cdot\mathtt{B}[j, c] : 0\bigr)$, and attention kernels further rescale running $\exp$ sums across tiles. SMT solvers cannot unroll reductions over symbolic bounds such as $K$ or decide nonlinear functions such as $\exp$, nor do $\mathit{val}$’s unrolled, masked tile terms match `C`$[r][c]$ syntactically. TensorLean instead folds unrolled terms in $\mathit{val}$ via e-graph anti-unification (Figure 13) and simplifies it with algebraic rewrite rules (Figure 14) before comparing it with `C`$[r][c]$.

![Figure 13](figures/fig13_egraph_antiunification.png)

**Figure 13:** Folding optimized unrolled symbolic terms via e-graph anti-unification.

First, TensorLean folds flat trees of unrolled operations in $\mathit{val}$ into symbolic reductions via *e-graph anti-unification* (Figure 13). Loop unrolling, `wgmma` accumulations, and `shfl.sync.bfly` warp reductions expand a tile’s reduction into $n$ near-identical leaves, but compiler optimizations break syntactic alignment across them: in Figure 13’s $4$-lane butterfly tile with $\mathtt{t} < 4$, constant folding optimizes leaf $0$’s $\mathtt{t} \oplus 0$ to $\mathtt{t}$, while leaf $3$’s $3 \oplus \mathtt{t}$ is a commutative variant of $\mathtt{t} \oplus 3$. TensorLean loads all $n$ leaves into an *e-graph* [willsey2021egg, egglog]—a graph that compactly groups equivalent expressions into equivalence classes (*e-classes*)—and runs equality saturation ① with identity rules ($\mathtt{t} = \mathtt{t} \oplus 0$, $x = x + 0$), commutativity ($c \oplus \mathtt{t} = \mathtt{t} \oplus c$), and rules $R_1$–$R_3$ (Figure 14), populating each e-class with rewrite-equivalent forms so the leaves align. Anti-unifying across e-classes ② generalizes only at per-leaf constants, extracting the common template with $\mathtt{t}\oplus\square$ and $\square \leftarrow [0, 1, 2, 3]$; binding $\square$ as $i$ yields a $\lambda$-fold:

$$\mathtt{fold}_{+}\!\bigl(\lambda i.\;\mathtt{A}[r, \mathtt{t}\oplus i]\cdot\mathtt{B}[\mathtt{t}\oplus i, c],\; [0, 1, 2, 3]\bigr).$$

In general, when an index expression $g(i)$ over constants $[c_0, \ldots, c_{n-1}]$ permutes $[0, n)$—as for sequential unrolled offsets or butterfly indices $\mathtt{t} \oplus i$ with $\mathtt{t} < 2^b$—commutativity and associativity of the reduction operator $\mathrm{op} \in \{+, \max, \min\}$ reindex $\mathtt{fold}_{\mathrm{op}}(\lambda i.\, T(g(i)), [c_0, \ldots, c_{n-1}])$ into $\bigoplus_{k < n} T(k)$ ③, yielding $\sum_{k < 4} \mathtt{A}[r, k]\cdot\mathtt{B}[k, c]$.

Second, TensorLean repeatedly applies algebraic rewrite rules formally verified in Lean (Figure 14) until $\mathit{val}$ reaches a fixed point. $R_4$ merges nested reductions into one range, while $R_5$–$R_6$ trim out-of-bounds guards ($0$ for $+$, $-\infty$ for $\max$) to $\min(\mathit{hi}, D)$ and simplify rounded-up tile bounds $\lceil D/B \rceil \cdot B$ back to $D$. Over reals, $R_7$ pulls index-independent multipliers and divisors out of $\sum$ and $R_8$ splits $\exp(a - b)$ into quotients and cancels positive factors across fractions; over integers, $R_9$ combines quotients and remainders back into flat indices. Finally, TensorLean compares the simplified $\mathit{val}$ against `C`$[r][c]$ top-down (modulo operand order in sums, products, and $\max$/$\min$, and bound-variable names in reductions) and sends remaining index or bound equalities to the SMT solver.

![Figure 14](figures/fig14_rewrite_rules.png)

**Figure 14:** Representative rewrite rules for simplification.

**Reasoning over Racy Kernels.** Theorems 2 and 4 assume the whole kernel is data-race free, yet production kernels are not always strictly race-free: while most buffers are synchronized by `hb`, threads sometimes update specific cells without ordering to avoid branch guards or cross-CTA barriers (Figure 15). TensorLean generalizes its verification to such kernels by separating memory into `hb`-ordered cells and unordered cells, checking during `race` analysis that their addresses never overlap. On unordered cells, TensorLean checks that conflicting accesses fall into three patterns that match sequentially consistent execution on PTX weak-memory hardware: (1) *Same-value stores*: multiple threads write to a cell $a$ without concurrent reads, such as all lanes of a warp storing a shared row maximum without a lane-$0$ branch. TensorLean checks that all writers have the same access width and store the same value $v$, so every write order on SC and PTX weak-memory hardware leaves $\mathtt{mem}[a] = v$. (2) *Commutative atomic reductions*: multiple groups or CTAs accumulate partial values into $a$ via atomic or TMA reductions on `add`, `max`, `min`, `and`, `or`, or `xor` whose old values are unused, ordered by `hb` after plain writes and before plain reads. Because hardware executes each atomic update indivisibly and the operator is associative and commutative over $\mathbb{R}$ and bit-vectors, every execution order under the real-value PTX semantics yields the same folded result $v_0 \oplus \bigoplus_i \delta_i$ (with floating-point rounding across arrival orders bounded in §4.4). (3) *Atomic read-modify-writes*: multiple groups or CTAs access $a$ via same-width, scoped atomic operations and read the returned old values. Because hardware executes each scoped atomic update indivisibly, PTX weak-memory hardware serializes them into some sequential order, matching SC [nvidia2026ptx]. Since which thread receives which old value varies across orders and becomes nondeterministic, TensorLean models each returned old value as an unconstrained variable $v_\theta$. When atomic read-modify-writes coordinate dynamic work claiming (such as the dynamic tile scheduler in §5.2), developers specify inductive invariants, and TensorLean proves that every step preserves them for all $v_\theta$, so every execution order satisfies the invariants by induction. All other unordered conflicts fail `race` checking and are reported as data races.

Because these unordered cells are address-disjoint from `hb`-ordered buffers and match SC on PTX weak-memory hardware, the whole kernel still has the same behavior on PTX weak memory and SC, extending Theorem 2. Furthermore, resolving $a$ to one representative store $\mathtt{mem}[a] = v$ in (1), the folded reduction $v_0 \oplus \bigoplus_i \delta_i$ in (2), or unconstrained return values $v_\theta$ in (3) reduces the kernel to an equivalent data-race-free program to which Theorem 4 applies directly.

### 4.4 Verifying Floating-Point Tolerance

**Motivation.** A kernel’s PTX computes in floating point, so its results in PTX memory are rounded and cannot be exactly the same as the real values of its tensor-level specification, but are correct if they lie within a floating-point tolerance. Furthermore, low-precision floating-point formats, such as BF16 and FP8, significantly increase throughput, as in mixed-precision training [deepseekai2025deepseekv3technicalreport], but their rounding errors can accumulate and silently corrupt training or inference. TensorLean verifies that each kernel’s floating-point results meet its tensor-level specification over the reals within a user-specified tolerance $\varepsilon$.

![Figure 15](figures/fig15_racy_cases.png)

**Figure 15:** Resolving intentional unordered updates on cell $a$ into deterministic symbolic terms.

As noted in Section 3, to specify a tolerance, the user binds each output or updated tensor (`spec_tol.tensor`) to a floating-point tolerance $\varepsilon$ (`spec_tol.`$\varepsilon$, Figure 4) that defines how far its elements in memory may differ from their exact real values. For example, PyTorch’s `allclose(rtol, atol)` [paszke2019pytorch] bounds each element’s error by an absolute tolerance `atol` plus a relative tolerance `rtol` times its exact magnitude:

```lean
def (≈ε) (tensor_FP : Tensor FP shape)
         (tensorℝ : Tensor ℝ shape) : Prop :=
  if ε = allclose(rtol, atol) then
    ∀ i, |tensor_FP[i] - tensorℝ[i]| ≤ atol + rtol*|tensorℝ[i]|
  else if ε = equal then ...
  ...
```

TensorLean proves functional correctness within $\varepsilon$ in two steps. Recall that in Section 4.3, TensorLean proves functional correctness on the real-valued PTX semantics, i.e., the symbolic value (`mem'_ℝ`) of each element of the output tensors (`output`) and the in-out tensor (`state`) equals its value in the tensor-level specification over the reals:

```lean
def final_values_real : Prop := ...
  let output := spec_math(input, state)
  let state' := spec_mut(input, state)
  mem'ℝ[spec_layout(output)] = output ∧
  mem'ℝ[spec_layout(state)] = state'
```

To prove that its floating-point value (`mem'`) is also correct, TensorLean is required to prove the bound within the tolerance $\varepsilon$ (`spec_tol`, §3), i.e.,

```lean
def final_values_fp : Prop := ...
  mem'[spec_layout(output)] ≈ε mem'ℝ[spec_layout(output)] ∧
  mem'[spec_layout(state)]  ≈ε mem'ℝ[spec_layout(state)]
```

**Challenge.** However, directly reasoning over floating-point PTX semantics to prove correctness is intractable. First, for IEEE 754 [ieee754] instructions, rounding breaks algebraic simplification (§4.3), and SMT bit-blasting [brain2019symfpu] times out over thousands of instructions. Second, for `.approx` instructions, symbolic execution cannot even compute `mem'`, because the PTX ISA [nvidia2026ptx] specifies only an error bound rather than a closed-form expression. For example, the softmax of FlashAttention-3 [shah2024flashattention3] uses `ex2.approx.ftz.f32`, whose result is within 2 ulp[^4] of the correctly rounded one:

```lean
axiom ex2_approx (x : FP32) :
  let expected := FP32.round(2^x)
  let approx := ex2.approx.ftz.f32(x)
  |approx - expected| ≤ 2 * FP32.ulp(expected)
```

**TensorLean: Inferring Round-off Errors.** Instead of directly computing `mem'`, TensorLean infers a bound on the round-off error $|{\mathtt{mem'[addr]}} - {\mathtt{mem'}_{\mathbb{R}}\mathtt{[addr]}}|$ at each address `addr` of `output` and `state'`, to prove the floating-point correctness goal `final_values_fp`. Given `mem'_ℝ[addr]`, the symbolic value of the after-execution PTX memory at `addr`, computed as a symbolic expression on the real-valued PTX semantics (§4.3), TensorLean directly computes the round-off error’s upper bound as a relation:

$$\begin{split}
  & |{\mathtt{mem'[addr]}} - {\mathtt{mem'}_{\mathbb{R}}\mathtt{[addr]}}| \\
  & \quad \le \mathtt{atol}_{\mathtt{addr}} + \mathtt{rtol}_{\mathtt{addr}}\cdot\,|{\mathtt{mem'}_{\mathbb{R}}\mathtt{[addr]}}| ,
\end{split} \tag{1}$$

with $\mathtt{atol}_{\mathtt{addr}}$ and $\mathtt{rtol}_{\mathtt{addr}}$ as the absolute and relative tolerances that TensorLean infers inductively from the ${\mathtt{mem'}_{\mathbb{R}}}$ symbolic expression. Given such a canonical-form bound, TensorLean directly compares the inferred tolerances against the user-specified tolerance $\varepsilon$ (`spec_tol`) to prove `final_values_fp`. For example, if $\varepsilon$`=allclose(rtol, atol)`, this reduces to comparing

$$\mathtt{atol}_{\mathtt{addr}} \le \mathtt{atol} \quad\wedge\quad \mathtt{rtol}_{\mathtt{addr}} \le \mathtt{rtol}.$$

We discuss how TensorLean proves such a round-off bound against a tolerance $\varepsilon$ carrying a format other than `allclose` at the end of this section. Next, we discuss how TensorLean inductively infers the absolute and relative tolerances, $\mathtt{atol}_{\mathtt{addr}}$ and $\mathtt{rtol}_{\mathtt{addr}}$, for the round-off error at each `addr`.

![Figure 16](figures/fig16_roundoff_induction.png)

**Figure 16:** Inferring the round-off bounds of the RoPE function (`apply_rotary_contiguous` in Figure 1, line 16) by induction. An operation and its PTX instruction share a color.

**Inferring Round-off Bounds by Induction.** Figure 16 illustrates how TensorLean infers $\mathtt{atol}_{\mathtt{addr}}$ and $\mathtt{rtol}_{\mathtt{addr}}$ by induction, for the RoPE of `append_kv` (line 16, Figure 1). To compute the tolerances, TensorLean tracks four numbers for each term of the symbolic expression `mem'_ℝ[addr]` and propagates them from the input elements to `mem'_ℝ[addr]`; they are (1) $\mathtt{lo}$ and (2) $\mathtt{hi}$, the lower and upper bounds of its real value, and (3) $\mathtt{atol}$ and (4) $\mathtt{rtol}$, the absolute and relative tolerances of its round-off error, as in Equation 1.

In Figure 16’s example, the subtraction ($-$) operation takes operands $\mathtt{X}$ and $\mathtt{Y}$ and computes $\mathtt{Z}$. Following IEEE 754 [ieee754], `sub.f32` computes the exact difference of its floating-point operands and rounds it once to FP32 (Figure 16). We show how to analyze the round-off error between the real and floating-point values over this operation, and finally derive the ranges and the absolute/relative tolerances of its output $\mathtt{Z}$.

**Inferring Real-Value Ranges.** Given the real-value ranges of $\mathtt{X}$ as $[\mathtt{lo}_{\mathtt{X}}, \mathtt{hi}_{\mathtt{X}}]$ and $\mathtt{Y}$ as $[\mathtt{lo}_{\mathtt{Y}}, \mathtt{hi}_{\mathtt{Y}}]$ (below $\mathtt{X}_{\mathrm{FP}}$ and $\mathtt{Y}_{\mathrm{FP}}$, Figure 16), TensorLean first infers the range of $\mathtt{Z}$ by interval arithmetic [moore2009introduction], as the real value of $\mathtt{Z}$ is $\mathtt{Z}_{\mathbb{R}} = \mathtt{X}_{\mathbb{R}} - \mathtt{Y}_{\mathbb{R}}$:

$$[\mathtt{lo}_{\mathtt{Z}}, \mathtt{hi}_{\mathtt{Z}}] = [\mathtt{lo}_{\mathtt{X}} - \mathtt{hi}_{\mathtt{Y}},\ \mathtt{hi}_{\mathtt{X}} - \mathtt{lo}_{\mathtt{Y}}] . \tag{2}$$

For general PTX operators, TensorLean infers the range of every other operation’s result likewise, propagating the ranges from the input elements, whose ranges come from `requires`, to `mem'_ℝ[addr]` along the symbolic expression.

**Inferring the Absolute and Relative Tolerances.** Given the tolerances of $\mathtt{X}$ and $\mathtt{Y}$, TensorLean bounds the round-off error of $\mathtt{Z}$ by the sum of two errors, the *propagated error* and the *rounding error* (Figure 16). With $\mathtt{Z}_{\mathrm{inter}} = \mathtt{X}_{\mathrm{FP}} -_{\mathbb{R}} \mathtt{Y}_{\mathrm{FP}}$ (on the dashed line), the exact intermediate result that `sub.f32` rounds into $\mathtt{Z}_{\mathrm{FP}}$, the triangle inequality gives

$$\begin{aligned}
  |\mathtt{Z}_{\mathrm{FP}} - \mathtt{Z}_{\mathbb{R}}| &= |\mathtt{Z}_{\mathrm{inter}} - \mathtt{Z}_{\mathbb{R}} + \mathtt{FP32.round}(\mathtt{Z}_{\mathrm{inter}}) - \mathtt{Z}_{\mathrm{inter}}|  \\
  &\le {\underbrace{|\mathtt{Z}_{\mathrm{inter}} - \mathtt{Z}_{\mathbb{R}}|}_{\text{Propagated Error (bounded in Table 2)}}} + {\underbrace{|\mathtt{FP32.round}(\mathtt{Z}_{\mathrm{inter}}) - \mathtt{Z}_{\mathrm{inter}}|}_{\text{Rounding Error}}} 
\end{aligned} \tag{3}$$

For the propagated error, TensorLean bounds the round-off errors of $\mathtt{X}$ and $\mathtt{Y}$ by their tolerances, and $|\mathtt{X}_{\mathbb{R}}|$ and $|\mathtt{Y}_{\mathbb{R}}|$ by their ranges, $S_{\mathtt{X}} = \max(|\mathtt{lo}_{\mathtt{X}}|, |\mathtt{hi}_{\mathtt{X}}|)$ and $S_{\mathtt{Y}}$ likewise:

$$\begin{aligned}
  |\mathtt{Z}_{\mathrm{inter}} - \mathtt{Z}_{\mathbb{R}}| &= |(\mathtt{X}_{\mathrm{FP}} - \mathtt{X}_{\mathbb{R}}) - (\mathtt{Y}_{\mathrm{FP}} - \mathtt{Y}_{\mathbb{R}})|  \\
  &\le (\mathtt{atol}_{\mathtt{X}} + \mathtt{rtol}_{\mathtt{X}} \cdot |\mathtt{X}_{\mathbb{R}}|) + (\mathtt{atol}_{\mathtt{Y}} + \mathtt{rtol}_{\mathtt{Y}} \cdot |\mathtt{Y}_{\mathbb{R}}|)  \\
  &\le \mathtt{atol}_{\mathtt{X}} + \mathtt{rtol}_{\mathtt{X}} \cdot S_{\mathtt{X}} + \mathtt{atol}_{\mathtt{Y}} + \mathtt{rtol}_{\mathtt{Y}} \cdot S_{\mathtt{Y}} . 
\end{aligned} \tag{4}$$

For the rounding error, $\mathtt{FP32.round}$ changes $\mathtt{Z}_{\mathrm{inter}}$ by at most $u \cdot |\mathtt{Z}_{\mathrm{inter}}|$, where $u = 2^{-24}$ is the unit roundoff of FP32 [higham2002accuracy][^5]:

$$\begin{aligned}
  |\mathtt{FP32.round}(\mathtt{Z}_{\mathrm{inter}}) - \mathtt{Z}_{\mathrm{inter}}| &\le u \cdot |\mathtt{Z}_{\mathrm{inter}}|  \\
  &\le u \cdot (|\mathtt{Z}_{\mathbb{R}}| + |\mathtt{Z}_{\mathrm{inter}} - \mathtt{Z}_{\mathbb{R}}|) . 
\end{aligned} \tag{5}$$

Together with Equations 4 and 5, Equation 3 gives the tolerances of $\mathtt{Z}$ (below $\mathtt{Z}_{\mathrm{FP}}$ in Figure 16):

$$\begin{aligned}
  &|\mathtt{Z}_{\mathrm{FP}} - \mathtt{Z}_{\mathbb{R}}|  \\
  &\quad \le (1 + u) \cdot {\underbrace{|\mathtt{Z}_{\mathrm{inter}} - \mathtt{Z}_{\mathbb{R}}|}_{\text{Propagated Error (bounded in Table 2)}}} + u \cdot |\mathtt{Z}_{\mathbb{R}}|  \\
  &\quad \le {\underbrace{(1 + u) \cdot (\mathtt{atol}_{\mathtt{X}} + \mathtt{rtol}_{\mathtt{X}} \cdot S_{\mathtt{X}} + \mathtt{atol}_{\mathtt{Y}} + \mathtt{rtol}_{\mathtt{Y}} \cdot S_{\mathtt{Y}})}_{\mathtt{atol}_{\mathtt{Z}}}}  \\
  &\quad \phantom{{}\le{}} + {\underbrace{u}_{\mathtt{rtol}_{\mathtt{Z}}}} \cdot |\mathtt{Z}_{\mathbb{R}}| . 
\end{aligned} \tag{6}$$

TensorLean computes the bounds on the propagated and rounding errors of every other PTX instruction as in Equation 6, and Table 2 lists these bounds for a subset of instructions. As with the ranges, TensorLean propagates the tolerances from the input elements, which have zero tolerances, to `mem'_ℝ[addr]` along the symbolic expression, and obtains $\mathtt{atol}_{\mathtt{addr}}$ and $\mathtt{rtol}_{\mathtt{addr}}$ there.

**Permutation-Invariant Round-off Bounds.** TensorLean ensures that every operation’s propagated and rounding error bounds (examples in Table 2) are *permutation-invariant*, i.e., each operator’s bounds always hold under any permutation of thread execution orders. Consequently, the tolerances $(\mathtt{atol}_{\mathtt{addr}}, \mathtt{rtol}_{\mathtt{addr}})$ inferred on the symbolic happens-before graph bound every valid execution path, even when paths that are equivalent over $\mathbb{R}$ (§4.3) accumulate different floating-point errors on hardware.

TensorLean achieves this by over-approximating the worst-case propagated and rounding errors across execution orders. For `hb`-ordered operations, data-race freedom fixes a unique write for every read (Theorem 2), so all thread schedules evaluate the exact same instruction tree, and commutative instructions in Table 2, such as `add` and `mul`, bound their operands symmetrically. For unordered atomic reductions (e.g., $m$ concurrent `atom.add` updates in Figure 15), where earlier arrivals undergo up to $m$ roundings and later ones fewer, TensorLean conservatively counts all $m$ roundings for every operand, yielding identical $(\mathtt{atol}, \mathtt{rtol})$ under any arrival order. TensorLean proves every instruction and reduction bound sound in Lean 4; therefore, propagating these bounds soundly extends functional correctness on the real-valued PTX semantics to the kernel’s floating-point PTX.

**Table 2:** Reference parameters of the propagated and rounding errors (Equation 3) of a subset of PTX instructions on FP32.

| Instruction | Propagated error: $\mathtt{rtol}$ | Propagated error: $\mathtt{atol}$ | Rounding error: $u$ |
|---|---|---|---|
| `sub` | $0$ | $\mathtt{atol}_{\mathtt{X}} + \mathtt{rtol}_{\mathtt{X}} \cdot S_{\mathtt{X}} + \mathtt{atol}_{\mathtt{Y}} + \mathtt{rtol}_{\mathtt{Y}} \cdot S_{\mathtt{Y}}$ | $2^{-24}$ |
| `mul` | $\mathtt{rtol}_{\mathtt{X}} + \mathtt{rtol}_{\mathtt{Y}} + \mathtt{rtol}_{\mathtt{X}} \cdot \mathtt{rtol}_{\mathtt{Y}}$ | $\mathtt{atol}_{\mathtt{X}} \cdot S_{\mathtt{Y}} \cdot (1 + \mathtt{rtol}_{\mathtt{Y}}) + \mathtt{atol}_{\mathtt{Y}} \cdot S_{\mathtt{X}} \cdot (1 + \mathtt{rtol}_{\mathtt{X}}) + \mathtt{atol}_{\mathtt{X}} \cdot \mathtt{atol}_{\mathtt{Y}}$ | $2^{-24}$ |
| `cvt.rn.f16` | $\mathtt{rtol}_{\mathtt{X}}$ | $\mathtt{atol}_{\mathtt{X}}$ | $2^{-11}$ |
| `ex2.approx` | $\mathtt{atol}_{\mathtt{X}} + \mathtt{rtol}_{\mathtt{X}} \cdot S_{\mathtt{X}}$ | $0$ | 2 ulp |

**Proving Round-off Bounds are within Tolerance.** By inductively computing the round-off bound ($\mathtt{atol}_{\mathtt{addr}}$, $\mathtt{rtol}_{\mathtt{addr}}$) at every address `addr` of each `output` and `state'` tensor, TensorLean proves the kernel’s floating-point correctness (`final_values_fp`) within the user-specified tolerance $\varepsilon$ (`spec_tol`). At each address, TensorLean proves that the kernel’s after-execution value `mem'[addr]` is within $\varepsilon$ of its real value `mem'_ℝ[addr]`:

$$\begin{alignedat}{2}
  & |{\mathtt{mem'[addr]}} - {\mathtt{mem'}_{\mathbb{R}}\mathtt{[addr]}}| &&  \\
  & \quad \le \mathtt{atol}_{\mathtt{addr}} + \mathtt{rtol}_{\mathtt{addr}} \cdot |{\mathtt{mem'}_{\mathbb{R}}\mathtt{[addr]}}| &\quad& \text{(Equation 1)}  \\
  & \quad \le {\mathtt{spec\_tol.}}\varepsilon &\quad& \text{(Table 3)} 
\end{alignedat} \tag{7}$$

The first bound is guaranteed by inductively computing the correct $\mathtt{atol}_{\mathtt{addr}}$ and $\mathtt{rtol}_{\mathtt{addr}}$; the second is guaranteed by proving that they satisfy the condition for the format of $\varepsilon$, which Table 3 lists for the formats that production kernels adopt. For example, the condition for `append_kv`’s `allclose(rtol=1e-3,atol=1e-3)` (line 22, Figure 4) is $\mathtt{atol}_{\mathtt{addr}} \le 10^{-3}$ and $\mathtt{rtol}_{\mathtt{addr}} \le 10^{-3}$.

**Table 3:** Conditions on the inferred $\mathtt{atol}_{\mathtt{addr}}$ and $\mathtt{rtol}_{\mathtt{addr}}$ that prove the second bound of Equation 7 for each tolerance format $\varepsilon$, with $a = {\mathtt{mem'[addr]}}$ and $b = {\mathtt{mem'}_{\mathbb{R}}\mathtt{[addr]}}$.

| Example Format $\varepsilon$ | Definition of $a \approx_\varepsilon b$ | Verification Condition |
|---|---|---|
| `equal` | $a = b$ | $\mathtt{atol}_{\mathtt{addr}} = \mathtt{rtol}_{\mathtt{addr}} = 0$ |
| `allclose` [paszke2019pytorch] | $\lvert a - b\rvert \le \mathtt{atol} + \mathtt{rtol} \cdot \lvert b\rvert$ | $\mathtt{atol}_{\mathtt{addr}} \le \mathtt{atol}$, $\mathtt{rtol}_{\mathtt{addr}} \le \mathtt{rtol}$ |
| `scaled` [higham2002accuracy] | $\lvert a - b\rvert \le \mathtt{tol} \cdot s + \mathtt{floor}$, with $s$ the inputs' magnitude | $\mathtt{atol}_{\mathtt{addr}} \le \mathtt{floor}$, $\mathtt{rtol}_{\mathtt{addr}} \le \mathtt{tol}$, relative to $s$ |

## 5 Kernel Verification at Production Scale

The compositional reasoning in §4 relies on summarizing loops with symbolic trip counts without unrolling: counting barrier occurrences (§4.1), bounding remaining iterations (§4.2), and folding per-iteration updates into contextual invariants (§4.3). This section presents two mechanisms that make this reasoning practical at production scale: TensorLean automatically infers closed-form invariants for common tile loops over a semiring (§5.1), and lets developers write source assertions as proof hints when a property exceeds automatic inference or fast SMT solving (§5.2).

### 5.1 Tile Loop Invariants Over Semirings

**Motivation.** In compiled PTX, fixed-bound loops are typically unrolled by the compiler; the loops that remain are *tile loops* whose trip counts depend on runtime tensor shapes and tiling or launch parameters, such as the `N` key tiles of `append_kv`, the $\lceil \mathtt{n}/\mathtt{B} \rceil$ row tiles of softmax, or the $\lceil \mathtt{K} / \mathtt{B}_{\mathtt{K}} \rceil$ reduction tiles of a GEMM. Because these parameters are symbolic, TensorLean cannot unroll tile loops either; instead, it automatically infers symbolic *loop invariants* characterizing every loop-carried state at an arbitrary iteration $k$ by formulating tile-loop updates as recurrences over a semiring.

Unlike general CPU loops that chase pointers or branch on arbitrary mutable state, a GPU kernel already maps fine-grained parallelism onto threads and CTAs.

![Figure 17](figures/fig17_tile_loops.png)

**Figure 17:** Representative tile-loop patterns in production GPU kernels and the recurrence $f(k{+}1) = (a(k)\otimes f(k)) \oplus b(k)$ extracted for each loop-carried state $f$, highlighting rescaling $a(k)$ and per-tile contribution $b(k)$ (in (c), `m_new` is the updated $\mathtt{m}(k{+}1)$, solved before `d`).

As illustrated in Figure 17, a tile loop performs a regular per-tile step across a dynamic tensor dimension: streaming disjoint tiles into an output tensor (a), staging input tiles through shared-memory ring slots across barriers (b), or reducing tiles into register accumulators (c). Because each iteration $k$ simply folds the current tile’s contribution into the prefix computed so far, most loop-carried states $f$ in production GPU kernels evolve from iteration $k$ to $k{+}1$—over exact integers $\mathbb{Z}$ and extended reals $\mathbb{R} \cup \{\pm\infty\}$—by one recurrence over a semiring $(\oplus, \otimes)$:

$$f(k{+}1) = \bigl(a(k) \otimes f(k)\bigr) \oplus b(k),$$

where $f(k)$ is the value of $f$ at the start of iteration $k$, $a(k)$ rescales earlier iterations, and $b(k)$ is iteration $k$’s contribution. TensorLean infers closed-form invariants for a loop under two conditions: (1) its exit condition (§4.2) and synchronization guards are CTA-uniform (*Uniform*) with a closed-form trip count; and (2) each loop-carried state updates in this form, with $a(k)$ and $b(k)$ depending only on $k$, loop-invariant inputs (such as launch parameters and input tensors), and loop-carried states already solved earlier (no cyclic dependencies).

**From One Iteration to the Closed Form.** In this recurrence, $\oplus$ combines contributions across iterations with identity $\mathbf{0}$, and $\otimes$ rescales prior results with identity $\mathbf{1}$; both operations are associative, $x \otimes \mathbf{0} = \mathbf{0}$, and $\otimes$ distributes over $\oplus$ from the left ($x \otimes (y \oplus z) = (x \otimes y) \oplus (x \otimes z)$), without requiring commutativity of $\oplus$ or $\otimes$ (without rescaling, $(\oplus,\,\_)$, any monoid $(\oplus, \mathbf{0})$ such as *overwrite* suffices). TensorLean reads each state’s initial value $f(0)$ before the loop and symbolically executes one iteration $k$ from $f(k)$ to extract $a(k)$ and $b(k)$ in dependency order. Unrolling from $f(0)$ and proving by induction on $k$ in Lean yields the closed form:

$$\begin{aligned}
f(1) &= \bigl(a(0) \otimes f(0)\bigr) \;\oplus\; b(0),\\
f(2) &= \bigl((a(1) \otimes a(0)) \otimes f(0)\bigr) \;\oplus\; \bigl(a(1) \otimes b(0)\bigr) \;\oplus\; b(1),\\
f(k) &= \Bigl(\bigotimes_{i<k} a(i)\Bigr) \otimes f(0)
  \;\oplus\; \bigoplus_{j<k} \Bigl(\bigotimes_{j<i<k} a(i)\Bigr) \otimes b(j),
\end{aligned}$$

where $\bigoplus$ runs from $0$ to $k{-}1$ (empty sums equal $\mathbf{0}$) and each $\bigotimes$ runs in descending order from $k{-}1$ down to $0$ or $j{+}1$ (empty products equal $\mathbf{1}$). TensorLean then simplifies this closed form with its verified algebraic rewrite rules (§4.3) into the compact invariants below.

**Inferring Occurrence Closed Forms for Synchronizations.** When building the happens-before graph (§4.1), TensorLean infers the occurrence of each synchronization primitive in a loop as a closed form. In `append_kv` (Figure 5), one iteration of the producer (`np`) and consumers (`nc`) synchronizes on `mbar_empty` and `mbar_full`:

```cpp
mbar_empty[np%2].wait((np/2+1)%2);           // producer (np)
mbar_full[np%2].arrive_and_expect_tx(...);
TMA_LOAD(k_smem[np%2], k[np], mbar_full[np%2]);
mbar_full[nc%2].wait((nc/2)%2);              // consumers (nc)
apply_K_contiguous(k_smem[nc%2], k_cache, ...);
mbar_empty[nc%2].arrive();
```

| | |
|---|---|
| **Semiring** | $(\oplus, \otimes) = (+, \times)$, $(\mathbf{0}, \mathbf{1}) = (0, 1)$ |
| **Recurrence** | $\mathit{occ}(s, k{+}1) = \mathit{occ}(s, k) + 1[k \,\%\, 2 = s]$<br>init: $\mathit{occ}^{\mathit{wait}}_{\mathtt{empty}}(s, 0) = -1$, others $\mathit{occ}(s, 0) = 0$ |
| **Invariant** | $\mathit{occ}(s, k) = \mathit{occ}(s, 0) + \lfloor k/2 \rfloor + 1[s < k \,\%\, 2]$<br>$\mathit{occ}^{\mathit{arrive}}_{\mathtt{full}}(\mathtt{np}\%2, \mathtt{np}) = \lfloor \mathtt{np}/2 \rfloor$, $\quad\mathit{occ}^{\mathit{wait}}_{\mathtt{empty}}(\mathtt{np}\%2, \mathtt{np}) = \lfloor \mathtt{np}/2 \rfloor - 1$<br>$\mathit{occ}^{\mathit{wait}}_{\mathtt{full}}(\mathtt{nc}\%2, \mathtt{nc}) = \lfloor \mathtt{nc}/2 \rfloor$, $\quad\mathit{occ}^{\mathit{arrive}}_{\mathtt{empty}}(\mathtt{nc}\%2, \mathtt{nc}) = \lfloor \mathtt{nc}/2 \rfloor$ |

For each slot $s \in \{0, 1\}$, the rules of §4.1 set $\mathit{occ}(s, 0) = 0$ for arrivals ($a_b = 1$) and $x_b$-byte `TMA_LOAD`s, and $\mathit{occ}(s, 0) = -q(w_1)$ from the first wait $w_1$ on slot $s$, where $\mathtt{np} = s$ passes $q(w_1) = 1$ on `mbar_empty` and $\mathtt{nc} = s$ passes $q(w_1) = 0$ on `mbar_full`. Iteration $k$ visits only slot $k\%2$, contributing one arrival or $x_b$-byte load and flipping the wait parity on its next visit at $k{+}2$, so all five operations update $\mathit{occ}(s, k)$ with $a(k) = 1$ and $b(k) = 1[k\%2 = s]$. Unrolling over $(+, \times)$ yields $\mathit{occ}(s, 0) + \textstyle\sum_{j < k} 1[j\%2 = s]$, which simplifies to the closed form $\mathit{occ}(s, k)$ above; substituting the accessed slot $s = k\%2$ (where $1[s < k\%2] = 0$) recovers the per-iteration occurrences in §4.1, with $\mathit{occ}_{\mathtt{full}}^{\mathit{tma}}$ matching $\mathit{occ}_{\mathtt{full}}^{\mathit{arrive}}$.

**Inferring Loop Ranking Functions.** Consider a grid-stride tile loop in CUTLASS [Thakkar_CUTLASS_2023], Liger [hsu2024liger], and DeepGEMM [deepseek2025deepgemm], where CTA `bx = blockIdx.x` of `gx = gridDim.x` CTAs sweeps `M` rows in tiles of `B`:

```cpp
for (row = bx * B; row < M; row += gx * B)
  Y[row : row+B] = rms_norm(X[row : row+B], W);
```

| | |
|---|---|
| **Semiring** | $\mathtt{row}$: $(+, \times)$, $(0, 1)$; $\quad\mathtt{mem}$ ($\mathtt{Y}$): $(\textit{overwrite}, \_)$, $([\,], \_)$ |
| **Recurrence** | $\mathtt{row}(k{+}1) = 1\cdot\mathtt{row}(k) + \mathtt{gx}\cdot\mathtt{B}\quad$ (with $r_k := \mathtt{row}(k)$)<br>$\mathtt{mem}(k{+}1) = \mathtt{mem}(k) \oplus [\mathtt{Y}[r_k : r_k{+}\mathtt{B}] \mapsto \mathit{rms\_norm}(\mathtt{X}[r_k : r_k{+}\mathtt{B}], \mathtt{W})]$<br>init: $\mathtt{row}(0) = \mathtt{bx}\cdot\mathtt{B}$, $\mathtt{mem}(0) = \mathtt{mem}_0$ |
| **Invariant** | $\mathtt{row}(k) = (\mathtt{bx} + k\cdot\mathtt{gx})\mathtt{B}$<br>$\forall j < k,\; \mathtt{mem}(k)[\mathtt{Y}[r_j : r_j{+}\mathtt{B}]] = \mathit{rms\_norm}(\mathtt{X}[r_j : r_j{+}\mathtt{B}], \mathtt{W})$ |

Starting from CTA `bx`’s initial tile offset, each iteration advances `row` by one grid stride, giving its closed-form invariant $\mathtt{row}(k)$ and indexing CTA `bx`’s disjoint tile writes to `Y` across prior iterations $j < k$. Dividing the remaining rows by this stride and rounding up gives the loop ranking function (§4.2):

$$\mathit{rank}_{\mathit{loop}}(k, \mathit{args}) = \max\bigl(0,\, \lceil (\mathtt{M} - \mathtt{row}(k)) \,/\, (\mathtt{gx}\cdot\mathtt{B}) \rceil\bigr),$$

whose value at loop entry ($k = 0$) is the CTA’s symbolic trip count, with countdown loops handled symmetrically.

**Inferring Loop Invariants.** For functional correctness (§4.3), exchanging per-iteration writes across ① and ② in `append_kv` (Figure 12) yields single-group per-iteration memory recurrences that fold over the *overwrite* monoid ($\mathtt{mem} \oplus [a \mapsto v] = \mathtt{mem}[a \mapsto v]$):

| | |
|---|---|
| **Semiring** | $(\oplus, \otimes) = (\textit{overwrite}, \_)$, $(\mathbf{0}, \mathbf{1}) = ([\,], \_)$ |
| **Recurrence** | $\mathtt{mem}_c(\mathtt{nc}{+}1) = \mathtt{mem}_c(\mathtt{nc}) \oplus [\mathtt{k\_cache}[\mathtt{nc}] \mapsto \mathit{rope}(\mathtt{k}[\mathtt{nc}])]$<br>$\mathtt{mem}_p(\mathtt{np}{+}1) = \mathtt{mem}_p(\mathtt{np}) \oplus [\mathtt{k\_smem}[\mathtt{np}\%2] \mapsto \mathtt{k}[\mathtt{np}]]$<br>init: $\mathtt{mem}_c(0) = \mathtt{mem}_p(0) = \mathtt{mem}_0$ |
| **Invariant** | $\mathit{Inv}_c(\mathtt{nc}) := \forall j < \mathtt{nc},\; \mathtt{mem}_c(\mathtt{nc})[\mathtt{k\_cache}[j]] = \mathit{rope}(\mathtt{k}[j])$<br>$\mathit{Inv}_p(\mathtt{np}) := \forall j \in [\max(0, \mathtt{np}{-}2), \mathtt{np}),\; \mathtt{mem}_p(\mathtt{np})[\mathtt{k\_smem}[j\%2]] = \mathtt{k}[j]$ |

Because map overwrite is associative with empty update $[\,]$ as identity, folding from $\mathtt{mem}_0$ across iterations $0, \dots, k{-}1$ retains the most recent write to each written address. Consumer iterations write to distinct cells of `k_cache`, so no write is overwritten and every $j \in [0, \mathtt{nc})$ survives. For `k_smem`, iteration $j$’s write to slot $j\%2$ is overwritten two iterations later at $j{+}2$ (once $j{+}2 < \mathtt{np}$); hence only prior iterations with $0 \le j < \mathtt{np}$ and $j{+}2 \ge \mathtt{np}$—i.e., $j \in [\max(0, \mathtt{np}{-}2), \mathtt{np})$—remain live.

Tile reductions that rescale earlier tiles use both semiring operations, as in online softmax (Figure 17c) [dao2022flashattention, hsu2024liger]:

| | |
|---|---|
| **Semiring** | $\mathtt{m}$: $(\max, +)$, $(-\infty, 0)$; $\quad\mathtt{d}$: $(+, \times)$, $(0, 1)$ |
| **Recurrence** | $\mathtt{m}(k{+}1) = \max\bigl(0 + \mathtt{m}(k),\; \max_{c \in [u_k, u_{k+1})} \mathtt{X}[\mathtt{row}, c]\bigr)$<br>$\mathtt{d}(k{+}1) = e^{\mathtt{m}(k) - \mathtt{m}(k+1)}\cdot\mathtt{d}(k) + \sum_{c \in [u_k, u_{k+1})} e^{\mathtt{X}[\mathtt{row}, c] - \mathtt{m}(k+1)}$<br>init: $\mathtt{m}(0) = -\infty$, $\mathtt{d}(0) = 0$ |
| **Invariant** | $\mathtt{m}(k) = \max_{c < u_k} \mathtt{X}[\mathtt{row}, c]\quad$ (with $u_k = \min(k\mathtt{B}, \mathtt{n})$)<br>$\mathtt{d}(k) = \sum_{c < u_k} e^{\mathtt{X}[\mathtt{row}, c] - \mathtt{m}(k)}$ |

TensorLean solves `start`, `m`, and `d` in dependency order. First, addition and multiplication give the tile offset `start`, and out-of-bounds masking ($R_5$) fixes each tile’s in-bounds column range $[u_k, u_{k+1})$ with $u_k = \min(k\mathtt{B}, \mathtt{n})$. Second, over $(\max, +)$ on $\mathbb{R} \cup \{-\infty\}$ (with identity $-\infty$ and rescaling $a(k) = 0$), `m` accumulates the running maximum across the tiles seen so far. Third, substituting the solved `m` (`m_new` $= \mathtt{m}(k{+}1)$) into `d`’s update gives a recurrence over $(+, \times)$ (with $e^{-\infty} = 0$ at $k = 0$) whose exponential rescaling factors cancel adjacent maxima across later iterations ($R_7$–$R_8$), shifting every earlier tile’s sum to the current maximum and merging the tiled ranges into the full-row result at loop exit ($R_4, R_6$).

### 5.2 Assertions as Proof Hints

**Motivation.** As illustrated in §4–5.1, TensorLean infers the kernel PTX’s happens-before graph, constructs its proof goals for data-race freedom, termination and functional correctness, derives its tile loops’ invariants, and discharges the proof goals to an SMT solver. Neither the derived loop invariants nor the SMT solver is complete in general. Without any proof hints, kernel verification is limited by decidability, scalability, and expressiveness.

```cpp
1  ghost int tiles[] = {blockIdx.x};
```

*Producer:*

```cpp
 2  // producer
 3  ghost int pk = 0;
 4  for (int ptile = blockIdx.x;
 5       ptile < total_blocks;) {
 6    assert(ptile == tiles[pk]);
 7    ...  // load Q, K, V
 8    int next = atomicAdd(
 9      tile_count_semaphore, 1)
10      + gridDim.x;
11    ghost tiles[pk+1] = next;
12    bar_empty.sync();
13    *tile_count_smem = next;
14    bar_full.arrive();
15    ghost pk = pk+1;
16    ptile = next; }
```

*Consumers:*

```cpp
17  // consumers
18  ghost int ck = 0;
19  bar_empty.arrive();
20  for (int ctile = blockIdx.x;
21       ctile < total_blocks;) {
22    assert(ctile == tiles[ck]);
23    ...  // attention
24    bar_full.sync();
25    ctile = *tile_count_smem;
26    bar_empty.arrive();
27    ghost ck = ck+1;
28    ... }  // epilogue
```

> Ghost statements and assertions (green in the original): lines 1, 3, 6, 11, 15, 18, 22, and 27.

**Figure 18:** Asserting and proving a relational loop invariant with TensorLean for FlashAttention-3’s dynamic scheduler (simplified). The ghost statements and assertions are in green.

**TensorLean: Assertions as Proof Hints.** To overcome these limits, TensorLean provides a library that allows developers to write `TENSORLEAN_ASSERT` (written `assert` below) in the kernel’s source code, such as CUDA or CuTe. An assertion states that a first-order formula over the kernel’s source variables holds whenever a thread reaches its line. Assertions emit no instructions in the compiled PTX. TensorLean lowers each assertion to the PTX operations of its line, which are nodes of the happens-before graph.

TensorLean first proves the assertion at these nodes, and then assumes it in the proof goals after them. To prevent circular reasoning, an assertion’s verification condition assumes only assertions that precede it in the happens-before graph. An incorrect assertion fails its own verification condition and introduces no unverified assumptions. Each assertion thus serves as a proof hint, as in other semi-automated program verifiers such as Dafny [leino2010dafny] and Verus [lattuada2023verus].

We next show how assertions serve as lemmas, verification-condition (VC) splits, and loop invariants to scale TensorLean to production kernels with three representative cases.

**Case 1: Assertions as Lemma Instances.** With assertions as lemmas, TensorLean can prove facts that SMT solvers do not decide. For example, FlashAttention-3’s split-KV combine kernel finds the head of an index `idx` as `idx / seqlen` with CUTLASS’s FastDivmod, which precomputes a multiplier `fd.m` and a shift `fd.s` from `seqlen`:

```cpp
FastDivmod fd(seqlen);                  // fd.m, fd.s
int bidh = __umulhi(idx, fd.m) >> fd.s; // idx / seqlen
assert(bidh == idx / seqlen) by lemma_fastdiv(idx, seqlen);
```

To prove that `bidh` indexes the correct head, TensorLean needs $\mathtt{bidh} = \mathtt{idx} / \mathtt{seqlen}$, a nonlinear equality SMT solvers do not decide in general. After `by`, the assertion names `lemma_fastdiv`, proved once in Lean: this FastDivmod computes the exact quotient for every positive divisor [granlund1994division]. TensorLean instantiates it with `idx` and `seqlen`, checks its premises on `fd.m` and `fd.s`, and substitutes `idx/seqlen` for `bidh` at subsequent nodes. This lemma is reused across every kernel that uses CUTLASS’s FastDivmod.

**Case 2: Assertions as VC Splits.** With assertions, TensorLean can split large verification conditions into small ones by cutting the term of a value at a node in the happens-before graph. For example, with a paged KV cache of `P` key blocks per page, FlashAttention-3 loads every K/V block `n` at its page and its offset `off = n % P`, both computed by FastDivmod:

```cpp
page = page_table[n / P];  off = n % P;    // FastDivmod
assert(0 <= off && off < P);
TMA_LOAD(k_smem, K[page][off]);            // every K, V load
```

Without the assertion, the verification condition of every load carries the symbolic value of `off`, a nonlinear term over `n` and FastDivmod’s multiplier and shift, and the solver does not decide one of them within minutes. With the assertion, TensorLean cuts this term at the assertion’s node: it proves $0 \le \mathtt{off} < \mathtt{P}$ once, as the assertion’s verification condition, and replaces `off` in subsequent memory-safety and data-race proof goals by a fresh variable $x$ with $0 \le x < \mathtt{P}$. The verification condition of each load then contains no nonlinear term, and the one undecided before is proved in seconds.

**Case 3: Assertions as Inductive Loop Invariants.** With assertions, TensorLean can express and prove the invariants of *data-dependent loops* in production kernels, such as the dynamic tile schedulers of FlashAttention-3 and -4.

We use Figure 18 to show how the dynamic tile scheduler of FlashAttention-3 is proved by TensorLean with proof hints. Its producer loop takes the index of each next tile from a global counter with `atomicAdd` (line 8) and passes it to the consumer loop through `tile_count_smem` (lines 13, 25). Recall that, before building the happens-before graph, TensorLean checks with a dependency analysis that the guards and trip counts of the synchronizations depend only on CTA-uniform values (*Uniform*, §4.1). Here, whether the producer’s arrive on `bar_full` (line 14) executes depends on its loop variable `ptile`, which is set to `next` (line 16), the value that `atomicAdd` returns (line 8) and that only the producer holds at runtime. Without any proof hints, the dependency analysis cannot prove that the kernel satisfies *Uniform*. However, the scheduler of FlashAttention-3 ensures a relational loop invariant between the two loops,

$$\mathit{Inv} \;:=\; \forall k.\; \mathtt{ptile}(k) = \mathtt{ctile}(k)$$

where $\mathtt{ptile}(k)$ and $\mathtt{ctile}(k)$ are the tiles at the start of the $k$-th iteration of each loop. In TensorLean, developers write such invariants as ghost statements and assertions in the kernel’s source, as shown in Figure 18. Here, the ghost array `tiles` records the producer’s tiles in order (lines 1, 11), the ghost counters `pk` and `ck` count the iterations of the two loops, and the two assertions (lines 6, 22), the invariants of the two loops, state that each loop’s tile at its $k$-th iteration is `tiles[k]`. TensorLean proves these invariants by induction on $k$. At the first iteration both tiles are `blockIdx.x` (lines 4, 20), and if the two loops hold the same tiles up to iteration $k$, the consumers’ read at iteration $k$ (line 25) returns the `next` that the producer wrote (line 13), through its arrive and their sync on `bar_full` (lines 14, 24). This induction on $k$ is well-founded and does not depend on the full happens-before graph. The inductive hypothesis up to iteration $k$ guarantees matching arrivals on `bar_full` in iteration $k$, establishing the happens-before edge for iteration $k+1$. With the invariants proved separately and assumed in the dependency analysis, the analysis finds that the producer’s loop condition on `ptile` always equals the consumers’ on `ctile` (lines 5, 21), a CTA-uniform value, and thus proves the kernel satisfies *Uniform*.

TensorLean assertions are written in the kernel source, so one assertion applies to all compiled kernel instances. We report the effort to verify production kernels in §6.4.

## 6 Evaluation

We answer the following questions: (1) Does TensorLean scale to verify production GPU kernels? (§6.1); (2) Can TensorLean uncover real bugs in production kernels, and how do they affect kernels and instances? (§6.2); (3) How does TensorLean compare to other state-of-the-art GPU kernel verifiers and bug detectors? (§6.3); (4) How much manual verification effort does TensorLean require? (§6.4); (5) What is the verification runtime breakdown of TensorLean across properties and proof components? (§6.5).

**Prototype Implementation.** We implement TensorLean in Lean 4 [moura2021lean4] with 80.7K lines of code (LoC). It includes a PTX parser that translates PTX instructions into structured statements (2.5K LoC), a tensor library and specification lowerer (7.3K LoC, §3), and a symbolic engine (Figure 3). The symbolic engine supports happens-before graph construction and data-race and termination checking (§4.1–4.2) with 16.8K LoC, functional correctness verification (§4.3) with 34.9K LoC, and floating-point round-off bound inference (§4.4) with 9.0K LoC. It supports tile-loop invariant inference (§5.1) with 6.0K LoC and assertion-based verification (§5.2) with 4.2K LoC. It also uses a 0.6K-LoC script to call egglog [egglog] for e-graph simplification, and queries cvc5 [barbosa2022cvc5] and Z3 [moura2008z3] in parallel to discharge proof goals.

**Trusted Computing Base.** We assume TensorLean’s PTX semantics is consistent with NVIDIA’s PTX ISA [nvidia2026ptx], and trust `ptxas` [nvidia2026nvcc] and the GPU hardware to implement the PTX ISA. For each kernel, we trust its tensor-level specification and assume the host satisfies `requires` at launch. In verification, we trust TensorLean’s implementation, Lean 4 [moura2021lean4], and the cvc5 [barbosa2022cvc5] and Z3 [moura2008z3] SMT solvers.

**Experimental Setup.** We evaluate upstream snapshots of FlashAttention (`94e22c9`), DeepGEMM (`057ca59`), and Liger Kernel (`488acbd`), covering every kernel in each repository at those commits. All verification experiments were run on a workstation with a 16-core AMD Ryzen 9 9950X CPU, 128 GB of RAM, and an NVIDIA RTX 5070 Ti GPU, running Ubuntu 24.04 with Linux kernel 6.18. Bugs in Hopper and Blackwell kernels were reproduced and confirmed on an NVIDIA H100 and an NVIDIA B200 GPU, respectively. We set a 5-second timeout per SMT query, as queries that exceed it typically require assertion hints rather than longer runtimes.

### 6.1 Verifying Production GPU Kernels

**Table 4:** Production kernels evaluated with TensorLean. ✓: # instances verified; 🐞: # instances with bugs (violating at least one property); ✗: # instances outside TensorLean’s verification scope. Time is max per instance.

| Library | Kernel Type (#) | LoC | Total instances | ✓ | 🐞 | ✗ | Unique Bugs | Time (max) |
|---|---|--:|--:|--:|--:|--:|---|--:|
| FlashAttention (35) | FlashAttention-2 (6) | 3.7K | 91 | 20 | 71 | 0 | **19 Bugs Found** | 48m44s |
| | FlashAttention-3 (6) | 10.1K | 131 | 36 | 95 | 0 | **14 Bugs Found** | 53m59s |
| | FlashAttention-4 (23) | 43.8K | 24 | 11 | 13 | 0 | **10 Bugs Found** | 74m13s |
| DeepGEMM (20) | GEMM (7) | 4.6K | 24 | 15 | 5 | 4 | **2 Bugs Found** | 77m31s |
| | Attention (6) | 4.0K | 6 | 0 | 4 | 2 | **3 Bugs Found** | 13m44s |
| | Hyper-Connections (3) | 3.1K | 35 | 25 | 8 | 2 | **1 Bug Found** | 9m48s |
| | Quantization (3) | 0.9K | 3 | 0 | 3 | 0 | **2 Bugs Found** | 0m09s |
| | MoE (1) | 2.3K | 2 | 0 | 0 | 2 | – | – |
| Liger Kernel (88) | Normalization (16) | 2.1K | 363 | 323 | 40 | 0 | **1 Bug Found** | 4m53s |
| | Loss (16) | 2.5K | 442 | 63 | 379 | 0 | **3 Bugs Found** | 12m08s |
| | Activation (14) | 1.1K | 140 | 136 | 4 | 0 | **1 Bug Found** | 2m25s |
| | Attention (11) | 1.5K | 98 | 0 | 98 | 0 | **3 Bugs Found** | 17m59s |
| | MoE (10) | 0.6K | 458 | 451 | 7 | 0 | **1 Bug Found** | 8m55s |
| | Hyper-Connections (9) | 1.5K | 27 | 20 | 7 | 0 | **1 Bug Found** | 12m06s |
| | Softmax (6) | 0.4K | 119 | 80 | 39 | 0 | **1 Bug Found** | 3m11s |
| | RoPE (3) | 0.5K | 90 | 0 | 90 | 0 | **2 Bugs Found** | 1m12s |
| | Embedding (2) | 0.2K | 10 | 0 | 10 | 0 | **1 Bug Found** | 0m22s |
| | GEMM (1) | 0.3K | 15 | 0 | 15 | 0 | **1 Bug Found** | 1m40s |
| **Total (143 kernels)** | | **80.8K** | **2,078** | **1,180** | **888** | **10** | **66 Bugs Found** | |

We evaluate TensorLean on all 143 kernels in three widely deployed, production kernel libraries: 35 in FlashAttention-2, -3, and -4 [dao2023flashattention2, shah2024flashattention3, zadouri2026flashattention4], 20 in DeepSeek DeepGEMM [deepseek2025deepgemm], and 88 in LinkedIn Liger Kernel [hsu2024liger]. These kernels are directly integrated into production training and serving frameworks, including PyTorch [paszke2019pytorch], vLLM [kwon2023vllm], and SGLang [zheng2024sglang], and run in frontier models such as DeepSeek-V4 [deepseekai2026deepseekv4] and DeepSeek-V3.2 [deepseekai2025deepseekv32pushingfrontieropen]. These kernels cover both foundational operators, such as attention, low-precision GEMM, Mixture-of-Experts [shazeer2017], normalization, and loss functions, and model-specific modules such as Manifold-Constrained Hyper-Connections (mHC) [xie2025mhc]. To our knowledge, TensorLean is the first to formally verify these production kernels.

Table 4 reports all 143 evaluated kernels, totaling 80.8K source lines (LoC), and the verification results. By verifying compiled PTX directly, TensorLean supports kernels written in multiple source languages, including CUDA C++ with CUTLASS/CuTe [Thakkar_CUTLASS_2023], the CuTe DSL, and Triton across Ampere `sm_80` [nvidia_a100], Hopper `sm_90a` [nvidia_h100], and Blackwell `sm_100a`/`sm_120` [nvidia_blackwell]. TensorLean verifies every instance separately because distinct combinations of compile-time parameters, such as target architecture, data type, and tile size, generate distinct PTX code. Across all 143 kernels, we evaluate 2,078 instances compiled from each library’s build, test, and autotuning configurations. We verify every compiled instance by default, and sample across data types and feature options only when compile-time combinations reach hundreds or thousands. Within each instance, parameters such as batch sizes, sequence lengths, and tensor strides remain symbolic, so a single run verifies all valid launches.

**Target 1: FlashAttention** is the de facto exact attention implementation for LLM training and serving, powering frameworks such as PyTorch [paszke2019pytorch], Hugging Face Transformers [wolf2020transformers], Megatron-LM [shoeybi2019megatron], vLLM [kwon2023vllm], and SGLang [zheng2024sglang]. We evaluate all 35 kernels across 246 instances in FlashAttention-2, -3, and -4[^6], covering every kernel therein, including forward, backward, KV-cache, pre/postprocessing, and more. Across these three generations, the kernels evolve from single-CTA synchronization to warp specialization and multi-CTA cluster execution. FlashAttention-2 [dao2023flashattention2] targets Ampere with bank-conflict-free shared-memory swizzling, `bar.sync`, and `mma.sync`. FlashAttention-3 [shah2024flashattention3] targets Hopper with warp-specialized TMA, mbarrier, and `wgmma` pipelines (simplified example in Figure 5), FP8 support, and dynamic persistent tile schedulers. FlashAttention-4 [zadouri2026flashattention4], written in the CuTe DSL, targets Hopper and Blackwell with `tcgen05.mma`, tensor memory (TMEM), 2-CTA clusters, block-sparse attention, and Multi-Head Latent Attention (MLA).

**Target 2: DeepGEMM** is DeepSeek’s CUDA C++ library for low-precision matrix multiplication and model-specific operators in frontier MoE models, including DeepSeek-V4 [deepseekai2026deepseekv4] and DeepSeek-V3.2 [deepseekai2025deepseekv32pushingfrontieropen]. We evaluate all 20 kernels across 70 instances targeting Hopper and Blackwell, covering dense and grouped MoE GEMMs, the MQA logits of DeepSeek-V3.2’s lightning indexer, mHC [xie2025mhc], and FP8/UE8M0 scale-layout conversions. To achieve high throughput in low precision, the kernels integrate fine-grained 1D and 2D block scaling with contiguous and masked expert-group scheduling across FP8, FP4, and BF16 inputs.

**Target 3: Liger Kernel** is LinkedIn’s Triton library for LLM pre-training and post-training, serving production training frameworks such as Hugging Face TRL [vonwerra2022trl], Axolotl [lian2023axolotl], LLaMA-Factory [zheng2024llamafactory], and torchtune [pytorch2024torchtune]. We evaluate all 88 kernels across 1,762 instances targeting Hopper and Blackwell, spanning ten operator categories across both forward and backward passes. Its Triton-compiled PTX kernels cover common training patterns such as row reductions, online softmax, and atomic gradient accumulation.

Across all 2,078 kernel instances in Table 4, TensorLean verifies data-race freedom, termination, functional correctness, and floating-point tolerance independently. Overall, TensorLean supports 2,068 (99.5%) of these instances: it verifies 1,180 end to end across all four properties (✓ column in Table 4) and uncovers 66 previously unknown correctness bugs across 888 instances in the three libraries (🐞 column in Table 4), all reported to upstream developers. Per-instance verification time ranges from 2 seconds for Liger’s `_swiglu_forward_kernel` to 78 minutes for DeepGEMM’s `sm90_bf16_gemm_impl`, with a median of 40 seconds. We report the breakdown of the end-to-end verification time in §6.5.

The remaining 10 DeepGEMM instances of the 2,078 (✗ column in Table 4) are currently not supported by TensorLean. This is because TensorLean builds the happens-before graph from PTX only for kernels with (1) CTA-uniform synchronization guards and loop bounds (*Uniform*) and (2) statically addressed barriers for closed-form occurrence counting (§4.1). In DeepGEMM, two hyper-connection instances violate *Uniform* by scheduling warps via atomic shared-memory ticket queues. The other eight use dynamically addressed `mbarrier`s, computed either from a runtime stage count or from memory-dependent inner-loop counts. We discuss limitations of TensorLean in §8.

Next, we discuss the kernel bugs found by TensorLean.

### 6.2 Finding Bugs via Verification

![Figure 19](figures/fig19_bug_breakdown.png)

**Figure 19:** Bugs found by TensorLean, classified by type and library. Bugs with multiple types are counted in each.

**Bug Classification.** With end-to-end formal verification, TensorLean captures a wide range of bugs in kernels:

1.  **Incorrect Algorithm Implementation** caused by kernel code that departs from its intended algorithm, such as an incorrect formula or condition, or an unhandled case. The kernel is incorrect even without any of the bugs below.

2.  **Numerical Bugs** caused by insufficient precision or range, or by numerical instability, leading to rounding error beyond the tolerance, overflow, NaN, or integer wraparound.

3.  **Uninitialized Memory**, where the kernel reads memory before initializing it, or leaves outputs unwritten. These lead to incorrect results or nondeterministic control flow.

4.  **Memory Access Errors** caused by an incorrect memory or distributed layout, or a missing bounds check, leading to out-of-bounds accesses and memory corruption.

5.  **Data Races** between two accesses to the same memory address, at least one of them a write, when no barrier or fence orders them. Data races silently corrupt tensor values.

6.  **Non-Termination**, where a loop never exits, or a wait never returns due to cyclic waiting or missing arrivals. Either hangs the kernel.

7.  **Undefined Behaviors**, where a kernel violates the PTX ISA, such as integer division by zero or re-initializing an active mbarrier. They introduce unpredictable computation results or cause unexpected hardware faults.

8.  **Miscompilations**, where a kernel compiler such as NVCC, Triton, or CuTe DSL compiles a correct source into incorrect PTX. It can introduce any of the bugs above.

Figure 19 reports the breakdown of the 66 bugs by type and library. These bugs span the first seven categories across the libraries, with memory access errors and numerical bugs being the most common. Many arise under practical configurations, including tensor dimensions not divisible by tile sizes (e.g., $D=80$ in Figures 1–2), long (128K+) contexts, and combinations of optional features such as paged KV caches with GQA. At runtime, most silently write wrong values to outputs or KV caches, leave outputs unwritten, or overwrite adjacent memory with no error, and the remainder cause crashes or latent synchronization hazards. Specifically, 57 of the 66 bugs directly corrupt outputs or crash in real-world kernel execution, while the remaining 9 are latent races, deadlocks, or PTX undefined behaviors untriggered under the current PTX-to-SASS compiler (NVIDIA’s `ptxas`) or hardware scheduling.

![Figure 20](figures/fig20_bug_instances.png)

**Figure 20:** How the 66 kernel bugs found by TensorLean affect kernels and their compiled instances.

**Bug Effects Across Kernels and Instances.** Table 4 shows that the 66 bugs affect a total of 86 kernels (of 143) and 888 instances (of 2,078), i.e., a single bug corrupts one or multiple kernels, and multiple compiled instances of a kernel across architectures, data types, tile sizes, optional features, etc.

Figure 20 shows how this happens through the code structure of kernel libraries. In production libraries, multiple kernels call functions from a shared library, and each kernel combines a shared body with compile-time branches that specialize into distinct instances. Depending on where a bug occurs, the 66 bugs fall into four types, **Types 1–4** in Figure 20, each affecting a distinct range of kernels and instances.

In our verification, 30 of the 66 found bugs occur in a shared library (**Type 1**) or in duplicated code across kernels (**Type 2**), and thus affect multiple kernels in a library. First, when a bug lies in a shared function (**Type 1**), it affects every kernel that calls it, such as `cdiv` in Figure 20. In Table 4, we find 12 such bugs, and each affects 2 to 4 kernels and 2 to 57 instances. The second case comes from duplicated code, because developers inline the same code across related kernels for operator fusion and performance. Therefore, when a bug lies in this duplicated code (**Type 2**), this bug repeats across every kernel with that code, such as the `off=bid*stride` indexing shared across both kernels in Figure 20. We find 18 such bugs, and each affects 2 to 11 kernels and 2 to 367 instances.

The remaining 36 of the 66 found bugs occur within a single kernel, either in its shared body (**Type 3**) or in a compile-time branch (**Type 4**), and thus affect all or a subset of its instances. First, when a bug lies in the kernel’s shared body (**Type 3**), it compiles into every instance of that kernel, such as `m-m_new` in `loss_fwd_kernel` in Figure 20. In Table 4, we find 18 such bugs, and each affects all instances (1–54) of the kernel. The second case comes from compile-time branches, because developers specialize a kernel template for optional features and tile sizes with compile-time conditions, and each instance compiles only its matching branch. Therefore, when a bug lies in a compile-time branch (**Type 4**), such as `page*stride` under `if (Paged)` in Figure 20, it affects only `instance 3` and leaves `instance 4` unaffected. We find 18 such bugs, and each affects a subset of 1 to 45 instances of the kernel across other parameters such as data types and tile sizes. Consequently, checking a single instance of a kernel misses bugs in other compile-time branches; by verifying every compiled PTX instance, TensorLean catches bugs across all four types.

Beyond the KV-cache corruption in §2 (Figures 1–2), we examine three representative bugs across DeepGEMM, Liger Kernel, and FlashAttention to show how these bugs arise and how TensorLean catches them. Together, they span memory corruption, data races, numerical `NaN`s, and deadlocks.

**Bug 1: Output Corruption and Race in DeepGEMM.** In DeepGEMM, the masked-grouped instances of `sm90_bf16_gemm_impl` and `sm90_fp8_gemm_1d2d_impl` compute `G` MoE experts’ outputs into a global tensor `out[G][M][N]`, with `M` rows per expert. Whenever `M` is not a multiple of 128, a CTA’s last tile overwrites the next expert’s output and causes a data race:

```cpp
1  half out[G][M][N];            // G experts, M rows each
2  __shared__ half smem[128][N]; // 128-row tile per CTA
3  tma = make_tma_2d(out, G * M); // BUG: 2D; FIX: 3D GxMxN
4  TMA_STORE(tma, smem, blockIdx.y*M + blockIdx.x*128);
5  // With G=2, M=200:
6  // CTA(y=0,x=1) writes 128..255 = out[0][128..199]+out[1][0..55]
7  // CTA(y=1,x=0) writes 200..327 = out[1][0..127]
```

After `make_tma_2d` (line 3), `tma` views `out[G][M][N]` as `G*M` contiguous rows, and `TMA_STORE` (line 4) writes each expert `blockIdx.y`’s `M` rows in full 128-row `smem` tiles. With `G=2` and `M=200`, `CTA(y=0,x=1)` writes rows `128..255` and `CTA(y=1,x=0)` concurrently writes rows `200..327`; the two CTAs race on `out[1]`’s first 56 rows (`200..255`) and leave them wrong and nondeterministic. Because `requires` allows any `M>0`, TensorLean finds no `hb` path between the two stores and reports `race`. DeepGEMM duplicates this 2D TMA store across four Hopper and Blackwell GEMM kernels (**Type 2** in Figure 20), so the bug affects each kernel’s masked-grouped instance across any unaligned `M`. Upstream tests miss it because they test only `M=4096`, a multiple of 128.

**Bug 2: Online-Softmax `NaN` in Liger Kernel.** Four loss and log-softmax kernels in Liger Kernel return `NaN` when the first block of a row’s logits is all `-inf`:

```python
1  m, d = -inf, 0.0                # init max & sumexp
2  for X_blk in ...:               # 1st block: X_blk = -inf
3    m_new = max(m, max(X_blk))    # max(-inf, -inf) = -inf
4    #  BUG: m - m_new = -inf - (-inf) = NaN!
5    d = d * exp(m - m_new) + ...  # d = NaN!
6    m = m_new
```

The kernels keep a running maximum `m` over blocks, so after a first block of all `-inf`, line 5 computes `-inf - (-inf)`, which is `NaN`. The `NaN` stays in the running sum `d`, so the row’s loss, log-probabilities, and gradients, as well as the batch’s mean loss, all become `NaN`. When inferring the round-off bound of this subtraction (§4.4), TensorLean finds that both operands can be `-inf` under `requires` and reports a violation of `spec_tol`. Because developers inline this loop across the four kernels’ shared bodies (**Type 2** in Figure 20), the bug affects all 282 autotuned instances of these kernels in Table 4. Masking invalid tokens with `-inf` is standard in PyTorch, but upstream tests use only unmasked random logits.

```cpp
 1  void FlashAttnFwdSm90(...) {
 2    __shared__ mbarrier bar_V, bar_O; // init: phase = 0
 3    if (tid < 32) {                   // producer
 4      for (int w = 0; w < W; ++w) {
 5        bool el = elect_one_sync();   // sync; tid 0: true
 6        bar_O.wait((w+1)%2);          // w=0: pass if phase==0
 7        // BUG: no __syncwarp();      // FIX: __syncwarp()
 8        if (el) TMA_LOAD(V, ..., bar_V);
 9      }
10    } else if (tid >= 128) {          // consumers
11      for (int w = 0; w < W; ++w) {
12        bar_V.wait(w%2);  ...;
13        bar_O.arrive();               // w=0: phase 0 -> 1
14  }}}
```

![Figure 21](figures/fig21_deadlock_hb.png)

> In the original figure, line 7 (the missing warp sync) is highlighted yellow, and lines 5–6 (the deadlocked operations) red.

**Figure 21:** (Bug 3) A latent deadlock in FlashAttention-3’s `FlashAttnFwdSm90` (simplified) and its happens-before graph, with execution order **Steps 1–4**. The yellow line marks the missing warp sync; red marks the deadlocked operations.

**Table 5:** Comparing verification capabilities across GPU kernel verifiers. $^\dagger$: models no architecture-specific operations. $^*$: mathematical equivalence on real-value results with a reference program (PyTorch or a reference kernel).

| | | **TensorLean** | **TensorRace** [tensorrace] | **SentryWard** [sentryward] | **Volta** [volta] | **FaialAA** [faialaa] | **GPUVerify** [GPUVerify] | **Weft** [weft] |
|---|---|---|---|---|---|---|---|---|
| **Kernel Model** | Target Program | PTX | TVM TIR | PTX | PTX | CUDA C++ | CUDA C++, OpenCL | PTX |
| | GPU Architecture | sm_80/90a/100a/120 | sm_90a/120 | sm_100a | sm_80 | N/A† | N/A† | sm_30 |
| | Arithmetic | Floating-Point | N/A | Real | Real | N/A | N/A | N/A |
| | Shapes & Launches | Symbolic | Symbolic | Concrete | Concrete | Symbolic | Symbolic | Concrete |
| **Formally Verified Properties** | Data-Race Freedom | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| | Termination | ✓ | – | ✓ | ✓ | – | – | ✓ |
| | Functional Correctness | ✓ | – | –\* | –\* | – | – | – |
| | Floating-Point Tolerance | ✓ | – | – | – | – | – | – |

**Bug 3: Deadlock in FlashAttention-3.** Figure 21 shows a latent deadlock in FlashAttention-3’s `FlashAttnFwdSm90`, triggered whenever a CTA runs `W>=2` tiles. Here, a producer warp (lines 3–9) loads tiles for consumers (lines 10–13). In tile `w=0`, all 32 producer threads synchronize at line 5 to elect `tid=0` (**Step 1**), and must pass line 6’s wait while `bar_O` is at `phase=0`. Without `__syncwarp()` (line 7), `tid=0` passes the wait alone and loads `V` (**Step 2**), so consumers finish `w=0` and advance `bar_O` to `phase=1` (**Step 3**) before `tid=1..31` reach line 6. Then `tid=1..31` block at line 6 on `phase=1`, and `tid=0` advances to `w=1` and blocks at line 5 waiting for them (**Step 4**), which hangs the kernel. In PTX, threads in a warp progress independently between warp synchronizations [nvidia2026ptx]. When checking happens-before soundness for termination (§4.1–4.2), TensorLean finds no `hb` path from `tid=1..31`’s wait (line 6) to the consumers’ arrive (line 13) at `w=0`, and reports a violation of *NotLapped* under the PTX ISA [nvidia2026ptx, cuda-guide]. Because this code lies in the single-producer-warp branch (**Type 4** in Figure 20), the bug affects three instances on any multi-tile launch (`W>=2`). Upstream tests miss it because `ptxas` reconverges all 32 threads before the wait.

**Summary.** Across all three libraries, upstream tests miss all 66 bugs because they run selected instances under a single compiler and hardware schedule, fixed small shapes, and random inputs. In contrast, TensorLean catches all of them by verifying every compiled PTX instance end to end. First, TensorLean models PTX concurrency and synchronization over the symbolic happens-before graph (§4.1–4.2) across all valid thread interleavings, catching data races, deadlocks, and undefined behaviors masked by `ptxas` or hardware scheduling. Second, TensorLean infers closed-form loop invariants (§5.1) to reason about loops with symbolic bounds across all valid tensor shapes and launches, catching unaligned-tile errors and 32-bit index overflows. Third, TensorLean proves floating-point functional correctness (§4.3–4.4) against the tensor specification (§3) across all valid inputs, catching silent output corruption, unwritten outputs, and `NaN`s.

### 6.3 Comparing with the State-of-the-Art GPU Kernel Verifiers and Bug Detectors

Next, we evaluate TensorLean against state-of-the-art tools on both kernel verification (§6.1) and bug finding (§6.2). We compare verification capabilities across GPU kernel verifiers (Table 5), and measure bug-finding effectiveness against both formal verifiers and bug detectors (Figure 22).

![Figure 22](figures/fig22_time_vs_bugs.png)

**Figure 22:** Time-to-detection across 91 bugs from 16 kernel libraries. Right-hand counts show bugs that the tools Found / Missed / Timeout / Unsupported. $^\dagger$: provided with bug setting.

**Verification Capabilities.** Table 5 compares TensorLean with six GPU kernel verifiers across their kernel models and formally verified properties. FaialAA [faialaa] and GPUVerify [GPUVerify] verify synchronous CUDA C++ or OpenCL source code, Weft [weft] verifies legacy `sm_30` PTX, and TensorRace [tensorrace] verifies TileLang [wang2026tilelang]’s TVM TIR; all four check only data-race freedom or termination without modeling real or floating-point arithmetic. Volta [volta] and SentryWard [sentryward] additionally check equivalence to a reference program on Ampere `sm_80` and Blackwell `sm_100a` PTX, respectively. However, they require *concrete shapes and launches* and fix all tensor dimensions, strides, and grid sizes to constants in each run to unroll loops and resolve branches statically, so each proof covers only one launch and leaves other runtime batch sizes and sequence lengths unverified. Moreover, they treat floating-point instructions as exact real arithmetic, so they cannot bound rounding errors or catch finite-precision overflows and `NaN`s. In contrast, TensorLean models floating-point PTX across Ampere, Hopper, and Blackwell, and verifies all four properties in Table 5 across symbolic shapes and launches.

**Real-World Kernel Bug Suite.** We evaluate bug-finding effectiveness on a suite of 91 unique GPU kernel bugs across 16 open-source libraries. The suite comprises the 66 bugs found by TensorLean (Table 4), 11 from SentryWard [sentryward], nine from M2K [m2k], and five shared by FaialAA [faialaa] and Volta [volta]. We deduplicate overlapping bugs across prior works and exclude those from synthetic microbenchmarks [sentryward, volta, faialaa, GPUVerify, cufuzz, m2k].

**Evaluating Bug-Finding Effectiveness.** Figure 22 evaluates TensorLean and seven publicly available baselines, namely SentryWard, Volta, FaialAA, GPUVerify, NVIDIA’s CUDA Sanitizer [compute-sanitizer], cuFuzz [cufuzz], and M2K [m2k], on the 91 buggy kernels. Each tool runs independently on every buggy kernel: the curves plot the bugs detected over per-kernel execution time, and the right-hand side reports how many of the 91 bugs are *Found*, *Missed*, *Timeout*, and *Unsupported*. Because SentryWard, Volta, and CUDA Sanitizer require concrete inputs or tensor shapes to run, we evaluate each under two settings. First, to reflect practical usage, the default setting runs them on the inputs and shapes from each kernel’s upstream tests. Second, to measure the maximum number of bugs they can detect, the bug setting ($^\dagger$) provides them with exact bug-triggering inputs and tensor shapes. We omit Weft because it supports only legacy `sm_30` PTX.

As shown in Figure 22, all baselines detect at most 17 bugs by default and at most 52 even in the bug setting ($^\dagger$). In contrast, TensorLean detects 89 of the 91 bugs in a single verification run per kernel, with zero missed bugs and zero timeouts. TensorLean finds more bugs than every default baseline within 10 seconds, overtakes every baseline even in the bug setting within 60 seconds, and finds 89 of the 91 bugs within 30 minutes. TensorLean fails to detect only two bugs: one places barrier synchronizations inside runtime-dependent branches (violating *Uniform*, §4.1), and the other relies on unordered shared-memory atomic histograms (§8).

**Table 6:** Line-of-code breakdown of soundness proofs.

| Type | Components | Lean LoC |
|---|---|--:|
| Definition | PTX Operational Semantics (§4.1) | 4.1K |
| | PTX Weak Memory Model (§4.1) | 0.2K |
| | Well-Formedness Conditions (§4.1–4.2) | 0.1K |
| Proof | Soundness of Happens-Before Graph (Theorem 1) | 4.5K |
| | Soundness of Weak-Memory Reduction (Theorem 2) | 1.1K |
| | Soundness of Termination (Theorem 3) | 0.9K |
| | Soundness of Composition (Theorem 4) | 6.5K |
| | Per-Instruction Round-off Bounds (Table 2, §4.4) | 13.4K |
| **Total** | | **30.8K** |

From Figure 22, we first observe that every baseline except CUDA Sanitizer fails to support nearly half or more (44 to 87) of the 91 kernels. This is because they either model only a single GPU architecture or target source code instead of compiled PTX (Table 5). First, SentryWard models Blackwell `sm_100a` PTX, rejecting 57 kernels by default and 53 in the bug setting when they include Ampere `sm_80` kernels, Hopper `sm_90a` `wgmma`, data-dependent branches, or unsupported CuTe and Triton layouts. Similarly, Volta models only synchronous Ampere `sm_80` PTX and rejects 87 kernels. Second, FaialAA and GPUVerify take only synchronous CUDA C++ as their input, so they reject 86 kernels implemented in Python DSLs, CUTLASS templates, or inline PTX. Likewise, cuFuzz instruments CUDA C++ and fails on 44 kernels that use Python DSLs or PTX intrinsics, while M2K compiles CUDA C++ to LLVM IR and rejects 58 kernels using Python DSLs or Hopper/Blackwell features. In contrast, TensorLean and CUDA Sanitizer directly operate on compiled PTX and GPU binaries across Ampere, Hopper, and Blackwell, so both support over 97% of the 91 kernels.

Furthermore, even on supported kernels, the baselines often miss bugs or time out (Figure 22). This is because they rely on fixed test inputs and shapes, use unsound models or narrow runtime checks, or unroll, fuzz, and symbolically explore concrete launches (Table 5). First, SentryWard, Volta, and CUDA Sanitizer use upstream test inputs and shapes that do not trigger input- or shape-dependent bugs, so they miss 13, 3, and 85 bugs. Second, SentryWard$^\dagger$ uses real arithmetic and an incomplete PTX model, and GPUVerify models shared-memory pointers unsoundly [faialaa], so they miss 4 and 2 bugs. Likewise, CUDA Sanitizer$^\dagger$ checks only invalid memory accesses, shared-memory races, and barrier errors, cuFuzz uses CUDA Sanitizer as its oracle with incomplete input fuzzing, and M2K omits read-side race tracking, so they miss 39, 25, and 3 bugs. Third, SentryWard and SentryWard$^\dagger$ unroll concrete launches and cuFuzz repeatedly executes fuzzed launches, so they time out on 4, 15, and 8 large-grid kernels, while M2K’s symbolic execution hits path explosion on 21 complex kernels. In contrast, TensorLean soundly verifies all four properties across symbolic shapes and launches, and detects all 89 supported bugs without timeouts.

### 6.4 Verification Effort

Tables 6–7 summarize the manual proof efforts required for soundness and each verification target.

**Soundness Proofs.** Table 6 breaks TensorLean’s soundness proofs, mechanized in Lean [moura2021lean4] with 30.8K lines of code, into three definitions and five proofs. First, we define the operational PTX semantics over machine states that hold registers, memories, barrier states, and pending asynchronous operations (§4.1). Second, we formalize the PTX weak memory model extending Lustig et al. [ptxmcm] to PTX 9.5 [nvidia2026ptx] (§4.1). Third, we define the well-formedness conditions of §4.1–4.2 over a launch’s synchronization operations and the occurrence of each operation. On these definitions, we prove five results. Theorem 1 guarantees that the order of the symbolic happens-before graph holds in every PTX execution. Theorem 2 guarantees that every weak-memory execution of a data-race-free kernel reaches the same final memory as a sequentially consistent execution. Once TensorLean proves a kernel data-race free, its proofs over the operational semantics hold on the PTX weak memory model. Theorem 3 guarantees that a kernel terminates in every fair execution once TensorLean proves *Fed* and *NoCycle* on the happens-before graph and a ranking function for each loop. Theorem 4 guarantees that what TensorLean proves by symbolically executing each thread group in isolation holds when all thread groups run concurrently. Lastly, we derive a round-off bound for each floating-point PTX instruction (Table 2, §4.4) and prove each bound sound, which takes 13.4K lines. Therefore, once TensorLean verifies a kernel, the kernel satisfies its tensor-level specification in every execution on the PTX weak memory model. The soundness proofs are a one-time effort.

**Table 7:** Line-of-code breakdown of kernel verification effort.

| Components | FA-2 | FA-3 | FA-4 | DeepGEMM | Liger Kernel |
|---|--:|--:|--:|--:|--:|
| Tensor Library | *0.4K, shared by all five* | | | | |
| Tensor Definitions | 0.2K | 0.2K | 0.6K | 0.4K | 1.5K |
| `requires` | 0.1K | 0.1K | 0.2K | 0.2K | 0.1K |
| `spec_math` | 0.1K | 0† | 0.3K | 0.1K | 0.7K |
| `spec_mut` | <0.1K | 0.2K | 0.1K | 0.2K | 0.1K |
| `spec_layout` | 0.9K | 1.6K | 1.9K | 2.5K | 2.7K |
| `spec_tol` | <0.1K | <0.1K | <0.1K | <0.1K | 0.1K |
| **Total Specification** | **1.2K** | **2.1K** | **3.1K** | **3.5K** | **5.3K** |
| Math Lemmas | *0.9K, shared by all five* | | | | |
| Loop Invariants | N/A | <0.1K | <0.1K | 0.1K | N/A |
| VC Splits | 0.3K | 1.2K | 0.5K | 1.2K | <0.1K |
| **Total Proof Hints** | **0.3K** | **1.3K** | **0.5K** | **1.3K** | **<0.1K** |
| **Total Manual Efforts** | **1.5K** | **3.4K** | **3.6K** | **4.8K** | **5.3K** |
| Total Source Impl. | 3.7K | 10.1K | 43.8K | 14.9K | 10.7K |
| **Proof:Code Ratio** | **0.4:1** | **0.3:1** | **0.1:1** | **0.3:1** | **0.5:1** |

† FA-3 reuses FA-2's `spec_math`.

**Tensor-Level Specifications.** Table 7 reports the manual effort required to specify and verify the kernels in each library. All specifications are written with TensorLean’s `Tensor.*` library, which defines PyTorch-style tensor operators such as `Tensor.softmax` and `Tensor.cat` in 0.4K lines (§3). Within each kernel library, the primary manual cost is `spec_layout`, which specifies the memory layout of every tensor for each kernel instance and takes 51–76% of the specification. The tensor-computation specifications (`requires`, `spec_math`, and `spec_mut`) take at most 0.9K lines, and are shared and reused across all instances of a kernel in their verification.

**Assertions as Proof Hints.** As shown in Table 7, assertions take at most 1.3K lines per kernel library, and the math lemmas that they instantiate take 0.9K lines shared across kernel libraries. TensorLean infers the invariants of tile loops automatically (§5.1). The invariants left for developers are those of data-dependent loops, such as dynamic tile schedulers (e.g., Figure 18 in §5.2). They take at most 0.1K lines per kernel library. The remaining assertions are used as VC splits for decomposing large verification conditions into smaller SMT queries. An incorrect assertion fails its own verification condition, so assertions are out of the trusted computing base.

Most importantly, by decoupling tensor computations from memory layouts (Figure 8), TensorLean eliminates duplicated proof effort across kernel libraries, hardware generations, and instances. Across libraries, all kernels share the 1.3K-line `Tensor.*` library and math lemmas. Across generations, rewritten kernels reuse the same tensor operators: from FlashAttention-2 to -4, source code grows $12\times$ from 3.7K to 43.8K lines while manual effort grows only from 1.5K to 3.6K lines, lowering the proof-to-code ratio from 0.4:1 to 0.1:1. Within each kernel, all instances share one tensor computation and one set of assertions, adding only 2–80 lines per instance on average for memory layout and tolerance. Overall, combining specification reuse with automated invariant inference enables TensorLean to verify an entire kernel library in 1.5K–5.3K lines of manual effort for 3.7K–43.8K lines of source, achieving a 0.1:1–0.5:1 proof-to-code ratio.

### 6.5 Verification Performance

**Table 8:** Per-instance verification time breakdown.

| Verification Component | FA-2 | FA-3 | FA-4 | DeepGEMM | Liger Kernel |
|---|--:|--:|--:|--:|--:|
| Data-Race Freedom | 0m09s | 1m17s | 3m43s | 3m01s | 0m33s |
| Termination | 0m05s | 0m30s | 5m04s | 0m27s | 0m07s |
| Functional Correctness | 8m32s | 8m17s | 7m31s | 7m07s | 1m05s |
| Floating-Point Tolerance | 3m15s | 4m36s | 1m55s | 1m13s | 0m32s |
| Loop-Invariant Inference | 0m02s | 0m04s | 0m05s | 0m06s | 0m01s |
| Assertion Verification | 0m08s | 0m28s | 0m11s | 0m16s | 0m01s |
| **Arithmetic Mean** | **12m11s** | **15m12s** | **18m29s** | **12m10s** | **2m19s** |
| Median | 3m04s | 10m38s | 8m38s | 4m22s | 0m29s |
| Max | 48m44s | 53m59s | 74m13s | 77m31s | 17m59s |

Table 8 breaks down TensorLean’s verification time per instance: overall, TensorLean verifies an instance in under 19 minutes on average, with a median of 40 seconds and a maximum of 78 minutes across all 2,068 supported instances.

Across properties, functional correctness and floating-point tolerance dominate TensorLean’s runtime cost, taking over 70% of the end-to-end verification time. This is because verifying them across thousands of PTX instructions requires computing symbolic memory updates against the specification (§4.3) and inductively bounding round-off errors across floating-point operations (§4.4). In contrast, data-race freedom and termination constrain only memory addresses and synchronization, most of which[^7] are independent of values in memory. Thus, most of their proof goals reduce to integer arithmetic queries over launch, thread, and loop indices without symbolic memory states, so TensorLean verifies both properties in under 10 minutes per instance.

Across the libraries, the average end-to-end verification time per kernel instance is 2 minutes on Liger Kernel, 12 minutes on DeepGEMM, and 12, 15, and 18 minutes on FA-2, FA-3, and FA-4. Recall that TensorLean reasons symbolically over the happens-before graph (§4) and loop invariants (§5), so its verification time is independent of input shapes, launch sizes, loop bounds, and thread interleavings. However, verification time grows with a kernel’s thread groups and synchronizations, which generate more proof goals, and with its unrolled PTX instructions, which produce larger symbolic terms. As kernels integrate optimizations across the GPU hierarchy, from single-CTA `bar.sync` to warp-specialized `mbarrier`s and two-CTA cluster barriers, they introduce more thread groups and synchronizations in the happens-before graph. Therefore, the average time to verify data-race freedom and termination rises from 14 seconds on FA-2 to under 2 minutes on FA-3 and about 9 minutes on FA-4. The average time to verify functional correctness and floating-point tolerance is about 10 minutes across FA-2, FA-3, FA-4, and DeepGEMM, compared to under 2 minutes on Liger Kernel.

Finally, Table 8 also reports the detailed time for inferring tile-loop invariants (§5.1) and proving assertion hints (§5.2), which together take under 4% of end-to-end verification time. Invariant inference takes at most 6 seconds because TensorLean derives closed forms directly in Lean without querying SMT solvers. Proving assertions takes under 30 seconds.

## 7 Related Work

**GPU Kernel Verification.** Production GPU kernels owe their performance to (1) dynamic scheduling over runtime shapes to balance work across SMs, (2) asynchronous operations on modern fixed-function units to overlap memory latency with computation, and (3) low-precision floating-point arithmetic for high throughput. Existing GPU kernel verifiers each assume at least one of these features away, requiring static shapes, synchronous memory operations, or exact real arithmetic. GPUVerify [GPUVerify], PUG [pug], FaialAA [faialaa], and Weft [weft] require synchronous memory operations and verify only data-race or deadlock freedom. TensorRace [tensorrace] models asynchronous operations over symbolic shapes on TVM TIR, but verifies only data-race freedom. Volta [volta] and SentryWard [sentryward] check equivalence to a reference kernel or PyTorch program only in exact real arithmetic and under a concrete shape and launch configuration, fixing every loop bound; Volta further requires synchronous memory operations. TxVerify [txverify] formalizes PTX semantics and verifies kernel instances in interactive proofs in Lean 4, yet it treats floating-point instructions as exact real-value functions. It requires 99K–532K lines of Lean per kernel instance, and 1.44 million lines in total to verify 13 kernels. Moreover, its theorems rely on unverified per-kernel assumptions beyond the PTX ISA, such as treating `tcgen05.ld` reads as complete without `tcgen05.wait::ld` [txverifytcld]. Such assumptions can be unsound and hide real bugs: in FlashAttention-4, TensorLean detects unawaited `tcgen05.ld` data races on TMEM in both `dKGemmKernel` [fa4pr3208] and the forward kernel [fa4issue3261], yet TxVerify wrongly proves that forward kernel race-free under its `tcgen05.ld` assumption [txverifyfa4]. Compared to existing work, TensorLean is the first framework to verify the correctness of production kernels, covering arbitrary symbolic shapes and launches, modeling asynchronous instructions, and proving correctness within floating-point tolerances.

Another line of work ensures the kernel’s correctness by construction with domain-specific languages (DSLs). Accelerate [Accelerate], Futhark [futhark], and Lift [lift] use functional data-parallel languages that cannot express conflicting memory accesses. Descend [descend] and cuTile-rs [cutile] leverage Rust-style ownership types to prevent data races. Cypress [Cypress] delegates synchronization to the DSL compiler, which can itself introduce races. These DSLs address concurrency or memory safety, but do not guarantee functional correctness. Kuiper [kuiper] and Exo-GPU [exogpu] ensure functional correctness or schedule equivalence, but assume exact real arithmetic and still trust unverified backend compilers to emit PTX. In contrast, TensorLean verifies kernels’ PTX directly without porting them to a new language, so it checks kernels written in CUDA C++, CuTe DSL [Thakkar_CUTLASS_2023], and Triton [triton] alike and captures bugs introduced by both source code and compilers.

**Dynamic Kernel Bug Detection.** Dynamic tools detect memory and concurrency bugs by monitoring kernel executions on concrete inputs. CUDA Sanitizer [compute-sanitizer] instruments binaries to detect out-of-bounds accesses, uninitialized reads, shared-memory races, and barrier divergence. GPUArmor [gpuarmor] and CuSafe [cusafe] reduce bounds-checking overhead with hardware support or pointer metadata. iGUARD [iGUARD], HiRace [hirace], and SuperCollider [supercollider] extend dynamic race detection to scoped synchronization, global memory, and `TMEM`. Simulee [simulee] and cuFuzz [cufuzz] use evolutionary search or coverage-guided fuzzing to generate inputs that trigger these bugs. However, without a kernel specification, these tools check only generic runtime invariants and cannot express or check functional correctness or floating-point tolerances. They also inspect only concrete runs under actual hardware and `ptxas` schedules, so they miss bugs under untested shapes or PTX interleavings (§6.3) and cannot prove bug freedom. In contrast, TensorLean verifies compiled PTX against tensor-level specifications and proves memory safety, race freedom, termination, and functional correctness within floating-point tolerances across all valid inputs and schedules.

**Correctness of ML Systems.** Beyond GPU kernels, recent work checks correctness across the machine learning (ML) system stack, from ML frameworks, to ML compilers, to GPU hardware. In ML frameworks, TrainVerify [lu2025trainverify] proves that distributed training matches single-device execution. TrainCheck [jiang2025traincheck] checks learned invariants to catch silent training errors, and OpGuard [zhou2026opguard] aligns operator outputs bitwise against a reference run to pinpoint the first divergence. Between frameworks and kernels, M2K [m2k] extracts model shape constraints and symbolically executes CUDA source to detect memory bugs. In ML compilers, TASO [jia2019taso] and Mirage [wu2025mirage] check that tensor-graph rewrites preserve algebraic equivalence, and NNSmith [liu2023nnsmith] uses differential fuzzing to find miscompilations. On GPU hardware, SuperBench [xiong2024superbench] runs validation benchmarks and SDCHunter [zheng2026sdchunter] replays workloads deterministically to identify faulty GPUs that silently corrupt data [ma2025understanding]. TensorLean complements these systems by proving GPU kernels’ race freedom, termination, and functional correctness within floating-point tolerances. It verifies the operator kernels that higher-level verifiers trust and eliminates kernel bugs before deployment.

## 8 Limitations and Future Work

**Limitations.** First, TensorLean verifies single-GPU kernels that compute deterministic mathematical functions. Thus, multi-GPU communication kernels, such as NCCL [nvidia2026nccl] and DeepEP [deepseek2025deepep], and randomized kernels, such as top-$p$ sampling [ye2025flashinfer], are out of scope. Second, TensorLean verifies PTX with uniform group control flow (*Uniform*) and static barrier indices (§4.1). Therefore, it does not support kernels with data-dependent intra-group divergence or runtime-dependent barrier indices. Third, TensorLean is sound but incomplete. Its rules for benign unordered accesses (§4.3) leave returned atomic old values unconstrained across threads, so properties requiring distinct threads to receive distinct counter values cannot be proved, and do not model lock-free handshakes or benign different-value plain races. The worst-case round-off bounds (§4.4) are conservative, so smaller actual rounding errors can still fail verification. Moreover, non-semiring loops (§5.1) and timed-out SMT queries require developer assertions (§5.2).

**Future Work.** First, TensorLean currently requires developers to write `spec_layout` manually (§3). However, compilers for DSLs such as Triton and the CuTe DSL already track tensor layouts during compilation. Extending TensorLean to generate `spec_layout` from this layout configuration can eliminate over 50% of the manual specification effort (§6.4). Second, TensorLean assumes that host code satisfies each kernel’s precondition `requires` (§3). In the future, TensorLean can support compiling `requires` into host-side checks before each launch, thereby catching invalid inputs and host dispatch errors (§6.2) at runtime. Third, TensorLean verifies one kernel at a time (§2). Composing per-kernel specifications (§3) across sequential launches can extend verification to multi-kernel pipelines. Finally, TensorLean models only NVIDIA’s PTX ISA on a single GPU. Extending TensorLean to other GPU architectures, such as AMD, and to multi-GPU kernels remains future work.

[^1]: Due to floating-point rounding, “the same” in a GPU execution means equal within a bound, known as a tolerance.

[^2]: Tensor layouts map tensors to hardware [linearlayouts]. *Memory layouts* map elements to memory addresses, and *distributed layouts* to threads and registers.

[^3]: A property $P$ of kernels is extensional if $(\forall m.\ f(m) = g(m)) \Rightarrow (P(f) \Leftrightarrow P(g))$ for any two kernels $f$ and $g$, where $f(m)$ is the set of final memories of kernel $f$’s executions from memory $m$.

[^4]: The ulp (unit in the last place) of a value is the gap between adjacent floating-point numbers at its magnitude, e.g., $2^{-23}$ for an FP32 value in $[1, 2)$.

[^5]: When $|\mathtt{Z}_{\mathrm{inter}}|$ is below FP32’s smallest normal value $2^{-126}$, the rounding error is an absolute error below $2^{-124}$, which TensorLean includes in $\mathtt{atol}_{\mathtt{Z}}$.

[^6]: We omit FlashAttention-1 [dao2022flashattention], as it has been unmaintained since 2023.

[^7]: When they depend on values in memory (e.g., paged-KV tables or Figure 18’s scheduler), TensorLean reasons about those values using `requires` (§3) for inputs and assertions (§5.2) for runtime updates.

## References

*The bibliography file (`references.bib`) was not part of the provided source, so citations appear as their BibTeX keys in square brackets, e.g. [GPUVerify].*
