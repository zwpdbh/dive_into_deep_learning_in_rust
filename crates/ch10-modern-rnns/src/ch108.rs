//! §10.8 Beam Search
//! https://d2l.ai/chapter_recurrent-modern/beam-search.html
//!
//! ══════════════════════════════════════════════════════════════════════════
//! WHAT THIS SECTION IS ABOUT
//! ══════════════════════════════════════════════════════════════════════════
//! Decoding strategies for seq2seq lie on a spectrum:
//!
//!   GREEDY     — argmax each step; cost O(|Y|·T′); NOT guaranteed to find
//!                the most likely SEQUENCE (the best token at step t can
//!                lead to a worse continuation)
//!   EXHAUSTIVE — enumerate all |Y|^T′ sequences; optimal but impossible
//!                (10⁴⁰ sequences for a small 10⁴-word vocab, T′=10)
//!   BEAM SEARCH— keep the k best PARTIAL sequences at every step;
//!                cost O(k·|Y|·T′); greedy is the k=1 special case
//!
//! Final candidate ranking uses a length-penalized log-probability
//! (the book's eq. 10.8.4):  (1/L^α)·Σ log P(y_t | …),  α usually 0.75.
//!
//! The current edition of the book is text-only for this section; the toy
//! demo below is the CLASSIC d2l beam-search code example (2019 edition):
//! tiny hand-made per-step vocab distributions, k=2. Pure Vec<f64> math —
//! no tensors needed.
//!
//! Run with: cargo run -p d2l-cli -- ch108

/// Python (d2l, classic edition):
///   def beam_search(c, k):
///       # c: per-time-step token probability vectors, 1-indexed by step
///       sequences = [[list(), 1.0]]
///       for t in range(1, 4):              # 3 time steps
///           all_candidates = list()
///           for seq, score in sequences:
///               for j in range(len(c[t])):  # vocabulary
///                   candidate = [seq + [j], score * -math.log(c[t][j])]
///                   all_candidates.append(candidate)
///           ordered = sorted(all_candidates, key=lambda tup: tup[1])
///           sequences = ordered[:k]
///       return sequences
///
/// Scores are NEGATIVE log-probabilities (lower = better): since
/// probabilities multiply, scores ADD.
///
/// DEVIATION: the classic code initializes score = 1.0 and MULTIPLIES by
/// -log p each step; the standard (equivalent-ranking) form initializes 0.0
/// and ADDS -log p, which is what real decoders use — and what the
/// length-penalized final score below assumes. For this `c` both pick the
/// same beams; we use the standard form.
fn beam_search(c: &[Vec<f64>], k: usize) -> Vec<(Vec<usize>, f64)> {
    let mut sequences: Vec<(Vec<usize>, f64)> = vec![(Vec::new(), 0.0)];
    for (t, probs) in c.iter().enumerate() {
        let mut all_candidates: Vec<(Vec<usize>, f64)> = Vec::new();
        for (seq, score) in &sequences {
            for (j, &p) in probs.iter().enumerate() {
                let mut candidate = seq.clone();
                candidate.push(j);
                all_candidates.push((candidate, score + -p.ln()));
            }
        }
        // Python's `sorted` is stable; total_cmp keeps this deterministic.
        all_candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
        sequences = all_candidates.into_iter().take(k).collect();
        let trace = sequences
            .iter()
            .map(|(seq, score)| format!("{seq:?} (score {score:.3})"))
            .collect::<Vec<_>>()
            .join(", ");
        println!("  step {}: beam = {trace}", t + 1);
    }
    sequences
}

/// The book's final ranking (eq. 10.8.4): length-penalized log-probability,
/// (1/L^α)·Σ log P — here applied to the beam's finished candidates.
/// Our scores are negative Σ log P, so the score to MAXIMIZE is −score/L^α.
fn length_penalized_score(neg_log_prob: f64, len: usize, alpha: f64) -> f64 {
    -neg_log_prob / (len as f64).powf(alpha)
}

pub fn run() {
    println!("=== §10.8 Beam search: the classic toy example ===");

    // Python (d2l, classic edition):
    //   c = {1: [0.1, 0.3, 0.6, 0.1],
    //        2: [0.1, 0.2, 0.7],
    //        3: [0.2, 0.5, 0.2, 0.1]}
    //   beam_search(c, 2)
    let c = [
        vec![0.1, 0.3, 0.6, 0.1], // step 1: 4-token vocab
        vec![0.1, 0.2, 0.7],      // step 2: 3-token vocab
        vec![0.2, 0.5, 0.2, 0.1], // step 3
    ];
    let k = 2;
    println!("distributions c = {c:?}, beam size k = {k}\n");

    let beam = beam_search(&c, k);
    println!("\nfinal candidates:");
    for (seq, score) in &beam {
        println!(
            "  {seq:?}  -log P = {score:.3}   prob = {:.4}   L^0.75-penalized = {:.3}",
            (-score).exp(),
            length_penalized_score(*score, seq.len(), 0.75)
        );
    }

    // Greedy = beam search with k = 1 — the special case from the book.
    let greedy = beam_search(&c, 1);
    println!(
        "\nk=1 (greedy)  : {:?}  -log P = {:.3}  — same first step ({:?}),",
        greedy[0].0, greedy[0].1, beam[0].0[0]
    );
    println!("but no second chance at later steps.");

    println!("\nReading the trace: at each step the beam keeps the k best PREFIXES");
    println!("by cumulative -log P; a prefix that looks best at step 1 can lose");
    println!("by step 3 (greedy's flaw, the book's Fig. 10.8.1 vs 10.8.2).");
    println!("Applied to a real decoder, c[t] would be ch107's softmax outputs");
    println!("per step; exercise 2 of the book is exactly that wiring.");
}
