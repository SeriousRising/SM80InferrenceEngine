//! Shadow measurement of lookup drafts (`sm80-serve --lookup-shadow`,
//! Unit PPPP, docs/lookup-shadow.md): at each MTP round, the draft a
//! lookup in the request's own prompt + reply would have given, scored
//! against the tokens the reply then really produced. Nothing here
//! reaches drafting, verification or the reply.

use std::collections::{HashMap, VecDeque};

const NGRAM: usize = 4;
const MAX_MATCH: usize = 64;
const DRAFT: usize = 8;
/// Earlier occurrences of the last 4 tokens that a lookup compares.
const CANDIDATES: usize = 8;

fn ngram_hash(ngram: &[i32]) -> u64 {
    ngram.iter().fold(0xcbf2_9ce4_8422_2325, |hash, token| {
        (hash ^ u64::from(*token as u32)).wrapping_mul(0x100_0000_01b3)
    })
}

struct LookupIndex {
    tokens: Vec<i32>,
    /// Hash of `tokens[i - 4..i]` -> `i`, for the most recent such `i`
    /// that has a token at it.
    after: HashMap<u64, u32>,
    /// `previous[i]`: the entry `after` held before `i` replaced it (0 for
    /// none), so the occurrences of one 4-token group form a chain.
    previous: Vec<u32>,
}

impl LookupIndex {
    fn with_capacity(tokens: usize) -> Self {
        Self {
            tokens: Vec::with_capacity(tokens),
            after: HashMap::with_capacity(tokens),
            previous: Vec::with_capacity(tokens),
        }
    }

    fn push(&mut self, token: i32) {
        let end = self.tokens.len();
        // An n-gram enters the map only once a token follows it, so the
        // last 4 tokens can never be found as their own occurrence.
        let previous = if end >= NGRAM {
            self.after
                .insert(ngram_hash(&self.tokens[end - NGRAM..]), end as u32)
        } else {
            None
        };
        self.previous.push(previous.unwrap_or(0));
        self.tokens.push(token);
    }

    /// The longest match among the 8 most recent earlier occurrences of
    /// the last 4 tokens, the more recent one on a tie: (match length
    /// going backwards, capped at 64; index of the token that followed
    /// it). The most recent occurrence alone is often a short unrelated
    /// one (a newline and its indent) inside a longer copy.
    fn lookup(&self) -> Option<(usize, usize)> {
        let suffix = self.tokens.len().checked_sub(NGRAM)?;
        let mut hit = *self.after.get(&ngram_hash(&self.tokens[suffix..]))? as usize;
        let mut best = None;
        for _ in 0..CANDIDATES {
            if hit == 0 {
                break;
            }
            let matched = self.tokens[..hit]
                .iter()
                .rev()
                .zip(self.tokens.iter().rev())
                .take(MAX_MATCH)
                .take_while(|(earlier, last)| earlier == last)
                .count();
            // Fewer than 4 equal tokens is a hash collision.
            if matched >= NGRAM && best.is_none_or(|(longest, _)| matched > longest) {
                best = Some((matched, hit));
            }
            hit = self.previous[hit] as usize;
        }
        best
    }
}

/// One match-length bucket: rounds, and over those rounds the drafts
/// the MTP round accepted and the lookup draft's correct prefix at
/// width 4 and width 8.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LookupBucket {
    pub rounds: u64,
    pub mtp: u64,
    pub a4: u64,
    pub a8: u64,
}

/// Buckets by match length: unmatched, 4-7, 8-15, 16 and over.
pub type LookupTotals = [LookupBucket; 4];

pub(super) struct LookupShadow {
    index: LookupIndex,
    prompt_tokens: usize,
    index_ms: f64,
    /// Matched rounds whose 8 truth tokens are not all there yet:
    /// (sequence length at the round, hit, bucket).
    pending: VecDeque<(usize, usize, usize)>,
    pub totals: LookupTotals,
}

impl LookupShadow {
    /// `first` is the reply token the prefill produced.
    pub fn new(prompt: &[i64], first: i32) -> Self {
        let started = std::time::Instant::now();
        let mut index = LookupIndex::with_capacity(prompt.len() + 1);
        for id in prompt {
            index.push(*id as i32);
        }
        index.push(first);
        Self {
            index,
            prompt_tokens: prompt.len(),
            index_ms: started.elapsed().as_secs_f64() * 1e3,
            pending: VecDeque::new(),
            totals: LookupTotals::default(),
        }
    }

    /// One MTP round, before its tokens are pushed: its match-length
    /// bucket, to pass to [`Self::credit`] once the round's tokens are in.
    pub fn round(&mut self) -> usize {
        let bucket = match self.index.lookup() {
            None => 0,
            Some((matched, hit)) => {
                let bucket = 1 + usize::from(matched >= 8) + usize::from(matched >= 16);
                self.pending
                    .push_back((self.index.tokens.len(), hit, bucket));
                bucket
            }
        };
        self.totals[bucket].rounds += 1;
        bucket
    }

    /// The drafts the MTP round got into the reply. A round cut short by
    /// `max_tokens` or an end token passes only those that were emitted,
    /// the same tokens the lookup draft is scored against.
    pub fn credit(&mut self, bucket: usize, mtp: usize) {
        self.totals[bucket].mtp += mtp as u64;
    }

    pub fn push(&mut self, token: i32) {
        self.index.push(token);
        while let Some(&(at, ..)) = self.pending.front()
            && at + DRAFT <= self.index.tokens.len()
        {
            self.score_front();
        }
    }

    /// Request end: scores the remaining rounds against the truth there is.
    pub fn finish(&mut self) {
        while !self.pending.is_empty() {
            self.score_front();
        }
    }

    fn score_front(&mut self) {
        let Some((at, hit, bucket)) = self.pending.pop_front() else {
            return;
        };
        let tokens = &self.index.tokens;
        // The draft as it stood at the round: it ends where the sequence
        // ended then.
        let draft = &tokens[hit..(hit + DRAFT).min(at)];
        let a8 = draft
            .iter()
            .zip(&tokens[at..])
            .take_while(|(draft, truth)| draft == truth)
            .count();
        self.totals[bucket].a4 += a8.min(4) as u64;
        self.totals[bucket].a8 += a8 as u64;
    }

    /// `drafts` is the MTP draft count the `mtp` sums are out of; `end` says how the request ended.
    pub fn line(&self, drafts: usize, end: &str) -> String {
        let [unmatched, l4, l8, l16] = self.totals;
        let bucket = |b: LookupBucket| format!("({},{},{},{})", b.rounds, b.mtp, b.a4, b.a8);
        format!(
            "sm80-serve lookup-shadow: prompt_tokens={} reply_tokens={} index_ms={:.3} rounds={} \
             unmatched=({},{}) l4={} l8={} l16={} k={drafts} end={end}",
            self.prompt_tokens,
            self.index.tokens.len() - self.prompt_tokens,
            self.index_ms,
            self.totals.iter().map(|bucket| bucket.rounds).sum::<u64>(),
            unmatched.rounds,
            unmatched.mtp,
            bucket(l4),
            bucket(l8),
            bucket(l16),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(tokens: &[i32]) -> LookupIndex {
        let mut index = LookupIndex::with_capacity(tokens.len());
        for token in tokens {
            index.push(*token);
        }
        index
    }

    #[test]
    fn lookup_finds_the_most_recent_earlier_occurrence() {
        // 1 2 3 4 occurs at 0, at 5 and as the suffix; the one at 5 wins.
        let found = index(&[1, 2, 3, 4, 50, 1, 2, 3, 4, 60, 1, 2, 3, 4]).lookup();
        assert_eq!(found, Some((4, 9)));
        assert_eq!(index(&[1, 2, 3, 4, 5, 6, 7, 8]).lookup(), None);
        assert_eq!(index(&[1, 2, 3]).lookup(), None);
        assert_eq!(index(&[]).lookup(), None);
    }

    #[test]
    fn lookup_never_matches_the_suffix_itself() {
        // The only occurrence of the last 4 tokens is the suffix.
        assert_eq!(index(&[9, 8, 1, 2, 3, 4]).lookup(), None);
        // Overlapping occurrence one token back: a hit, with one token after it.
        assert_eq!(index(&[7, 7, 7, 7, 7]).lookup(), Some((4, 4)));
    }

    #[test]
    fn lookup_rejects_a_hash_collision() {
        let mut index = index(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(index.lookup(), None);
        // Forced collision: the suffix's hash points after 1 2 3 4.
        index.after.insert(ngram_hash(&[6, 7, 8, 9]), 4);
        assert_eq!(index.lookup(), None);
        // A true entry at the same place is a hit.
        index.tokens[..4].copy_from_slice(&[6, 7, 8, 9]);
        assert_eq!(index.lookup(), Some((4, 4)));
    }

    #[test]
    fn match_length_counts_backwards_and_caps_at_64() {
        // 0 1 2 3 4 5 6 | 99 | 1 2 3 4 5 6: six tokens match, then 0 != 99.
        let found = index(&[0, 1, 2, 3, 4, 5, 6, 99, 1, 2, 3, 4, 5, 6]).lookup();
        assert_eq!(found, Some((6, 7)));
        // The match runs into the start of the sequence.
        let found = index(&[1, 2, 3, 4, 5, 99, 1, 2, 3, 4, 5]).lookup();
        assert_eq!(found, Some((5, 5)));
        let run: Vec<i32> = (0..100).collect();
        let twice = [run.clone(), vec![-1], run.clone()].concat();
        assert_eq!(index(&twice).lookup(), Some((64, 100)));
        let twice = [&run[..63], &[-1][..], &run[..63]].concat();
        assert_eq!(index(&twice).lookup(), Some((63, 63)));
    }

    #[test]
    fn index_extends_with_emitted_tokens() {
        let mut shadow = LookupShadow::new(&[1, 2, 3, 4, 5, 6, 7], 8);
        assert_eq!(shadow.index.lookup(), None);
        for token in [9, 5, 6, 7] {
            shadow.push(token);
        }
        assert_eq!(shadow.index.lookup(), None, "5 6 7 8 != 9 5 6 7");
        shadow.push(8);
        // 5 6 7 8 was completed by the first reply token; 9 followed it.
        assert_eq!(shadow.index.lookup(), Some((4, 8)));
        // An occurrence wholly inside the reply replaces the older one.
        for token in [40, 5, 6, 7, 8] {
            shadow.push(token);
        }
        assert_eq!(shadow.index.lookup(), Some((4, 13)));
        assert_eq!(shadow.index.tokens[13], 40);
    }

    #[test]
    fn draft_is_shorter_than_8_near_the_end_and_scores_what_exists() {
        // 1 2 3 4 | 5 6 | 1 2 3 4: only 5 6 1 2 3 4 follow the hit.
        let mut shadow = LookupShadow::new(&[1, 2, 3, 4, 5, 6, 1, 2, 3], 4);
        let bucket = shadow.round();
        shadow.credit(bucket, 3);
        assert_eq!(shadow.pending, [(10, 4, 1)]);
        // Truth repeats the draft and goes on: only its 6 tokens count,
        // although the sequence has since grown past the draft's end.
        for token in [5, 6, 1, 2, 3, 4, 5, 6] {
            assert_eq!(shadow.totals[1].a8, 0, "scored only with 8 truth tokens");
            shadow.push(token);
        }
        assert!(shadow.pending.is_empty());
        let l4 = LookupBucket {
            rounds: 1,
            mtp: 3,
            a4: 4,
            a8: 6,
        };
        assert_eq!(
            shadow.totals,
            [
                LookupBucket::default(),
                l4,
                Default::default(),
                Default::default()
            ]
        );
        let line = shadow.line(4, "finished");
        assert_eq!(
            line.split_once("index_ms=").unwrap().0,
            "sm80-serve lookup-shadow: prompt_tokens=9 reply_tokens=9 "
        );
        assert!(
            line.ends_with(
                " rounds=1 unmatched=(0,0) l4=(1,3,4,6) l8=(0,0,0,0) l16=(0,0,0,0) k=4 end=finished"
            ),
            "{line}"
        );
    }

    #[test]
    fn lookup_takes_the_longest_of_the_eight_most_recent_occurrences() {
        // 5 6 7 8 follows 1 2 3 4 at the start and stands alone after 90:
        // the nearer occurrence matches 4 tokens, the older one all 8.
        let copy = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut tokens = copy.to_vec();
        tokens.extend([90, 5, 6, 7, 8, 91]);
        tokens.extend(copy);
        assert_eq!(index(&tokens).lookup(), Some((8, 8)));
        // Eight nearer short occurrences: the long one is the ninth back
        // and is not compared.
        let mut tokens = copy.to_vec();
        for block in 0..8 {
            tokens.extend([90 + block, 5, 6, 7, 8]);
        }
        tokens.push(99);
        tokens.extend(copy);
        assert_eq!(index(&tokens).lookup(), Some((4, 48)));
    }

    #[test]
    fn buckets_split_at_match_lengths_8_and_16() {
        for (length, bucket) in [(4, 1), (7, 1), (8, 2), (15, 2), (16, 3), (40, 3)] {
            // 1..=length, a separator, then 1..=length again as the suffix.
            let mut prompt: Vec<i64> = (1..=length).collect();
            prompt.push(0);
            prompt.extend(1..length);
            let mut shadow = LookupShadow::new(&prompt, length as i32);
            assert_eq!(shadow.round(), bucket, "match length {length}");
        }
    }
}
