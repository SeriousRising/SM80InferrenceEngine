//! Unit YYYY measurement counter, not for merge: with `SM80_DRAFT_PAD_STATS=1` every sampled
//! drafter proposal is compared with the one the old copy-of-row-0 padding would have built
//! from the same 64 candidates.

use super::sample::{self, Proposal, Sampling};

const PRINT_EVERY: u64 = 4096;

#[derive(Debug, Default)]
pub(super) struct DraftPadStats {
    file_len: usize,
    rows: u64,
    row0_candidate: u64,
    differ: u64,
    tv_sum: f64,
    filled_in_new: u64,
}

impl DraftPadStats {
    pub(super) fn from_env(file_len: usize) -> Option<Self> {
        (std::env::var("SM80_DRAFT_PAD_STATS").as_deref() == Ok("1")).then(|| Self {
            file_len,
            ..Self::default()
        })
    }

    /// `rows` are the head rows `lm_topk` returned, `ids` their mapped tokens, `new` the
    /// proposal drawn from them.
    pub(super) fn record(
        &mut self,
        logits: &[f32],
        rows: &[i32],
        ids: &[i32],
        sampling: &Sampling,
        position: u64,
        new: Option<&Proposal>,
    ) {
        let Some(new) = new else { return };
        let keep = old_candidates(logits, rows, self.file_len);
        let old_logits: Vec<f32> = keep.iter().map(|&index| logits[index]).collect();
        let old_ids: Vec<i32> = keep.iter().map(|&index| ids[index]).collect();
        let old = sample::draft(&old_logits, &old_ids, sampling, position);
        let old_q = old.as_ref().map_or(&[][..], |old| &old.q[..]);
        self.rows += 1;
        self.row0_candidate += u64::from(rows.contains(&0));
        self.differ += u64::from(old_q != new.q.as_slice());
        self.tv_sum += total_variation(old_q, &new.q);
        let filled = |id: &i32| {
            rows.iter()
                .zip(ids)
                .any(|(row, mapped)| mapped == id && *row as usize >= self.file_len)
        };
        self.filled_in_new += u64::from(new.q.iter().any(|(id, _)| filled(id)));
        if self.rows.is_multiple_of(PRINT_EVERY) {
            self.print();
        }
    }

    fn print(&self) {
        eprintln!(
            "draft-pad-stats: rows={} row0_candidate={} differ={} tv_sum={:.6} \
             tv_mean={:.6} filled_in_new={}",
            self.rows,
            self.row0_candidate,
            self.differ,
            self.tv_sum,
            self.tv_sum / self.rows.max(1) as f64,
            self.filled_in_new
        );
    }
}

impl Drop for DraftPadStats {
    fn drop(&mut self) {
        self.print();
    }
}

/// Indices of the candidates the old padding would have kept: no filled row, and with row 0
/// among them nothing below row 0's logit, since its 119 copies took every slot after its ties.
/// shortcut: without row 0 the old list held file rows ranked past the 64 seen here, which
/// cannot be rebuilt; they are left out.
fn old_candidates(logits: &[f32], rows: &[i32], file_len: usize) -> Vec<usize> {
    let floor = rows
        .iter()
        .position(|&row| row == 0)
        .map_or(f32::NEG_INFINITY, |index| logits[index]);
    (0..rows.len())
        .filter(|&index| (rows[index] as usize) < file_len && logits[index] >= floor)
        .collect()
}

fn total_variation(a: &[(i32, f64)], b: &[(i32, f64)]) -> f64 {
    let weight = |q: &[(i32, f64)], id: i32| q.iter().find(|(t, _)| *t == id).map_or(0.0, |w| w.1);
    let only_b: f64 = b
        .iter()
        .filter(|(id, _)| !a.iter().any(|(t, _)| t == id))
        .map(|w| w.1)
        .sum();
    0.5 * (a
        .iter()
        .map(|(id, w)| (w - weight(b, *id)).abs())
        .sum::<f64>()
        + only_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_list_drops_filled_rows_and_everything_below_row_0() {
        // File rows 0..5, filled rows 5.. ; descending logit, lowest row first among ties.
        let rows = [1, 6, 0, 3, 9, 2];
        let logits = [2.0, 1.5, 1.0, 1.0, 0.8, 0.5];
        assert_eq!(old_candidates(&logits, &rows, 5), [0, 2, 3]);
        let rows = [1, 6, 2, 4];
        let logits = [2.0, 1.5, 1.0, 0.5];
        assert_eq!(
            old_candidates(&logits, &rows, 5),
            [0, 2, 3],
            "no row 0: only fills go"
        );
        assert_eq!(
            total_variation(&[(1, 0.5), (2, 0.5)], &[(1, 0.25), (3, 0.75)]),
            0.75
        );
    }
}
