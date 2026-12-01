//! Physical verify tickets retain all their staged rows and a single rank handoff.
//! Only shape-sensitive operators select the arithmetic of successive one-row calls.
use super::{HeadRows, RankDevice, ResidentTarget, TargetPlan, Ticket, err};
use crate::cuda::DeviceBuffer;
use crate::executor::hy4::{HIDDEN, STREAMS};
use crate::hy4_cache::VERIFY_ROWS;

struct IndependentQueries<'a, 'c>(&'a mut ResidentTarget<'c>);

impl Drop for IndependentQueries<'_, '_> {
    fn drop(&mut self) {
        for rank in &mut self.0.ranks {
            rank.dev.independent_q1 = false;
        }
    }
}

impl<'c> ResidentTarget<'c> {
    pub(super) fn with_independent_q1<T>(
        &mut self,
        plans: &[&TargetPlan<'_>],
        which: HeadRows,
        run: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        self.usable()?;
        if self.pending.is_some() || which != HeadRows::All {
            return Err("independent Q1 requires a free handoff and logits for every query".into());
        }
        if self.ranks.iter().any(|r| !r.dev.fidelity()) {
            return Err("independent Q1 requires the ordered target arithmetic".into());
        }
        for plan in plans {
            self.validate(plan)?;
            if !plan.is_verification() || plan.rows().len() > VERIFY_ROWS {
                return Err("independent Q1 requires an anchor and up to five proposals in a verification ticket".into());
            }
        }
        let scope = IndependentQueries(self);
        for rank in &mut scope.0.ranks {
            rank.dev.independent_q1 = true;
        }
        run(scope.0)
    }

    /// Verify every submitted row with ordered Q1 arithmetic in its original ticket.
    /// The ordinary cache store can commit any accepted prefix after this call returns.
    pub fn forward_independent_q1_scoped<G>(
        &mut self,
        plan: &TargetPlan<'_>,
        which: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<Vec<f32>, String> {
        self.with_independent_q1(&[plan], which, |target| {
            target.forward_scoped(plan, which, enter)
        })
    }

    /// Use the existing PP2 overlap for two independent verification tickets.
    pub fn forward_independent_q1_pair_scoped<G>(
        &mut self,
        a: &TargetPlan<'_>,
        b: &TargetPlan<'_>,
        which: HeadRows,
        enter: impl FnMut(Ticket, usize) -> G,
    ) -> Result<[Vec<f32>; 2], String> {
        self.with_independent_q1(&[a, b], which, |target| {
            target.forward_pair_scoped(a, b, which, enter)
        })
    }
}

impl<'c> RankDevice<'c> {
    /// The pinned iHC GEMV changes reduction order when the launch grid contains
    /// multiple token rows. The per-row RMS and elementwise residuals have no such branch.
    pub(super) fn ordered_hc(
        &self,
        streams: &DeviceBuffer<'c, u16>,
        weight: &DeviceBuffer<'c, f32>,
        base: &DeviceBuffer<'c, f32>,
        scale: &DeviceBuffer<'c, f32>,
        post: Option<&DeviceBuffer<'c, f32>>,
        hidden: &DeviceBuffer<'c, u16>,
        rows: usize,
    ) -> Result<(), String> {
        let ordered = self.ordered.as_ref().ok_or("missing ordered iHC kernels")?;
        let submit = |x: &DeviceBuffer<'c, u16>,
                      p: Option<&DeviceBuffer<'c, f32>>,
                      out: &DeviceBuffer<'c, u16>,
                      count| {
            match p {
                Some(p) => ordered.hc_pre(&self.stream, x, weight, base, scale, p, out, count),
                None => ordered.hc_head(&self.stream, x, weight, base, scale, out, count),
            }
        };
        if !self.independent_q1() || rows == 1 {
            return submit(streams, post, hidden, rows);
        }
        let width = STREAMS * HIDDEN;
        for row in 0..rows {
            let x = streams.view(row * width, width).map_err(err)?;
            let p = post
                .map(|buf| buf.view(row * STREAMS, STREAMS))
                .transpose()
                .map_err(err)?;
            let out = hidden.view(row * HIDDEN, HIDDEN).map_err(err)?;
            submit(&x, p.as_ref(), &out, 1)?;
        }
        Ok(())
    }
}
